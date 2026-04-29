#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from round5_snackpack_pairs import (
    SNACKPACK_PRODUCTS,
    annualized_like_sharpe,
    file_fingerprint,
    find_repo_root,
    load_snackpack_prices,
    max_drawdown,
    pivot_snackpack_prices,
    round5_price_files,
)


CACHE_VERSION = 1


@dataclass(frozen=True)
class MispricingResult:
    summary: pd.DataFrame
    curve: pd.DataFrame
    overlay: pd.DataFrame
    cache_dir: Path
    metadata: dict
    used_cache: bool


def safe_pca_state(window: pd.DataFrame, n_factors: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    mean = window.mean(axis=0).to_numpy(dtype=float)
    std = window.std(axis=0, ddof=1).to_numpy(dtype=float)
    values = window.to_numpy(dtype=float)
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and np.isfinite(values).all()):
        return None
    if np.any(std <= 0):
        return None

    standardized = (values - mean) / std
    _, _, vt = np.linalg.svd(standardized, full_matrices=False)
    loadings = vt[:n_factors].T
    return loadings, mean, std


def project_to_benchmark(
    log_price: np.ndarray,
    loadings: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    current_z = (log_price - mean) / std
    fair_z = loadings @ (loadings.T @ current_z)
    residual_z = current_z - fair_z
    fair_log_price = mean + fair_z * std
    return fair_log_price, residual_z


def neutralize_and_clip(raw_target: np.ndarray, loadings: np.ndarray, position_limit: int) -> np.ndarray:
    target = np.asarray(raw_target, dtype=float)
    target = target - loadings @ (loadings.T @ target)

    max_abs = float(np.nanmax(np.abs(target))) if target.size else 0.0
    if math.isfinite(max_abs) and max_abs > position_limit:
        target = target * float(position_limit) / max_abs

    return np.clip(np.rint(target), -position_limit, position_limit).astype(int)


def positions_to_row(target: np.ndarray, prefix: str = "target") -> dict:
    return {f"{prefix}_{product}": int(value) for product, value in zip(SNACKPACK_PRODUCTS, target)}


def simulate_mispricing_strategy(
    mids: pd.DataFrame,
    half_spreads: pd.DataFrame,
    *,
    lookback: int,
    min_periods: int,
    n_factors: int,
    entry_z: float,
    exit_z: float,
    target_scale: float,
    fit_interval: int,
    rebalance_interval: int,
    position_limit: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    curve_rows = []
    overlay_rows = []

    for day, mids_day in mids.groupby(level="day"):
        half_spreads_day = half_spreads.loc[mids_day.index]
        prices = mids_day[SNACKPACK_PRODUCTS]
        log_prices = np.log(prices)
        current_target = np.zeros(len(SNACKPACK_PRODUCTS), dtype=int)
        pca_state: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        for i, idx in enumerate(prices.index):
            timestamp = int(idx[1])
            price_vec = prices.iloc[i].to_numpy(dtype=float)
            log_vec = log_prices.iloc[i].to_numpy(dtype=float)
            prev_price_vec = prices.iloc[i - 1].to_numpy(dtype=float) if i > 0 else price_vec
            price_diff = price_vec - prev_price_vec
            gross_pnl = float(current_target @ price_diff)

            if i >= min_periods and (pca_state is None or i % fit_interval == 0):
                window = log_prices.iloc[max(0, i - lookback):i]
                if len(window) >= min_periods:
                    next_state = safe_pca_state(window, n_factors=n_factors)
                    if next_state is not None:
                        pca_state = next_state

            fair_log_vec = np.full(len(SNACKPACK_PRODUCTS), np.nan)
            residual_z = np.full(len(SNACKPACK_PRODUCTS), np.nan)
            if pca_state is not None:
                loadings, mean, std = pca_state
                fair_log_vec, residual_z = project_to_benchmark(log_vec, loadings, mean, std)

            new_target = current_target.copy()
            if i == len(prices) - 1:
                new_target = np.zeros_like(current_target)
            elif pca_state is not None and i % rebalance_interval == 0 and np.isfinite(residual_z).all():
                loadings, _, _ = pca_state
                raw_target = current_target.astype(float)
                for j, score in enumerate(residual_z):
                    if abs(score) >= entry_z:
                        raw_target[j] = -target_scale * score
                    elif abs(score) <= exit_z:
                        raw_target[j] = 0.0
                new_target = neutralize_and_clip(raw_target, loadings, position_limit)

            delta = new_target - current_target
            cost = float(np.abs(delta) @ half_spreads_day.iloc[i].fillna(0).to_numpy(dtype=float))
            net_pnl = gross_pnl - cost
            current_target = new_target

            curve_rows.append(
                {
                    "day": int(day),
                    "timestamp": timestamp,
                    "gross_pnl": gross_pnl,
                    "transaction_cost": cost,
                    "net_pnl": net_pnl,
                    "position_change": int(np.abs(delta).sum()),
                    "max_abs_mispricing_z": float(np.nanmax(np.abs(residual_z)))
                    if np.isfinite(residual_z).any()
                    else np.nan,
                    **positions_to_row(current_target),
                }
            )

            fair_prices = np.exp(fair_log_vec)
            log_mispricing = log_vec - fair_log_vec
            for product_idx, product in enumerate(SNACKPACK_PRODUCTS):
                overlay_rows.append(
                    {
                        "day": int(day),
                        "timestamp": timestamp,
                        "product": product,
                        "mid_price": float(price_vec[product_idx]),
                        "fair_price": float(fair_prices[product_idx])
                        if math.isfinite(fair_prices[product_idx])
                        else np.nan,
                        "log_mispricing": float(log_mispricing[product_idx])
                        if math.isfinite(log_mispricing[product_idx])
                        else np.nan,
                        "mispricing_bps": float(10_000.0 * log_mispricing[product_idx])
                        if math.isfinite(log_mispricing[product_idx])
                        else np.nan,
                        "mispricing_z": float(residual_z[product_idx])
                        if math.isfinite(residual_z[product_idx])
                        else np.nan,
                        "target": int(current_target[product_idx]),
                    }
                )

    curve = pd.DataFrame(curve_rows)
    overlay = pd.DataFrame(overlay_rows)
    min_day = int(curve["day"].min())
    curve["plot_time"] = (curve["day"].astype(int) - min_day) * 1_000_000 + curve["timestamp"]
    overlay["plot_time"] = (overlay["day"].astype(int) - min_day) * 1_000_000 + overlay["timestamp"]
    curve["equity"] = curve["net_pnl"].cumsum()
    curve["gross_equity"] = curve["gross_pnl"].cumsum()
    return curve, overlay


def summarize_curve(curve: pd.DataFrame) -> pd.DataFrame:
    target_cols = [f"target_{product}" for product in SNACKPACK_PRODUCTS]
    equity = curve["equity"]
    summary = {
        "final_gross_pnl": float(curve["gross_equity"].iloc[-1]),
        "total_transaction_cost": float(curve["transaction_cost"].sum()),
        "final_net_pnl": float(equity.iloc[-1]),
        "max_drawdown": max_drawdown(equity),
        "sharpe_like": annualized_like_sharpe(curve["net_pnl"]),
        "position_change_ticks": int((curve["position_change"] > 0).sum()),
        "total_position_change": int(curve["position_change"].sum()),
        "active_fraction": float((curve[target_cols].abs().sum(axis=1) > 0).mean()),
        "mean_abs_position": float(curve[target_cols].abs().mean(axis=1).mean()),
        "mean_abs_mispricing_z": float(curve["max_abs_mispricing_z"].abs().mean()),
    }
    return pd.DataFrame([summary])


def compute_mispricing_test(
    root: Path,
    *,
    lookback: int = 600,
    min_periods: int | None = None,
    n_factors: int = 1,
    entry_z: float = 2.5,
    exit_z: float = 0.75,
    target_scale: float = 2.0,
    fit_interval: int = 50,
    rebalance_interval: int = 100,
    position_limit: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    min_periods = min_periods or max(50, lookback // 2)
    prices = load_snackpack_prices(root)
    mids, half_spreads = pivot_snackpack_prices(prices)
    curve, overlay = simulate_mispricing_strategy(
        mids,
        half_spreads,
        lookback=lookback,
        min_periods=min_periods,
        n_factors=n_factors,
        entry_z=entry_z,
        exit_z=exit_z,
        target_scale=target_scale,
        fit_interval=fit_interval,
        rebalance_interval=rebalance_interval,
        position_limit=position_limit,
    )
    summary = summarize_curve(curve)
    return summary, curve, overlay


def cache_stem(
    *,
    lookback: int,
    min_periods: int,
    n_factors: int,
    entry_z: float,
    exit_z: float,
    target_scale: float,
    fit_interval: int,
    rebalance_interval: int,
    position_limit: int,
) -> str:
    return (
        f"snackpack_mispricing_lb{lookback}_min{min_periods}_f{n_factors}_"
        f"entry{entry_z:g}_exit{exit_z:g}_scale{target_scale:g}_"
        f"fit{fit_interval}_reb{rebalance_interval}_limit{position_limit}"
    ).replace(".", "p")


def expected_metadata(
    root: Path,
    *,
    lookback: int,
    min_periods: int,
    n_factors: int,
    entry_z: float,
    exit_z: float,
    target_scale: float,
    fit_interval: int,
    rebalance_interval: int,
    position_limit: int,
) -> dict:
    return {
        "cache_version": CACHE_VERSION,
        "products": SNACKPACK_PRODUCTS,
        "lookback": int(lookback),
        "min_periods": int(min_periods),
        "n_factors": int(n_factors),
        "entry_z": float(entry_z),
        "exit_z": float(exit_z),
        "target_scale": float(target_scale),
        "fit_interval": int(fit_interval),
        "rebalance_interval": int(rebalance_interval),
        "position_limit": int(position_limit),
        "price_files": file_fingerprint(round5_price_files(root)),
    }


def compute_or_load_mispricing_test(
    root: Path | None = None,
    *,
    lookback: int = 600,
    min_periods: int | None = None,
    n_factors: int = 1,
    entry_z: float = 2.5,
    exit_z: float = 0.75,
    target_scale: float = 2.0,
    fit_interval: int = 50,
    rebalance_interval: int = 100,
    position_limit: int = 10,
    cache_dir: Path | None = None,
    force: bool = False,
) -> MispricingResult:
    root = find_repo_root(root)
    min_periods = min_periods or max(50, lookback // 2)
    cache_dir = cache_dir or root / "research" / "round5" / "snackpack" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    stem = cache_stem(
        lookback=lookback,
        min_periods=min_periods,
        n_factors=n_factors,
        entry_z=entry_z,
        exit_z=exit_z,
        target_scale=target_scale,
        fit_interval=fit_interval,
        rebalance_interval=rebalance_interval,
        position_limit=position_limit,
    )
    summary_path = cache_dir / f"{stem}_summary.csv"
    curve_path = cache_dir / f"{stem}_curve.csv.gz"
    overlay_path = cache_dir / f"{stem}_overlay.csv.gz"
    metadata_path = cache_dir / f"{stem}.metadata.json"
    metadata = expected_metadata(
        root,
        lookback=lookback,
        min_periods=min_periods,
        n_factors=n_factors,
        entry_z=entry_z,
        exit_z=exit_z,
        target_scale=target_scale,
        fit_interval=fit_interval,
        rebalance_interval=rebalance_interval,
        position_limit=position_limit,
    )

    if (
        not force
        and summary_path.exists()
        and curve_path.exists()
        and overlay_path.exists()
        and metadata_path.exists()
    ):
        cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if cached_metadata == metadata:
            summary = pd.read_csv(summary_path)
            curve = pd.read_csv(curve_path)
            overlay = pd.read_csv(overlay_path)
            return MispricingResult(summary, curve, overlay, cache_dir, metadata, used_cache=True)

    summary, curve, overlay = compute_mispricing_test(
        root,
        lookback=lookback,
        min_periods=min_periods,
        n_factors=n_factors,
        entry_z=entry_z,
        exit_z=exit_z,
        target_scale=target_scale,
        fit_interval=fit_interval,
        rebalance_interval=rebalance_interval,
        position_limit=position_limit,
    )
    summary.to_csv(summary_path, index=False)
    curve.to_csv(curve_path, index=False, compression="gzip")
    overlay.to_csv(overlay_path, index=False, compression="gzip")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return MispricingResult(summary, curve, overlay, cache_dir, metadata, used_cache=False)


def plot_mispricing_overlay(
    overlay: pd.DataFrame,
    *,
    products: list[str] | None = None,
    sample_every: int = 5,
):
    products = products or SNACKPACK_PRODUCTS
    fig, axes = plt.subplots(
        len(products),
        1,
        figsize=(16, 2.7 * len(products)),
        sharex=True,
        constrained_layout=True,
    )
    if len(products) == 1:
        axes = [axes]

    for ax, product in zip(axes, products):
        product_df = overlay[overlay["product"] == product].sort_values("plot_time")
        if sample_every and sample_every > 1:
            product_df = product_df.iloc[::sample_every]
        ax.plot(product_df["plot_time"], product_df["mid_price"], lw=0.9, label="mid")
        ax.plot(product_df["plot_time"], product_df["fair_price"], lw=0.9, label="PCA fair", alpha=0.85)
        ax.set_title(product, loc="left", fontsize=10)
        ax.set_ylabel("price")
        ax.margins(x=0)
        resid_ax = ax.twinx()
        resid_ax.plot(
            product_df["plot_time"],
            product_df["mispricing_z"],
            color="#d62728",
            lw=0.55,
            alpha=0.35,
            label="mispricing z",
        )
        resid_ax.axhline(0, color="0.35", lw=0.5, alpha=0.4)
        resid_ax.set_ylabel("z", color="#d62728")
        resid_ax.tick_params(axis="y", colors="#d62728")

    axes[0].legend(loc="upper right", ncols=2, frameon=True)
    axes[-1].set_xlabel("session timestamp")
    fig.suptitle("Snack-pack mid price vs PCA benchmark fair price", fontsize=15, fontweight="bold")
    return axes


def plot_mispricing_pnl(curve: pd.DataFrame, *, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 7))
    ax.plot(curve["plot_time"], curve["gross_equity"], lw=0.9, ls="--", alpha=0.65, label="gross")
    ax.plot(curve["plot_time"], curve["equity"], lw=1.3, label="net after half-spread costs")
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_title("Snack-pack PCA benchmark mispricing strategy PnL")
    ax.set_xlabel("session timestamp")
    ax.set_ylabel("PnL")
    ax.legend()
    return ax


def plot_mispricing_positions(curve: pd.DataFrame, *, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 6))
    for product in SNACKPACK_PRODUCTS:
        ax.step(curve["plot_time"], curve[f"target_{product}"], where="post", lw=0.9, label=product)
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_title("Snack-pack PCA benchmark mispricing strategy positions")
    ax.set_xlabel("session timestamp")
    ax.set_ylabel("position")
    ax.legend(fontsize=8, ncols=2)
    return ax


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute and cache snack-pack PCA benchmark mispricing test.")
    parser.add_argument("--lookback", type=int, default=600)
    parser.add_argument("--min-periods", type=int, default=0)
    parser.add_argument("--n-factors", type=int, default=1)
    parser.add_argument("--entry-z", type=float, default=2.5)
    parser.add_argument("--exit-z", type=float, default=0.75)
    parser.add_argument("--target-scale", type=float, default=2.0)
    parser.add_argument("--fit-interval", type=int, default=50)
    parser.add_argument("--rebalance-interval", type=int, default=100)
    parser.add_argument("--position-limit", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot", action="store_true", help="Write overlay, PnL, and position PNGs to cache dir.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = compute_or_load_mispricing_test(
        lookback=args.lookback,
        min_periods=args.min_periods or None,
        n_factors=args.n_factors,
        entry_z=args.entry_z,
        exit_z=args.exit_z,
        target_scale=args.target_scale,
        fit_interval=args.fit_interval,
        rebalance_interval=args.rebalance_interval,
        position_limit=args.position_limit,
        force=args.force,
    )
    status = "loaded cache" if result.used_cache else "computed cache"
    print(f"{status}: {result.cache_dir}")
    print(result.summary.to_string(index=False))

    if args.plot:
        min_periods = args.min_periods or max(50, args.lookback // 2)
        stem = cache_stem(
            lookback=args.lookback,
            min_periods=min_periods,
            n_factors=args.n_factors,
            entry_z=args.entry_z,
            exit_z=args.exit_z,
            target_scale=args.target_scale,
            fit_interval=args.fit_interval,
            rebalance_interval=args.rebalance_interval,
            position_limit=args.position_limit,
        )
        overlay_path = result.cache_dir / f"{stem}_overlay.png"
        pnl_path = result.cache_dir / f"{stem}_pnl.png"
        positions_path = result.cache_dir / f"{stem}_positions.png"

        plot_mispricing_overlay(result.overlay)
        plt.tight_layout()
        plt.savefig(overlay_path, dpi=180)
        plt.close()
        plot_mispricing_pnl(result.curve)
        plt.tight_layout()
        plt.savefig(pnl_path, dpi=180)
        plt.close()
        plot_mispricing_positions(result.curve)
        plt.tight_layout()
        plt.savefig(positions_path, dpi=180)
        plt.close()
        print(f"wrote: {overlay_path}")
        print(f"wrote: {pnl_path}")
        print(f"wrote: {positions_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
