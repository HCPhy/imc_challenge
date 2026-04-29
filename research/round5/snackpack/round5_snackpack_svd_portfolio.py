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
class SvdPortfolioResult:
    summary: pd.DataFrame
    curves: pd.DataFrame
    cache_dir: Path
    metadata: dict
    used_cache: bool


def _safe_standardize(window: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    mean = window.mean(axis=0).to_numpy(dtype=float)
    std = window.std(axis=0, ddof=1).to_numpy(dtype=float)
    values = window.to_numpy(dtype=float)
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and np.isfinite(values).all()):
        return None
    if np.any(std <= 0):
        return None
    return (values - mean) / std, mean, std


def _fit_standardized_pca(window: pd.DataFrame, n_factors: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    standardized = _safe_standardize(window)
    if standardized is None:
        return None
    x, mean, std = standardized
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    loadings = vt[:n_factors].T
    return loadings, mean, std


def _neutralize_and_clip(
    raw_target: np.ndarray,
    neutral_loadings: np.ndarray | None,
    *,
    position_limit: int,
) -> np.ndarray:
    target = np.asarray(raw_target, dtype=float).copy()
    if neutral_loadings is not None and neutral_loadings.size > 0:
        target = target - neutral_loadings @ (neutral_loadings.T @ target)

    max_abs = float(np.nanmax(np.abs(target))) if target.size else 0.0
    if math.isfinite(max_abs) and max_abs > position_limit:
        target *= float(position_limit) / max_abs

    return np.clip(np.rint(target), -position_limit, position_limit).astype(int)


def _positions_to_row(target: np.ndarray, prefix: str = "target") -> dict:
    return {f"{prefix}_{product}": int(value) for product, value in zip(SNACKPACK_PRODUCTS, target)}


def _scores_to_row(scores: np.ndarray, prefix: str) -> dict:
    return {f"{prefix}_{product}": float(value) for product, value in zip(SNACKPACK_PRODUCTS, scores)}


def simulate_pca_residual_variant(
    mids: pd.DataFrame,
    half_spreads: pd.DataFrame,
    *,
    lookback: int,
    min_periods: int,
    n_factors: int,
    entry_z: float,
    exit_z: float,
    target_scale: float,
    rebalance_interval: int,
    position_limit: int,
) -> pd.DataFrame:
    rows = []
    variant = f"pca_residual_{n_factors}factor"

    for day, mids_day in mids.groupby(level="day"):
        half_spreads_day = half_spreads.loc[mids_day.index]
        prices = mids_day[SNACKPACK_PRODUCTS]
        log_prices = np.log(prices)
        returns = log_prices.diff()
        current_target = np.zeros(len(SNACKPACK_PRODUCTS), dtype=int)

        for i, idx in enumerate(prices.index):
            timestamp = int(idx[1])
            price_vec = prices.iloc[i].to_numpy(dtype=float)
            prev_price_vec = prices.iloc[i - 1].to_numpy(dtype=float) if i > 0 else price_vec
            price_diff = price_vec - prev_price_vec
            gross_pnl = float(current_target @ price_diff)

            new_target = current_target.copy()
            residual_scores = np.full(len(SNACKPACK_PRODUCTS), np.nan)
            if i == len(prices) - 1:
                new_target = np.zeros_like(current_target)
            elif i >= min_periods and i % rebalance_interval == 0:
                window = returns.iloc[max(1, i - lookback):i].dropna()
                current_return = returns.iloc[i].to_numpy(dtype=float)
                pca = _fit_standardized_pca(window, n_factors=n_factors)
                if pca is not None and len(window) >= min_periods and np.isfinite(current_return).all():
                    loadings, mean, std = pca
                    current_z = (current_return - mean) / std
                    projected = loadings @ (loadings.T @ current_z)
                    residual_scores = current_z - projected

                    raw_target = current_target.astype(float)
                    for j, score in enumerate(residual_scores):
                        if abs(score) >= entry_z:
                            raw_target[j] = -target_scale * score
                        elif abs(score) <= exit_z:
                            raw_target[j] = 0.0
                    new_target = _neutralize_and_clip(
                        raw_target,
                        loadings,
                        position_limit=position_limit,
                    )

            delta = new_target - current_target
            cost = float(np.abs(delta) @ half_spreads_day.iloc[i].fillna(0).to_numpy(dtype=float))
            net_pnl = gross_pnl - cost
            current_target = new_target

            rows.append(
                {
                    "variant": variant,
                    "day": int(day),
                    "timestamp": timestamp,
                    "gross_pnl": gross_pnl,
                    "transaction_cost": cost,
                    "net_pnl": net_pnl,
                    "position_change": int(np.abs(delta).sum()),
                    "max_abs_signal": float(np.nanmax(np.abs(residual_scores)))
                    if np.isfinite(residual_scores).any()
                    else np.nan,
                    **_positions_to_row(current_target),
                    **_scores_to_row(residual_scores, "residual_z"),
                }
            )

    return pd.DataFrame(rows)


def simulate_eigen_spread_variant(
    mids: pd.DataFrame,
    half_spreads: pd.DataFrame,
    *,
    lookback: int,
    min_periods: int,
    n_spreads: int,
    neutral_factors: int,
    entry_z: float,
    exit_z: float,
    target_scale: float,
    rebalance_interval: int,
    position_limit: int,
) -> pd.DataFrame:
    rows = []
    variant = f"eigen_spread_{n_spreads}tail"

    for day, mids_day in mids.groupby(level="day"):
        half_spreads_day = half_spreads.loc[mids_day.index]
        prices = mids_day[SNACKPACK_PRODUCTS]
        log_prices = np.log(prices)
        current_target = np.zeros(len(SNACKPACK_PRODUCTS), dtype=int)

        for i, idx in enumerate(prices.index):
            timestamp = int(idx[1])
            price_vec = prices.iloc[i].to_numpy(dtype=float)
            prev_price_vec = prices.iloc[i - 1].to_numpy(dtype=float) if i > 0 else price_vec
            price_diff = price_vec - prev_price_vec
            gross_pnl = float(current_target @ price_diff)

            new_target = current_target.copy()
            spread_z = np.full(n_spreads, np.nan)
            if i == len(prices) - 1:
                new_target = np.zeros_like(current_target)
            elif i >= min_periods and i % rebalance_interval == 0:
                window = log_prices.iloc[max(0, i - lookback):i]
                standardized = _safe_standardize(window)
                current_level = log_prices.iloc[i].to_numpy(dtype=float)
                if standardized is not None and len(window) >= min_periods and np.isfinite(current_level).all():
                    x, mean, std = standardized
                    _, _, vt = np.linalg.svd(x, full_matrices=False)
                    current_z_level = (current_level - mean) / std

                    top_loadings = vt[:neutral_factors].T if neutral_factors > 0 else None
                    tail_vectors = vt[-n_spreads:]
                    raw_target = np.zeros(len(SNACKPACK_PRODUCTS), dtype=float)
                    active_signal = False

                    for k, weights in enumerate(tail_vectors):
                        historical_spread = x @ weights
                        spread_std = float(historical_spread.std(ddof=1))
                        if spread_std <= 0 or not math.isfinite(spread_std):
                            continue
                        z = float((current_z_level @ weights) / spread_std)
                        spread_z[k] = z
                        if abs(z) >= entry_z:
                            raw_target += -target_scale * z * weights
                            active_signal = True

                    if active_signal:
                        new_target = _neutralize_and_clip(
                            raw_target,
                            top_loadings,
                            position_limit=position_limit,
                        )
                    elif np.isfinite(spread_z).any() and float(np.nanmax(np.abs(spread_z))) <= exit_z:
                        new_target = np.zeros_like(current_target)

            delta = new_target - current_target
            cost = float(np.abs(delta) @ half_spreads_day.iloc[i].fillna(0).to_numpy(dtype=float))
            net_pnl = gross_pnl - cost
            current_target = new_target

            row = {
                "variant": variant,
                "day": int(day),
                "timestamp": timestamp,
                "gross_pnl": gross_pnl,
                "transaction_cost": cost,
                "net_pnl": net_pnl,
                "position_change": int(np.abs(delta).sum()),
                "max_abs_signal": float(np.nanmax(np.abs(spread_z))) if np.isfinite(spread_z).any() else np.nan,
                **_positions_to_row(current_target),
            }
            for k, z in enumerate(spread_z, start=1):
                row[f"spread_z_{k}"] = float(z)
            rows.append(row)

    return pd.DataFrame(rows)


def summarize_variant_curve(curve: pd.DataFrame) -> dict:
    equity = curve["net_pnl"].cumsum()
    gross_equity = curve["gross_pnl"].cumsum()
    target_cols = [f"target_{product}" for product in SNACKPACK_PRODUCTS]
    return {
        "variant": str(curve["variant"].iloc[0]),
        "final_gross_pnl": float(gross_equity.iloc[-1]),
        "total_transaction_cost": float(curve["transaction_cost"].sum()),
        "final_net_pnl": float(equity.iloc[-1]),
        "max_drawdown": max_drawdown(equity),
        "sharpe_like": annualized_like_sharpe(curve["net_pnl"]),
        "position_change_ticks": int((curve["position_change"] > 0).sum()),
        "total_position_change": int(curve["position_change"].sum()),
        "active_fraction": float((curve[target_cols].abs().sum(axis=1) > 0).mean()),
        "mean_abs_position": float(curve[target_cols].abs().mean(axis=1).mean()),
        "mean_abs_signal": float(curve["max_abs_signal"].abs().mean()),
    }


def compute_svd_portfolio_tests(
    root: Path,
    *,
    lookback: int = 600,
    min_periods: int | None = None,
    residual_factors: int = 1,
    eigen_spreads: int = 2,
    neutral_factors: int = 1,
    entry_z: float = 2.5,
    exit_z: float = 0.75,
    target_scale: float = 3.0,
    rebalance_interval: int = 50,
    position_limit: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    min_periods = min_periods or max(50, lookback // 2)
    prices = load_snackpack_prices(root)
    mids, half_spreads = pivot_snackpack_prices(prices)

    curves = [
        simulate_pca_residual_variant(
            mids,
            half_spreads,
            lookback=lookback,
            min_periods=min_periods,
            n_factors=residual_factors,
            entry_z=entry_z,
            exit_z=exit_z,
            target_scale=target_scale,
            rebalance_interval=rebalance_interval,
            position_limit=position_limit,
        ),
        simulate_eigen_spread_variant(
            mids,
            half_spreads,
            lookback=lookback,
            min_periods=min_periods,
            n_spreads=eigen_spreads,
            neutral_factors=neutral_factors,
            entry_z=entry_z,
            exit_z=exit_z,
            target_scale=target_scale,
            rebalance_interval=rebalance_interval,
            position_limit=position_limit,
        ),
    ]
    curves_df = pd.concat(curves, ignore_index=True)
    min_day = int(curves_df["day"].min())
    curves_df["plot_time"] = (curves_df["day"].astype(int) - min_day) * 1_000_000 + curves_df["timestamp"]
    curves_df["equity"] = curves_df.groupby("variant")["net_pnl"].cumsum()
    curves_df["gross_equity"] = curves_df.groupby("variant")["gross_pnl"].cumsum()

    summary = (
        pd.DataFrame([summarize_variant_curve(curve) for _, curve in curves_df.groupby("variant", sort=False)])
        .sort_values("final_net_pnl", ascending=False)
        .reset_index(drop=True)
    )
    return summary, curves_df


def cache_stem(
    *,
    lookback: int,
    min_periods: int,
    residual_factors: int,
    eigen_spreads: int,
    neutral_factors: int,
    entry_z: float,
    exit_z: float,
    target_scale: float,
    rebalance_interval: int,
    position_limit: int,
) -> str:
    return (
        f"snackpack_svd_lb{lookback}_min{min_periods}_rf{residual_factors}_"
        f"tail{eigen_spreads}_nf{neutral_factors}_entry{entry_z:g}_exit{exit_z:g}_"
        f"scale{target_scale:g}_reb{rebalance_interval}_limit{position_limit}"
    ).replace(".", "p")


def expected_metadata(
    root: Path,
    *,
    lookback: int,
    min_periods: int,
    residual_factors: int,
    eigen_spreads: int,
    neutral_factors: int,
    entry_z: float,
    exit_z: float,
    target_scale: float,
    rebalance_interval: int,
    position_limit: int,
) -> dict:
    return {
        "cache_version": CACHE_VERSION,
        "products": SNACKPACK_PRODUCTS,
        "lookback": int(lookback),
        "min_periods": int(min_periods),
        "residual_factors": int(residual_factors),
        "eigen_spreads": int(eigen_spreads),
        "neutral_factors": int(neutral_factors),
        "entry_z": float(entry_z),
        "exit_z": float(exit_z),
        "target_scale": float(target_scale),
        "rebalance_interval": int(rebalance_interval),
        "position_limit": int(position_limit),
        "price_files": file_fingerprint(round5_price_files(root)),
    }


def compute_or_load_svd_portfolio_tests(
    root: Path | None = None,
    *,
    lookback: int = 600,
    min_periods: int | None = None,
    residual_factors: int = 1,
    eigen_spreads: int = 2,
    neutral_factors: int = 1,
    entry_z: float = 2.5,
    exit_z: float = 0.75,
    target_scale: float = 3.0,
    rebalance_interval: int = 50,
    position_limit: int = 10,
    cache_dir: Path | None = None,
    force: bool = False,
) -> SvdPortfolioResult:
    root = find_repo_root(root)
    min_periods = min_periods or max(50, lookback // 2)
    cache_dir = cache_dir or root / "research" / "round5" / "snackpack" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    stem = cache_stem(
        lookback=lookback,
        min_periods=min_periods,
        residual_factors=residual_factors,
        eigen_spreads=eigen_spreads,
        neutral_factors=neutral_factors,
        entry_z=entry_z,
        exit_z=exit_z,
        target_scale=target_scale,
        rebalance_interval=rebalance_interval,
        position_limit=position_limit,
    )
    summary_path = cache_dir / f"{stem}_summary.csv"
    curves_path = cache_dir / f"{stem}_curves.csv.gz"
    metadata_path = cache_dir / f"{stem}.metadata.json"
    metadata = expected_metadata(
        root,
        lookback=lookback,
        min_periods=min_periods,
        residual_factors=residual_factors,
        eigen_spreads=eigen_spreads,
        neutral_factors=neutral_factors,
        entry_z=entry_z,
        exit_z=exit_z,
        target_scale=target_scale,
        rebalance_interval=rebalance_interval,
        position_limit=position_limit,
    )

    if not force and summary_path.exists() and curves_path.exists() and metadata_path.exists():
        cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if cached_metadata == metadata:
            summary = pd.read_csv(summary_path)
            curves = pd.read_csv(curves_path)
            return SvdPortfolioResult(summary, curves, cache_dir, metadata, used_cache=True)

    summary, curves = compute_svd_portfolio_tests(
        root,
        lookback=lookback,
        min_periods=min_periods,
        residual_factors=residual_factors,
        eigen_spreads=eigen_spreads,
        neutral_factors=neutral_factors,
        entry_z=entry_z,
        exit_z=exit_z,
        target_scale=target_scale,
        rebalance_interval=rebalance_interval,
        position_limit=position_limit,
    )
    summary.to_csv(summary_path, index=False)
    curves.to_csv(curves_path, index=False, compression="gzip")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return SvdPortfolioResult(summary, curves, cache_dir, metadata, used_cache=False)


def plot_svd_equity(curves: pd.DataFrame, *, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 7))
    for variant, curve in curves.groupby("variant", sort=False):
        ax.plot(curve["plot_time"], curve["gross_equity"], lw=0.9, alpha=0.55, ls="--", label=f"{variant} gross")
        ax.plot(curve["plot_time"], curve["equity"], lw=1.3, label=f"{variant} net")
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_title("Snack-pack SVD/PCA portfolio equity")
    ax.set_xlabel("session timestamp")
    ax.set_ylabel("PnL")
    ax.legend(fontsize=8)
    return ax


def plot_svd_positions(curves: pd.DataFrame, variant: str, *, ax=None):
    curve = curves[curves["variant"] == variant]
    if curve.empty:
        raise ValueError(f"Unknown variant: {variant}")
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 6))
    for product in SNACKPACK_PRODUCTS:
        ax.step(curve["plot_time"], curve[f"target_{product}"], where="post", lw=0.9, label=product)
    ax.axhline(0, color="black", lw=0.8, alpha=0.4)
    ax.set_title(f"{variant} positions")
    ax.set_xlabel("session timestamp")
    ax.set_ylabel("position")
    ax.legend(fontsize=8, ncols=2)
    return ax


def plot_svd_signal(curves: pd.DataFrame, variant: str, *, entry_z: float = 2.5, ax=None):
    curve = curves[curves["variant"] == variant]
    if curve.empty:
        raise ValueError(f"Unknown variant: {variant}")
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 5))

    if variant.startswith("pca_residual"):
        for product in SNACKPACK_PRODUCTS:
            ax.plot(curve["plot_time"], curve[f"residual_z_{product}"], lw=0.7, alpha=0.8, label=product)
        ax.set_ylabel("residual return z")
    else:
        spread_cols = [col for col in curve.columns if col.startswith("spread_z_")]
        for col in spread_cols:
            ax.plot(curve["plot_time"], curve[col], lw=0.8, alpha=0.9, label=col)
        ax.set_ylabel("tail spread z")

    ax.axhline(entry_z, color="#d62728", lw=0.8, ls="--", alpha=0.7)
    ax.axhline(-entry_z, color="#2ca02c", lw=0.8, ls="--", alpha=0.7)
    ax.axhline(0, color="black", lw=0.6, alpha=0.5)
    ax.set_title(f"{variant} signals")
    ax.set_xlabel("session timestamp")
    ax.legend(fontsize=8, ncols=2)
    return ax


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest SVD/PCA portfolio trades for Round 5 snack packs.")
    parser.add_argument("--lookback", type=int, default=600)
    parser.add_argument("--min-periods", type=int, default=0)
    parser.add_argument("--residual-factors", type=int, default=1)
    parser.add_argument("--eigen-spreads", type=int, default=2)
    parser.add_argument("--neutral-factors", type=int, default=1)
    parser.add_argument("--entry-z", type=float, default=2.5)
    parser.add_argument("--exit-z", type=float, default=0.75)
    parser.add_argument("--target-scale", type=float, default=3.0)
    parser.add_argument("--rebalance-interval", type=int, default=50)
    parser.add_argument("--position-limit", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot", action="store_true", help="Write equity and position PNGs to cache dir.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = compute_or_load_svd_portfolio_tests(
        lookback=args.lookback,
        min_periods=args.min_periods or None,
        residual_factors=args.residual_factors,
        eigen_spreads=args.eigen_spreads,
        neutral_factors=args.neutral_factors,
        entry_z=args.entry_z,
        exit_z=args.exit_z,
        target_scale=args.target_scale,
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
            residual_factors=args.residual_factors,
            eigen_spreads=args.eigen_spreads,
            neutral_factors=args.neutral_factors,
            entry_z=args.entry_z,
            exit_z=args.exit_z,
            target_scale=args.target_scale,
            rebalance_interval=args.rebalance_interval,
            position_limit=args.position_limit,
        )
        equity_path = result.cache_dir / f"{stem}_equity.png"
        plot_svd_equity(result.curves)
        plt.tight_layout()
        plt.savefig(equity_path, dpi=180)
        plt.close()
        print(f"wrote: {equity_path}")

        for variant in result.summary["variant"]:
            position_path = result.cache_dir / f"{stem}_{variant}_positions.png"
            signal_path = result.cache_dir / f"{stem}_{variant}_signals.png"
            plot_svd_positions(result.curves, variant)
            plt.tight_layout()
            plt.savefig(position_path, dpi=180)
            plt.close()
            plot_svd_signal(result.curves, variant, entry_z=args.entry_z)
            plt.tight_layout()
            plt.savefig(signal_path, dpi=180)
            plt.close()
            print(f"wrote: {position_path}")
            print(f"wrote: {signal_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
