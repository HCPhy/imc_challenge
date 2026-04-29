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
    file_fingerprint,
    find_repo_root,
    load_snackpack_prices,
    max_drawdown,
    pivot_snackpack_prices,
    round5_price_files,
)


CACHE_VERSION = 1
TARGET_METHODS = ("raw_ewm", "pc1_unit_neutral", "pc1_vol_price_neutral")


@dataclass(frozen=True)
class NeutralPortfolioResult:
    summary: pd.DataFrame
    correlation: pd.DataFrame
    loadings: pd.DataFrame
    prices: pd.DataFrame
    targets: pd.DataFrame
    cache_dir: Path
    metadata: dict
    used_cache: bool


def _safe_log_returns(mids: pd.DataFrame) -> pd.DataFrame:
    returns = np.log(mids).groupby(level="day").diff()
    return returns.replace([np.inf, -np.inf], np.nan).dropna(how="all")


def _top_pc1(correlation: pd.DataFrame) -> tuple[np.ndarray, float]:
    values = correlation.reindex(index=SNACKPACK_PRODUCTS, columns=SNACKPACK_PRODUCTS).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Correlation matrix contains non-finite values.")

    eigvals, eigvecs = np.linalg.eigh(values)
    order = np.argsort(eigvals)[::-1]
    top_value = float(eigvals[order[0]])
    top_vector = eigvecs[:, order[0]].astype(float)
    if float(top_vector.sum()) < 0:
        top_vector = -top_vector
    explained_ratio = top_value / float(np.sum(eigvals))
    return top_vector, explained_ratio


def _build_loading_table(
    mids: pd.DataFrame,
    returns: pd.DataFrame,
    pc1: np.ndarray,
    explained_ratio: float,
) -> pd.DataFrame:
    vols = returns[SNACKPACK_PRODUCTS].std(axis=0, ddof=1)
    avg_mid = mids[SNACKPACK_PRODUCTS].mean(axis=0)
    exposure = pd.Series(pc1, index=SNACKPACK_PRODUCTS) * vols * avg_mid
    denom = float(exposure.abs().max()) or 1.0

    return pd.DataFrame(
        {
            "product": SNACKPACK_PRODUCTS,
            "pc1_loading": pc1,
            "return_vol_per_tick": vols.reindex(SNACKPACK_PRODUCTS).to_numpy(dtype=float),
            "avg_mid": avg_mid.reindex(SNACKPACK_PRODUCTS).to_numpy(dtype=float),
            "pc1_vol_price_exposure": exposure.reindex(SNACKPACK_PRODUCTS).to_numpy(dtype=float),
            "relative_vol_price_exposure": (exposure / denom).reindex(SNACKPACK_PRODUCTS).to_numpy(dtype=float),
            "pc1_explained_ratio": explained_ratio,
        }
    )


def _ewm_reference(mids: pd.DataFrame, *, span: int, min_periods: int) -> pd.DataFrame:
    return mids.groupby(level="day", group_keys=False).apply(
        lambda frame: frame.shift(1).ewm(span=span, adjust=False, min_periods=min_periods).mean()
    )


def _raw_ewm_target(
    mids: pd.DataFrame,
    ewm_ref: pd.DataFrame,
    *,
    target_edge: float,
    position_limit: int,
) -> pd.DataFrame:
    edge = max(1.0, float(target_edge))
    raw = -((mids - ewm_ref) * float(position_limit) / edge)
    return raw.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _neutralize_vector(raw: np.ndarray, exposure: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    denom = float(exposure @ exposure)
    if not math.isfinite(denom) or denom <= 1e-12:
        return raw.copy()
    return raw - exposure * float(exposure @ raw) / denom


def _clip_round(vec: np.ndarray, *, position_limit: int) -> np.ndarray:
    return np.clip(np.rint(vec), -position_limit, position_limit).astype(int)


def _scale_to_effective_limits(
    vec: np.ndarray,
    *,
    position_limit: int,
    target_limit_fraction: float,
) -> np.ndarray:
    target_limit_fraction = max(0.1, min(1.0, float(target_limit_fraction)))
    effective_limit = float(position_limit) * target_limit_fraction
    max_abs = float(np.nanmax(np.abs(vec))) if len(vec) else 0.0
    if math.isfinite(max_abs) and max_abs > effective_limit and max_abs > 1e-12:
        return vec * effective_limit / max_abs
    return vec


def _targets_for_methods(
    mids: pd.DataFrame,
    raw_float_targets: pd.DataFrame,
    pc1: np.ndarray,
    vols: pd.Series,
    *,
    position_limit: int,
    target_limit_fraction: float,
) -> pd.DataFrame:
    rows = []
    unit_exposure = np.asarray(pc1, dtype=float)
    vol_values = vols.reindex(SNACKPACK_PRODUCTS).to_numpy(dtype=float)
    min_day = int(mids.index.get_level_values("day").min())

    for idx in mids.index:
        day, timestamp = int(idx[0]), int(idx[1])
        mid_vec = mids.loc[idx, SNACKPACK_PRODUCTS].to_numpy(dtype=float)
        raw_vec = raw_float_targets.loc[idx, SNACKPACK_PRODUCTS].to_numpy(dtype=float)
        vol_price_exposure = unit_exposure * vol_values * mid_vec

        method_vectors = {
            "raw_ewm": raw_vec,
            "pc1_unit_neutral": _neutralize_vector(raw_vec, unit_exposure),
            "pc1_vol_price_neutral": _neutralize_vector(raw_vec, vol_price_exposure),
        }

        for method, target_float in method_vectors.items():
            scaled_target = _scale_to_effective_limits(
                target_float,
                position_limit=position_limit,
                target_limit_fraction=target_limit_fraction,
            )
            target = _clip_round(scaled_target, position_limit=position_limit)
            row = {
                "method": method,
                "day": day,
                "timestamp": timestamp,
                "plot_time": (day - min_day) * 1_000_000 + timestamp,
                "unit_common_exposure": float(target @ unit_exposure),
                "vol_price_common_exposure": float(target @ vol_price_exposure),
                "gross_abs_position": int(np.abs(target).sum()),
            }
            for product, value in zip(SNACKPACK_PRODUCTS, target):
                row[f"target_{product}"] = int(value)
            rows.append(row)

    targets = pd.DataFrame(rows)
    last_rows = targets.groupby(["method", "day"], sort=False).tail(1).index
    target_cols = [f"target_{product}" for product in SNACKPACK_PRODUCTS]
    targets.loc[last_rows, target_cols] = 0
    targets.loc[last_rows, ["unit_common_exposure", "vol_price_common_exposure", "gross_abs_position"]] = 0.0
    return targets


def _price_long_frame(mids: pd.DataFrame) -> pd.DataFrame:
    min_day = int(mids.index.get_level_values("day").min())
    rows = []
    for day, mids_day in mids.groupby(level="day"):
        start = mids_day.iloc[0]
        normalized = 10_000.0 * (np.log(mids_day) - np.log(start))
        for idx in mids_day.index:
            timestamp = int(idx[1])
            plot_time = (int(day) - min_day) * 1_000_000 + timestamp
            for product in SNACKPACK_PRODUCTS:
                rows.append(
                    {
                        "day": int(day),
                        "timestamp": timestamp,
                        "plot_time": plot_time,
                        "product": product,
                        "mid_price": float(mids_day.loc[idx, product]),
                        "day_open_log_bps": float(normalized.loc[idx, product]),
                    }
                )
    return pd.DataFrame(rows)


def _add_target_pnl(
    targets: pd.DataFrame,
    mids: pd.DataFrame,
    half_spreads: pd.DataFrame,
) -> pd.DataFrame:
    target_cols = [f"target_{product}" for product in SNACKPACK_PRODUCTS]
    price_diff = mids[SNACKPACK_PRODUCTS].groupby(level="day").diff().fillna(0.0)
    half_spreads = half_spreads[SNACKPACK_PRODUCTS].fillna(0.0)

    out_frames = []
    for method, group in targets.groupby("method", sort=False):
        group = group.sort_values(["day", "timestamp"]).copy()
        target_matrix = group[target_cols].copy()
        target_matrix.columns = SNACKPACK_PRODUCTS
        target_matrix.index = pd.MultiIndex.from_frame(group[["day", "timestamp"]])

        prev_target = target_matrix.groupby(level="day").shift(1).fillna(0.0)
        delta = target_matrix - prev_target
        gross_pnl = (prev_target * price_diff.loc[target_matrix.index]).sum(axis=1)
        transaction_cost = (delta.abs() * half_spreads.loc[target_matrix.index]).sum(axis=1)

        group["gross_pnl"] = gross_pnl.to_numpy(dtype=float)
        group["transaction_cost"] = transaction_cost.to_numpy(dtype=float)
        group["net_pnl"] = group["gross_pnl"] - group["transaction_cost"]
        group["equity"] = group["net_pnl"].cumsum()
        group["gross_equity"] = group["gross_pnl"].cumsum()
        group["position_change"] = delta.abs().sum(axis=1).to_numpy(dtype=float)
        out_frames.append(group)

    return pd.concat(out_frames, ignore_index=True)


def _summarize_targets(targets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in targets.groupby("method", sort=False):
        equity = group["equity"]
        rows.append(
            {
                "method": method,
                "final_gross_pnl": float(group["gross_equity"].iloc[-1]),
                "total_transaction_cost": float(group["transaction_cost"].sum()),
                "final_net_pnl": float(equity.iloc[-1]),
                "max_drawdown": max_drawdown(equity),
                "mean_abs_unit_exposure": float(group["unit_common_exposure"].abs().mean()),
                "max_abs_unit_exposure": float(group["unit_common_exposure"].abs().max()),
                "mean_abs_vol_price_exposure": float(group["vol_price_common_exposure"].abs().mean()),
                "max_abs_vol_price_exposure": float(group["vol_price_common_exposure"].abs().max()),
                "mean_gross_abs_position": float(group["gross_abs_position"].mean()),
                "total_position_change": int(group["position_change"].sum()),
            }
        )
    return pd.DataFrame(rows)


def compute_neutral_portfolio_diagnostics(
    root: Path,
    *,
    ewm_span: int = 200,
    ewm_min_periods: int = 20,
    target_edge: float = 50.0,
    target_limit_fraction: float = 0.95,
    position_limit: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prices = load_snackpack_prices(root)
    mids, half_spreads = pivot_snackpack_prices(prices)
    returns = _safe_log_returns(mids)
    correlation = returns[SNACKPACK_PRODUCTS].corr().reindex(index=SNACKPACK_PRODUCTS, columns=SNACKPACK_PRODUCTS)
    pc1, explained_ratio = _top_pc1(correlation)
    loadings = _build_loading_table(mids, returns, pc1, explained_ratio)

    ewm_ref = _ewm_reference(mids, span=ewm_span, min_periods=ewm_min_periods)
    raw_targets = _raw_ewm_target(
        mids,
        ewm_ref,
        target_edge=target_edge,
        position_limit=position_limit,
    )
    targets = _targets_for_methods(
        mids,
        raw_targets,
        pc1,
        returns[SNACKPACK_PRODUCTS].std(axis=0, ddof=1),
        position_limit=position_limit,
        target_limit_fraction=target_limit_fraction,
    )
    targets = _add_target_pnl(targets, mids, half_spreads)
    summary = _summarize_targets(targets)
    price_long = _price_long_frame(mids)
    return summary, correlation, loadings, price_long, targets


def cache_stem(
    *,
    ewm_span: int,
    ewm_min_periods: int,
    target_edge: float,
    target_limit_fraction: float,
    position_limit: int,
) -> str:
    return (
        f"snackpack_neutral_ewm{ewm_span}_min{ewm_min_periods}_"
        f"edge{target_edge:g}_frac{target_limit_fraction:g}_limit{position_limit}"
    ).replace(".", "p")


def expected_metadata(
    root: Path,
    *,
    ewm_span: int,
    ewm_min_periods: int,
    target_edge: float,
    target_limit_fraction: float,
    position_limit: int,
) -> dict:
    return {
        "cache_version": CACHE_VERSION,
        "products": SNACKPACK_PRODUCTS,
        "ewm_span": int(ewm_span),
        "ewm_min_periods": int(ewm_min_periods),
        "target_edge": float(target_edge),
        "target_limit_fraction": float(target_limit_fraction),
        "position_limit": int(position_limit),
        "price_files": file_fingerprint(round5_price_files(root)),
    }


def compute_or_load_neutral_portfolio_diagnostics(
    root: Path | None = None,
    *,
    ewm_span: int = 200,
    ewm_min_periods: int = 20,
    target_edge: float = 50.0,
    target_limit_fraction: float = 0.95,
    position_limit: int = 10,
    cache_dir: Path | None = None,
    force: bool = False,
) -> NeutralPortfolioResult:
    root = find_repo_root(root)
    cache_dir = cache_dir or root / "research" / "round5" / "snackpack" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = cache_stem(
        ewm_span=ewm_span,
        ewm_min_periods=ewm_min_periods,
        target_edge=target_edge,
        target_limit_fraction=target_limit_fraction,
        position_limit=position_limit,
    )

    summary_path = cache_dir / f"{stem}_summary.csv"
    correlation_path = cache_dir / f"{stem}_correlation.csv"
    loadings_path = cache_dir / f"{stem}_loadings.csv"
    prices_path = cache_dir / f"{stem}_prices.csv.gz"
    targets_path = cache_dir / f"{stem}_targets.csv.gz"
    metadata_path = cache_dir / f"{stem}.metadata.json"
    metadata = expected_metadata(
        root,
        ewm_span=ewm_span,
        ewm_min_periods=ewm_min_periods,
        target_edge=target_edge,
        target_limit_fraction=target_limit_fraction,
        position_limit=position_limit,
    )

    if (
        not force
        and summary_path.exists()
        and correlation_path.exists()
        and loadings_path.exists()
        and prices_path.exists()
        and targets_path.exists()
        and metadata_path.exists()
    ):
        cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if cached_metadata == metadata:
            return NeutralPortfolioResult(
                summary=pd.read_csv(summary_path),
                correlation=pd.read_csv(correlation_path, index_col=0),
                loadings=pd.read_csv(loadings_path),
                prices=pd.read_csv(prices_path),
                targets=pd.read_csv(targets_path),
                cache_dir=cache_dir,
                metadata=metadata,
                used_cache=True,
            )

    summary, correlation, loadings, price_long, targets = compute_neutral_portfolio_diagnostics(
        root,
        ewm_span=ewm_span,
        ewm_min_periods=ewm_min_periods,
        target_edge=target_edge,
        target_limit_fraction=target_limit_fraction,
        position_limit=position_limit,
    )
    summary.to_csv(summary_path, index=False)
    correlation.to_csv(correlation_path)
    loadings.to_csv(loadings_path, index=False)
    price_long.to_csv(prices_path, index=False, compression="gzip")
    targets.to_csv(targets_path, index=False, compression="gzip")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return NeutralPortfolioResult(
        summary=summary,
        correlation=correlation,
        loadings=loadings,
        prices=price_long,
        targets=targets,
        cache_dir=cache_dir,
        metadata=metadata,
        used_cache=False,
    )


def _day_ticks(days: Iterable[int]) -> tuple[list[int], list[str], list[int]]:
    day_list = [int(day) for day in sorted(days)]
    min_day = min(day_list)
    xticks: list[int] = []
    labels: list[str] = []
    starts: list[int] = []
    for day in day_list:
        base = (day - min_day) * 1_000_000
        starts.append(base)
        xticks.extend([base, base + 500_000, base + 999_900])
        labels.extend([f"day {day}\n0", f"day {day}\n500k", f"day {day}\n999.9k"])
    return xticks, labels, starts


def plot_snackpack_correlation_heatmap(correlation: pd.DataFrame, *, ax=None):
    corr = correlation.reindex(index=SNACKPACK_PRODUCTS, columns=SNACKPACK_PRODUCTS)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(SNACKPACK_PRODUCTS)))
    ax.set_yticks(range(len(SNACKPACK_PRODUCTS)))
    ax.set_xticklabels([product.replace("SNACKPACK_", "") for product in SNACKPACK_PRODUCTS], rotation=45, ha="right")
    ax.set_yticklabels([product.replace("SNACKPACK_", "") for product in SNACKPACK_PRODUCTS])
    for i in range(len(SNACKPACK_PRODUCTS)):
        for j in range(len(SNACKPACK_PRODUCTS)):
            value = corr.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9, color="black")
    ax.set_title("SNACKPACK log-return correlation")
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="corr")
    return ax


def plot_snackpack_price_evolution(prices: pd.DataFrame, *, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 6))
    for product, group in prices.groupby("product", sort=False):
        ax.plot(
            group["plot_time"],
            group["day_open_log_bps"],
            lw=1.0,
            label=product.replace("SNACKPACK_", ""),
        )
    xticks, labels, starts = _day_ticks(prices["day"].unique())
    for start in starts[1:]:
        ax.axvline(start, color="black", lw=0.8, alpha=0.35)
    ax.axhline(0, color="black", lw=0.7, alpha=0.4)
    ax.set_xticks(xticks)
    ax.set_xticklabels(labels)
    ax.set_title("SNACKPACK price evolution, normalized to day open")
    ax.set_ylabel("log move from day open (bps)")
    ax.legend(ncols=3, fontsize=8)
    return ax


def plot_factor_loadings(loadings: pd.DataFrame, *, axes=None):
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    products = loadings["product"].str.replace("SNACKPACK_", "", regex=False)

    axes[0].bar(products, loadings["pc1_loading"], color="#4c78a8")
    axes[0].axhline(0, color="black", lw=0.7)
    axes[0].set_title("PC1 loading")
    axes[0].tick_params(axis="x", rotation=35)

    axes[1].bar(products, loadings["relative_vol_price_exposure"], color="#f58518")
    axes[1].axhline(0, color="black", lw=0.7)
    axes[1].set_title("Relative per-unit vol-price exposure")
    axes[1].tick_params(axis="x", rotation=35)
    return axes


def plot_common_exposures(targets: pd.DataFrame, *, axes=None):
    if axes is None:
        _, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
    method_labels = {
        "raw_ewm": "raw EWM",
        "pc1_unit_neutral": "PC1 unit-neutral",
        "pc1_vol_price_neutral": "PC1 vol-price neutral",
    }
    for method, group in targets.groupby("method", sort=False):
        label = method_labels.get(method, method)
        axes[0].plot(group["plot_time"], group["unit_common_exposure"], lw=0.9, label=label)
        axes[1].plot(group["plot_time"], group["vol_price_common_exposure"], lw=0.9, label=label)

    xticks, labels, starts = _day_ticks(targets["day"].unique())
    for ax in axes:
        for start in starts[1:]:
            ax.axvline(start, color="black", lw=0.8, alpha=0.35)
        ax.axhline(0, color="black", lw=0.7, alpha=0.5)
        ax.legend(fontsize=8)
    axes[0].set_title("Common-factor exposure after integer target rounding")
    axes[0].set_ylabel("target dot PC1")
    axes[1].set_ylabel("target dot PC1*vol*mid")
    axes[1].set_xticks(xticks)
    axes[1].set_xticklabels(labels)
    return axes


def plot_method_positions(targets: pd.DataFrame, method: str = "pc1_vol_price_neutral", *, ax=None):
    group = targets[targets["method"] == method].copy()
    if group.empty:
        raise ValueError(f"Unknown target method: {method}")
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 5))
    for product in SNACKPACK_PRODUCTS:
        ax.step(
            group["plot_time"],
            group[f"target_{product}"],
            where="post",
            lw=0.9,
            label=product.replace("SNACKPACK_", ""),
        )
    xticks, labels, starts = _day_ticks(group["day"].unique())
    for start in starts[1:]:
        ax.axvline(start, color="black", lw=0.8, alpha=0.35)
    ax.axhline(0, color="black", lw=0.7, alpha=0.5)
    ax.set_xticks(xticks)
    ax.set_xticklabels(labels)
    ax.set_title(f"{method} integer target positions")
    ax.set_ylabel("target units")
    ax.legend(ncols=3, fontsize=8)
    return ax


def plot_target_equity(targets: pd.DataFrame, *, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 5))
    method_labels = {
        "raw_ewm": "raw EWM",
        "pc1_unit_neutral": "PC1 unit-neutral",
        "pc1_vol_price_neutral": "PC1 vol-price neutral",
    }
    for method, group in targets.groupby("method", sort=False):
        ax.plot(group["plot_time"], group["equity"], lw=1.1, label=method_labels.get(method, method))
    xticks, labels, starts = _day_ticks(targets["day"].unique())
    for start in starts[1:]:
        ax.axvline(start, color="black", lw=0.8, alpha=0.35)
    ax.axhline(0, color="black", lw=0.7, alpha=0.5)
    ax.set_xticks(xticks)
    ax.set_xticklabels(labels)
    ax.set_title("Simple target-holding PnL, half-spread cost model")
    ax.set_ylabel("cumulative net PnL")
    ax.legend(fontsize=8)
    return ax


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SNACKPACK PCA-neutral EWM target diagnostics.")
    parser.add_argument("--ewm-span", type=int, default=200)
    parser.add_argument("--ewm-min-periods", type=int, default=20)
    parser.add_argument("--target-edge", type=float, default=50.0)
    parser.add_argument("--target-limit-fraction", type=float, default=0.95)
    parser.add_argument("--position-limit", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot", action="store_true", help="Write diagnostic PNGs to the cache dir.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = compute_or_load_neutral_portfolio_diagnostics(
        ewm_span=args.ewm_span,
        ewm_min_periods=args.ewm_min_periods,
        target_edge=args.target_edge,
        target_limit_fraction=args.target_limit_fraction,
        position_limit=args.position_limit,
        force=args.force,
    )
    status = "loaded cache" if result.used_cache else "computed cache"
    print(f"{status}: {result.cache_dir}")
    print("\nPC1 loadings:")
    print(result.loadings.to_string(index=False))
    print("\nTarget summary:")
    print(result.summary.to_string(index=False))

    if args.plot:
        stem = cache_stem(
            ewm_span=args.ewm_span,
            ewm_min_periods=args.ewm_min_periods,
            target_edge=args.target_edge,
            target_limit_fraction=args.target_limit_fraction,
            position_limit=args.position_limit,
        )

        paths = {
            "correlation": result.cache_dir / f"{stem}_correlation.png",
            "price": result.cache_dir / f"{stem}_price_evolution.png",
            "loadings": result.cache_dir / f"{stem}_loadings.png",
            "exposure": result.cache_dir / f"{stem}_common_exposure.png",
            "positions": result.cache_dir / f"{stem}_vol_price_positions.png",
            "equity": result.cache_dir / f"{stem}_equity.png",
        }

        plot_snackpack_correlation_heatmap(result.correlation)
        plt.tight_layout()
        plt.savefig(paths["correlation"], dpi=180)
        plt.close()

        plot_snackpack_price_evolution(result.prices)
        plt.tight_layout()
        plt.savefig(paths["price"], dpi=180)
        plt.close()

        plot_factor_loadings(result.loadings)
        plt.savefig(paths["loadings"], dpi=180)
        plt.close()

        plot_common_exposures(result.targets)
        plt.savefig(paths["exposure"], dpi=180)
        plt.close()

        plot_method_positions(result.targets, method="pc1_vol_price_neutral")
        plt.tight_layout()
        plt.savefig(paths["positions"], dpi=180)
        plt.close()

        plot_target_equity(result.targets)
        plt.tight_layout()
        plt.savefig(paths["equity"], dpi=180)
        plt.close()

        for path in paths.values():
            print(f"wrote: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
