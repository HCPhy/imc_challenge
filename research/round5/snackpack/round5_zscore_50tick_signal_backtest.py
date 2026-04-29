#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from round5_snackpack_mispricing import compute_or_load_mispricing_test, positions_to_row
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
DEFAULT_THRESHOLDS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


@dataclass(frozen=True)
class ZScore50TickBacktestResult:
    summary: pd.DataFrame
    curves: pd.DataFrame
    cache_dir: Path
    metadata: dict
    used_cache: bool


def fmt_float(value: float) -> str:
    return f"{float(value):g}".replace(".", "p").replace("-", "m")


def cache_stem(
    *,
    thresholds: Sequence[float],
    hold_steps: int,
    signal_stride: int,
    units_per_signal: int,
    position_limit: int,
    lookback: int,
    min_periods: int,
    n_factors: int,
    fit_interval: int,
) -> str:
    threshold_part = "-".join(fmt_float(threshold) for threshold in thresholds)
    return (
        f"snackpack_zscore_50tick_backtest_thr{threshold_part}_hold{hold_steps}_stride{signal_stride}_u{units_per_signal}_"
        f"limit{position_limit}_lb{lookback}_min{min_periods}_f{n_factors}_fit{fit_interval}"
    )


def expected_metadata(
    root: Path,
    *,
    thresholds: Sequence[float],
    hold_steps: int,
    signal_stride: int,
    units_per_signal: int,
    position_limit: int,
    lookback: int,
    min_periods: int,
    n_factors: int,
    fit_interval: int,
) -> dict:
    return {
        "cache_version": CACHE_VERSION,
        "products": SNACKPACK_PRODUCTS,
        "thresholds": [float(threshold) for threshold in thresholds],
        "hold_steps": int(hold_steps),
        "signal_stride": int(signal_stride),
        "units_per_signal": int(units_per_signal),
        "position_limit": int(position_limit),
        "lookback": int(lookback),
        "min_periods": int(min_periods),
        "n_factors": int(n_factors),
        "fit_interval": int(fit_interval),
        "price_files": file_fingerprint(round5_price_files(root)),
    }


def load_signal_inputs(
    root: Path,
    *,
    lookback: int,
    min_periods: int,
    n_factors: int,
    fit_interval: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prices = load_snackpack_prices(root)
    mids, half_spreads = pivot_snackpack_prices(prices)
    mispricing = compute_or_load_mispricing_test(
        root,
        lookback=lookback,
        min_periods=min_periods,
        n_factors=n_factors,
        fit_interval=fit_interval,
        # Execution params do not affect the z-score overlay.
        entry_z=2.5,
        exit_z=0.75,
        target_scale=2.0,
        rebalance_interval=100,
        position_limit=10,
    )
    z_scores = (
        mispricing.overlay.pivot(index=["day", "timestamp"], columns="product", values="mispricing_z")
        .reindex(columns=SNACKPACK_PRODUCTS)
        .sort_index()
    )
    common_index = mids.index.intersection(z_scores.index)
    return mids.loc[common_index], half_spreads.loc[common_index], z_scores.loc[common_index]


def signal_order(score: float, *, threshold: float, units_per_signal: int) -> int:
    if not math.isfinite(score) or abs(score) < threshold:
        return 0
    return int(-math.copysign(units_per_signal, score))


def clip_order_to_limit(current_position: int, desired_order: int, position_limit: int) -> int:
    if desired_order > 0:
        return min(desired_order, position_limit - current_position)
    if desired_order < 0:
        return -min(-desired_order, current_position + position_limit)
    return 0


def simulate_threshold_curve(
    mids: pd.DataFrame,
    half_spreads: pd.DataFrame,
    z_scores: pd.DataFrame,
    *,
    threshold: float,
    hold_steps: int,
    signal_stride: int,
    units_per_signal: int,
    position_limit: int,
) -> pd.DataFrame:
    rows = []
    product_count = len(SNACKPACK_PRODUCTS)

    for day, mids_day in mids.groupby(level="day", sort=True):
        half_spreads_day = half_spreads.loc[mids_day.index]
        z_day = z_scores.loc[mids_day.index]
        current_target = np.zeros(product_count, dtype=int)
        scheduled_closes: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(product_count, dtype=int))

        for i, idx in enumerate(mids_day.index):
            timestamp = int(idx[1])
            price_vec = mids_day.iloc[i].to_numpy(dtype=float)
            prev_price_vec = mids_day.iloc[i - 1].to_numpy(dtype=float) if i > 0 else price_vec
            gross_pnl = float(current_target @ (price_vec - prev_price_vec))

            new_target = current_target.copy()
            close_vec = scheduled_closes.pop(i, np.zeros(product_count, dtype=int))
            new_target -= close_vec

            entry_vec = np.zeros(product_count, dtype=int)
            if i + hold_steps < len(mids_day) and i % signal_stride == 0:
                score_vec = z_day.iloc[i].to_numpy(dtype=float)
                for product_idx, score in enumerate(score_vec):
                    desired = signal_order(score, threshold=threshold, units_per_signal=units_per_signal)
                    order = clip_order_to_limit(int(new_target[product_idx]), desired, position_limit)
                    if order != 0:
                        entry_vec[product_idx] = order
                        new_target[product_idx] += order
                        scheduled_closes[i + hold_steps][product_idx] += order

            if i == len(mids_day) - 1:
                new_target = np.zeros(product_count, dtype=int)

            delta = new_target - current_target
            cost = float(np.abs(delta) @ half_spreads_day.iloc[i].fillna(0).to_numpy(dtype=float))
            net_pnl = gross_pnl - cost
            score_vec = z_day.iloc[i].to_numpy(dtype=float)

            rows.append(
                {
                    "variant": f"z50_thr{fmt_float(threshold)}",
                    "threshold": float(threshold),
                    "hold_steps": int(hold_steps),
                    "signal_stride": int(signal_stride),
                    "day": int(day),
                    "timestamp": timestamp,
                    "gross_pnl": gross_pnl,
                    "transaction_cost": cost,
                    "net_pnl": net_pnl,
                    "position_change": int(np.abs(delta).sum()),
                    "entry_quantity": int(np.abs(entry_vec).sum()),
                    "max_abs_signal_z": float(np.nanmax(np.abs(score_vec))) if np.isfinite(score_vec).any() else np.nan,
                    **positions_to_row(new_target),
                }
            )
            current_target = new_target

    curve = pd.DataFrame(rows)
    min_day = int(curve["day"].min())
    curve["plot_time"] = (curve["day"].astype(int) - min_day) * 1_000_000 + curve["timestamp"]
    curve["equity"] = curve["net_pnl"].cumsum()
    curve["gross_equity"] = curve["gross_pnl"].cumsum()
    return curve


def summarize_curve(curve: pd.DataFrame) -> dict:
    target_cols = [f"target_{product}" for product in SNACKPACK_PRODUCTS]
    equity = curve["equity"]
    gross_equity = curve["gross_equity"]
    return {
        "variant": str(curve["variant"].iloc[0]),
        "threshold": float(curve["threshold"].iloc[0]),
        "hold_steps": int(curve["hold_steps"].iloc[0]),
        "signal_stride": int(curve["signal_stride"].iloc[0]),
        "final_gross_pnl": float(gross_equity.iloc[-1]),
        "total_transaction_cost": float(curve["transaction_cost"].sum()),
        "final_net_pnl": float(equity.iloc[-1]),
        "max_drawdown": max_drawdown(equity),
        "sharpe_like": annualized_like_sharpe(curve["net_pnl"]),
        "position_change_ticks": int((curve["position_change"] > 0).sum()),
        "total_position_change": int(curve["position_change"].sum()),
        "total_entry_quantity": int(curve["entry_quantity"].sum()),
        "active_fraction": float((curve[target_cols].abs().sum(axis=1) > 0).mean()),
        "mean_abs_position": float(curve[target_cols].abs().mean(axis=1).mean()),
        "mean_abs_signal_z": float(curve["max_abs_signal_z"].abs().mean()),
    }


def compute_zscore_50tick_backtest(
    root: Path,
    *,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    hold_steps: int = 50,
    signal_stride: int = 50,
    units_per_signal: int = 1,
    position_limit: int = 10,
    lookback: int = 600,
    min_periods: int | None = None,
    n_factors: int = 1,
    fit_interval: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    min_periods = min_periods or max(50, lookback // 2)
    mids, half_spreads, z_scores = load_signal_inputs(
        root,
        lookback=lookback,
        min_periods=min_periods,
        n_factors=n_factors,
        fit_interval=fit_interval,
    )

    curves = []
    summaries = []
    for threshold in thresholds:
        curve = simulate_threshold_curve(
            mids,
            half_spreads,
            z_scores,
            threshold=float(threshold),
            hold_steps=hold_steps,
            signal_stride=signal_stride,
            units_per_signal=units_per_signal,
            position_limit=position_limit,
        )
        curves.append(curve)
        summary = summarize_curve(curve)
        summary["units_per_signal"] = int(units_per_signal)
        summary["position_limit"] = int(position_limit)
        summaries.append(summary)

    curves_df = pd.concat(curves, ignore_index=True)
    summary_df = pd.DataFrame(summaries).sort_values("final_net_pnl", ascending=False).reset_index(drop=True)
    return summary_df, curves_df


def compute_or_load_zscore_50tick_backtest(
    root: Path | None = None,
    *,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    hold_steps: int = 50,
    signal_stride: int = 50,
    units_per_signal: int = 1,
    position_limit: int = 10,
    lookback: int = 600,
    min_periods: int | None = None,
    n_factors: int = 1,
    fit_interval: int = 50,
    cache_dir: Path | None = None,
    force: bool = False,
) -> ZScore50TickBacktestResult:
    root = find_repo_root(root)
    min_periods = min_periods or max(50, lookback // 2)
    cache_dir = cache_dir or root / "research" / "round5" / "snackpack" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    stem = cache_stem(
        thresholds=thresholds,
        hold_steps=hold_steps,
        signal_stride=signal_stride,
        units_per_signal=units_per_signal,
        position_limit=position_limit,
        lookback=lookback,
        min_periods=min_periods,
        n_factors=n_factors,
        fit_interval=fit_interval,
    )
    summary_path = cache_dir / f"{stem}_summary.csv"
    curves_path = cache_dir / f"{stem}_curves.csv.gz"
    metadata_path = cache_dir / f"{stem}.metadata.json"
    metadata = expected_metadata(
        root,
        thresholds=thresholds,
        hold_steps=hold_steps,
        signal_stride=signal_stride,
        units_per_signal=units_per_signal,
        position_limit=position_limit,
        lookback=lookback,
        min_periods=min_periods,
        n_factors=n_factors,
        fit_interval=fit_interval,
    )

    if not force and summary_path.exists() and curves_path.exists() and metadata_path.exists():
        cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if cached_metadata == metadata:
            return ZScore50TickBacktestResult(
                summary=pd.read_csv(summary_path),
                curves=pd.read_csv(curves_path),
                cache_dir=cache_dir,
                metadata=metadata,
                used_cache=True,
            )

    summary, curves = compute_zscore_50tick_backtest(
        root,
        thresholds=thresholds,
        hold_steps=hold_steps,
        signal_stride=signal_stride,
        units_per_signal=units_per_signal,
        position_limit=position_limit,
        lookback=lookback,
        min_periods=min_periods,
        n_factors=n_factors,
        fit_interval=fit_interval,
    )
    summary.to_csv(summary_path, index=False)
    curves.to_csv(curves_path, index=False, compression="gzip")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return ZScore50TickBacktestResult(summary, curves, cache_dir, metadata, used_cache=False)


def plot_threshold_summary(summary: pd.DataFrame, *, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))
    df = summary.sort_values("threshold")
    ax.bar(df["threshold"].astype(str), df["final_net_pnl"], color="#4c78a8", label="net")
    ax.plot(df["threshold"].astype(str), df["final_gross_pnl"], color="#f58518", marker="o", label="gross")
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    hold_steps = int(df["hold_steps"].iloc[0]) if "hold_steps" in df else 50
    signal_stride = int(df["signal_stride"].iloc[0]) if "signal_stride" in df else hold_steps
    ax.set_title(f"{hold_steps}-tick z-score signal PnL by threshold, stride {signal_stride}")
    ax.set_xlabel("|z| entry threshold")
    ax.set_ylabel("final PnL")
    ax.legend()
    return ax


def plot_equity_curves(curves: pd.DataFrame, *, thresholds: Sequence[float] | None = None, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))
    df = curves.copy()
    if thresholds is not None:
        df = df[df["threshold"].isin([float(threshold) for threshold in thresholds])]
    for threshold, group in df.groupby("threshold", sort=True):
        group = group.sort_values("plot_time")
        ax.plot(group["plot_time"], group["equity"], lw=1.1, label=f"|z|>={threshold:g}")
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_title("50-tick z-score signal equity")
    ax.set_xlabel("stitched timestamp")
    ax.set_ylabel("net PnL")
    ax.legend(ncol=2)
    return ax


def plot_best_positions(curves: pd.DataFrame, summary: pd.DataFrame, *, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 5))
    best_variant = str(summary.sort_values("final_net_pnl", ascending=False)["variant"].iloc[0])
    curve = curves[curves["variant"] == best_variant].sort_values("plot_time")
    target_cols = [f"target_{product}" for product in SNACKPACK_PRODUCTS]
    ax.plot(curve["plot_time"], curve[target_cols].abs().sum(axis=1), lw=0.9)
    ax.set_title(f"Gross absolute position for best threshold ({best_variant})")
    ax.set_xlabel("stitched timestamp")
    ax.set_ylabel("sum abs positions")
    return ax


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest the snack-pack z-score signal as fixed 50-tick holding lots.")
    parser.add_argument("--thresholds", default="0.5,1,1.5,2,2.5,3")
    parser.add_argument("--hold-steps", type=int, default=50)
    parser.add_argument("--signal-stride", type=int, default=50)
    parser.add_argument("--units-per-signal", type=int, default=1)
    parser.add_argument("--position-limit", type=int, default=10)
    parser.add_argument("--lookback", type=int, default=600)
    parser.add_argument("--min-periods", type=int, default=0)
    parser.add_argument("--n-factors", type=int, default=1)
    parser.add_argument("--fit-interval", type=int, default=50)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    thresholds = tuple(float(value) for value in args.thresholds.split(",") if value.strip())
    result = compute_or_load_zscore_50tick_backtest(
        thresholds=thresholds,
        hold_steps=args.hold_steps,
        signal_stride=args.signal_stride,
        units_per_signal=args.units_per_signal,
        position_limit=args.position_limit,
        lookback=args.lookback,
        min_periods=args.min_periods or None,
        n_factors=args.n_factors,
        fit_interval=args.fit_interval,
        force=args.force,
    )
    status = "loaded cache" if result.used_cache else "computed cache"
    print(f"{status}: {result.cache_dir}")
    print(result.summary.to_string(index=False))

    if args.plot:
        plot_threshold_summary(result.summary)
        plt.tight_layout()
        plt.savefig(result.cache_dir / "snackpack_zscore_50tick_threshold_summary.png", dpi=180)
        plt.close()
        plot_equity_curves(result.curves)
        plt.tight_layout()
        plt.savefig(result.cache_dir / "snackpack_zscore_50tick_equity.png", dpi=180)
        plt.close()
        plot_best_positions(result.curves, result.summary)
        plt.tight_layout()
        plt.savefig(result.cache_dir / "snackpack_zscore_50tick_best_positions.png", dpi=180)
        plt.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
