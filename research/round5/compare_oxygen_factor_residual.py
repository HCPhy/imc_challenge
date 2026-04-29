#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASELINE = ROOT / "research" / "round5" / "cache" / "oxygen_baseline_ewm_backtest"
DEFAULT_FACTOR = ROOT / "research" / "round5" / "cache" / "oxygen_factor_residual_mm_backtest_best"
DEFAULT_OUT = ROOT / "research" / "round5" / "cache" / "oxygen_factor_residual_comparison"


def max_drawdown(curve: pd.Series) -> float:
    running_max = curve.cummax()
    return float((curve - running_max).min())


def load_strategy_curves(label: str, root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    aggregate = pd.read_csv(root / "aggregate_summary.csv")
    curve_frames = []
    metric_rows = []
    for day_idx, row in enumerate(aggregate.itertuples(index=False)):
        equity = pd.read_csv(root / row.dataset_name / "equity_curve.csv")
        curve = equity["total_equity"].astype(float)
        stitched_time = day_idx * 1_000_000 + equity["timestamp"].astype(int)
        curve_frames.append(
            pd.DataFrame(
                {
                    "strategy": label,
                    "dataset_name": row.dataset_name,
                    "plot_time": stitched_time,
                    "timestamp": equity["timestamp"].astype(int),
                    "total_equity": curve,
                    "stitched_equity": curve + sum(metric["final_equity"] for metric in metric_rows),
                }
            )
        )
        metric_rows.append(
            {
                "strategy": label,
                "dataset_name": row.dataset_name,
                "final_equity": float(row.final_total_equity),
                "fills": int(row.num_fills),
                "max_drawdown": max_drawdown(curve),
                "tick_pnl_std": float(curve.diff().fillna(0.0).std()),
            }
        )
    return pd.concat(curve_frames, ignore_index=True), pd.DataFrame(metric_rows)


def build_comparison(
    *,
    baseline_dir: Path = DEFAULT_BASELINE,
    factor_dir: Path = DEFAULT_FACTOR,
    output_dir: Path = DEFAULT_OUT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline_curves, baseline_metrics = load_strategy_curves("baseline_ewm", baseline_dir)
    factor_curves, factor_metrics = load_strategy_curves("factor_residual_mm", factor_dir)
    curves = pd.concat([baseline_curves, factor_curves], ignore_index=True)
    metrics = pd.concat([baseline_metrics, factor_metrics], ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    curves.to_csv(output_dir / "curves.csv.gz", index=False, compression="gzip")
    metrics.to_csv(output_dir / "per_day_metrics.csv", index=False)

    totals = (
        metrics.groupby("strategy", as_index=False)
        .agg(
            total_final_equity=("final_equity", "sum"),
            total_fills=("fills", "sum"),
            min_day_equity=("final_equity", "min"),
            worst_day_drawdown=("max_drawdown", "min"),
            mean_tick_pnl_std=("tick_pnl_std", "mean"),
        )
        .sort_values("total_final_equity", ascending=False)
    )
    totals.to_csv(output_dir / "totals.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    for strategy, group in curves.groupby("strategy", sort=False):
        ax.plot(group["plot_time"], group["stitched_equity"], lw=1.3, label=strategy)
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_title("Oxygen baseline EWM vs PC1 residual market-making")
    ax.set_xlabel("stitched timestamp")
    ax.set_ylabel("cumulative PnL")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "equity_comparison.png", dpi=180)
    plt.close(fig)
    return metrics, totals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Oxygen baseline EWM and PC1-residual MM backtests.")
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--factor-dir", type=Path, default=DEFAULT_FACTOR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metrics, totals = build_comparison(
        baseline_dir=args.baseline_dir,
        factor_dir=args.factor_dir,
        output_dir=args.out,
    )
    print("Per-day metrics:")
    print(metrics.to_string(index=False))
    print("\nTotals:")
    print(totals.to_string(index=False))
    print(f"\nwrote: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
