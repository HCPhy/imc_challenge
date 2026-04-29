#!/usr/bin/env python3
from __future__ import annotations

import json
import textwrap
from pathlib import Path


NOTEBOOK_PATH = Path(__file__).with_name("round5_microchips_analysis.ipynb")


def _source_lines(source: str) -> list[str]:
    cleaned = textwrap.dedent(source).strip("\n") + "\n"
    return cleaned.splitlines(keepends=True)


def markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _source_lines(source),
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _source_lines(source),
    }


def build_notebook() -> dict:
    return {
        "cells": [
            markdown_cell(
                """
# Round 5 Microchips

This notebook uses `round5_microchips_analysis.py` for all loading and computations, then renders the Microchip bid/ask/mid dynamics, volume and spread diagnostics, one-step drift checks, and level/return correlations.
                """
            ),
            code_cell(
                """
from pathlib import Path
import os
import sys


def find_repo_root(start: Path | None = None) -> Path:
    start = (start or Path.cwd()).resolve()
    for path in (start, *start.parents):
        if (path / "data" / "rounds" / "ROUND_5").exists():
            return path
    raise FileNotFoundError("Could not find data/rounds/ROUND_5 from the current working directory.")


ROOT = find_repo_root()
ROUND5_RESEARCH = ROOT / "research" / "round5"
if str(ROUND5_RESEARCH) not in sys.path:
    sys.path.insert(0, str(ROUND5_RESEARCH))

CACHE_DIR = ROUND5_RESEARCH / "cache" / "microchips"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

import round5_microchips_analysis as chips

plt.style.use("seaborn-v0_8-whitegrid")
pd.set_option("display.max_columns", 120)
pd.set_option("display.width", 160)

print(f"repo root: {ROOT}")
print(f"cache dir: {CACHE_DIR}")
                """
            ),
            markdown_cell(
                """
## Run Computations

The script loads Round 5 days 2-4, rebuilds top-of-book bid/ask/mid/spread/depth, merges trade prints, computes forward mid changes for several horizons, and writes reusable CSV outputs under `research/round5/cache/microchips`.
                """
            ),
            code_cell(
                """
HORIZONS = (1, 5, 10, 50, 100)

analysis = chips.run_analysis(
    root=ROOT,
    horizons=HORIZONS,
    write_cache=True,
    cache_dir=CACHE_DIR,
)
quotes = analysis.frame

print(f"loaded rows: {len(quotes):,}")
print(f"days: {sorted(quotes['day'].unique().tolist())}")
print(f"products: {chips.MICROCHIP_PRODUCTS}")
print("wrote:")
for name, path in analysis.output_paths.items():
    print(f"  {name}: {path.relative_to(ROOT)}")

display(analysis.pricing_summary.round(4))
                """
            ),
            markdown_cell(
                """
## Pricing Dynamics

Top-of-book bid, ask, and mid. Set `SELECTED_DAY = None` to plot days 2-4 on one continuous axis, or set it to `2`, `3`, or `4` for a single-day zoom.
                """
            ),
            code_cell(
                """
SELECTED_DAY = 4
PRICE_SAMPLE_STRIDE = 1

fig, axes = chips.plot_pricing_dynamics(quotes, day=SELECTED_DAY, stride=PRICE_SAMPLE_STRIDE)
plt.show()
                """
            ),
            markdown_cell(
                """
## Volume And Spread

This shows top-level bid/ask volume, visible three-level book depth, sparse trade quantity prints, and quoted spread on the right axis.
                """
            ),
            code_cell(
                """
volume_cols = [
    "product",
    "day",
    "spread_mean",
    "spread_median",
    "spread_max",
    "top_bid_volume_mean",
    "top_ask_volume_mean",
    "book_bid_volume_mean",
    "book_ask_volume_mean",
    "top_imbalance_mean",
    "trade_qty_sum",
    "trade_count_sum",
]
display(analysis.pricing_summary[volume_cols].round(4))

fig, axes = chips.plot_volume_and_spread(quotes, day=SELECTED_DAY, stride=1, show_book_depth=True)
plt.show()
                """
            ),
            markdown_cell(
                """
## Next-Step Distribution

The drift tables summarize `future_mid - current_mid`. The one-tick distribution plot includes the product-level sample mean as the red vertical line.
                """
            ),
            code_cell(
                """
h1_summary = analysis.next_step_summary[analysis.next_step_summary["horizon"].eq(1)].copy()
display(
    h1_summary[
        [
            "product",
            "n",
            "mean_change",
            "mean_change_bp",
            "median_change",
            "mean_abs_change",
            "prob_up",
            "prob_down",
            "prob_flat",
            "t_stat_mean_change",
        ]
    ].round(5)
)

display(
    analysis.next_step_by_day[analysis.next_step_by_day["horizon"].eq(1)]
    .sort_values(["product", "day"])
    .round(5)
)

top_buckets = (
    analysis.next_step_distribution_h1
    .sort_values(["product", "probability"], ascending=[True, False])
    .groupby("product")
    .head(12)
    .sort_values(["product", "change_bucket"])
)
display(top_buckets.round(5))

fig, axes = chips.plot_next_step_distribution(quotes, horizon=1, bins=61)
plt.show()
                """
            ),
            markdown_cell(
                """
## Drift By Horizon

Longer horizons help separate tiny one-tick noise from persistent directional drift.
                """
            ),
            code_cell(
                """
drift_wide = (
    analysis.next_step_summary
    .pivot(index="product", columns="horizon", values="mean_change")
    .reindex(chips.MICROCHIP_PRODUCTS)
)
display(drift_wide.round(5))

fig, ax = chips.plot_mean_drift_by_horizon(analysis.next_step_summary)
plt.show()
                """
            ),
            markdown_cell(
                """
## Correlation Matrices

Level correlation uses raw mid-price levels across days 2-4. Return correlation uses within-day percent changes so day boundaries do not create artificial jumps.
                """
            ),
            code_cell(
                """
display(analysis.level_corr.round(3))
display(chips.pair_correlation_table(analysis.level_corr).round(4))

display(analysis.return_corr.round(3))
display(chips.pair_correlation_table(analysis.return_corr).round(4))

fig, axes = chips.plot_correlation_matrices(analysis.level_corr, analysis.return_corr)
plt.show()
                """
            ),
            markdown_cell(
                """
## Per-Day Return Correlations

Use this to check whether the return correlation structure is stable by day.
                """
            ),
            code_cell(
                """
DAY_FOR_CORR = 4
day_return_corrs = chips.day_correlation_matrices(quotes, transform="returns")

for day, corr in day_return_corrs.items():
    print(f"day {day}")
    display(corr.round(3))

fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
chips.plot_correlation_heatmap(
    day_return_corrs[DAY_FOR_CORR],
    title=f"Return correlation, day {DAY_FOR_CORR}",
    ax=ax,
)
plt.show()
                """
            ),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "pygments_lexer": "ipython3",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    notebook = build_notebook()
    NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"wrote {NOTEBOOK_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
