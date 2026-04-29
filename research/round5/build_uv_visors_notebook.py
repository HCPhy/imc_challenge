#!/usr/bin/env python3
from __future__ import annotations

import json
import textwrap
from pathlib import Path


NOTEBOOK_PATH = Path(__file__).with_name("round5_uv_visors_analysis.ipynb")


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
# Round 5 UV Visors

This notebook uses `round5_uv_visors_analysis.py` for the data loading and computations, then renders the pricing, volume/spread, next-step drift, and correlation diagnostics for the `UV_VISOR_*` products.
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

CACHE_DIR = ROUND5_RESEARCH / "cache" / "uv_visors"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

import round5_uv_visors_analysis as uv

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

The script loads Round 5 days 2-4, reconstructs top-of-book mid/spread/depth, merges trade prints, computes forward mid moves for several horizons, and writes reusable CSV outputs under `research/round5/cache/uv_visors`.
                """
            ),
            code_cell(
                """
HORIZONS = (1, 5, 10, 50, 100)

analysis = uv.run_analysis(
    root=ROOT,
    horizons=HORIZONS,
    write_cache=True,
    cache_dir=CACHE_DIR,
)
quotes = analysis.frame

print(f"loaded rows: {len(quotes):,}")
print(f"days: {sorted(quotes['day'].unique().tolist())}")
print(f"products: {uv.UV_VISOR_PRODUCTS}")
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

fig, axes = uv.plot_pricing_dynamics(quotes, day=SELECTED_DAY, stride=PRICE_SAMPLE_STRIDE)
plt.show()
                """
            ),
            markdown_cell(
                """
## Volume And Spread

This shows top-level bid/ask volume, visible three-level book depth, sparse trade quantity prints, and the quoted spread on the right axis.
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

fig, axes = uv.plot_volume_and_spread(quotes, day=SELECTED_DAY, stride=1, show_book_depth=True)
plt.show()
                """
            ),
            markdown_cell(
                """
## Thin-Spread Events

Thin spread is defined as the product/day 1% lower tail of quoted spread. The event table marks whether the thin quote looks like a cheap ask or rich bid relative to a trailing EWM mid reference, then compares passive and crossing markouts.
                """
            ),
            code_cell(
                """
thin_cols = [
    "product",
    "day",
    "thin_cutoff",
    "thin_rows",
    "thin_rate",
    "cheap_ask",
    "rich_bid",
    "thin_only",
    "passive_buy_markout_h1",
    "cross_buy_markout_h1",
    "passive_sell_markout_h1",
    "cross_sell_markout_h1",
]
display(analysis.thin_spread_summary[[col for col in thin_cols if col in analysis.thin_spread_summary.columns]].round(4))

display(
    analysis.thin_spread_markout[
        (analysis.thin_spread_markout["horizon"].eq(1))
        & (analysis.thin_spread_markout["thin_signal"].isin(["ALL", "cheap_ask", "rich_bid"]))
    ].round(4)
)

fig, axes = uv.plot_thin_spread_events(quotes, day=SELECTED_DAY)
plt.show()

fig, ax = uv.plot_thin_spread_markout(analysis.thin_spread_markout, horizon=1)
plt.show()
                """
            ),
            markdown_cell(
                """
### Rendered Thin-Spread Plots

![UV Visor thin-spread events, day 4](cache/uv_visors/uv_visors_thin_spread_events_day4.png)

![UV Visor thin-spread markout, horizon 1](cache/uv_visors/uv_visors_thin_spread_markout_h1.png)
                """
            ),
            markdown_cell(
                """
## Spread And Price Level

The table regresses spread against within-day mid-price z-score. Positive slope means the quote gets wider as that visor trades higher inside the day.
                """
            ),
            code_cell(
                """
display(analysis.spread_level_correlation.round(4))

display(
    analysis.spread_level_bins[
        analysis.spread_level_bins["day"].eq(SELECTED_DAY)
    ].round(4)
)

fig, ax = uv.plot_spread_level_bins(analysis.spread_level_bins, day=SELECTED_DAY)
plt.show()
                """
            ),
            markdown_cell(
                """
### Rendered Spread/Level Plot

![UV Visor spread versus within-day mid z-score, day 4](cache/uv_visors/uv_visors_spread_vs_mid_z_day4.png)
                """
            ),
            markdown_cell(
                """
## Relative Spread And Log-Spread Model

This tests the protocol `log(spread) ~ a + b log(mid)` per product/day. The fit excludes the anomalous mispriced bid/ask rows from the thin-spread research layer: unusually thin spread plus a bid or ask that is on the profitable side of the lagged EWM mid reference. The residual is positive when the current quoted spread is wider than expected for the current mid-price level.
                """
            ),
            code_cell(
                """
display(
    analysis.spread_model_fit[
        [
            "product",
            "day",
            "n_fit",
            "excluded_mispriced_rows",
            "excluded_mispriced_rate",
            "slope",
            "r_squared",
            "raw_r_squared",
            "residual_std",
        ]
    ].round(4)
)

display(
    analysis.spread_residual_bins[
        (analysis.spread_residual_bins["group"].eq("ALL"))
        & (analysis.spread_residual_bins["horizon"].eq(1))
    ].round(4)
)

clean_bin_cols = [
    "product",
    "day",
    "bin_id",
    "n_total",
    "n_clean",
    "excluded_mispriced_rate",
    "mid_min",
    "mid_mean",
    "mid_max",
    "raw_spread_mean",
    "clean_spread_mean",
    "clean_spread_median",
    "predicted_spread_mean",
    "spread_residual_z_mean",
]
display(
    analysis.cleaned_spread_level_bins[
        analysis.cleaned_spread_level_bins["day"].eq(SELECTED_DAY)
    ][clean_bin_cols].round(4)
)

fig, axes = uv.plot_relative_spread(quotes, day=SELECTED_DAY)
plt.show()

fig, axes = uv.plot_log_spread_fit_overlay(quotes, day=SELECTED_DAY)
plt.show()

fig, ax = uv.plot_spread_residual_quote_bins(
    analysis.spread_residual_bins,
    horizon=1,
    group="ALL",
)
plt.show()

fig, axes = uv.plot_cleaned_spread_level_bin_means(
    analysis.cleaned_spread_level_bins,
    day=SELECTED_DAY,
)
plt.show()

fig, axes = uv.plot_cleaned_spread_distribution_by_price_bin(
    quotes,
    day=SELECTED_DAY,
)
plt.show()
                """
            ),
            markdown_cell(
                """
### Residual-Spread Quote Gate

The gate below is a diagnostic for step 6. `high_residual` means top-quartile spread residual inside product/day. `low_adv` is an ex-ante proxy using low trailing EWM absolute mid-price movement. `inventory_ok` means the mid is not near a price-regime boundary.
                """
            ),
            code_cell(
                """
gate_h1 = analysis.spread_residual_quote_summary[
    analysis.spread_residual_quote_summary["horizon"].eq(1)
].copy()

display(
    gate_h1[gate_h1["product"].eq("ALL")][
        [
            "scope",
            "n",
            "rate_in_group",
            "mean_spread_residual_z",
            "mean_relative_spread_bp",
            "mean_recent_abs_mid_change_ewm",
            "mean_abs_mid_change",
            "regime_transition_rate",
            "mean_passive_buy_markout",
            "mean_passive_sell_markout",
            "mean_worst_side_markout",
            "worst_side_positive_rate",
            "mean_regime_mr_side_markout",
            "regime_mr_side_positive_rate",
        ]
    ].round(4)
)

display(
    gate_h1[
        gate_h1["scope"].eq("high_residual_low_adv_inventory_ok")
    ].round(4)
)
                """
            ),
            markdown_cell(
                """
### Rendered Relative/Log-Spread Plots

![UV Visor relative spread, day 4](cache/uv_visors/uv_visors_relative_spread_day4.png)

![UV Visor log-spread fit, day 4](cache/uv_visors/uv_visors_log_spread_fit_day4.png)

![UV Visor quote markout by spread residual, horizon 1](cache/uv_visors/uv_visors_spread_residual_quote_bins_h1.png)

![UV Visor cleaned spread means by price level, day 4](cache/uv_visors/uv_visors_cleaned_spread_level_bin_means_day4.png)

![UV Visor cleaned spread distribution by price bin, day 4](cache/uv_visors/uv_visors_cleaned_spread_distribution_by_price_bin_day4.png)
                """
            ),
            markdown_cell(
                """
## Price/Spread Distributions And Regimes

The regime labels use within-product/day decile bins: `price_regime` from mid-price and `spread_regime` from quoted spread. If the two regime maps really match, the alignment heatmap should be close to diagonal.
                """
            ),
            code_cell(
                """
display(analysis.distribution_summary.round(4))

display(
    analysis.regime_alignment[
        [
            "product",
            "day",
            "price_regime_count",
            "spread_regime_count",
            "spearman_price_spread_regime",
            "exact_regime_match_rate",
            "normalized_decile_match_rate",
            "normalized_within_1_bin_rate",
            "mean_abs_normalized_gap",
        ]
    ].round(4)
)

fig, axes = uv.plot_price_spread_distributions(quotes, day=SELECTED_DAY)
plt.show()

fig, axes = uv.plot_regime_alignment_heatmap(quotes, day=SELECTED_DAY)
plt.show()
                """
            ),
            markdown_cell(
                """
### Rendered Regime Distribution Plots

![UV Visor price and spread distributions, day 4](cache/uv_visors/uv_visors_price_spread_distributions_day4.png)

![UV Visor price/spread regime alignment, day 4](cache/uv_visors/uv_visors_price_spread_regime_alignment_day4.png)
                """
            ),
            markdown_cell(
                """
## Within-Regime Mean Reversion

`mid_regime_residual` is the distance from the current mid to the mean mid inside its current price regime. A negative slope means the next price change tends to pull back toward that regime center. The safer market-making protocol is to use this only when the next tick stays inside the same regime and the quote is not near a regime boundary.
                """
            ),
            code_cell(
                """
regime_h1 = analysis.regime_reversion[analysis.regime_reversion["horizon"].eq(1)].copy()
display(
    regime_h1[
        regime_h1["scope"].isin(["all_rows", "same_regime", "same_regime_interior", "transition", "near_edge"])
    ].round(5)
)

display(
    analysis.regime_transition[analysis.regime_transition["horizon"].eq(1)].round(5)
)

display(
    analysis.price_regime_summary[
        analysis.price_regime_summary["day"].eq(SELECTED_DAY)
    ].round(4)
)

fig, ax = uv.plot_regime_reversion_summary(
    analysis.regime_reversion,
    horizon=1,
    scope="same_regime_interior",
)
plt.show()
                """
            ),
            markdown_cell(
                """
### Regime-Change Protocol

Use the regime center as the local mean-reversion anchor only while price remains in the same regime. Near a regime boundary, reduce passive quote size, widen the quote, or flatten residual inventory; after a regime change, re-center the anchor to the new regime before restarting mean reversion.

![UV Visor within-regime reversion markout, horizon 1](cache/uv_visors/uv_visors_regime_reversion_h1.png)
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

fig, axes = uv.plot_next_step_distribution(quotes, horizon=1, bins=61)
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
    .reindex(uv.UV_VISOR_PRODUCTS)
)
display(drift_wide.round(5))

fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
for product, row in drift_wide.iterrows():
    ax.plot(row.index, row.values, marker="o", lw=1.2, label=uv.SHORT_NAMES.get(product, product))
ax.axhline(0.0, color="0.2", lw=0.8)
ax.set_title("UV Visor mean forward mid change by horizon")
ax.set_xlabel("horizon in ticks")
ax.set_ylabel("mean future mid - current mid")
ax.legend(ncols=3, fontsize=8)
plt.show()
                """
            ),
            markdown_cell(
                """
## Conditional Drift Checks

These bins ask whether the next mid move changes with top-of-book imbalance or with quoted spread. A monotone slope away from zero would be more interesting than a flat/noisy line.
                """
            ),
            code_cell(
                """
display(analysis.imbalance_drift_h1.round(5))
fig, ax = uv.plot_conditional_next_step(
    analysis.imbalance_drift_h1,
    title="Next one-tick mid change by top-of-book imbalance decile",
)
plt.show()

display(analysis.spread_drift_h1.round(5))
fig, ax = uv.plot_conditional_next_step(
    analysis.spread_drift_h1,
    title="Next one-tick mid change by spread decile",
)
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
display(uv.pair_correlation_table(analysis.level_corr).round(4))

display(analysis.return_corr.round(3))
display(uv.pair_correlation_table(analysis.return_corr).round(4))

fig, axes = uv.plot_correlation_matrices(analysis.level_corr, analysis.return_corr)
plt.show()
                """
            ),
            markdown_cell(
                """
## PCA Structure

This PCA is fit on within-day z-scored log mid levels. Mixed-sign loadings mean the component is a relative-value axis rather than a pure all-products market mode.
                """
            ),
            code_cell(
                """
display(analysis.pca["explained_variance"].round(4))
display(analysis.pca["loadings"].round(4))

fig, axes = uv.plot_pca_explained_and_loadings(analysis.pca)
plt.show()

fig, ax = plt.subplots(figsize=(13, 4), constrained_layout=True)
uv.plot_pc_scores(analysis.pca["scores"], component="PC1", ax=ax)
plt.show()
                """
            ),
            markdown_cell(
                """
## PC Mean Reversion Check

For a reverting PC, `delta_on_score_slope` should be negative: when the score is high, the next score change tends to be lower, and vice versa. The decile plot shows the same idea without assuming a linear relationship.
                """
            ),
            code_cell(
                """
display(analysis.pc_reversion.round(5))
display(analysis.pc1_reversion_bins_h1.round(5))

fig, ax = uv.plot_pc_reversion_bins(
    analysis.pc1_reversion_bins_h1,
    title="PC1 one-tick score reversion by score decile",
)
plt.show()
                """
            ),
            markdown_cell(
                """
## Diagnostic PC Mean-Reversion Target

This is the target-position rule: if PC1 is stretched, hold the opposite loading vector so inventory exposure leans against the stretched PC. This is a mid-price markout diagnostic, not a full execution-cost backtest.
                """
            ),
            code_cell(
                """
target_pivot = (
    analysis.pc1_mean_reversion_targets
    .pivot_table(index=["day", "timestamp"], columns="product", values="target_position", aggfunc="first")
    .reindex(columns=uv.UV_VISOR_PRODUCTS)
)
display(target_pivot.head(12))

markout_by_day = (
    analysis.pc1_mean_reversion_markout
    .groupby("day", as_index=False)
    .agg(
        active_rate=("pc_active", "mean"),
        mean_gross_abs_position=("gross_abs_position", "mean"),
        total_next_markout_pnl=("next_markout_pnl", "sum"),
    )
)
display(markout_by_day.round(4))

fig, axes = uv.plot_pc_mean_reversion_markout(analysis.pc1_mean_reversion_markout)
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
day_return_corrs = uv.day_correlation_matrices(quotes, transform="returns")

for day, corr in day_return_corrs.items():
    print(f"day {day}")
    display(corr.round(3))

fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
uv.plot_correlation_heatmap(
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
