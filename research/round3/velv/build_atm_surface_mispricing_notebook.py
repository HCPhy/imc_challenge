#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parent / "round3_velv_atm_surface_mispricing.ipynb"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


CELLS = [
    md(
        """
# Round 3 VELV ATM / Shallow-ITM Surface Mispricing

This notebook checks the `VEV_5000` case using an IV surface fair.

Main idea:

```text
surface_fair(K) = BlackScholesCall(S, K, T, sigma_surface(K, T))
mispricing = market_mid - surface_fair
```

For `VEV_5000`, the surface is fit from nearby core strikes **excluding `VEV_5000`**. That matters because otherwise the product's own mid price would define its own fair.

Interpretation:

- `market_mid - surface_fair > 0`: market is rich vs surface
- `market_mid - surface_fair < 0`: market is cheap vs surface
- `surface_fair - ask > 0`: theoretically actionable buy
- `bid - surface_fair > 0`: theoretically actionable sell

The plots also include `VEV_5200 / VEV_5300` as true ATM reference points.
"""
    ),
    code(
        """
from pathlib import Path
import math
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DAYS = [0, 1, 2]
TARGET_PRODUCTS = {
    "VEV_5000": 5000,
    "VEV_5200": 5200,
    "VEV_5300": 5300,
}
SURFACE_FIT_PRODUCTS = {
    "VEV_5100": 5100,
    "VEV_5200": 5200,
    "VEV_5300": 5300,
    "VEV_5400": 5400,
    "VEV_5500": 5500,
}
IV_FIT_MIN = 0.15
MIN_SIGMA = 0.12
MAX_SIGMA = 5.0


def find_repo_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / "data" / "rounds" / "ROUND_3").exists():
            return candidate
    raise FileNotFoundError("Could not locate repo root from the current working directory.")


ROOT = find_repo_root(Path.cwd())
DATA_DIR = ROOT / "data" / "rounds" / "ROUND_3"
VELV_DIR = ROOT / "research" / "round3" / "velv"
if str(VELV_DIR) not in sys.path:
    sys.path.insert(0, str(VELV_DIR))

from velv_bs_utils import (
    historical_tte_days,
    implied_vol_call,
    bs_call_price,
    bs_call_delta,
    bs_call_gamma,
    bs_call_vega,
)


def effective_moneyness(spot: float, strike: float, tte_years: float) -> float:
    return math.log(float(strike) / float(spot)) / math.sqrt(float(tte_years))


def fit_surface_sigma(
    row,
    target_product: str,
    spot: float,
    tte_years: float,
) -> tuple[float, int]:
    xs = []
    ys = []
    for product, strike in SURFACE_FIT_PRODUCTS.items():
        if product == target_product:
            continue
        option_mid = float(getattr(row, f"{product}_mid"))
        sigma = implied_vol_call(
            float(spot),
            float(strike),
            float(tte_years),
            option_mid,
        )
        if sigma is None or not math.isfinite(float(sigma)):
            continue
        if sigma <= IV_FIT_MIN:
            continue
        xs.append(effective_moneyness(float(spot), float(strike), float(tte_years)))
        ys.append(float(sigma))

    if len(xs) < 3:
        return np.nan, len(xs)

    degree = 2 if len(xs) >= 3 else 1
    coefficients = np.polyfit(xs, ys, degree)
    target_x = effective_moneyness(float(spot), float(TARGET_PRODUCTS[target_product]), float(tte_years))
    sigma = float(np.polyval(coefficients, target_x))
    sigma = max(MIN_SIGMA, min(MAX_SIGMA, sigma))
    return sigma, len(xs)
"""
    ),
    code(
        """
def load_surface_mispricing_day(day: int) -> pd.DataFrame:
    prices = pd.read_csv(DATA_DIR / f"prices_round_3_day_{day}.csv", sep=";")
    tte_days = historical_tte_days(day)
    tte_years = tte_days / 365.0

    base = (
        prices.loc[prices["product"].eq("VELVETFRUIT_EXTRACT"), ["timestamp", "mid_price"]]
        .rename(columns={"mid_price": "spot_mid"})
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    needed_products = dict(SURFACE_FIT_PRODUCTS)
    needed_products.update(TARGET_PRODUCTS)
    frame = base
    for product in sorted(needed_products):
        option = (
            prices.loc[
                prices["product"].eq(product),
                ["timestamp", "bid_price_1", "ask_price_1", "mid_price"],
            ]
            .rename(
                columns={
                    "bid_price_1": f"{product}_bid",
                    "ask_price_1": f"{product}_ask",
                    "mid_price": f"{product}_mid",
                }
            )
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        frame = frame.merge(option, on="timestamp", how="inner")

    records = []
    for row in frame.itertuples(index=False):
        spot = float(row.spot_mid)
        for target_product, strike in TARGET_PRODUCTS.items():
            mid = float(getattr(row, f"{target_product}_mid"))
            bid = float(getattr(row, f"{target_product}_bid"))
            ask = float(getattr(row, f"{target_product}_ask"))
            sigma_surface, fit_points = fit_surface_sigma(
                row=row,
                target_product=target_product,
                spot=spot,
                tte_years=tte_years,
            )
            sigma_market = implied_vol_call(spot, float(strike), tte_years, mid)

            if pd.isna(sigma_surface):
                fair = np.nan
                delta = np.nan
                gamma = np.nan
                vega = np.nan
            else:
                fair = bs_call_price(spot, float(strike), tte_years, float(sigma_surface))
                delta = bs_call_delta(spot, float(strike), tte_years, float(sigma_surface))
                gamma = bs_call_gamma(spot, float(strike), tte_years, float(sigma_surface))
                vega = bs_call_vega(spot, float(strike), tte_years, float(sigma_surface))

            spread = ask - bid
            half_spread = 0.5 * spread
            deviation = mid - fair if pd.notna(fair) else np.nan
            records.append(
                {
                    "day": int(day),
                    "timestamp": int(row.timestamp),
                    "product": target_product,
                    "strike": int(strike),
                    "tte_days": float(tte_days),
                    "spot_mid": spot,
                    "bid": bid,
                    "ask": ask,
                    "mid": mid,
                    "spread": spread,
                    "half_spread": half_spread,
                    "intrinsic": max(spot - float(strike), 0.0),
                    "time_value": mid - max(spot - float(strike), 0.0),
                    "sigma_market_mid": sigma_market,
                    "sigma_surface": sigma_surface,
                    "surface_fit_points": int(fit_points),
                    "surface_fair": fair,
                    "delta_surface": delta,
                    "gamma_surface": gamma,
                    "vega_surface": vega,
                    "deviation_mid_minus_fair": deviation,
                    "deviation_in_half_spreads": deviation / half_spread if half_spread > 0 else np.nan,
                    "buy_edge_fair_minus_ask": fair - ask if pd.notna(fair) else np.nan,
                    "sell_edge_bid_minus_fair": bid - fair if pd.notna(fair) else np.nan,
                }
            )

    return pd.DataFrame.from_records(records)


surface_mispricing = pd.concat(
    [load_surface_mispricing_day(day) for day in DAYS],
    ignore_index=True,
)
display(surface_mispricing.head())
"""
    ),
    code(
        """
summary = (
    surface_mispricing
    .dropna(subset=["surface_fair"])
    .groupby(["product", "day"])
    .agg(
        n=("surface_fair", "size"),
        median_spot_minus_strike=("spot_mid", lambda s: float(np.median(s - surface_mispricing.loc[s.index, "strike"]))),
        median_market_iv=("sigma_market_mid", "median"),
        median_surface_iv=("sigma_surface", "median"),
        median_mid_minus_fair=("deviation_mid_minus_fair", "median"),
        p05_mid_minus_fair=("deviation_mid_minus_fair", lambda s: float(np.quantile(s, 0.05))),
        p95_mid_minus_fair=("deviation_mid_minus_fair", lambda s: float(np.quantile(s, 0.95))),
        median_half_spread=("half_spread", "median"),
        buy_edge_positive_count=("buy_edge_fair_minus_ask", lambda s: int((s > 0.0).sum())),
        sell_edge_positive_count=("sell_edge_bid_minus_fair", lambda s: int((s > 0.0).sum())),
        buy_edge_gt_1_count=("buy_edge_fair_minus_ask", lambda s: int((s > 1.0).sum())),
        sell_edge_gt_1_count=("sell_edge_bid_minus_fair", lambda s: int((s > 1.0).sum())),
    )
    .reset_index()
)
display(summary.round(4))
"""
    ),
    code(
        """
focus = surface_mispricing.loc[surface_mispricing["product"].eq("VEV_5000")].copy()

fig, axes = plt.subplots(len(DAYS), 2, figsize=(16.0, 4.2 * len(DAYS)), sharex=False)
axes = np.atleast_2d(axes)

for row_idx, day in enumerate(DAYS):
    sub = focus.loc[focus["day"].eq(day)].dropna(subset=["surface_fair"]).copy()

    ax = axes[row_idx, 0]
    ax.plot(
        sub["timestamp"],
        sub["deviation_mid_minus_fair"],
        color="black",
        linewidth=1.1,
        label="mid - surface fair",
    )
    ax.fill_between(
        sub["timestamp"],
        -sub["half_spread"],
        sub["half_spread"],
        color="gray",
        alpha=0.18,
        label="+/- half spread",
    )
    ax.axhline(0.0, color="tab:blue", linewidth=1.0)
    ax.set_title(f"VEV_5000 Surface Mispricing, day={day}, T={historical_tte_days(day):.0f}d")
    ax.set_ylabel("price points")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    ax = axes[row_idx, 1]
    ax.plot(
        sub["timestamp"],
        sub["buy_edge_fair_minus_ask"],
        color="tab:green",
        linewidth=1.0,
        label="buy edge = fair - ask",
    )
    ax.plot(
        sub["timestamp"],
        sub["sell_edge_bid_minus_fair"],
        color="tab:red",
        linewidth=1.0,
        label="sell edge = bid - fair",
    )
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.axhline(1.0, color="gray", linewidth=0.9, linestyle="--", alpha=0.8)
    ax.set_title(f"VEV_5000 Actionable Edge vs Surface, day={day}")
    ax.set_ylabel("edge")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

for ax in axes[-1]:
    ax.set_xlabel("timestamp")

plt.tight_layout()
"""
    ),
    code(
        """
fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.8))

ax = axes[0]
for day in DAYS:
    sub = focus.loc[focus["day"].eq(day)].dropna(subset=["deviation_mid_minus_fair"])
    ax.hist(
        sub["deviation_mid_minus_fair"],
        bins=55,
        alpha=0.45,
        density=True,
        label=f"day {day}",
    )
ax.axvline(0.0, color="black", linewidth=1.0)
ax.set_title("VEV_5000 Mispricing Distribution")
ax.set_xlabel("mid - surface fair")
ax.set_ylabel("density")
ax.legend(loc="best")
ax.grid(True, alpha=0.2)

ax = axes[1]
for day in DAYS:
    sub = focus.loc[focus["day"].eq(day)].dropna(subset=["deviation_mid_minus_fair"])
    ax.scatter(
        sub["spot_mid"] - sub["strike"],
        sub["deviation_mid_minus_fair"],
        s=8,
        alpha=0.22,
        label=f"day {day}",
    )
ax.axhline(0.0, color="black", linewidth=1.0)
ax.set_title("Mispricing vs Moneyness")
ax.set_xlabel("spot - strike")
ax.set_ylabel("mid - surface fair")
ax.grid(True, alpha=0.2)
ax.legend(loc="best")

ax = axes[2]
for day in DAYS:
    sub = focus.loc[focus["day"].eq(day)].dropna(subset=["sigma_market_mid", "sigma_surface"])
    ax.scatter(
        sub["sigma_surface"],
        sub["sigma_market_mid"] - sub["sigma_surface"],
        s=8,
        alpha=0.22,
        label=f"day {day}",
    )
ax.axhline(0.0, color="black", linewidth=1.0)
ax.set_title("Market IV Minus Surface IV")
ax.set_xlabel("surface IV")
ax.set_ylabel("market IV - surface IV")
ax.grid(True, alpha=0.2)
ax.legend(loc="best")

plt.tight_layout()
"""
    ),
    code(
        """
fig, axes = plt.subplots(len(TARGET_PRODUCTS), 1, figsize=(14.0, 3.6 * len(TARGET_PRODUCTS)), sharex=False)
axes = np.atleast_1d(axes)

for ax, product in zip(axes, TARGET_PRODUCTS):
    sub = surface_mispricing.loc[surface_mispricing["product"].eq(product)].dropna(subset=["surface_fair"]).copy()
    grouped = (
        sub.groupby("day")
        .agg(
            median_dev=("deviation_mid_minus_fair", "median"),
            p25=("deviation_mid_minus_fair", lambda s: float(np.quantile(s, 0.25))),
            p75=("deviation_mid_minus_fair", lambda s: float(np.quantile(s, 0.75))),
            buy_gt_1=("buy_edge_fair_minus_ask", lambda s: int((s > 1.0).sum())),
            sell_gt_1=("sell_edge_bid_minus_fair", lambda s: int((s > 1.0).sum())),
        )
        .reset_index()
    )
    ax.errorbar(
        grouped["day"],
        grouped["median_dev"],
        yerr=[
            grouped["median_dev"] - grouped["p25"],
            grouped["p75"] - grouped["median_dev"],
        ],
        marker="o",
        capsize=5,
        linewidth=1.4,
    )
    for _, row in grouped.iterrows():
        ax.annotate(
            f"buy>1: {int(row.buy_gt_1)}\\nsell>1: {int(row.sell_gt_1)}",
            xy=(row.day, row.median_dev),
            xytext=(6, 8),
            textcoords="offset points",
            fontsize=8,
        )
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_title(f"{product}: Median Surface Mispricing By Historical Day")
    ax.set_xlabel("historical day")
    ax.set_ylabel("mid - surface fair")
    ax.set_xticks(DAYS)
    ax.grid(True, alpha=0.25)

plt.tight_layout()
"""
    ),
    md(
        """
## Practical Read

For `VEV_5000`, the surface usually prices near the market mid but often below the ask, so most deviations are not actually crossable. A negative `mid - surface_fair` means the market looks cheap against the surface, but the useful test is whether `fair - ask` is positive after a buffer.

This is why the backtest found only a thin unhedged opportunity: the surface can identify occasional cheapness, but there are not many spread-clearing trades once `VEV_5000` is priced from the nearby IV surface.
"""
    ),
]


NOTEBOOK_CONTENT = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.x",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def main() -> None:
    NOTEBOOK.write_text(json.dumps(NOTEBOOK_CONTENT, indent=2), encoding="utf-8")
    print(f"Wrote notebook: {NOTEBOOK}")


if __name__ == "__main__":
    main()
