#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parent / "round3_velv_option_mm_structure.ipynb"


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
# Round 3 VELV Option MM Structure

This notebook focuses on the three current market-making legs:

- `VELVETFRUIT_EXTRACT`
- `VEV_4000`
- `VEV_4500`

It shows:

1. time evolution of bid / ask / mid and top-of-book volumes
2. mid-price distribution and empirical CDF
3. empirical CDF of the **signal used in the ERF market-making logic**, with the fitted ERF-shaped CDF overlay

Important note:

- the underlying ERF market-making bot uses **raw mid price** as its signal
- the ERF market-making bots use **time value**, not raw option mid price:
  `time_value = option_mid - max(spot - strike, 0)`
- for `VEV_4500`, the ERF overlay is shown for diagnostics from the independent ERF sweep, even though the live bot was later reverted to the packet-style model
"""
    ),
    code(
        """
from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PLOT_DAY = 2
CDF_DAYS = [0, 1, 2]

PRODUCT_SPECS = {
    "VELVETFRUIT_EXTRACT": {
        "strike": 0,
        "display": "VELV",
        "erf_center": 5256.0,
        "erf_width": 36.0,
        "erf_source": "active tuned VELV ERF/MM bot",
        "signal_mode": "mid",
        "signal_label": "underlying mid price",
        "mid_label": "underlying mid price",
    },
    "VEV_4000": {
        "strike": 4000,
        "display": "K=4000",
        "erf_center": 0.25,
        "erf_width": 0.80,
        "erf_source": "active tuned 4000 ERF/MM bot",
        "signal_mode": "time_value",
        "signal_label": "time value = option mid - intrinsic",
        "mid_label": "option mid price",
    },
    "VEV_4500": {
        "strike": 4500,
        "display": "K=4500",
        "erf_center": -0.50,
        "erf_width": 0.25,
        "erf_source": "best diagnostic ERF stage for 4500",
        "signal_mode": "time_value",
        "signal_label": "time value = option mid - intrinsic",
        "mid_label": "option mid price",
    },
}


def find_repo_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / "data" / "rounds" / "ROUND_3").exists():
            return candidate
    raise FileNotFoundError("Could not locate repo root from the current working directory.")


ROOT = find_repo_root(Path.cwd())
DATA_DIR = ROOT / "data" / "rounds" / "ROUND_3"


def erf_cdf(x, center, width):
    width = max(float(width), 1e-9)
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + np.vectorize(math.erf)((x - float(center)) / width))


def load_product_day(day: int, product: str, strike: int, signal_mode: str) -> pd.DataFrame:
    prices = pd.read_csv(DATA_DIR / f"prices_round_3_day_{day}.csv", sep=";")
    velv = (
        prices.loc[prices["product"].eq("VELVETFRUIT_EXTRACT")]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    option = (
        prices.loc[prices["product"].eq(product)]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    frame = pd.DataFrame(
        {
            "day": day,
            "timestamp": velv["timestamp"].to_numpy(dtype=int),
            "spot_mid": velv["mid_price"].to_numpy(dtype=float),
            "bid_price_1": option["bid_price_1"].to_numpy(dtype=float),
            "ask_price_1": option["ask_price_1"].to_numpy(dtype=float),
            "mid_price": option["mid_price"].to_numpy(dtype=float),
            "bid_volume_1": option["bid_volume_1"].to_numpy(dtype=float),
            "ask_volume_1": option["ask_volume_1"].to_numpy(dtype=float),
        }
    )
    frame["strike"] = int(strike)
    frame["intrinsic"] = np.maximum(frame["spot_mid"] - float(strike), 0.0)
    frame["time_value"] = frame["mid_price"] - frame["intrinsic"]
    if signal_mode == "mid":
        frame["signal_value"] = frame["mid_price"]
    else:
        frame["signal_value"] = frame["time_value"]
    frame["spread"] = frame["ask_price_1"] - frame["bid_price_1"]
    total_volume = frame["bid_volume_1"] + frame["ask_volume_1"]
    frame["signed_book_imbalance"] = np.where(
        total_volume > 0,
        (frame["bid_volume_1"] - frame["ask_volume_1"]) / total_volume,
        np.nan,
    )
    return frame


day_frames = {
    product: load_product_day(PLOT_DAY, product, spec["strike"], spec["signal_mode"])
    for product, spec in PRODUCT_SPECS.items()
}
all_frames = {
    product: pd.concat(
        [load_product_day(day, product, spec["strike"], spec["signal_mode"]) for day in CDF_DAYS],
        ignore_index=True,
    )
    for product, spec in PRODUCT_SPECS.items()
}

summary_rows = []
for product, spec in PRODUCT_SPECS.items():
    day_frame = day_frames[product]
    all_frame = all_frames[product]
    summary_rows.append(
        {
            "product": product,
            "day_used_for_orderbook": PLOT_DAY,
            "cdf_days": str(CDF_DAYS),
            "mean_spread_day": day_frame["spread"].mean(),
            "median_spread_day": day_frame["spread"].median(),
            "mean_bid_volume_day": day_frame["bid_volume_1"].mean(),
            "mean_ask_volume_day": day_frame["ask_volume_1"].mean(),
            "mean_signed_imbalance_day": day_frame["signed_book_imbalance"].mean(),
            "signal_mean_all_days": all_frame["signal_value"].mean(),
            "signal_std_all_days": all_frame["signal_value"].std(ddof=0),
        }
    )

display(pd.DataFrame(summary_rows).round(4))
"""
    ),
    code(
        """
n_products = len(PRODUCT_SPECS)
fig, axes = plt.subplots(n_products, 2, figsize=(16.0, 4.4 * n_products), sharex=False)
if n_products == 1:
    axes = np.asarray([axes])

for row_idx, (product, spec) in enumerate(PRODUCT_SPECS.items()):
    frame = day_frames[product]

    ax = axes[row_idx, 0]
    ax.plot(frame["timestamp"], frame["bid_price_1"], color="tab:blue", linewidth=1.0, label="bid 1")
    ax.plot(frame["timestamp"], frame["ask_price_1"], color="tab:red", linewidth=1.0, label="ask 1")
    ax.plot(frame["timestamp"], frame["mid_price"], color="black", linewidth=1.4, label="mid")
    ax.fill_between(
        frame["timestamp"],
        frame["bid_price_1"],
        frame["ask_price_1"],
        color="gray",
        alpha=0.16,
        label="spread",
    )
    ax.set_title(f"{spec['display']} Order Book Prices, day={PLOT_DAY}")
    ax.set_ylabel("price")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    ax = axes[row_idx, 1]
    ax.step(
        frame["timestamp"],
        frame["bid_volume_1"],
        where="mid",
        color="tab:blue",
        linewidth=1.1,
        label="bid volume 1",
    )
    ax.step(
        frame["timestamp"],
        frame["ask_volume_1"],
        where="mid",
        color="tab:red",
        linewidth=1.1,
        label="ask volume 1",
    )
    ax.fill_between(
        frame["timestamp"],
        0,
        frame["bid_volume_1"],
        step="mid",
        color="tab:blue",
        alpha=0.08,
    )
    ax.fill_between(
        frame["timestamp"],
        0,
        frame["ask_volume_1"],
        step="mid",
        color="tab:red",
        alpha=0.08,
    )
    ax.set_title(f"{spec['display']} Top-Of-Book Volumes, day={PLOT_DAY}")
    ax.set_ylabel("volume")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

for ax in np.atleast_1d(axes[-1]):
    ax.set_xlabel("timestamp")

plt.tight_layout()
"""
    ),
    code(
        """
fig, axes = plt.subplots(n_products, 2, figsize=(16.0, 4.2 * n_products))
if n_products == 1:
    axes = np.asarray([axes])

for row_idx, (product, spec) in enumerate(PRODUCT_SPECS.items()):
    frame = all_frames[product]
    mid_values = frame["mid_price"].dropna().to_numpy(dtype=float)
    sorted_mid = np.sort(mid_values)
    empirical_cdf = np.arange(1, len(sorted_mid) + 1, dtype=float) / len(sorted_mid)

    ax = axes[row_idx, 0]
    ax.hist(mid_values, bins=60, color="tab:purple", alpha=0.78, edgecolor="white")
    ax.set_title(f"{spec['display']} Mid-Price Distribution, days={CDF_DAYS}")
    ax.set_xlabel(spec["mid_label"])
    ax.set_ylabel("count")
    ax.grid(True, alpha=0.25)

    ax = axes[row_idx, 1]
    ax.plot(sorted_mid, empirical_cdf, color="black", linewidth=1.6, label="empirical CDF")
    ax.set_title(f"{spec['display']} Mid-Price Empirical CDF, days={CDF_DAYS}")
    ax.set_xlabel(spec["mid_label"])
    ax.set_ylabel("CDF")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

plt.tight_layout()
"""
    ),
    code(
        """
fig, axes = plt.subplots(n_products, 2, figsize=(16.0, 4.4 * n_products))
if n_products == 1:
    axes = np.asarray([axes])

for row_idx, (product, spec) in enumerate(PRODUCT_SPECS.items()):
    frame = all_frames[product]
    signal = frame["signal_value"].dropna().to_numpy(dtype=float)
    sorted_signal = np.sort(signal)
    empirical_cdf = np.arange(1, len(sorted_signal) + 1, dtype=float) / len(sorted_signal)
    x_grid = np.linspace(float(sorted_signal.min()), float(sorted_signal.max()), 500)
    fitted_cdf = erf_cdf(x_grid, spec["erf_center"], spec["erf_width"])

    ax = axes[row_idx, 0]
    ax.hist(signal, bins=70, color="tab:green", alpha=0.78, edgecolor="white")
    ax.axvline(spec["erf_center"], color="tab:red", linestyle="--", linewidth=1.2, label="ERF center")
    ax.set_title(f"{spec['display']} Signal Distribution, days={CDF_DAYS}")
    ax.set_xlabel(spec["signal_label"])
    ax.set_ylabel("count")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    ax = axes[row_idx, 1]
    ax.plot(sorted_signal, empirical_cdf, color="black", linewidth=1.7, label="empirical CDF")
    ax.plot(
        x_grid,
        fitted_cdf,
        color="tab:red",
        linewidth=1.8,
        linestyle="--",
        label=(
            f"ERF-shaped CDF: center={spec['erf_center']}, width={spec['erf_width']}\\n"
            f"source: {spec['erf_source']}"
        ),
    )
    ax.axvline(spec["erf_center"], color="tab:red", linestyle=":", linewidth=1.0, alpha=0.85)
    ax.set_title(f"{spec['display']} Signal CDF vs Fitted ERF, days={CDF_DAYS}")
    ax.set_xlabel(spec["signal_label"])
    ax.set_ylabel("CDF")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

plt.tight_layout()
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
