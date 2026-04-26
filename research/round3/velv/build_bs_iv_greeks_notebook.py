#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parent / "round3_velv_bs_iv_greeks.ipynb"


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
# Round 3 VELV Black-Scholes IV And Greeks

This notebook uses a plain Black-Scholes **call** model for the VELV vouchers.

Contract details from `docs/round3.md`:

- the vouchers are call options on `VELVETFRUIT_EXTRACT`
- historical TTE is:
  - day 0: `8d`
  - day 1: `7d`
  - day 2: `6d`
- live round-3 simulation TTE is `5d`

Assumptions used here:

- option type: European call
- rate `r = 0`
- dividend / carry `q = 0`
- implied vol is solved from the **mid price**

For market-making drift calibration, the local BS expansion is:

```text
dC ≈ Δ dS + 0.5 Γ (dS)^2 + Θ dt + Vega dσ
```

Even for ITM options, the Greeks are still useful:

- `delta` tells you the spot drift loading
- `gamma` tells you curvature
- `vega` tells you how much IV drift matters
- `theta` tells you deterministic time decay
"""
    ),
    code(
        """
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DAY = 2
SELECTED_TIMESTAMP = 499000
RATE = 0.0
DIVIDEND_YIELD = 0.0
HISTORICAL_DAYS = [0, 1, 2]

STRIKE_MAP = {
    "VEV_4000": 4000,
    "VEV_4500": 4500,
    "VEV_5000": 5000,
    "VEV_5100": 5100,
    "VEV_5200": 5200,
    "VEV_5300": 5300,
    "VEV_5400": 5400,
    "VEV_5500": 5500,
    "VEV_6000": 6000,
    "VEV_6500": 6500,
}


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
    live_round3_tte_days,
    bs_call_price,
    bs_call_delta,
    bs_call_gamma,
    bs_call_theta,
    bs_call_vega,
    implied_vol_call,
)


TTE_DAYS = historical_tte_days(DAY)
TTE_YEARS = TTE_DAYS / 365.0
LIVE_TTE_DAYS = live_round3_tte_days()
print(f"Historical day {DAY} uses TTE = {TTE_DAYS:.0f} days = {TTE_YEARS:.6f} years")
print(f"Live round-3 simulation TTE = {LIVE_TTE_DAYS:.0f} days")
"""
    ),
    code(
        """
def load_day_prices(day: int) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"prices_round_3_day_{day}.csv", sep=";")


def build_option_chain(day: int) -> pd.DataFrame:
    tte_days = historical_tte_days(day)
    tte_years = tte_days / 365.0
    prices_day = load_day_prices(day)
    underlying = (
        prices_day.loc[prices_day["product"].eq("VELVETFRUIT_EXTRACT"), ["timestamp", "mid_price"]]
        .rename(columns={"mid_price": "spot_mid"})
        .sort_values("timestamp")
    )

    records = []
    for product, strike in STRIKE_MAP.items():
        option = (
            prices_day.loc[
                prices_day["product"].eq(product),
                ["timestamp", "mid_price", "bid_price_1", "ask_price_1"],
            ]
            .rename(columns={"mid_price": "option_mid"})
            .sort_values("timestamp")
        )
        merged = underlying.merge(option, on="timestamp", how="inner")

        for row in merged.itertuples(index=False):
            spot = float(row.spot_mid)
            mid = float(row.option_mid)
            intrinsic = max(spot - float(strike), 0.0)
            time_value = mid - intrinsic
            iv = implied_vol_call(
                spot,
                float(strike),
                tte_years,
                mid,
                rate=RATE,
                dividend_yield=DIVIDEND_YIELD,
            )
            if iv is None:
                delta = np.nan
                gamma = np.nan
                vega = np.nan
                theta = np.nan
                fair = np.nan
            else:
                fair = bs_call_price(
                    spot,
                    float(strike),
                    tte_years,
                    iv,
                    rate=RATE,
                    dividend_yield=DIVIDEND_YIELD,
                )
                delta = bs_call_delta(
                    spot,
                    float(strike),
                    tte_years,
                    iv,
                    rate=RATE,
                    dividend_yield=DIVIDEND_YIELD,
                )
                gamma = bs_call_gamma(
                    spot,
                    float(strike),
                    tte_years,
                    iv,
                    rate=RATE,
                    dividend_yield=DIVIDEND_YIELD,
                )
                vega = bs_call_vega(
                    spot,
                    float(strike),
                    tte_years,
                    iv,
                    rate=RATE,
                    dividend_yield=DIVIDEND_YIELD,
                )
                theta = bs_call_theta(
                    spot,
                    float(strike),
                    tte_years,
                    iv,
                    rate=RATE,
                    dividend_yield=DIVIDEND_YIELD,
                )

            records.append(
                {
                    "day": int(day),
                    "timestamp": int(row.timestamp),
                    "tte_days": float(tte_days),
                    "tte_years": float(tte_years),
                    "product": product,
                    "strike": int(strike),
                    "spot_mid": spot,
                    "mid_price": mid,
                    "bid_price_1": float(row.bid_price_1),
                    "ask_price_1": float(row.ask_price_1),
                    "intrinsic": intrinsic,
                    "time_value": time_value,
                    "iv_mid": iv,
                    "bs_fair": fair,
                    "delta": delta,
                    "gamma": gamma,
                    "vega": vega,
                    "theta_per_year": theta,
                    "theta_per_day": theta / 365.0 if pd.notna(theta) else np.nan,
                }
            )

    return pd.DataFrame.from_records(records)


chain = build_option_chain(DAY)
display(chain.head())
"""
    ),
    code(
        """
snapshot = (
    chain.loc[chain["timestamp"].eq(SELECTED_TIMESTAMP)]
    .copy()
    .sort_values("strike")
    .reset_index(drop=True)
)

snapshot["price_minus_fair"] = snapshot["mid_price"] - snapshot["bs_fair"]
snapshot["delta_drift_1pt"] = snapshot["delta"] * 1.0
snapshot["gamma_curvature_1pt"] = 0.5 * snapshot["gamma"] * (1.0 ** 2)
snapshot["theta_1day"] = snapshot["theta_per_day"]

display(
    snapshot[
        [
            "product",
            "strike",
            "spot_mid",
            "mid_price",
            "intrinsic",
            "time_value",
            "iv_mid",
            "delta",
            "gamma",
            "vega",
            "theta_per_day",
            "price_minus_fair",
        ]
    ].round(6)
)
"""
    ),
    code(
        """
fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0))

ax = axes[0, 0]
ax.plot(snapshot["strike"], snapshot["iv_mid"], marker="o", linewidth=1.6)
ax.set_title(f"IV By Strike, day={DAY}, t={SELECTED_TIMESTAMP}")
ax.set_xlabel("strike")
ax.set_ylabel("implied vol")
ax.grid(True, alpha=0.25)

ax = axes[0, 1]
ax.plot(snapshot["strike"], snapshot["delta"], marker="o", linewidth=1.6, label="delta")
ax.plot(snapshot["strike"], snapshot["gamma"], marker="o", linewidth=1.3, label="gamma")
ax.set_title("Delta And Gamma By Strike")
ax.set_xlabel("strike")
ax.set_ylabel("value")
ax.grid(True, alpha=0.25)
ax.legend(loc="best")

ax = axes[1, 0]
ax.plot(snapshot["strike"], snapshot["vega"], marker="o", linewidth=1.6, color="tab:green")
ax.set_title("Vega By Strike")
ax.set_xlabel("strike")
ax.set_ylabel("vega")
ax.grid(True, alpha=0.25)

ax = axes[1, 1]
ax.plot(snapshot["strike"], snapshot["theta_per_day"], marker="o", linewidth=1.6, color="tab:red")
ax.set_title("Theta Per Day By Strike")
ax.set_xlabel("strike")
ax.set_ylabel("theta / day")
ax.grid(True, alpha=0.25)

plt.tight_layout()
"""
    ),
    md(
        """
## IV Surface `sigma(K, T)`

The smile above is one maturity slice: `sigma(K)` at the selected historical day. To look at the surface, combine the historical slices:

- day 0 gives `T = 8d`
- day 1 gives `T = 7d`
- day 2 gives `T = 6d`

This is a sparse empirical surface, not a dense market surface: each maturity comes from a different historical day, so read it as a term-structure diagnostic and smooth/extrapolate carefully.

`NaN` means the observed option mid was below intrinsic value, so a Black-Scholes IV was not well-defined; the plots interpolate those holes only for visualization.
"""
    ),
    code(
        """
SURFACE_TIMESTAMP = SELECTED_TIMESTAMP
surface_chain_by_day = {DAY: chain}
for day in HISTORICAL_DAYS:
    if day not in surface_chain_by_day:
        surface_chain_by_day[day] = build_option_chain(day)

surface_chain = pd.concat(
    [surface_chain_by_day[day] for day in HISTORICAL_DAYS],
    ignore_index=True,
)

surface_snapshot = (
    surface_chain.loc[surface_chain["timestamp"].eq(SURFACE_TIMESTAMP)]
    .dropna(subset=["iv_mid"])
    .sort_values(["tte_days", "strike"])
    .reset_index(drop=True)
)

iv_surface = (
    surface_snapshot.pivot_table(
        index="tte_days",
        columns="strike",
        values="iv_mid",
        aggfunc="mean",
    )
    .sort_index(ascending=False)
)
iv_surface.index.name = "TTE days"
iv_surface.columns.name = "strike"

display(iv_surface.round(4))

surface_grid_raw = iv_surface.sort_index()
surface_grid = (
    surface_grid_raw
    .interpolate(axis=1, limit_direction="both")
    .interpolate(axis=0, limit_direction="both")
)
strikes = surface_grid.columns.astype(float).to_numpy()
tte_days = surface_grid.index.astype(float).to_numpy()
K_grid, T_grid = np.meshgrid(strikes, tte_days)
Z = surface_grid.to_numpy(dtype=float)

fig = plt.figure(figsize=(16.0, 6.5))

ax = fig.add_subplot(1, 2, 1)
contour = ax.contourf(K_grid, T_grid, Z, levels=14, cmap="viridis")
ax.scatter(K_grid, T_grid, color="white", edgecolor="black", linewidth=0.25, s=18)
ax.set_title(f"IV Surface Heatmap, t={SURFACE_TIMESTAMP}")
ax.set_xlabel("strike K")
ax.set_ylabel("TTE days")
ax.grid(True, alpha=0.18)
fig.colorbar(contour, ax=ax, label="implied vol")

ax = fig.add_subplot(1, 2, 2, projection="3d")
surface = ax.plot_surface(
    K_grid,
    T_grid,
    Z,
    cmap="viridis",
    edgecolor="black",
    linewidth=0.35,
    alpha=0.92,
)
ax.set_title("IV Surface `sigma(K, T)`")
ax.set_xlabel("strike K")
ax.set_ylabel("TTE days")
ax.set_zlabel("implied vol")
fig.colorbar(surface, ax=ax, shrink=0.68, pad=0.12, label="implied vol")

plt.tight_layout()
"""
    ),
    code(
        """
live_rows = []
for strike in surface_grid_raw.columns:
    series = surface_grid_raw[strike].dropna()
    if len(series) >= 2:
        slope, intercept = np.polyfit(
            series.index.to_numpy(dtype=float),
            series.to_numpy(dtype=float),
            deg=1,
        )
        live_iv = max(float(slope * LIVE_TTE_DAYS + intercept), 0.0)
    else:
        slope = np.nan
        live_iv = np.nan

    live_rows.append(
        {
            "strike": int(strike),
            "iv_live_linear_extrap": live_iv,
            "slope_iv_per_day": slope,
        }
    )

live_surface_slice = pd.DataFrame(live_rows)
selected_day_slice = (
    snapshot[["strike", "iv_mid"]]
    .rename(columns={"iv_mid": f"iv_day_{DAY}_{TTE_DAYS:.0f}d"})
)
live_surface_compare = selected_day_slice.merge(live_surface_slice, on="strike", how="left")
live_surface_compare["live_minus_selected_day"] = (
    live_surface_compare["iv_live_linear_extrap"]
    - live_surface_compare[f"iv_day_{DAY}_{TTE_DAYS:.0f}d"]
)

display(live_surface_compare.round(5))

fig, ax = plt.subplots(figsize=(11.5, 5.5))
for tte, row in iv_surface.sort_index(ascending=False).iterrows():
    ax.plot(row.index, row.values, marker="o", linewidth=1.3, label=f"historical T={tte:.0f}d")

ax.plot(
    live_surface_slice["strike"],
    live_surface_slice["iv_live_linear_extrap"],
    marker="D",
    linewidth=1.7,
    linestyle="--",
    color="black",
    label=f"linear extrapolated live T={LIVE_TTE_DAYS:.0f}d",
)
ax.set_title(f"Historical Surface Slices And Live-TTE Extrapolation, t={SURFACE_TIMESTAMP}")
ax.set_xlabel("strike K")
ax.set_ylabel("implied vol")
ax.grid(True, alpha=0.25)
ax.legend(loc="best")
plt.tight_layout()
"""
    ),
    code(
        """
SELECTED_PRODUCTS = ["VEV_4000", "VEV_4500", "VEV_5000", "VEV_6000"]
fig, axes = plt.subplots(len(SELECTED_PRODUCTS), 3, figsize=(16.0, 11.0), sharex=True)

for row_idx, product in enumerate(SELECTED_PRODUCTS):
    sub = chain.loc[chain["product"].eq(product)].copy()
    strike = int(sub["strike"].iloc[0])

    ax = axes[row_idx, 0]
    ax.plot(sub["timestamp"], sub["iv_mid"], linewidth=1.2, color="tab:purple")
    ax.set_title(f"{product} IV")
    ax.set_ylabel("IV")
    ax.grid(True, alpha=0.25)

    ax = axes[row_idx, 1]
    ax.plot(sub["timestamp"], sub["delta"], linewidth=1.2, color="tab:blue", label="delta")
    ax.plot(sub["timestamp"], sub["vega"], linewidth=1.0, color="tab:green", label="vega")
    ax.set_title(f"{product} Delta / Vega")
    ax.grid(True, alpha=0.25)
    if row_idx == 0:
        ax.legend(loc="best")

    ax = axes[row_idx, 2]
    ax.plot(sub["timestamp"], sub["time_value"], linewidth=1.2, color="black", label="time value")
    ax.plot(sub["timestamp"], sub["theta_per_day"], linewidth=1.0, color="tab:red", label="theta/day")
    ax.set_title(f"{product} Time Value / Theta")
    ax.grid(True, alpha=0.25)
    if row_idx == 0:
        ax.legend(loc="best")

for ax in axes[-1]:
    ax.set_xlabel("timestamp")

plt.tight_layout()
"""
    ),
    md(
        """
## Practical Read

For market making, a useful local approximation is:

```text
option drift from underlying move ≈ delta * dS + 0.5 * gamma * dS^2
```

Then add:

```text
time decay ≈ theta * dt
vol move ≈ vega * dσ
```

So even for ITM options:

- if `delta` is near `1`, the option will drift almost one-for-one with spot
- if `gamma` and `vega` are small, the option behaves more like a synthetic underlying
- if `time_value` is tiny, IV becomes unstable even though price-space Greeks can still be useful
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
