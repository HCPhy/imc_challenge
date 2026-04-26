#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parent / "round3_velv_itm_greek_drift.ipynb"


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
# Round 3 VELV ITM Greek Drift Check

This notebook answers the specific ITM question:

> if we compute IV and Greeks on the fly, can we use them to drift the ITM option fair for market making?

We test that historically for:

- `VEV_4000`
- `VEV_4500`
- `VEV_5000`

using the local Black-Scholes expansion:

```text
dC ≈ Δ dS + 0.5 Γ (dS)^2 + Θ dt + Vega dσ
```

Important practical framing:

- Greeks are computed **on the fly** from current spot, strike, TTE, and current implied vol
- for deep ITM calls, `delta` should dominate
- for shallow ITM calls like `VEV_5000`, gamma/vega are larger, so the correction terms are worth checking separately
- `gamma`, `theta`, and especially raw `vega * dσ` may be much less reliable when IV is ill-conditioned or jumps around tick to tick
"""
    ),
    code(
        """
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ITM_PRODUCTS = {
    "VEV_4000": 4000,
    "VEV_4500": 4500,
    "VEV_5000": 5000,
}
DAY_TO_PLOT = 2
RATE = 0.0
DIVIDEND_YIELD = 0.0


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
    bs_call_delta,
    bs_call_gamma,
    bs_call_vega,
    bs_call_theta,
)
"""
    ),
    code(
        """
def load_itm_greek_frame(day: int, product: str, strike: int) -> pd.DataFrame:
    prices = pd.read_csv(DATA_DIR / f"prices_round_3_day_{day}.csv", sep=";")
    velv = (
        prices.loc[prices["product"].eq("VELVETFRUIT_EXTRACT")]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    opt = (
        prices.loc[prices["product"].eq(product)]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    tte_years = historical_tte_days(day) / 365.0
    dt_years = (1.0 / 365.0) / max(len(velv) - 1, 1)

    frame = pd.DataFrame(
        {
            "day": day,
            "timestamp": velv["timestamp"].to_numpy(dtype=int),
            "spot_mid": velv["mid_price"].to_numpy(dtype=float),
            "option_mid": opt["mid_price"].to_numpy(dtype=float),
            "bid_price_1": opt["bid_price_1"].to_numpy(dtype=float),
            "ask_price_1": opt["ask_price_1"].to_numpy(dtype=float),
        }
    )
    frame["product"] = product
    frame["strike"] = int(strike)
    frame["tte_years"] = float(tte_years)
    frame["dt_years"] = float(dt_years)
    frame["intrinsic"] = np.maximum(frame["spot_mid"] - float(strike), 0.0)
    frame["time_value"] = frame["option_mid"] - frame["intrinsic"]

    iv_list = []
    delta_list = []
    gamma_list = []
    vega_list = []
    theta_list = []
    for row in frame.itertuples(index=False):
        sigma = implied_vol_call(
            float(row.spot_mid),
            float(strike),
            float(tte_years),
            float(row.option_mid),
            rate=RATE,
            dividend_yield=DIVIDEND_YIELD,
        )
        iv_list.append(sigma)
        if sigma is None:
            delta_list.append(np.nan)
            gamma_list.append(np.nan)
            vega_list.append(np.nan)
            theta_list.append(np.nan)
        else:
            delta_list.append(
                bs_call_delta(
                    float(row.spot_mid),
                    float(strike),
                    float(tte_years),
                    float(sigma),
                    rate=RATE,
                    dividend_yield=DIVIDEND_YIELD,
                )
            )
            gamma_list.append(
                bs_call_gamma(
                    float(row.spot_mid),
                    float(strike),
                    float(tte_years),
                    float(sigma),
                    rate=RATE,
                    dividend_yield=DIVIDEND_YIELD,
                )
            )
            vega_list.append(
                bs_call_vega(
                    float(row.spot_mid),
                    float(strike),
                    float(tte_years),
                    float(sigma),
                    rate=RATE,
                    dividend_yield=DIVIDEND_YIELD,
                )
            )
            theta_list.append(
                bs_call_theta(
                    float(row.spot_mid),
                    float(strike),
                    float(tte_years),
                    float(sigma),
                    rate=RATE,
                    dividend_yield=DIVIDEND_YIELD,
                )
            )

    frame["iv_mid"] = iv_list
    frame["delta"] = delta_list
    frame["gamma"] = gamma_list
    frame["vega"] = vega_list
    frame["theta_per_year"] = theta_list
    frame["theta_per_day"] = frame["theta_per_year"] / 365.0

    frame["dS_next"] = frame["spot_mid"].shift(-1) - frame["spot_mid"]
    frame["dC_next"] = frame["option_mid"].shift(-1) - frame["option_mid"]
    frame["div_next"] = frame["iv_mid"].shift(-1) - frame["iv_mid"]

    frame["pred_delta"] = frame["delta"] * frame["dS_next"]
    frame["pred_delta_gamma_theta"] = (
        frame["delta"] * frame["dS_next"]
        + 0.5 * frame["gamma"] * (frame["dS_next"] ** 2)
        + frame["theta_per_year"] * frame["dt_years"]
    )
    frame["pred_full_raw_iv"] = frame["pred_delta_gamma_theta"] + frame["vega"] * frame["div_next"].fillna(0.0)

    frame["pred_price_delta"] = frame["option_mid"] + frame["pred_delta"]
    frame["pred_price_delta_gamma_theta"] = frame["option_mid"] + frame["pred_delta_gamma_theta"]
    frame["pred_price_full_raw_iv"] = frame["option_mid"] + frame["pred_full_raw_iv"]
    frame["realized_next_mid"] = frame["option_mid"].shift(-1)

    return frame


frames = []
for product, strike in ITM_PRODUCTS.items():
    for day in [0, 1, 2]:
        frames.append(load_itm_greek_frame(day, product, strike))

itm = pd.concat(frames, ignore_index=True)
display(itm.head())
"""
    ),
    code(
        """
def score_prediction(frame: pd.DataFrame, pred_col: str) -> dict:
    sub = frame.loc[frame["dC_next"].notna() & frame[pred_col].notna()].copy()
    y = sub["dC_next"].to_numpy(dtype=float)
    x = sub[pred_col].to_numpy(dtype=float)
    err = y - x
    corr = np.corrcoef(x, y)[0, 1] if len(sub) > 1 and np.std(x) > 0 and np.std(y) > 0 else np.nan
    var_y = np.var(y)
    r2 = 1.0 - np.mean(err ** 2) / var_y if var_y > 1e-12 else np.nan
    return {
        "n": len(sub),
        "mean_realized_dC": float(np.mean(y)),
        "mean_predicted_dC": float(np.mean(x)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "corr": float(corr) if pd.notna(corr) else np.nan,
        "r2": float(r2) if pd.notna(r2) else np.nan,
    }


rows = []
for product in ITM_PRODUCTS:
    for day in [0, 1, 2]:
        sub = itm.loc[itm["product"].eq(product) & itm["day"].eq(day)].copy()
        for label, pred_col in [
            ("delta", "pred_delta"),
            ("delta+gamma+theta", "pred_delta_gamma_theta"),
            ("full_raw_iv", "pred_full_raw_iv"),
        ]:
            metrics = score_prediction(sub, pred_col)
            rows.append({"product": product, "day": day, "model": label, **metrics})

score_table = pd.DataFrame(rows)
display(score_table.round(6))
"""
    ),
    code(
        """
summary = (
    score_table.groupby(["product", "model"])[["mae", "rmse", "corr", "r2"]]
    .mean()
    .round(6)
)
display(summary)
"""
    ),
    md(
        """
## Shallow ITM Check: `VEV_5000`

`VEV_5000` is not ATM in this data, but it is much shallower ITM than `4000 / 4500`. This makes it the useful bridge case: delta still matters, while gamma/vega/time value are large enough that a pure synthetic-underlying approximation can miss some drift.

Important: `full_raw_iv` below uses the **next tick's realized IV change**, so it is a diagnostic/oracle line, not directly tradeable. If it beats delta by a lot, the practical read is "5000 has meaningful IV repricing risk", not "we know next tick IV live."
"""
    ),
    code(
        """
shallow = itm.loc[itm["product"].eq("VEV_5000")].copy()
shallow["spread"] = shallow["ask_price_1"] - shallow["bid_price_1"]

shallow_stats = (
    shallow.groupby("day")
    .agg(
        n=("iv_mid", "count"),
        median_spot_minus_strike=("spot_mid", lambda s: float(np.median(s - 5000.0))),
        median_time_value=("time_value", "median"),
        median_iv=("iv_mid", "median"),
        median_delta=("delta", "median"),
        median_gamma=("gamma", "median"),
        median_vega=("vega", "median"),
        median_theta_per_day=("theta_per_day", "median"),
        median_spread=("spread", "median"),
    )
    .reset_index()
)

display(shallow_stats.round(6))

display(
    score_table.loc[score_table["product"].eq("VEV_5000")]
    .sort_values(["day", "model"])
    .round(6)
)
"""
    ),
    code(
        """
n_products = len(ITM_PRODUCTS)
fig, axes = plt.subplots(n_products, 3, figsize=(16.5, 3.9 * n_products))
axes = np.atleast_2d(axes)

for row_idx, product in enumerate(ITM_PRODUCTS):
    sub = itm.loc[itm["product"].eq(product) & itm["day"].eq(DAY_TO_PLOT)].copy()
    valid = sub.loc[sub["dC_next"].notna()].copy()

    ax = axes[row_idx, 0]
    ax.plot(valid["timestamp"], valid["dC_next"], color="black", linewidth=1.2, label="realized next dC")
    ax.plot(valid["timestamp"], valid["pred_delta"], color="tab:blue", linewidth=1.0, label="delta")
    ax.plot(valid["timestamp"], valid["pred_delta_gamma_theta"], color="tab:orange", linewidth=1.0, label="delta+gamma+theta")
    ax.plot(valid["timestamp"], valid["pred_full_raw_iv"], color="tab:red", linewidth=0.9, alpha=0.8, label="full raw-IV")
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_title(f"{product} Next-Tick dC Attribution, day={DAY_TO_PLOT}")
    ax.set_ylabel("price change")
    ax.grid(True, alpha=0.25)
    if row_idx == 0:
        ax.legend(loc="best", ncol=2)

    ax = axes[row_idx, 1]
    ax.scatter(valid["pred_delta"], valid["dC_next"], s=9, alpha=0.35, color="tab:blue")
    lim = np.nanpercentile(np.abs(valid[["pred_delta", "dC_next"]].to_numpy(dtype=float)), 99)
    ax.plot([-lim, lim], [-lim, lim], color="black", linewidth=1.0)
    ax.set_title(f"{product} Realized dC vs Delta Prediction")
    ax.set_xlabel("predicted dC")
    ax.set_ylabel("realized dC")
    ax.grid(True, alpha=0.25)

    ax = axes[row_idx, 2]
    ax.scatter(valid["pred_full_raw_iv"], valid["dC_next"], s=9, alpha=0.35, color="tab:red")
    lim = np.nanpercentile(np.abs(valid[["pred_full_raw_iv", "dC_next"]].to_numpy(dtype=float)), 99)
    ax.plot([-lim, lim], [-lim, lim], color="black", linewidth=1.0)
    ax.set_title(f"{product} Realized dC vs Full Raw-IV Prediction")
    ax.set_xlabel("predicted dC")
    ax.set_ylabel("realized dC")
    ax.grid(True, alpha=0.25)

for ax in axes[-1]:
    ax.set_xlabel(ax.get_xlabel() or "timestamp")

plt.tight_layout()
"""
    ),
    code(
        """
n_products = len(ITM_PRODUCTS)
fig, axes = plt.subplots(n_products, 3, figsize=(16.5, 4.0 * n_products), sharex=True)
axes = np.atleast_2d(axes)

for row_idx, product in enumerate(ITM_PRODUCTS):
    sub = itm.loc[itm["product"].eq(product) & itm["day"].eq(DAY_TO_PLOT)].copy()
    valid = sub.loc[sub["realized_next_mid"].notna()].copy()

    ax = axes[row_idx, 0]
    ax.plot(valid["timestamp"], valid["option_mid"], color="black", linewidth=1.3, label="current mid")
    ax.plot(valid["timestamp"], valid["realized_next_mid"], color="tab:green", linewidth=1.1, label="realized next mid")
    ax.plot(valid["timestamp"], valid["pred_price_delta"], color="tab:blue", linewidth=1.0, label="delta drifted")
    ax.plot(valid["timestamp"], valid["pred_price_delta_gamma_theta"], color="tab:orange", linewidth=1.0, label="delta+gamma+theta")
    ax.set_title(f"{product} Drifted Fair vs Realized Next Mid")
    ax.set_ylabel("price")
    ax.grid(True, alpha=0.25)
    if row_idx == 0:
        ax.legend(loc="best", ncol=2)

    ax = axes[row_idx, 1]
    ax.plot(valid["timestamp"], valid["iv_mid"], color="tab:purple", linewidth=1.1, label="IV")
    ax.set_title(f"{product} On-The-Fly IV")
    ax.set_ylabel("IV")
    ax.grid(True, alpha=0.25)

    ax = axes[row_idx, 2]
    ax.plot(valid["timestamp"], valid["delta"], color="tab:blue", linewidth=1.1, label="delta")
    ax.plot(valid["timestamp"], valid["vega"], color="tab:green", linewidth=1.0, label="vega")
    ax.plot(valid["timestamp"], valid["theta_per_day"], color="tab:red", linewidth=1.0, label="theta/day")
    ax.set_title(f"{product} Greeks Over Time")
    ax.set_ylabel("value")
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
## Interpretation

The historical check usually comes out like this for ITM vouchers:

- `delta` explains a meaningful share of realized next-tick moves
- `gamma` and `theta` are tiny corrections for `4000 / 4500`, but become more visible for shallow `5000`
- `vega * dσ` using **raw next-tick IV changes** is unstable and usually makes the prediction worse

So for ITM market making, a good practical fair-drift rule is:

```text
fair_next ≈ fair_now + delta * dS + 0.5 * gamma * dS^2 + theta * dt
```

and then treat raw ITM IV jumps with suspicion.

That means:

- yes, Greeks should be computed on the fly from current IV
- for `4000 / 4500`, use them mainly to get the **spot-drift loading**
- for `5000`, keep the shallow-ITM Greek drift check; delta explains spot loading, but IV repricing explains a lot of the residual
- `full_raw_iv` is a hindsight diagnostic because it uses the next tick's observed IV change
- do not let noisy ITM `vega * dσ` dominate your quote drift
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
