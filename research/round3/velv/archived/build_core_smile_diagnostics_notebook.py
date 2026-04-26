#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parent / "round3_velv_core_smile_diagnostics.ipynb"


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
# Round 3 VELV Core Smile Diagnostics

This notebook is the lightweight standalone version of the old `## Current Core/ATM Smile Diagnostics` section.

The expensive part now lives in:

```bash
python3 research/round3/velv/build_core_smile_diagnostics.py --day 2 --plot-timestamp 499000
```

That script writes a compact `.npz` artifact plus metadata, and this notebook only loads the result and plots it.
"""
    ),
    code(
        """
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DAY = 2
PLOT_TIMESTAMP = 499000

def find_repo_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / "data" / "rounds" / "ROUND_3").exists():
            return candidate
    raise FileNotFoundError("Could not locate repo root from the current working directory.")


ROOT = find_repo_root(Path.cwd())
ARTIFACT_DIR = ROOT / "outputs" / "velv_core_smile_diagnostics" / f"day_{DAY}"
ARTIFACT_PATH = ARTIFACT_DIR / "core_smile_diag.npz"
META_PATH = ARTIFACT_DIR / "core_smile_diag_meta.json"

if not ARTIFACT_PATH.exists() or not META_PATH.exists():
    raise FileNotFoundError(
        "Missing diagnostics artifact. Run "
        "`python3 research/round3/velv/build_core_smile_diagnostics.py --day 2 --plot-timestamp 499000` first."
    )

with META_PATH.open("r", encoding="utf-8") as handle:
    meta = json.load(handle)
artifact = np.load(ARTIFACT_PATH)

timestamps = artifact["timestamps"].astype(int)
strikes = artifact["strikes"].astype(int)
products = [f"VEV_{int(strike)}" for strike in strikes]
selected_timestamp = int(meta["selected_timestamp"])

display(pd.DataFrame([meta["timings_seconds"]]).rename(index={0: "seconds"}))
print(f"selected timestamp: {selected_timestamp}")
"""
    ),
    code(
        """
timestamp_grid = np.tile(timestamps, len(strikes))
strike_grid = np.repeat(strikes, len(timestamps))
product_grid = np.repeat(np.array(products, dtype=object), len(timestamps))

diag = pd.DataFrame(
    {
        "timestamp": timestamp_grid,
        "strike": strike_grid,
        "product": product_grid,
        "spot": np.tile(artifact["spot_mid"], len(strikes)),
        "mid_price": artifact["option_mid"].reshape(-1),
        "iv_mid": artifact["iv_mid"].reshape(-1),
        "effective_moneyness": artifact["effective_moneyness"].reshape(-1),
        "intrinsic": artifact["intrinsic"].reshape(-1),
        "fair_seg_core": artifact["fair_seg_core"].reshape(-1),
        "iv_fit_seg_core": artifact["iv_fit_seg_core"].reshape(-1),
        "fair_seg_core_quad": artifact["fair_seg_core_quad"].reshape(-1),
        "iv_fit_seg_core_quad": artifact["iv_fit_seg_core_quad"].reshape(-1),
        "fair_seg_core_piecewise": artifact["fair_seg_core_piecewise"].reshape(-1),
        "iv_fit_seg_core_piecewise": artifact["iv_fit_seg_core_piecewise"].reshape(-1),
    }
)

diag["bucket"] = np.select(
    [
        diag["strike"].le(4500),
        diag["strike"].between(5000, 5500),
    ],
    [
        "ITM anchor",
        "core/ATM fit",
    ],
    default="OTM wing",
)
diag["iv_deviation_seg_core"] = diag["iv_fit_seg_core"] - diag["iv_mid"]
diag["price_deviation_seg_core"] = diag["fair_seg_core"] - diag["mid_price"]
diag["iv_deviation_seg_core_quad"] = diag["iv_fit_seg_core_quad"] - diag["iv_mid"]
diag["price_deviation_seg_core_quad"] = diag["fair_seg_core_quad"] - diag["mid_price"]
diag["iv_deviation_seg_core_piecewise"] = diag["iv_fit_seg_core_piecewise"] - diag["iv_mid"]
diag["price_deviation_seg_core_piecewise"] = diag["fair_seg_core_piecewise"] - diag["mid_price"]
diag["iv_dev_roll_quad"] = (
    diag.groupby("product")["iv_deviation_seg_core_quad"]
    .transform(lambda s: s.rolling(9, min_periods=1).median())
)
diag["price_dev_roll_quad"] = (
    diag.groupby("product")["price_deviation_seg_core_quad"]
    .transform(lambda s: s.rolling(9, min_periods=1).median())
)
diag["iv_dev_roll_pchip"] = (
    diag.groupby("product")["iv_deviation_seg_core"]
    .transform(lambda s: s.rolling(9, min_periods=1).median())
)
diag["price_dev_roll_pchip"] = (
    diag.groupby("product")["price_deviation_seg_core"]
    .transform(lambda s: s.rolling(9, min_periods=1).median())
)
diag["iv_dev_roll_piecewise"] = (
    diag.groupby("product")["iv_deviation_seg_core_piecewise"]
    .transform(lambda s: s.rolling(9, min_periods=1).median())
)
diag["price_dev_roll_piecewise"] = (
    diag.groupby("product")["price_deviation_seg_core_piecewise"]
    .transform(lambda s: s.rolling(9, min_periods=1).median())
)

display(
    diag.groupby("bucket")[
        [
            "iv_deviation_seg_core",
            "price_deviation_seg_core",
            "iv_deviation_seg_core_quad",
            "price_deviation_seg_core_quad",
            "iv_deviation_seg_core_piecewise",
            "price_deviation_seg_core_piecewise",
        ]
    ]
    .agg(["mean", "median", "std"])
    .round(4)
)
"""
    ),
    code(
        """
K4500_IDX = int(np.where(strikes == 4500)[0][0])
k4500_quotes = pd.DataFrame(
    {
        "timestamp": timestamps,
        "bid_price_1": artifact["option_bid"][K4500_IDX],
        "ask_price_1": artifact["option_ask"][K4500_IDX],
        "mid_price": artifact["option_mid"][K4500_IDX],
        "bid_volume_1": artifact["option_bid_volume"][K4500_IDX],
        "ask_volume_1": artifact["option_ask_volume"][K4500_IDX],
        "fair_piecewise": artifact["fair_seg_core_piecewise"][K4500_IDX],
    }
)

fig, axes = plt.subplots(
    2,
    1,
    figsize=(13.5, 7.0),
    sharex=True,
    gridspec_kw={"height_ratios": [3.2, 1.2]},
)

ax = axes[0]
ax.plot(k4500_quotes["timestamp"], k4500_quotes["mid_price"], color="black", linewidth=1.4, label="mid")
ax.plot(k4500_quotes["timestamp"], k4500_quotes["bid_price_1"], color="tab:blue", linewidth=1.0, alpha=0.95, label="bid 1")
ax.plot(k4500_quotes["timestamp"], k4500_quotes["ask_price_1"], color="tab:red", linewidth=1.0, alpha=0.95, label="ask 1")
ax.plot(
    k4500_quotes["timestamp"],
    k4500_quotes["fair_piecewise"],
    color="tab:purple",
    linewidth=1.1,
    linestyle="--",
    alpha=0.9,
    label="piecewise fair",
)
ax.fill_between(
    k4500_quotes["timestamp"],
    k4500_quotes["bid_price_1"],
    k4500_quotes["ask_price_1"],
    color="gray",
    alpha=0.14,
    label="bid/ask spread",
)
ax.axvline(selected_timestamp, color="tab:green", linestyle=":", linewidth=1.0, alpha=0.9, label="selected timestamp")
ax.set_title(f"K=4500 Option Quote Evolution, day={DAY}")
ax.set_ylabel("price")
ax.grid(True, alpha=0.25)
ax.legend(loc="best", ncol=3)

ax = axes[1]
ax.step(
    k4500_quotes["timestamp"],
    k4500_quotes["bid_volume_1"],
    where="mid",
    color="tab:blue",
    linewidth=1.2,
    label="bid volume 1",
)
ax.step(
    k4500_quotes["timestamp"],
    k4500_quotes["ask_volume_1"],
    where="mid",
    color="tab:red",
    linewidth=1.2,
    label="ask volume 1",
)
ax.fill_between(
    k4500_quotes["timestamp"],
    0,
    k4500_quotes["bid_volume_1"],
    step="mid",
    color="tab:blue",
    alpha=0.08,
)
ax.fill_between(
    k4500_quotes["timestamp"],
    0,
    k4500_quotes["ask_volume_1"],
    step="mid",
    color="tab:red",
    alpha=0.08,
)
ax.axvline(selected_timestamp, color="tab:green", linestyle=":", linewidth=1.0, alpha=0.9)
ax.set_xlabel("timestamp")
ax.set_ylabel("volume")
ax.grid(True, alpha=0.25)
ax.legend(loc="best")

plt.tight_layout()
display(k4500_quotes.head())
"""
    ),
    code(
        """
k4500_diag = k4500_quotes.copy()
k4500_diag["spot"] = artifact["spot_mid"]
k4500_diag["intrinsic"] = np.maximum(k4500_diag["spot"] - 4500.0, 0.0)
k4500_diag["time_value"] = k4500_diag["mid_price"] - k4500_diag["intrinsic"]
k4500_diag["iv_mid"] = artifact["iv_mid"][K4500_IDX]
k4500_diag["iv_fit_piecewise"] = artifact["iv_fit_seg_core_piecewise"][K4500_IDX]
k4500_diag["iv_deviation"] = k4500_diag["iv_fit_piecewise"] - k4500_diag["iv_mid"]
k4500_diag["price_deviation"] = k4500_diag["fair_piecewise"] - k4500_diag["mid_price"]
k4500_diag["spread"] = k4500_diag["ask_price_1"] - k4500_diag["bid_price_1"]

tte = float(meta["tte_years"])
sigma = k4500_diag["iv_fit_piecewise"].to_numpy(dtype=float)
spot = k4500_diag["spot"].to_numpy(dtype=float)
vol_time = sigma * np.sqrt(tte)
d1 = (np.log(spot / 4500.0) + 0.5 * sigma * sigma * tte) / np.maximum(vol_time, 1e-12)
pdf = np.exp(-0.5 * d1 * d1) / np.sqrt(2.0 * np.pi)
k4500_diag["vega_fit"] = spot * pdf * np.sqrt(tte)

k4500_diag["iv_mode"] = np.select(
    [
        k4500_diag["iv_mid"].isna(),
        k4500_diag["iv_mid"].le(0.121),
        k4500_diag["iv_mid"].ge(0.59),
        k4500_diag["iv_mid"].ge(0.30),
    ],
    [
        "invalid IV",
        "floor IV ~ 0.12",
        "cap IV ~ 0.60",
        "high IV cluster",
    ],
    default="other",
)

display(
    k4500_diag.groupby("iv_mode")[
        ["iv_mid", "iv_deviation", "price_deviation", "time_value", "spread", "vega_fit"]
    ]
    .agg(["count", "mean", "median", "std"])
    .round(4)
)

display(
    k4500_diag.groupby("time_value")[
        ["iv_mid", "iv_deviation", "price_deviation", "spread", "vega_fit"]
    ]
    .agg(["count", "mean", "median", "std"])
    .sort_values(("iv_mid", "count"), ascending=False)
    .head(12)
    .round(4)
)
"""
    ),
    code(
        """
price_dev_values = k4500_diag["price_deviation"].dropna().to_numpy(dtype=float)
price_dev_counts = (
    k4500_diag["price_deviation"]
    .round(4)
    .value_counts()
    .sort_index()
)

if len(price_dev_values) > 0:
    min_edge = np.floor(price_dev_values.min() / 0.5) * 0.5 - 0.25
    max_edge = np.ceil(price_dev_values.max() / 0.5) * 0.5 + 0.25
    hist_bins = np.arange(min_edge, max_edge + 0.5, 0.5)
else:
    hist_bins = 30

bar_colors = [
    "tab:red" if value < 0 else ("tab:green" if value > 0 else "tab:gray")
    for value in price_dev_counts.index
]

fig, axes = plt.subplots(1, 2, figsize=(16.0, 4.8))

ax = axes[0]
ax.hist(price_dev_values, bins=hist_bins, color="tab:purple", alpha=0.78, edgecolor="white")
ax.axvline(0.0, color="black", linewidth=1.0)
ax.set_title("K=4500 Price Deviation Distribution")
ax.set_xlabel("piecewise fair - market mid")
ax.set_ylabel("count")
ax.grid(True, alpha=0.25)

ax = axes[1]
ax.bar(price_dev_counts.index.astype(float), price_dev_counts.values, width=0.42, color=bar_colors, alpha=0.88)
ax.axvline(0.0, color="black", linewidth=1.0)
ax.set_title("K=4500 Exact Price-Deviation Mass")
ax.set_xlabel("piecewise fair - market mid")
ax.set_ylabel("count")
ax.grid(True, axis="y", alpha=0.25)

plt.tight_layout()

display(
    price_dev_counts.rename_axis("price_deviation")
    .reset_index(name="count")
    .sort_values("count", ascending=False)
    .head(15)
)
"""
    ),
    md(
        """
## K=4500 Dummy Buy-Low / Sell-High Test

This is the sanity check for the symmetric `price_deviation` mass.

We compare two deliberately simple toy strategies:

1. `mid fantasy`
   Treat `piecewise fair - market mid` as directly tradable and buy/sell at the mid.
   This is not executable, but it is a useful upper bound for the pattern itself.

2. `quote executable`
   Buy at the ask only when `fair - ask` is positive enough, and sell at the bid only
   when `bid - fair` is positive enough. This is much closer to what a live market-taker
   can actually do.

The gap between the two tells us whether the symmetric histogram is real edge or mostly
an artifact of looking in mid-price space.
"""
    ),
    code(
        """
k4500_diag["buy_edge_exec"] = k4500_diag["fair_piecewise"] - k4500_diag["ask_price_1"]
k4500_diag["sell_edge_exec"] = k4500_diag["bid_price_1"] - k4500_diag["fair_piecewise"]

display(
    pd.DataFrame(
        {
            "mean_spread": [k4500_diag["spread"].mean()],
            "median_spread": [k4500_diag["spread"].median()],
            "buy_edge_ticks_ge_0": [(k4500_diag["buy_edge_exec"] >= 0.0).sum()],
            "sell_edge_ticks_ge_0": [(k4500_diag["sell_edge_exec"] >= 0.0).sum()],
            "buy_edge_ticks_ge_0.5": [(k4500_diag["buy_edge_exec"] >= 0.5).sum()],
            "sell_edge_ticks_ge_0.5": [(k4500_diag["sell_edge_exec"] >= 0.5).sum()],
        }
    ).round(4)
)

def simulate_mid_fantasy(frame, entry_threshold=0.5, size=1):
    cash = 0.0
    position = 0
    pnl_path = []
    buys = 0
    sells = 0
    deviation = frame["price_deviation"].to_numpy(dtype=float)
    mid = frame["mid_price"].to_numpy(dtype=float)
    timestamps = frame["timestamp"].to_numpy(dtype=int)

    prev = deviation[0]
    for i in range(1, len(frame)):
        current = deviation[i]
        if current >= entry_threshold and prev <= 0.0 and position < size:
            qty = size - position
            cash -= mid[i] * qty
            position += qty
            buys += qty
        elif current <= -entry_threshold and prev >= 0.0 and position > 0:
            qty = position
            cash += mid[i] * qty
            position = 0
            sells += qty
        pnl_path.append(cash + position * mid[i])
        prev = current

    return {
        "timestamps": timestamps[1:],
        "pnl_path": np.asarray(pnl_path, dtype=float),
        "final_pnl": float(cash + position * mid[-1]),
        "final_position": int(position),
        "buy_qty": int(buys),
        "sell_qty": int(sells),
    }


def simulate_quote_roundtrip(frame, threshold=0.5):
    cash = 0.0
    position = 0
    pnl_path = []
    buys = 0
    sells = 0
    ask = frame["ask_price_1"].to_numpy(dtype=float)
    bid = frame["bid_price_1"].to_numpy(dtype=float)
    mid = frame["mid_price"].to_numpy(dtype=float)
    buy_edge = frame["buy_edge_exec"].to_numpy(dtype=float)
    sell_edge = frame["sell_edge_exec"].to_numpy(dtype=float)
    timestamps = frame["timestamp"].to_numpy(dtype=int)

    for i in range(len(frame)):
        if position == 0 and buy_edge[i] >= threshold:
            cash -= ask[i]
            position = 1
            buys += 1
        elif position == 1 and sell_edge[i] >= threshold:
            cash += bid[i]
            position = 0
            sells += 1
        mark_price = bid[i] if position > 0 else 0.0
        pnl_path.append(cash + mark_price)

    final_mark = bid[-1] if position > 0 else 0.0
    return {
        "timestamps": timestamps,
        "pnl_path": np.asarray(pnl_path, dtype=float),
        "final_pnl": float(cash + final_mark),
        "final_position": int(position),
        "buy_qty": int(buys),
        "sell_qty": int(sells),
    }


mid_fantasy_1 = simulate_mid_fantasy(k4500_diag, entry_threshold=0.5, size=1)
mid_fantasy_10 = simulate_mid_fantasy(k4500_diag, entry_threshold=0.5, size=10)
quote_exec_1 = simulate_quote_roundtrip(k4500_diag, threshold=0.5)

display(
    pd.DataFrame(
        [
            {
                "strategy": "mid fantasy, 1 lot",
                "final_pnl": mid_fantasy_1["final_pnl"],
                "final_position": mid_fantasy_1["final_position"],
                "buy_qty": mid_fantasy_1["buy_qty"],
                "sell_qty": mid_fantasy_1["sell_qty"],
            },
            {
                "strategy": "mid fantasy, 10 lots",
                "final_pnl": mid_fantasy_10["final_pnl"],
                "final_position": mid_fantasy_10["final_position"],
                "buy_qty": mid_fantasy_10["buy_qty"],
                "sell_qty": mid_fantasy_10["sell_qty"],
            },
            {
                "strategy": "quote executable, 1 lot",
                "final_pnl": quote_exec_1["final_pnl"],
                "final_position": quote_exec_1["final_position"],
                "buy_qty": quote_exec_1["buy_qty"],
                "sell_qty": quote_exec_1["sell_qty"],
            },
        ]
    ).round(2)
)

fig, axes = plt.subplots(1, 2, figsize=(16.0, 4.8))

ax = axes[0]
ax.plot(mid_fantasy_1["timestamps"], mid_fantasy_1["pnl_path"], color="tab:blue", linewidth=1.4, label="mid fantasy, 1 lot")
ax.plot(mid_fantasy_10["timestamps"], mid_fantasy_10["pnl_path"], color="tab:orange", linewidth=1.4, label="mid fantasy, 10 lots")
ax.axhline(0.0, color="black", linewidth=1.0)
ax.set_title("K=4500 Dummy Mid-Fantasy PnL")
ax.set_xlabel("timestamp")
ax.set_ylabel("PnL")
ax.grid(True, alpha=0.25)
ax.legend(loc="best")

ax = axes[1]
ax.plot(quote_exec_1["timestamps"], quote_exec_1["pnl_path"], color="tab:green", linewidth=1.4, label="quote executable, 1 lot")
ax.axhline(0.0, color="black", linewidth=1.0)
ax.set_title("K=4500 Dummy Executable PnL")
ax.set_xlabel("timestamp")
ax.set_ylabel("PnL")
ax.grid(True, alpha=0.25)
ax.legend(loc="best")

plt.tight_layout()
"""
    ),
    code(
        """
finite_iv = k4500_diag.loc[k4500_diag["iv_deviation"].notna()].copy()

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

ax = axes[0]
ax.hist(finite_iv["iv_deviation"], bins=60, color="tab:purple", alpha=0.78)
ax.set_title("K=4500 IV Deviation Distribution")
ax.set_xlabel("piecewise theory IV - market IV")
ax.set_ylabel("count")
ax.grid(True, alpha=0.25)

ax = axes[1]
scatter = ax.scatter(
    finite_iv["time_value"],
    finite_iv["iv_deviation"],
    c=finite_iv["spread"],
    cmap="viridis",
    s=14,
    alpha=0.65,
)
ax.axhline(0.0, color="black", linewidth=1.0)
ax.set_title("IV Deviation vs Time Value")
ax.set_xlabel("time value = mid - intrinsic")
ax.set_ylabel("IV deviation")
ax.grid(True, alpha=0.25)
fig.colorbar(scatter, ax=ax, label="spread")

ax = axes[2]
scatter = ax.scatter(
    finite_iv["price_deviation"],
    finite_iv["iv_deviation"],
    c=np.clip(finite_iv["vega_fit"], 0.0, np.nanpercentile(finite_iv["vega_fit"], 99)),
    cmap="magma",
    s=14,
    alpha=0.65,
)
ax.axhline(0.0, color="black", linewidth=1.0)
ax.axvline(0.0, color="black", linewidth=1.0)
ax.set_title("IV Deviation vs Price Deviation")
ax.set_xlabel("piecewise fair - market mid")
ax.set_ylabel("IV deviation")
ax.grid(True, alpha=0.25)
fig.colorbar(scatter, ax=ax, label="fit vega")

plt.tight_layout()
"""
    ),
    code(
        """
fig, ax = plt.subplots(figsize=(13.5, 4.8))
palette = {
    "floor IV ~ 0.12": "tab:blue",
    "high IV cluster": "tab:orange",
    "cap IV ~ 0.60": "tab:red",
    "invalid IV": "gray",
    "other": "tab:green",
}

for mode, sub in k4500_diag.groupby("iv_mode", sort=False):
    ax.scatter(
        sub["timestamp"],
        sub["iv_deviation"],
        s=10,
        alpha=0.55,
        color=palette.get(mode, "black"),
        label=mode,
    )

ax.axhline(0.0, color="black", linewidth=1.0)
ax.axvline(selected_timestamp, color="tab:green", linestyle=":", linewidth=1.0, alpha=0.9)
ax.set_title("K=4500 IV Deviation Over Time by IV Regime")
ax.set_xlabel("timestamp")
ax.set_ylabel("piecewise theory IV - market IV")
ax.grid(True, alpha=0.25)
ax.legend(loc="best", ncol=3)
plt.tight_layout()
"""
    ),
    code(
        """
plot_strikes = meta["plot_strikes"]
marginal_fit_strikes = meta["marginal_fit_strikes"]
fit_strikes = meta["fit_strikes"]
LEFT_X_MIN, LEFT_X_MAX = meta["piecewise_left_region"]
CORE_X_MIN, CORE_X_MAX = meta["piecewise_core_region"]
WING_X_MIN = meta["piecewise_wing_min"]

snapshot_diag = (
    diag.loc[diag["timestamp"].eq(selected_timestamp)]
    .copy()
    .sort_values("strike")
)
plot_diag = snapshot_diag.loc[snapshot_diag["strike"].isin(plot_strikes)].copy()
core_points = (
    snapshot_diag.loc[snapshot_diag["strike"].isin(fit_strikes) & snapshot_diag["iv_mid"].notna()]
    .copy()
    .sort_values("effective_moneyness")
)
marginal_points = (
    snapshot_diag.loc[snapshot_diag["strike"].isin(marginal_fit_strikes) & snapshot_diag["iv_mid"].notna()]
    .copy()
    .sort_values("effective_moneyness")
)

current_left_region = marginal_points.loc[
    marginal_points["effective_moneyness"].between(LEFT_X_MIN, LEFT_X_MAX)
].copy()
current_core_region = plot_diag.loc[
    plot_diag["iv_mid"].notna()
    & plot_diag["effective_moneyness"].between(CORE_X_MIN, CORE_X_MAX)
].copy()
current_wing_region = plot_diag.loc[
    plot_diag["iv_mid"].notna()
    & plot_diag["effective_moneyness"].ge(WING_X_MIN)
].copy()

def fit_line(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if len(xs) < 2:
        return np.nan, np.nan, False
    slope, intercept = np.polyfit(xs, ys, 1)
    return float(slope), float(intercept), True

def line_eval(line_fit, x_value):
    slope, intercept, ok = line_fit
    if not ok:
        return np.nan
    return slope * x_value + intercept

def piecewise_predict(x_eval, left_fit, core_fit, wing_fit):
    x_eval = np.asarray(x_eval, dtype=float)
    output = np.full_like(x_eval, np.nan, dtype=float)
    for idx, x_value in enumerate(x_eval):
        if left_fit[2] and x_value <= LEFT_X_MAX:
            output[idx] = line_eval(left_fit, x_value)
        elif core_fit[2] and CORE_X_MIN <= x_value <= CORE_X_MAX:
            output[idx] = line_eval(core_fit, x_value)
        elif wing_fit[2] and x_value >= WING_X_MIN:
            output[idx] = line_eval(wing_fit, x_value)
        elif left_fit[2] and core_fit[2] and x_value < CORE_X_MIN:
            left_edge_value = line_eval(left_fit, LEFT_X_MAX)
            core_edge_value = line_eval(core_fit, CORE_X_MIN)
            bridge_width = max(CORE_X_MIN - LEFT_X_MAX, 1e-9)
            weight = min(max((x_value - LEFT_X_MAX) / bridge_width, 0.0), 1.0)
            output[idx] = (1.0 - weight) * left_edge_value + weight * core_edge_value
        elif core_fit[2] and wing_fit[2]:
            core_edge_value = line_eval(core_fit, CORE_X_MAX)
            wing_edge_value = line_eval(wing_fit, WING_X_MIN)
            bridge_width = max(WING_X_MIN - CORE_X_MAX, 1e-9)
            weight = min(max((x_value - CORE_X_MAX) / bridge_width, 0.0), 1.0)
            output[idx] = (1.0 - weight) * core_edge_value + weight * wing_edge_value
        elif left_fit[2]:
            output[idx] = line_eval(left_fit, x_value)
        elif core_fit[2]:
            output[idx] = line_eval(core_fit, x_value)
        elif wing_fit[2]:
            output[idx] = line_eval(wing_fit, x_value)
    return np.clip(output, 0.12, 0.60)

current_left_x = current_left_region["effective_moneyness"].to_numpy(dtype=float)
current_left_y = current_left_region["iv_mid"].to_numpy(dtype=float)
current_core_x = current_core_region["effective_moneyness"].to_numpy(dtype=float)
current_core_y = current_core_region["iv_mid"].to_numpy(dtype=float)
current_wing_x = current_wing_region["effective_moneyness"].to_numpy(dtype=float)
current_wing_y = current_wing_region["iv_mid"].to_numpy(dtype=float)

fit_idx = int(np.abs(timestamps - selected_timestamp).argmin())
history_left_count = int(artifact["left_fit_count"][fit_idx])
history_left_x = artifact["left_fit_x"][fit_idx, :history_left_count]
history_left_y = artifact["left_fit_y"][fit_idx, :history_left_count]
history_core_count = int(artifact["core_fit_count"][fit_idx])
history_core_x = artifact["core_fit_x"][fit_idx, :history_core_count]
history_core_y = artifact["core_fit_y"][fit_idx, :history_core_count]
history_wing_count = int(artifact["wing_fit_count"][fit_idx])
history_wing_x = artifact["wing_fit_x"][fit_idx, :history_wing_count]
history_wing_y = artifact["wing_fit_y"][fit_idx, :history_wing_count]

current_left_fit = fit_line(current_left_x, current_left_y)
current_core_fit = fit_line(current_core_x, current_core_y)
current_wing_fit = fit_line(current_wing_x, current_wing_y)
history_left_fit = fit_line(history_left_x, history_left_y)
history_core_fit = fit_line(history_core_x, history_core_y)
history_wing_fit = fit_line(history_wing_x, history_wing_y)

x_grid = np.linspace(
    float(plot_diag["effective_moneyness"].min()) - 0.05,
    float(plot_diag["effective_moneyness"].max()) + 0.05,
    300,
)
current_piecewise_y = piecewise_predict(x_grid, current_left_fit, current_core_fit, current_wing_fit)
history_piecewise_y = piecewise_predict(x_grid, history_left_fit, history_core_fit, history_wing_fit)

fig, ax = plt.subplots(figsize=(10.5, 5.5))
scatter = ax.scatter(
    plot_diag["effective_moneyness"],
    plot_diag["iv_mid"],
    c=plot_diag["strike"],
    cmap="viridis",
    s=70,
    alpha=0.90,
    label="market IV at selected timestamp",
)

ax.scatter(
    core_points["effective_moneyness"],
    core_points["iv_mid"],
    facecolors="none",
    edgecolors="tab:red",
    s=140,
    linewidths=1.6,
    label="current core/ATM points",
)
if not marginal_points.empty:
    ax.scatter(
        marginal_points["effective_moneyness"],
        marginal_points["iv_mid"],
        facecolors="none",
        edgecolors="tab:blue",
        s=150,
        linewidths=1.6,
        label="current marginal ATM point (4500)",
    )

if np.isfinite(current_piecewise_y).any():
    ax.plot(
        x_grid,
        current_piecewise_y,
        color="tab:orange",
        linewidth=2.0,
        label="current piecewise linear fit",
    )
if np.isfinite(history_piecewise_y).any():
    ax.plot(
        x_grid,
        history_piecewise_y,
        color="tab:red",
        linewidth=2.2,
        linestyle="--",
        label="past-only piecewise tradable fit",
    )
if len(history_core_x) > 0:
    ax.scatter(
        history_core_x,
        history_core_y,
        marker="x",
        color="black",
        s=55,
        alpha=0.80,
        label="historical core binned points",
    )
if len(history_left_x) > 0:
    ax.scatter(
        history_left_x,
        history_left_y,
        marker="x",
        color="tab:blue",
        s=55,
        alpha=0.85,
        label="historical 4500 binned points",
    )
if len(history_wing_x) > 0:
    ax.scatter(
        history_wing_x,
        history_wing_y,
        marker="x",
        color="tab:gray",
        s=55,
        alpha=0.80,
        label="historical wing binned points",
    )

ax.scatter(
    plot_diag["effective_moneyness"],
    plot_diag["iv_fit_seg_core_piecewise"],
    marker="^",
    color="tab:red",
    s=48,
    alpha=0.75,
    label="piecewise theory IV at each strike",
)

ax.axvline(LEFT_X_MAX, color="tab:blue", linestyle=":", linewidth=1.0, alpha=0.65)
ax.axvline(CORE_X_MIN, color="tab:orange", linestyle=":", linewidth=1.0, alpha=0.45)
ax.axvline(CORE_X_MAX, color="tab:orange", linestyle=":", linewidth=1.0, alpha=0.65)
ax.axvline(WING_X_MIN, color="tab:red", linestyle=":", linewidth=1.0, alpha=0.65)
ax.set_title(
    f"Piecewise Linear Left/Core/Wing Smile Diagnostic, day={DAY}, t={selected_timestamp}"
)
ax.set_xlabel(r"effective moneyness $m_t = \\log(K/S_t) / \\sqrt{T_t}$")
ax.set_ylabel("implied volatility")
ax.grid(True, alpha=0.25)
ax.legend(loc="best")
fig.colorbar(scatter, ax=ax, label="strike")
plt.tight_layout()
"""
    ),
    code(
        """
iv_plot = diag.loc[
    diag["strike"].isin(plot_strikes)
    & diag["iv_deviation_seg_core_piecewise"].notna()
].copy()

colors = plt.cm.tab10(np.linspace(0, 1, len(plot_strikes)))
fig, ax = plt.subplots(figsize=(13.5, 5.8))
ax.axhline(0.0, color="black", linewidth=1.0)
for color, strike in zip(colors, plot_strikes):
    sub = iv_plot.loc[iv_plot["strike"].eq(strike)].sort_values("timestamp")
    ax.plot(sub["timestamp"], sub["iv_deviation_seg_core_piecewise"], color=color, alpha=0.14, linewidth=0.8)
    ax.plot(sub["timestamp"], sub["iv_dev_roll_piecewise"], color=color, linewidth=1.6, label=f"K={strike}")

ax.set_title(f"IV Deviations Over Time, day={DAY}: piecewise theory IV − market IV")
ax.set_xlabel("timestamp")
ax.set_ylabel("IV deviation")
ax.grid(True, alpha=0.25)
ax.legend(loc="upper left", ncol=2)
plt.tight_layout()
"""
    ),
    code(
        """
price_plot = diag.loc[diag["strike"].isin(plot_strikes)].copy()

colors = plt.cm.tab10(np.linspace(0, 1, len(plot_strikes)))
fig, ax = plt.subplots(figsize=(13.5, 5.8))
ax.axhline(0.0, color="black", linewidth=1.0)
for color, strike in zip(colors, plot_strikes):
    sub = price_plot.loc[price_plot["strike"].eq(strike)].sort_values("timestamp")
    ax.plot(sub["timestamp"], sub["price_deviation_seg_core_piecewise"], color=color, alpha=0.14, linewidth=0.8)
    ax.plot(sub["timestamp"], sub["price_dev_roll_piecewise"], color=color, linewidth=1.6, label=f"K={strike}")

ax.set_title(f"Price Deviations Over Time, day={DAY}: piecewise theory fair − market mid")
ax.set_xlabel("timestamp")
ax.set_ylabel("price deviation")
ax.grid(True, alpha=0.25)
ax.legend(loc="upper left", ncol=2)
plt.tight_layout()
"""
    ),
]


def main() -> None:
    notebook = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"Wrote notebook: {NOTEBOOK}")


if __name__ == "__main__":
    main()
