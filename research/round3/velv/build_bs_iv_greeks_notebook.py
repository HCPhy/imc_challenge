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

This notebook uses a plain Black-Scholes **call** model for the VELV vouchers and now combines historical data from **rounds 3 and 4**.

Contract details from `docs/round3.md` and the round-4 data drop:

- the vouchers are call options on `VELVETFRUIT_EXTRACT`
- one round = one calendar day, expiry was set 7 days after round 1
- historical TTE coverage:
  - round 3 day 0 → `8d`  (tutorial)
  - round 3 day 1 → `7d`  (= round 4 day 1, identical data)
  - round 3 day 2 → `6d`  (= round 4 day 2, identical data)
  - **round 4 day 3 → `5d`**  (NEW — this is the round-3 live simulation, now historical)
- live round-3 simulation TTE was `5d` — we can now compare what we extrapolated to what actually happened
- live **round-4** simulation TTE is `4d`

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

# (round_id, day_idx, tte_days) — one preferred source per maturity slice
HISTORICAL_SLICES = [
    (3, 0, 8.0),
    (3, 1, 7.0),
    (3, 2, 6.0),
    (4, 3, 5.0),
]

# pick which slice to use for the single-maturity Greeks/snapshot panel below
SELECTED_ROUND = 4
SELECTED_DAY = 3
SELECTED_TIMESTAMP = 499000

LIVE_ROUND = 4
RATE = 0.0
DIVIDEND_YIELD = 0.0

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
VELV_DIR = ROOT / "research" / "round3" / "velv"
if str(VELV_DIR) not in sys.path:
    sys.path.insert(0, str(VELV_DIR))

from velv_bs_utils import (
    historical_tte_days,
    live_round_tte_days,
    bs_call_price,
    bs_call_delta,
    bs_call_gamma,
    bs_call_theta,
    bs_call_vega,
    implied_vol_call,
)


def data_path(round_id: int, day: int) -> Path:
    return ROOT / "data" / "rounds" / f"ROUND_{int(round_id)}" / f"prices_round_{int(round_id)}_day_{int(day)}.csv"


TTE_DAYS = historical_tte_days(SELECTED_DAY, round_id=SELECTED_ROUND)
TTE_YEARS = TTE_DAYS / 365.0
LIVE_TTE_DAYS = live_round_tte_days(LIVE_ROUND)
print(f"Historical R{SELECTED_ROUND}D{SELECTED_DAY} → TTE = {TTE_DAYS:.0f} days = {TTE_YEARS:.6f} years")
print(f"Live round-{LIVE_ROUND} simulation TTE = {LIVE_TTE_DAYS:.0f} days")
print(f"Surface slices used: {[f'R{r}D{d} (T={t:.0f}d)' for r, d, t in HISTORICAL_SLICES]}")
"""
    ),
    code(
        """
def load_day_prices(round_id: int, day: int) -> pd.DataFrame:
    return pd.read_csv(data_path(round_id, day), sep=";")


def build_option_chain(round_id: int, day: int) -> pd.DataFrame:
    tte_days = historical_tte_days(day, round_id=round_id)
    tte_years = tte_days / 365.0
    prices_day = load_day_prices(round_id, day)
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
                fair = bs_call_price(spot, float(strike), tte_years, iv, rate=RATE, dividend_yield=DIVIDEND_YIELD)
                delta = bs_call_delta(spot, float(strike), tte_years, iv, rate=RATE, dividend_yield=DIVIDEND_YIELD)
                gamma = bs_call_gamma(spot, float(strike), tte_years, iv, rate=RATE, dividend_yield=DIVIDEND_YIELD)
                vega = bs_call_vega(spot, float(strike), tte_years, iv, rate=RATE, dividend_yield=DIVIDEND_YIELD)
                theta = bs_call_theta(spot, float(strike), tte_years, iv, rate=RATE, dividend_yield=DIVIDEND_YIELD)

            records.append(
                {
                    "round_id": int(round_id),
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
                    "log_moneyness": float(np.log(float(strike) / spot)),
                }
            )

    return pd.DataFrame.from_records(records)


chain = build_option_chain(SELECTED_ROUND, SELECTED_DAY)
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
ax.set_title(f"IV By Strike, R{SELECTED_ROUND}D{SELECTED_DAY} (T={TTE_DAYS:.0f}d), t={SELECTED_TIMESTAMP}")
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

We now have **four** maturity slices instead of three:

| TTE | source                  |
|----:|:------------------------|
| 8d  | round 3 day 0           |
| 7d  | round 3 day 1           |
| 6d  | round 3 day 2           |
| 5d  | **round 4 day 3 (new)** |

Each maturity comes from a different historical day, so this is still a sparse term-structure diagnostic, not a dense market surface. But the new TTE=5d slice is exactly the one round-3 was extrapolating *to*, so we can now validate the previous extrapolation against ground truth.

`NaN` means the observed mid was below intrinsic and BS IV is undefined; the heatmap interpolates those holes only for visualization. We also plot in **log-moneyness** `m = log(K / S)` so the wings line up across maturities.
"""
    ),
    code(
        """
SURFACE_TIMESTAMP = SELECTED_TIMESTAMP

surface_chain_by_slice = {}
for round_id, day, _tte in HISTORICAL_SLICES:
    if (round_id, day) == (SELECTED_ROUND, SELECTED_DAY):
        surface_chain_by_slice[(round_id, day)] = chain
    else:
        surface_chain_by_slice[(round_id, day)] = build_option_chain(round_id, day)

surface_chain = pd.concat(
    [surface_chain_by_slice[(r, d)] for r, d, _t in HISTORICAL_SLICES],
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
    md(
        """
### Validation: round-3 linear extrapolation vs realized round-4 day 3

The previous version of this notebook fit a per-strike linear `IV(T) = a + b·T` on round-3 days 0–2 (TTE=8/7/6) and extrapolated to TTE=5d. Now that TTE=5d has actually happened (round 4 day 3), we can score that prediction.
"""
    ),
    code(
        """
ROUND3_ONLY_SLICES = [(3, 0), (3, 1), (3, 2)]
realized_5d = (
    surface_snapshot.loc[surface_snapshot["tte_days"].eq(5.0)]
    [["strike", "iv_mid"]]
    .rename(columns={"iv_mid": "iv_realized_5d"})
    .reset_index(drop=True)
)

r3_pivot = (
    surface_snapshot.loc[
        surface_snapshot.apply(
            lambda r: (int(r["round_id"]), int(r["day"])) in ROUND3_ONLY_SLICES,
            axis=1,
        )
    ]
    .pivot_table(index="tte_days", columns="strike", values="iv_mid", aggfunc="mean")
    .sort_index()
)

predicted_rows = []
for strike in r3_pivot.columns:
    series = r3_pivot[strike].dropna()
    if len(series) >= 2:
        slope, intercept = np.polyfit(series.index.to_numpy(float), series.to_numpy(float), deg=1)
        pred = max(float(slope * 5.0 + intercept), 0.0)
    else:
        slope, pred = np.nan, np.nan
    predicted_rows.append({"strike": int(strike), "iv_predicted_5d": pred, "slope_iv_per_day": slope})

predicted_5d = pd.DataFrame(predicted_rows)
validation = predicted_5d.merge(realized_5d, on="strike", how="outer").sort_values("strike")
validation["error"] = validation["iv_realized_5d"] - validation["iv_predicted_5d"]

valid_rows = validation.dropna(subset=["iv_realized_5d", "iv_predicted_5d"])
mae = float(np.abs(valid_rows["error"]).mean()) if len(valid_rows) else float("nan")
bias = float(valid_rows["error"].mean()) if len(valid_rows) else float("nan")
print(f"Linear-extrap @ TTE=5d → MAE = {mae:.4f}, mean error (real - pred) = {bias:+.4f}")
display(validation.round(5))

fig, ax = plt.subplots(figsize=(11.0, 5.0))
ax.plot(validation["strike"], validation["iv_predicted_5d"], marker="D", linestyle="--", color="black", label="round-3 linear extrap → 5d")
ax.plot(validation["strike"], validation["iv_realized_5d"], marker="o", linewidth=1.7, color="tab:red", label="realized R4D3 (5d)")
ax.set_title(f"Predicted vs Realized 5d IV Smile, t={SURFACE_TIMESTAMP}")
ax.set_xlabel("strike K")
ax.set_ylabel("implied vol")
ax.grid(True, alpha=0.25)
ax.legend(loc="best")
plt.tight_layout()
"""
    ),
    md(
        """
### Smile fit: per-maturity quadratic in log-moneyness

The raw smile is noisy at the deep wings because tiny option premiums round to 1 tick and the IV solver is hitting the `min_sigma` floor. A quadratic in `m = log(K/S)`, fit on points where IV is comfortably above the floor, gives a smoother surface.

We use `IV(m, T) ≈ a(T) + b(T)·m + c(T)·m²` per maturity, then interpolate the coefficients linearly in T to extrapolate to the live TTE.
"""
    ),
    code(
        """
SMILE_VOL_FLOOR = 0.13   # drop points pinned at the implied-vol-solver floor
SMILE_MIN_TIME_VALUE = 0.5

smile_input = surface_snapshot.copy()
smile_input = smile_input.loc[
    (smile_input["iv_mid"] > SMILE_VOL_FLOOR)
    & (smile_input["time_value"] > SMILE_MIN_TIME_VALUE)
].copy()

def fit_quadratic_smile(group: pd.DataFrame) -> pd.Series:
    if len(group) < 3:
        return pd.Series({"a": np.nan, "b": np.nan, "c": np.nan, "n_points": len(group)})
    coefs = np.polyfit(group["log_moneyness"].to_numpy(float), group["iv_mid"].to_numpy(float), deg=2)
    return pd.Series({"c": float(coefs[0]), "b": float(coefs[1]), "a": float(coefs[2]), "n_points": int(len(group))})


smile_fits = (
    smile_input.groupby("tte_days")[["log_moneyness", "iv_mid"]]
    .apply(fit_quadratic_smile)
    .sort_index(ascending=False)
)
display(smile_fits.round(5))


def smile_eval(coefs: dict, m: np.ndarray) -> np.ndarray:
    return coefs["a"] + coefs["b"] * m + coefs["c"] * m ** 2


def interp_coefs(fits: pd.DataFrame, T: float) -> dict | None:
    Ts = np.sort(fits.dropna(subset=["a", "b", "c"]).index.to_numpy(float))
    if len(Ts) == 0:
        return None
    if T <= Ts[0]:
        T0, T1 = Ts[0], Ts[min(1, len(Ts) - 1)]
    elif T >= Ts[-1]:
        T0, T1 = Ts[-2] if len(Ts) >= 2 else Ts[-1], Ts[-1]
    else:
        T0 = Ts[Ts <= T].max()
        T1 = Ts[Ts > T].min()
    if T1 == T0:
        w = 0.0
    else:
        w = (T - T0) / (T1 - T0)
    out = {}
    for k in ("a", "b", "c"):
        out[k] = float((1 - w) * fits.loc[T0, k] + w * fits.loc[T1, k])
    return out


fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.5))

ax = axes[0]
m_grid = np.linspace(smile_input["log_moneyness"].min() - 0.02, smile_input["log_moneyness"].max() + 0.02, 200)
colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(smile_fits)))
for color, (tte, row) in zip(colors, smile_fits.sort_index(ascending=False).iterrows()):
    raw = smile_input.loc[smile_input["tte_days"].eq(tte)].sort_values("log_moneyness")
    ax.scatter(raw["log_moneyness"], raw["iv_mid"], s=32, color=color, edgecolor="black", linewidth=0.4, label=f"T={tte:.0f}d raw")
    if not np.isnan(row["a"]):
        ax.plot(m_grid, smile_eval(row.to_dict(), m_grid), color=color, linewidth=1.5, linestyle="--")
ax.set_title("Per-maturity Smile in Log-Moneyness")
ax.set_xlabel("log-moneyness m = log(K / S)")
ax.set_ylabel("implied vol")
ax.grid(True, alpha=0.25)
ax.legend(loc="best", fontsize=8)

ax = axes[1]
atm_iv = []
for tte, row in smile_fits.iterrows():
    atm_iv.append({"tte_days": float(tte), "atm_iv": float(row["a"])})
atm_iv_df = pd.DataFrame(atm_iv).sort_values("tte_days")
ax.plot(atm_iv_df["tte_days"], atm_iv_df["atm_iv"], marker="o", linewidth=1.7, color="tab:blue")
ax.set_title("ATM IV Term Structure (smile-fit a(T))")
ax.set_xlabel("TTE days")
ax.set_ylabel("ATM IV")
ax.grid(True, alpha=0.25)

plt.tight_layout()
"""
    ),
    code(
        """
# Smooth surface: quadratic smile per fitted maturity, linearly interpolated in T to a fine grid.
spot_at_t = float(surface_snapshot["spot_mid"].iloc[0])
fitted_T = smile_fits.dropna(subset=["a"]).index.to_numpy(float)
T_fine = np.linspace(min(fitted_T.min(), LIVE_TTE_DAYS), fitted_T.max(), 30)
K_fine = np.linspace(min(STRIKE_MAP.values()), max(STRIKE_MAP.values()), 60)
m_fine = np.log(K_fine / spot_at_t)

Z_fitted = np.zeros((len(T_fine), len(K_fine)))
for i, T in enumerate(T_fine):
    coefs = interp_coefs(smile_fits, float(T))
    Z_fitted[i, :] = smile_eval(coefs, m_fine) if coefs is not None else np.nan
K_fine_grid, T_fine_grid = np.meshgrid(K_fine, T_fine)

fig = plt.figure(figsize=(16.0, 6.5))

ax = fig.add_subplot(1, 2, 1)
cont = ax.contourf(K_fine_grid, T_fine_grid, Z_fitted, levels=18, cmap="viridis")
ax.scatter(surface_snapshot["strike"], surface_snapshot["tte_days"], c="white", edgecolor="black", s=22, label="raw observations")
ax.axhline(LIVE_TTE_DAYS, linestyle="--", color="red", linewidth=1.0, label=f"live R{LIVE_ROUND} TTE = {LIVE_TTE_DAYS:.0f}d")
ax.set_title("Fitted Smile Surface (quadratic-in-m, linear-in-T)")
ax.set_xlabel("strike K")
ax.set_ylabel("TTE days")
ax.legend(loc="upper right", fontsize=8)
fig.colorbar(cont, ax=ax, label="implied vol")

ax = fig.add_subplot(1, 2, 2, projection="3d")
surf = ax.plot_surface(K_fine_grid, T_fine_grid, Z_fitted, cmap="viridis", edgecolor="black", linewidth=0.18, alpha=0.9)
ax.scatter(surface_snapshot["strike"], surface_snapshot["tte_days"], surface_snapshot["iv_mid"], c="red", s=24, label="raw")
ax.set_title("Fitted IV Surface")
ax.set_xlabel("strike K")
ax.set_ylabel("TTE days")
ax.set_zlabel("implied vol")
fig.colorbar(surf, ax=ax, shrink=0.7, pad=0.12, label="implied vol")
plt.tight_layout()
"""
    ),
    code(
        """
# Live-TTE forecast comparison: raw linear-per-strike vs smile-fit + T-interp.
live_rows = []
for strike in surface_grid_raw.columns:
    series = surface_grid_raw[strike].dropna()
    if len(series) >= 2:
        slope, intercept = np.polyfit(series.index.to_numpy(float), series.to_numpy(float), deg=1)
        live_iv = max(float(slope * LIVE_TTE_DAYS + intercept), 0.0)
    else:
        slope, live_iv = np.nan, np.nan
    live_rows.append({"strike": int(strike), "iv_live_linear_extrap": live_iv, "slope_iv_per_day": slope})

live_surface_slice = pd.DataFrame(live_rows)

live_coefs = interp_coefs(smile_fits, float(LIVE_TTE_DAYS))
live_surface_slice["iv_live_smile_fit"] = (
    [float(smile_eval(live_coefs, np.log(k / spot_at_t))) for k in live_surface_slice["strike"]]
    if live_coefs is not None else np.nan
)

selected_day_slice = (
    snapshot[["strike", "iv_mid"]]
    .rename(columns={"iv_mid": f"iv_R{SELECTED_ROUND}D{SELECTED_DAY}_{TTE_DAYS:.0f}d"})
)
live_surface_compare = selected_day_slice.merge(live_surface_slice, on="strike", how="left")
display(live_surface_compare.round(5))

fig, ax = plt.subplots(figsize=(12.0, 5.5))
for tte, row in iv_surface.sort_index(ascending=False).iterrows():
    ax.plot(row.index, row.values, marker="o", linewidth=1.2, label=f"historical T={tte:.0f}d")

ax.plot(
    live_surface_slice["strike"],
    live_surface_slice["iv_live_linear_extrap"],
    marker="D",
    linewidth=1.4,
    linestyle="--",
    color="black",
    label=f"per-strike linear extrap T={LIVE_TTE_DAYS:.0f}d",
)
ax.plot(
    live_surface_slice["strike"],
    live_surface_slice["iv_live_smile_fit"],
    marker="s",
    linewidth=1.7,
    linestyle="-",
    color="tab:red",
    label=f"smile-fit + T-interp T={LIVE_TTE_DAYS:.0f}d",
)
ax.set_title(f"Historical Surface Slices And Live-TTE (R{LIVE_ROUND}) Extrapolation, t={SURFACE_TIMESTAMP}")
ax.set_xlabel("strike K")
ax.set_ylabel("implied vol")
ax.grid(True, alpha=0.25)
ax.legend(loc="best", fontsize=8)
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

For the surface fit specifically:

- the **smile-fit + T-interp** estimate is more robust than per-strike linear extrap because it pools information across nearby strikes (curvature) and only extrapolates the smile *coefficients* in T, not the raw IV at each K
- the validation cell quantifies how well this would have worked on the round-3 → round-4 transition; use that as a sanity check before trusting the live R{LIVE_ROUND} forecast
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
