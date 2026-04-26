#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parent / "round3_velv_black_scholes_analysis.ipynb"
MARKER = "## Current Core/ATM Smile Diagnostics"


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


NEW_CELLS = [
    md(
        """
## Current Core/ATM Smile Diagnostics

These plots follow the current `seg_core_pchip` idea more directly:

- treat `VEV_4000` / `VEV_4500` as ITM time-value anchors
- extract IV only from the core / ATM set `5000-5500`
- fit a past-only PCHIP smile in effective moneyness
- compare market IV and market price against that fitted surface

Two important cautions:

- the **current cross-section** and the **past-only tradable model** are not the same object
- deep OTM IV can look wildly wrong even when price fit is not too bad, because IV inversion is very unstable near the tick floor

This section now also builds a **quadratic alternative** on top of the same past-only core bins.  
That is useful when we want a more visibly smile-shaped wing for diagnostics, even if the live tradable model is still PCHIP-based.

The goal here is not to prove the model is right, but to make its errors visible.
"""
    ),
    code(
        """
from scipy.interpolate import PchipInterpolator

CORE_SMILE_DAY = 2
CORE_SMILE_PLOT_TIMESTAMP = 499000
CORE_SMILE_ITM_STRIKES = [4000, 4500]
CORE_SMILE_FIT_STRIKES = [5000, 5100, 5200, 5300, 5400, 5500]
CORE_SMILE_PLOT_STRIKES = [5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]
CORE_SMILE_IV_MIN = 0.15
CORE_SMILE_BASE_SIGMA = 0.235
CORE_SMILE_MIN_SIGMA = 0.12
CORE_SMILE_MAX_SIGMA = 0.60
CORE_SMILE_VOL_ALPHA = 0.35
CORE_SMILE_TIME_VALUE_ALPHA = 0.08
CORE_SMILE_BIN_COUNT = 18
CORE_SMILE_BIN_MIN_M = -2.40
CORE_SMILE_BIN_MAX_M = 2.00
CORE_SMILE_ROLL_WINDOW = 9


def core_smile_clip_sigma(value: float) -> float:
    return float(np.clip(float(value), CORE_SMILE_MIN_SIGMA, CORE_SMILE_MAX_SIGMA))


def core_smile_effective_moneyness(spot: float, strike: float, tte: float) -> float:
    return math.log(float(strike) / float(spot)) / math.sqrt(max(float(tte), 1e-12))


def core_smile_predict(xs, ys, x_eval):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    x_eval = np.asarray(x_eval, dtype=float)
    if len(xs) == 0:
        return np.full_like(x_eval, np.nan, dtype=float)
    grouped = (
        pd.DataFrame({"x": xs, "y": ys})
        .groupby("x", as_index=False)["y"].mean()
        .sort_values("x")
    )
    x_fit = grouped["x"].to_numpy(dtype=float)
    y_fit = grouped["y"].to_numpy(dtype=float)
    if len(x_fit) == 1:
        return np.full_like(x_eval, y_fit[0], dtype=float)
    if len(x_fit) == 2:
        return np.interp(x_eval, x_fit, y_fit, left=y_fit[0], right=y_fit[-1])
    interpolator = PchipInterpolator(x_fit, y_fit, extrapolate=True)
    return interpolator(x_eval)


def core_smile_quadratic_predict(xs, ys, x_eval):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    x_eval = np.asarray(x_eval, dtype=float)
    if len(xs) < 3:
        return np.full_like(x_eval, np.nan, dtype=float)
    grouped = (
        pd.DataFrame({"x": xs, "y": ys})
        .groupby("x", as_index=False)["y"].mean()
        .sort_values("x")
    )
    if len(grouped) < 3:
        return np.full_like(x_eval, np.nan, dtype=float)
    coefs = np.polyfit(grouped["x"].to_numpy(dtype=float), grouped["y"].to_numpy(dtype=float), 2)
    return np.polyval(coefs, x_eval)


def build_seg_core_smile_day(day: int = CORE_SMILE_DAY) -> tuple[pd.DataFrame, pd.DataFrame]:
    day_chain = chain.loc[chain["day"].eq(day)].copy().sort_values(["timestamp", "strike"])
    timestamps = np.sort(day_chain["timestamp"].unique())
    if len(timestamps) == 0:
        raise ValueError(f"No snapshots for day={day}")

    first_snapshot = day_chain.loc[day_chain["timestamp"].eq(timestamps[0])].sort_values("strike")
    initial_spot = float(first_snapshot["vel_mid"].iloc[0])
    initial_tte = float(first_snapshot["tte_years"].iloc[0])

    prev_sigma = {int(strike): CORE_SMILE_BASE_SIGMA for strike in STRIKES}
    prev_time_value = {}
    for strike in CORE_SMILE_ITM_STRIKES:
        intrinsic = max(initial_spot - float(strike), 0.0)
        base_fair = bs_call_price(initial_spot, float(strike), initial_tte, CORE_SMILE_BASE_SIGMA)
        prev_time_value[int(strike)] = max(base_fair - intrinsic, 0.0)

    bin_count = np.zeros(CORE_SMILE_BIN_COUNT, dtype=int)
    bin_x = np.zeros(CORE_SMILE_BIN_COUNT, dtype=float)
    bin_y = np.zeros(CORE_SMILE_BIN_COUNT, dtype=float)
    bin_width = (CORE_SMILE_BIN_MAX_M - CORE_SMILE_BIN_MIN_M) / CORE_SMILE_BIN_COUNT

    diag_rows = []
    fit_rows = []

    for ts in timestamps:
        snapshot = day_chain.loc[day_chain["timestamp"].eq(ts)].copy().sort_values("strike")
        spot = float(snapshot["vel_mid"].iloc[0])
        tte = float(snapshot["tte_years"].iloc[0])

        fit_x = [float(bin_x[idx]) for idx in range(CORE_SMILE_BIN_COUNT) if bin_count[idx] > 0]
        fit_y = [float(bin_y[idx]) for idx in range(CORE_SMILE_BIN_COUNT) if bin_count[idx] > 0]
        fit_rows.append(
            {
                "timestamp": int(ts),
                "spot": spot,
                "tte_years": tte,
                "fit_x": fit_x,
                "fit_y": fit_y,
                "fit_count": len(fit_x),
            }
        )

        for row in snapshot.itertuples(index=False):
            strike = int(row.strike)
            option_mid = float(row.mid_price)
            iv_mid = float(row.iv_mid) if pd.notna(row.iv_mid) else np.nan
            effective_m = core_smile_effective_moneyness(spot, strike, tte)
            intrinsic = max(spot - float(strike), 0.0)

            if strike in CORE_SMILE_ITM_STRIKES:
                model_sigma = prev_sigma[strike]
                fair = intrinsic + prev_time_value[strike]
                iv_fit = np.nan
                iv_deviation = np.nan
            else:
                raw_sigma = prev_sigma[strike]
                if len(fit_x) >= 3:
                    raw_sigma = float(core_smile_predict(fit_x, fit_y, np.array([effective_m]))[0])
                raw_sigma = core_smile_clip_sigma(raw_sigma)
                model_sigma = core_smile_clip_sigma(
                    CORE_SMILE_VOL_ALPHA * raw_sigma
                    + (1.0 - CORE_SMILE_VOL_ALPHA) * prev_sigma[strike]
                )
                prev_sigma[strike] = model_sigma
                fair = bs_call_price(spot, float(strike), tte, model_sigma)
                iv_fit = model_sigma
                iv_deviation = iv_mid - iv_fit if np.isfinite(iv_mid) else np.nan

            diag_rows.append(
                {
                    "day": int(day),
                    "timestamp": int(ts),
                    "product": row.product,
                    "strike": strike,
                    "spot": spot,
                    "tte_years": tte,
                    "mid_price": option_mid,
                    "iv_mid": iv_mid,
                    "effective_moneyness": effective_m,
                    "intrinsic": intrinsic,
                    "fair_seg_core": fair,
                    "iv_fit_seg_core": iv_fit,
                    "sigma_model": model_sigma,
                    "iv_deviation_seg_core": (iv_fit - iv_mid) if np.isfinite(iv_fit) and np.isfinite(iv_mid) else np.nan,
                    "price_deviation_seg_core": fair - option_mid,
                    "bucket": (
                        "ITM anchor"
                        if strike in CORE_SMILE_ITM_STRIKES
                        else ("core/ATM fit" if strike in CORE_SMILE_FIT_STRIKES else "OTM wing")
                    ),
                }
            )

        for row in snapshot.itertuples(index=False):
            strike = int(row.strike)
            option_mid = float(row.mid_price)
            spot = float(row.vel_mid)
            tte = float(row.tte_years)
            intrinsic = max(spot - float(strike), 0.0)

            if strike in CORE_SMILE_ITM_STRIKES:
                time_value = max(option_mid - intrinsic, 0.0)
                prev_time_value[strike] = (
                    CORE_SMILE_TIME_VALUE_ALPHA * time_value
                    + (1.0 - CORE_SMILE_TIME_VALUE_ALPHA) * prev_time_value[strike]
                )
                continue

            if strike not in CORE_SMILE_FIT_STRIKES:
                continue
            iv_mid = float(row.iv_mid) if pd.notna(row.iv_mid) else np.nan
            if not np.isfinite(iv_mid) or iv_mid <= CORE_SMILE_IV_MIN:
                continue
            sigma = core_smile_clip_sigma(iv_mid)
            effective_m = core_smile_effective_moneyness(spot, strike, tte)
            raw_idx = int(math.floor((effective_m - CORE_SMILE_BIN_MIN_M) / bin_width))
            idx = max(0, min(CORE_SMILE_BIN_COUNT - 1, raw_idx))
            old_count = int(bin_count[idx])
            new_count = old_count + 1
            bin_count[idx] = new_count
            bin_x[idx] = bin_x[idx] + (effective_m - bin_x[idx]) / new_count
            bin_y[idx] = bin_y[idx] + (sigma - bin_y[idx]) / new_count

    diag = pd.DataFrame(diag_rows).sort_values(["timestamp", "strike"]).reset_index(drop=True)
    fit_state = pd.DataFrame(fit_rows).sort_values("timestamp").reset_index(drop=True)
    return diag, fit_state


core_smile_diag, core_smile_fit_state = build_seg_core_smile_day(CORE_SMILE_DAY)
fit_state_map = core_smile_fit_state.set_index("timestamp")

quad_iv = []
quad_fair = []
for row in core_smile_diag.itertuples(index=False):
    strike = int(row.strike)
    if strike in CORE_SMILE_ITM_STRIKES:
        quad_iv.append(np.nan)
        quad_fair.append(float(row.fair_seg_core))
        continue

    fit_state_row = fit_state_map.loc[int(row.timestamp)]
    fit_x = np.asarray(fit_state_row["fit_x"], dtype=float)
    fit_y = np.asarray(fit_state_row["fit_y"], dtype=float)
    if len(fit_x) >= 3:
        raw_sigma = float(core_smile_quadratic_predict(fit_x, fit_y, np.array([row.effective_moneyness]))[0])
    else:
        raw_sigma = float(row.sigma_model)
    sigma = core_smile_clip_sigma(raw_sigma)
    quad_iv.append(sigma)
    quad_fair.append(bs_call_price(float(row.spot), float(strike), float(row.tte_years), sigma))

core_smile_diag["iv_fit_seg_core_quad"] = quad_iv
core_smile_diag["fair_seg_core_quad"] = quad_fair
core_smile_diag["iv_deviation_seg_core_quad"] = (
    core_smile_diag["iv_fit_seg_core_quad"] - core_smile_diag["iv_mid"]
)
core_smile_diag["price_deviation_seg_core_quad"] = (
    core_smile_diag["fair_seg_core_quad"] - core_smile_diag["mid_price"]
)

core_smile_diag["iv_dev_roll"] = (
    core_smile_diag.groupby("product")["iv_deviation_seg_core"]
    .transform(lambda s: s.rolling(CORE_SMILE_ROLL_WINDOW, min_periods=1).median())
)
core_smile_diag["price_dev_roll"] = (
    core_smile_diag.groupby("product")["price_deviation_seg_core"]
    .transform(lambda s: s.rolling(CORE_SMILE_ROLL_WINDOW, min_periods=1).median())
)
core_smile_diag["iv_dev_roll_quad"] = (
    core_smile_diag.groupby("product")["iv_deviation_seg_core_quad"]
    .transform(lambda s: s.rolling(CORE_SMILE_ROLL_WINDOW, min_periods=1).median())
)
core_smile_diag["price_dev_roll_quad"] = (
    core_smile_diag.groupby("product")["price_deviation_seg_core_quad"]
    .transform(lambda s: s.rolling(CORE_SMILE_ROLL_WINDOW, min_periods=1).median())
)

nearest_idx = np.abs(core_smile_fit_state["timestamp"] - CORE_SMILE_PLOT_TIMESTAMP).argmin()
CORE_SMILE_SELECTED_TIMESTAMP = int(core_smile_fit_state.iloc[nearest_idx]["timestamp"])

print(f"Built current core-smile diagnostics for day {CORE_SMILE_DAY}")
print(f"Selected timestamp for smile plot: {CORE_SMILE_SELECTED_TIMESTAMP}")
display(
    core_smile_diag.groupby("bucket")[
        [
            "iv_deviation_seg_core",
            "price_deviation_seg_core",
            "iv_deviation_seg_core_quad",
            "price_deviation_seg_core_quad",
        ]
    ]
    .agg(["mean", "median", "std"])
    .round(4)
)
"""
    ),
    code(
        """
snapshot_diag = (
    core_smile_diag.loc[core_smile_diag["timestamp"].eq(CORE_SMILE_SELECTED_TIMESTAMP)]
    .copy()
    .sort_values("strike")
)
plot_diag = snapshot_diag.loc[snapshot_diag["strike"].isin(CORE_SMILE_PLOT_STRIKES)].copy()
fit_state_row = core_smile_fit_state.loc[
    core_smile_fit_state["timestamp"].eq(CORE_SMILE_SELECTED_TIMESTAMP)
].iloc[0]
fit_x = np.asarray(fit_state_row["fit_x"], dtype=float)
fit_y = np.asarray(fit_state_row["fit_y"], dtype=float)
core_points = snapshot_diag.loc[
    snapshot_diag["strike"].isin(CORE_SMILE_FIT_STRIKES) & snapshot_diag["iv_mid"].notna()
].copy().sort_values("effective_moneyness")
current_x = core_points["effective_moneyness"].to_numpy(dtype=float)
current_y = core_points["iv_mid"].to_numpy(dtype=float)

current_x_grid = None
current_y_grid = None
if len(current_x) >= 3:
    current_x_grid = np.linspace(
        float(plot_diag["effective_moneyness"].min()) - 0.05,
        float(plot_diag["effective_moneyness"].max()) + 0.05,
        300,
    )
    current_y_grid = np.clip(
        core_smile_quadratic_predict(current_x, current_y, current_x_grid),
        CORE_SMILE_MIN_SIGMA,
        CORE_SMILE_MAX_SIGMA,
    )

history_x_grid = None
history_y_grid = None
if len(fit_x) >= 3:
    history_x_grid = np.linspace(
        float(plot_diag["effective_moneyness"].min()) - 0.05,
        float(plot_diag["effective_moneyness"].max()) + 0.05,
        300,
    )
    history_y_grid = np.clip(
        core_smile_quadratic_predict(fit_x, fit_y, history_x_grid),
        CORE_SMILE_MIN_SIGMA,
        CORE_SMILE_MAX_SIGMA,
    )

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

if current_x_grid is not None:
    ax.plot(
        current_x_grid,
        current_y_grid,
        color="tab:orange",
        linewidth=2.0,
        label="current quadratic core smile",
    )
if history_x_grid is not None:
    ax.plot(
        history_x_grid,
        history_y_grid,
        color="tab:red",
        linewidth=2.2,
        linestyle="--",
        label="past-only quadratic tradable fit",
    )
    ax.scatter(
        fit_x,
        fit_y,
        marker="x",
        color="black",
        s=55,
        alpha=0.80,
        label="historical binned fit points",
    )

ax.scatter(
    plot_diag["effective_moneyness"],
    plot_diag["iv_fit_seg_core_quad"],
    marker="^",
    color="tab:red",
    s=48,
    alpha=0.75,
    label="quadratic theory IV at each strike",
)

ax.set_title(
    f"Quadratic Core/ATM Smile Diagnostic, day={CORE_SMILE_DAY}, t={CORE_SMILE_SELECTED_TIMESTAMP}"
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
iv_plot = core_smile_diag.loc[
    core_smile_diag["strike"].isin(CORE_SMILE_PLOT_STRIKES)
    & core_smile_diag["iv_deviation_seg_core_quad"].notna()
].copy()

colors = plt.cm.tab10(np.linspace(0, 1, len(CORE_SMILE_PLOT_STRIKES)))
fig, ax = plt.subplots(figsize=(13.5, 5.8))
ax.axhline(0.0, color="black", linewidth=1.0)
for color, strike in zip(colors, CORE_SMILE_PLOT_STRIKES):
    sub = iv_plot.loc[iv_plot["strike"].eq(strike)].sort_values("timestamp")
    ax.plot(sub["timestamp"], sub["iv_deviation_seg_core_quad"], color=color, alpha=0.14, linewidth=0.8)
    ax.plot(sub["timestamp"], sub["iv_dev_roll_quad"], color=color, linewidth=1.6, label=f"K={strike}")

ax.set_title(
    f"IV Deviations Over Time, day={CORE_SMILE_DAY}: quadratic theory IV − market IV"
)
ax.set_xlabel("timestamp")
ax.set_ylabel("IV deviation")
ax.grid(True, alpha=0.25)
ax.legend(loc="upper left", ncol=2)
plt.tight_layout()
"""
    ),
    code(
        """
price_plot = core_smile_diag.loc[
    core_smile_diag["strike"].isin(CORE_SMILE_PLOT_STRIKES)
].copy()

colors = plt.cm.tab10(np.linspace(0, 1, len(CORE_SMILE_PLOT_STRIKES)))
fig, ax = plt.subplots(figsize=(13.5, 5.8))
ax.axhline(0.0, color="black", linewidth=1.0)
for color, strike in zip(colors, CORE_SMILE_PLOT_STRIKES):
    sub = price_plot.loc[price_plot["strike"].eq(strike)].sort_values("timestamp")
    ax.plot(sub["timestamp"], sub["price_deviation_seg_core_quad"], color=color, alpha=0.14, linewidth=0.8)
    ax.plot(sub["timestamp"], sub["price_dev_roll_quad"], color=color, linewidth=1.6, label=f"K={strike}")

ax.set_title(
    f"Price Deviations Over Time, day={CORE_SMILE_DAY}: quadratic theory fair − market mid"
)
ax.set_xlabel("timestamp")
ax.set_ylabel("price deviation")
ax.grid(True, alpha=0.25)
ax.legend(loc="upper left", ncol=2)
plt.tight_layout()
"""
    ),
]


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    marker_index = None
    for idx, cell in enumerate(cells):
        source = "".join(cell.get("source", []))
        if cell.get("cell_type") == "markdown" and MARKER in source:
            marker_index = idx
            break

    if marker_index is not None:
        cells = cells[:marker_index]
    cells.extend(NEW_CELLS)
    notebook["cells"] = cells
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Updated notebook: {NOTEBOOK}")


if __name__ == "__main__":
    main()
