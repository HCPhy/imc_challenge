"""
Standalone VEV_4000 anomaly overlay plot for round 4.

This overlays VEV_4000 anomaly points directly on the book path.

By default it uses an old-style round-1/2 online fair: an EWM of the VEV_4000
mid itself. A full-day joint regression fair is also available if you want the
same visual style as the old full-day anomaly plots.

    cheap ask: ask_price_1 < fair_price
    rich bid:  bid_price_1 > fair_price

By default the script opens a popup matplotlib window on macOS. Use `--save`
to render to a file instead.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def _configure_backend(save_path: Optional[str]) -> None:
    import matplotlib

    if save_path:
        matplotlib.use("Agg")
    else:
        matplotlib.use("MacOSX")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", nargs="*", type=int, default=[1, 2, 3])
    parser.add_argument("--fair-mode", choices=["regression", "ewm", "commodity", "bs"], default="ewm")
    parser.add_argument("--cheap-threshold", type=float, default=0.0)
    parser.add_argument("--rich-threshold", type=float, default=0.0)
    parser.add_argument("--large-edge", type=float, default=1.0)
    parser.add_argument("--scan-method", choices=["fair", "hybrid"], default="hybrid")
    parser.add_argument("--local-window", type=int, default=61)
    parser.add_argument("--local-z-threshold", type=float, default=2.5)
    parser.add_argument("--local-edge-min", type=float, default=1.0)
    parser.add_argument("--ewm-span", type=int, default=31)
    parser.add_argument("--save", type=str, default=None)
    return parser.parse_args()


ARGS = parse_args()
_configure_backend(ARGS.save)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "rounds" / "ROUND_4"
UNDERLYING = "VELVETFRUIT_EXTRACT"
OPTION = "VEV_4000"
CORE_PRODUCTS = ["VEV_5000", "VEV_5100", "VEV_5200", "VEV_5300", "VEV_5500"]
TTE_DAYS_BY_DAY = {1: 7.0, 2: 6.0, 3: 5.0}

# Match the round-4 VEV_4000 fair logic when using the commodity / bs modes:
#   fair = intrinsic + smoothed(clipped_time_value)
TV_FAIR_SPAN = 30
TV_ALPHA = 2.0 / (TV_FAIR_SPAN + 1.0)
TV_UPDATE_MIN = -1.0
TV_UPDATE_MAX = 3.0
ITM_BS_DRIFT_ALPHA = 0.35
ITM_BS_DRIFT_SCALE = 0.10
ITM_BS_SPOT_MOVE_CLIP = 12.0
ITM_BS_FAIR_DRIFT_CLIP = 0.25
ITM_BS_MIN_SIGMA = 0.12
ITM_BS_MAX_SIGMA = 5.0
ITM_BS_SURFACE_IV_MIN = 0.15
ITM_BS_SURFACE_MIN_POINTS = 3
ITM_BS_TICKS_PER_DAY = 10000.0

INV_SQRT_TWO = 1.0 / math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x * INV_SQRT_TWO))


def bs_call_price(spot: float, strike: float, tte_years: float, sigma: float) -> float:
    intrinsic = max(float(spot) - float(strike), 0.0)
    if sigma <= 0.0 or tte_years <= 0.0:
        return intrinsic
    vol_time = sigma * math.sqrt(tte_years)
    if vol_time <= 0.0:
        return intrinsic
    d1 = (math.log(float(spot) / float(strike)) + 0.5 * sigma * sigma * tte_years) / vol_time
    d2 = d1 - vol_time
    return float(spot) * norm_cdf(d1) - float(strike) * norm_cdf(d2)


def bs_implied_vol(spot: float, strike: float, option_price: float, tte_years: float) -> Optional[float]:
    intrinsic = max(float(spot) - float(strike), 0.0)
    if option_price < intrinsic - 1e-9:
        return None
    if option_price <= intrinsic + 1e-9:
        return float(ITM_BS_MIN_SIGMA)

    low = 1e-6
    high = float(ITM_BS_MAX_SIGMA)
    high_price = bs_call_price(spot, strike, tte_years, high)
    while high_price < option_price and high < 10.0:
        high *= 2.0
        high_price = bs_call_price(spot, strike, tte_years, high)
    if high_price < option_price:
        return None

    for _ in range(28):
        mid = 0.5 * (low + high)
        mid_price = bs_call_price(spot, strike, tte_years, mid)
        if mid_price < option_price:
            low = mid
        else:
            high = mid
    return max(float(ITM_BS_MIN_SIGMA), min(float(ITM_BS_MAX_SIGMA), 0.5 * (low + high)))


def effective_moneyness(spot: float, strike: float, sqrt_tte: float) -> float:
    return math.log(float(strike) / float(spot)) / sqrt_tte


def solve_quadratic_fit(xs: List[float], ys: List[float]) -> Tuple[float, float, float]:
    X = np.column_stack([np.ones(len(xs)), xs, np.square(xs)])
    beta, *_ = np.linalg.lstsq(X, np.asarray(ys, dtype=float), rcond=None)
    return tuple(map(float, beta))


def load_prices(days: Iterable[int]) -> pd.DataFrame:
    frames = []
    for day in days:
        frame = pd.read_csv(DATA_DIR / f"prices_round_4_day_{day}.csv", sep=";")
        frame["day"] = int(day)
        frames.append(frame)
    prices = pd.concat(frames, ignore_index=True)
    prices.columns = [c.strip() for c in prices.columns]
    return prices.sort_values(["day", "timestamp", "product"]).reset_index(drop=True)


def build_regression_frame(prices: pd.DataFrame, days: Iterable[int]) -> pd.DataFrame:
    vev = prices.loc[prices["product"].eq(OPTION) & prices["day"].isin(list(days))].copy()
    vev = vev.sort_values(["day", "timestamp"]).reset_index(drop=True)
    vev["mid_bbo"] = (vev["bid_price_1"] + vev["ask_price_1"]) / 2.0
    vev["t_rel"] = vev["timestamp"] - vev.groupby("day")["timestamp"].transform("min")

    fit_days = sorted(vev["day"].unique())
    day_dummy = np.column_stack([vev["day"].eq(day).to_numpy(float) for day in fit_days])
    X = np.column_stack([day_dummy, vev["t_rel"].to_numpy(float)])
    y = vev["mid_bbo"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    mid0_by_day = {int(day): float(b) for day, b in zip(fit_days, beta[:-1])}
    slope = float(beta[-1])
    vev["regressed_mid0"] = vev["day"].map(mid0_by_day)
    vev["fair_price"] = vev["regressed_mid0"] + slope * vev["t_rel"]
    vev["ask_edge"] = vev["fair_price"] - vev["ask_price_1"]
    vev["bid_edge"] = vev["bid_price_1"] - vev["fair_price"]
    vev["cheap_ask"] = vev["ask_edge"] > float(ARGS.cheap_threshold)
    vev["rich_bid"] = vev["bid_edge"] > float(ARGS.rich_threshold)
    vev["large_cheap_ask"] = vev["ask_edge"] > float(ARGS.large_edge)
    vev["large_rich_bid"] = vev["bid_edge"] > float(ARGS.large_edge)
    vev["fair_label"] = f"joint regression fair (k={slope:.5f})"
    return vev


def build_ewm_frame(prices: pd.DataFrame, days: Iterable[int]) -> pd.DataFrame:
    vev = prices.loc[prices["product"].eq(OPTION) & prices["day"].isin(list(days))].copy()
    vev = vev.sort_values(["day", "timestamp"]).reset_index(drop=True)
    vev["mid_bbo"] = (vev["bid_price_1"] + vev["ask_price_1"]) / 2.0
    span = max(2, int(ARGS.ewm_span))
    vev["fair_price"] = (
        vev.groupby("day", sort=True)["mid_bbo"]
        .transform(lambda s: s.ewm(span=span, adjust=False).mean())
    )
    vev["ask_edge"] = vev["fair_price"] - vev["ask_price_1"]
    vev["bid_edge"] = vev["bid_price_1"] - vev["fair_price"]
    vev["cheap_ask"] = vev["ask_edge"] > float(ARGS.cheap_threshold)
    vev["rich_bid"] = vev["bid_edge"] > float(ARGS.rich_threshold)
    vev["large_cheap_ask"] = vev["ask_edge"] > float(ARGS.large_edge)
    vev["large_rich_bid"] = vev["bid_edge"] > float(ARGS.large_edge)
    vev["fair_label"] = f"EWM fair (span={span})"
    return vev


def build_sigma_surface_context(core_quotes: pd.DataFrame, tte_years: float) -> Dict[Tuple[int, int], Optional[Tuple[float, float, float]]]:
    sqrt_tte = math.sqrt(tte_years)
    contexts: Dict[Tuple[int, int], Optional[Tuple[float, float, float]]] = {}

    for (day, timestamp), group in core_quotes.groupby(["day", "timestamp"], sort=True):
        spot_mid = float(group["spot_mid"].iloc[0])
        xs: List[float] = []
        ys: List[float] = []

        if not math.isfinite(spot_mid) or spot_mid <= 0.0:
            contexts[(int(day), int(timestamp))] = None
            continue

        for _, row in group.iterrows():
            strike = float(str(row["product"]).split("_")[-1])
            sigma = bs_implied_vol(
                spot=spot_mid,
                strike=strike,
                option_price=float(row["mid_bbo"]),
                tte_years=tte_years,
            )
            if sigma is None or not math.isfinite(sigma):
                continue
            if sigma <= float(ITM_BS_SURFACE_IV_MIN):
                continue
            xs.append(effective_moneyness(spot_mid, strike, sqrt_tte))
            ys.append(max(float(ITM_BS_MIN_SIGMA), min(float(ITM_BS_MAX_SIGMA), sigma)))

        if len(xs) >= max(3, int(ITM_BS_SURFACE_MIN_POINTS)):
            contexts[(int(day), int(timestamp))] = solve_quadratic_fit(xs, ys)
        else:
            contexts[(int(day), int(timestamp))] = None

    return contexts


def build_vev4000_frame(prices: pd.DataFrame, days: Iterable[int]) -> pd.DataFrame:
    option_frames: List[pd.DataFrame] = []

    for day in days:
        day = int(day)
        tte_years = float(TTE_DAYS_BY_DAY[day]) / 365.0
        sqrt_tte = math.sqrt(tte_years)
        dt_years = 1.0 / (365.0 * float(ITM_BS_TICKS_PER_DAY))

        day_prices = prices.loc[prices["day"].eq(day)].copy()
        spot = day_prices.loc[day_prices["product"].eq(UNDERLYING), ["timestamp", "mid_price"]]
        spot = spot.rename(columns={"mid_price": "spot_mid"})

        sigma_contexts: Dict[Tuple[int, int], Optional[Tuple[float, float, float]]] = {}
        if ARGS.fair_mode == "bs":
            core_quotes = day_prices.loc[day_prices["product"].isin(CORE_PRODUCTS)].merge(spot, on="timestamp", how="left")
            core_quotes["mid_bbo"] = (core_quotes["bid_price_1"] + core_quotes["ask_price_1"]) / 2.0
            sigma_contexts = build_sigma_surface_context(core_quotes, tte_years=tte_years)

        vev = day_prices.loc[day_prices["product"].eq(OPTION)].merge(spot, on="timestamp", how="left")
        vev = vev.sort_values("timestamp").reset_index(drop=True)
        vev["mid_bbo"] = (vev["bid_price_1"] + vev["ask_price_1"]) / 2.0
        vev["spot_move"] = vev["spot_mid"].diff().fillna(0.0)
        vev["spot_drift_ema"] = vev["spot_move"].ewm(alpha=float(ITM_BS_DRIFT_ALPHA), adjust=False).mean()
        vev["spot_drift_ema"] = vev["spot_drift_ema"].clip(-float(ITM_BS_SPOT_MOVE_CLIP), float(ITM_BS_SPOT_MOVE_CLIP))
        vev["intrinsic"] = (vev["spot_mid"] - 4000.0).clip(lower=0.0)
        vev["raw_time_value"] = vev["mid_bbo"] - vev["intrinsic"]
        vev["clipped_time_value"] = vev["raw_time_value"].clip(float(TV_UPDATE_MIN), float(TV_UPDATE_MAX))

        signal_fairs: List[float] = []
        fair_drifts: List[float] = []
        fair_prices: List[float] = []
        sigma_fits: List[float] = []
        prev_signal_fair: Optional[float] = None

        for _, row in vev.iterrows():
            clipped_update = float(row["clipped_time_value"])
            signal_fair = clipped_update if prev_signal_fair is None else (
                float(TV_ALPHA) * clipped_update + (1.0 - float(TV_ALPHA)) * float(prev_signal_fair)
            )
            prev_signal_fair = signal_fair

            fair_drift = 0.0
            sigma_fit = np.nan
            if ARGS.fair_mode == "bs":
                ctx = sigma_contexts.get((day, int(row["timestamp"])))
                spot_mid = float(row["spot_mid"])
                if ctx is not None and math.isfinite(spot_mid) and spot_mid > 0.0:
                    x = effective_moneyness(spot_mid, 4000.0, sqrt_tte)
                    a, b, c = ctx
                    sigma_fit = max(float(ITM_BS_MIN_SIGMA), min(float(ITM_BS_MAX_SIGMA), a + b * x + c * x * x))
                    vol_time = sigma_fit * sqrt_tte
                    expected_dS = float(row["spot_drift_ema"])
                    if vol_time <= 0.0:
                        delta = 1.0 if spot_mid > 4000.0 else 0.0
                        gamma = 0.0
                        theta = 0.0
                    else:
                        d1 = (math.log(spot_mid / 4000.0) + 0.5 * sigma_fit * sigma_fit * tte_years) / vol_time
                        pdf_d1 = math.exp(-0.5 * d1 * d1) * INV_SQRT_2PI
                        delta = norm_cdf(d1)
                        gamma = pdf_d1 / (spot_mid * sigma_fit * sqrt_tte)
                        theta = -spot_mid * pdf_d1 * sigma_fit / (2.0 * sqrt_tte)
                    drift = delta * expected_dS + 0.5 * gamma * expected_dS * expected_dS + theta * dt_years
                    fair_drift = float(np.clip(float(ITM_BS_DRIFT_SCALE) * drift, -float(ITM_BS_FAIR_DRIFT_CLIP), float(ITM_BS_FAIR_DRIFT_CLIP)))

            fair_price = float(row["intrinsic"]) + float(signal_fair) + float(fair_drift)
            signal_fairs.append(signal_fair)
            fair_drifts.append(fair_drift)
            fair_prices.append(fair_price)
            sigma_fits.append(sigma_fit)

        vev["tv_fair"] = signal_fairs
        vev["fair_drift"] = fair_drifts
        vev["sigma_fit"] = sigma_fits
        vev["fair_price"] = fair_prices
        vev["ask_edge"] = vev["fair_price"] - vev["ask_price_1"]
        vev["bid_edge"] = vev["bid_price_1"] - vev["fair_price"]
        vev["cheap_ask"] = vev["ask_edge"] > float(ARGS.cheap_threshold)
        vev["rich_bid"] = vev["bid_edge"] > float(ARGS.rich_threshold)
        vev["large_cheap_ask"] = vev["ask_edge"] > float(ARGS.large_edge)
        vev["large_rich_bid"] = vev["bid_edge"] > float(ARGS.large_edge)
        vev["fair_label"] = "commodity fair" if ARGS.fair_mode == "commodity" else "bs fair"
        option_frames.append(vev)

    return pd.concat(option_frames, ignore_index=True)


def attach_local_anomaly_scan(frame: pd.DataFrame) -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    window = max(5, int(ARGS.local_window))
    min_periods = max(5, window // 3)

    for day, group in frame.groupby("day", sort=True):
        group = group.sort_values("timestamp").copy()
        if "intrinsic" in group.columns and ARGS.fair_mode in {"commodity", "bs"}:
            group["ask_scan_value"] = group["ask_price_1"] - group["intrinsic"]
            group["bid_scan_value"] = group["bid_price_1"] - group["intrinsic"]
        else:
            group["ask_scan_value"] = group["ask_price_1"]
            group["bid_scan_value"] = group["bid_price_1"]

        for side in ("ask", "bid"):
            scan_col = f"{side}_scan_value"
            med = group[scan_col].rolling(window=window, center=True, min_periods=min_periods).median()
            mad = (group[scan_col] - med).abs().rolling(window=window, center=True, min_periods=min_periods).median()
            scale = 1.4826 * mad.replace(0.0, np.nan)
            group[f"{side}_local_med"] = med
            if side == "ask":
                group["ask_local_edge"] = med - group[scan_col]
                group["ask_local_z"] = group["ask_local_edge"] / scale
            else:
                group["bid_local_edge"] = group[scan_col] - med
                group["bid_local_z"] = group["bid_local_edge"] / scale

        parts.append(group)

    out = pd.concat(parts, ignore_index=True)
    out["cheap_ask_local"] = (
        (out["ask_local_z"] > float(ARGS.local_z_threshold))
        & (out["ask_local_edge"] >= float(ARGS.local_edge_min))
    )
    out["rich_bid_local"] = (
        (out["bid_local_z"] > float(ARGS.local_z_threshold))
        & (out["bid_local_edge"] >= float(ARGS.local_edge_min))
    )
    out["cheap_ask_any"] = out["cheap_ask"] | out["cheap_ask_local"]
    out["rich_bid_any"] = out["rich_bid"] | out["rich_bid_local"]
    out["cheap_ask_fair_only"] = out["cheap_ask"] & ~out["cheap_ask_local"]
    out["cheap_ask_local_only"] = out["cheap_ask_local"] & ~out["cheap_ask"]
    out["cheap_ask_both"] = out["cheap_ask"] & out["cheap_ask_local"]
    out["rich_bid_fair_only"] = out["rich_bid"] & ~out["rich_bid_local"]
    out["rich_bid_local_only"] = out["rich_bid_local"] & ~out["rich_bid"]
    out["rich_bid_both"] = out["rich_bid"] & out["rich_bid_local"]
    return out


def plot_overlay(frame: pd.DataFrame, days: Iterable[int]) -> plt.Figure:
    days = list(days)
    fig, axes = plt.subplots(len(days), 1, figsize=(18, 5 * len(days)), sharex=False)
    if len(days) == 1:
        axes = [axes]

    for ax, day in zip(axes, days):
        group = frame.loc[frame["day"].eq(int(day))].copy()
        ax.plot(group["timestamp"], group["mid_bbo"], color="steelblue", lw=1.2, label="VEV_4000 mid")
        fair_label = str(group["fair_label"].iloc[0]) if "fair_label" in group.columns else f"{ARGS.fair_mode} fair"
        ax.plot(group["timestamp"], group["fair_price"], color="darkorange", lw=1.4, ls="--", label=fair_label)
        ax.plot(group["timestamp"], group["ask_price_1"], color="salmon", lw=0.7, alpha=0.7, label="best ask")
        ax.plot(group["timestamp"], group["bid_price_1"], color="cornflowerblue", lw=0.7, alpha=0.7, label="best bid")

        cheap = group.loc[group["cheap_ask"]]
        rich = group.loc[group["rich_bid"]]
        large_cheap = group.loc[group["large_cheap_ask"]]
        large_rich = group.loc[group["large_rich_bid"]]

        if ARGS.scan_method == "hybrid":
            cheap_fair_only = group.loc[group["cheap_ask_fair_only"]]
            cheap_local_only = group.loc[group["cheap_ask_local_only"]]
            cheap_both = group.loc[group["cheap_ask_both"]]
            rich_fair_only = group.loc[group["rich_bid_fair_only"]]
            rich_local_only = group.loc[group["rich_bid_local_only"]]
            rich_both = group.loc[group["rich_bid_both"]]

            if not cheap_fair_only.empty:
                ax.scatter(
                    cheap_fair_only["timestamp"],
                    cheap_fair_only["ask_price_1"],
                    s=18,
                    color="red",
                    alpha=0.70,
                    label=f"cheap ask fair-only ({len(cheap_fair_only)})",
                    zorder=5,
                )
            if not cheap_local_only.empty:
                ax.scatter(
                    cheap_local_only["timestamp"],
                    cheap_local_only["ask_price_1"],
                    s=24,
                    color="purple",
                    alpha=0.75,
                    marker="x",
                    label=f"cheap ask local-only ({len(cheap_local_only)})",
                    zorder=5,
                )
            if not cheap_both.empty:
                ax.scatter(
                    cheap_both["timestamp"],
                    cheap_both["ask_price_1"],
                    s=28,
                    color="darkred",
                    alpha=0.85,
                    marker="o",
                    label=f"cheap ask both ({len(cheap_both)})",
                    zorder=6,
                )
            if not rich_fair_only.empty:
                ax.scatter(
                    rich_fair_only["timestamp"],
                    rich_fair_only["bid_price_1"],
                    s=20,
                    color="green",
                    alpha=0.70,
                    marker="^",
                    label=f"rich bid fair-only ({len(rich_fair_only)})",
                    zorder=5,
                )
            if not rich_local_only.empty:
                ax.scatter(
                    rich_local_only["timestamp"],
                    rich_local_only["bid_price_1"],
                    s=26,
                    color="goldenrod",
                    alpha=0.80,
                    marker="x",
                    label=f"rich bid local-only ({len(rich_local_only)})",
                    zorder=5,
                )
            if not rich_both.empty:
                ax.scatter(
                    rich_both["timestamp"],
                    rich_both["bid_price_1"],
                    s=30,
                    color="darkgreen",
                    alpha=0.85,
                    marker="^",
                    label=f"rich bid both ({len(rich_both)})",
                    zorder=6,
                )
        else:
            if not cheap.empty:
                ax.scatter(
                    cheap["timestamp"],
                    cheap["ask_price_1"],
                    s=18,
                    color="red",
                    alpha=0.70,
                    label=f"cheap ask ({len(cheap)})",
                    zorder=5,
                )
            if not rich.empty:
                ax.scatter(
                    rich["timestamp"],
                    rich["bid_price_1"],
                    s=20,
                    color="green",
                    alpha=0.70,
                    marker="^",
                    label=f"rich bid ({len(rich)})",
                    zorder=5,
                )

        if not large_cheap.empty:
            ax.scatter(
                large_cheap["timestamp"],
                large_cheap["ask_price_1"],
                s=70,
                facecolors="none",
                edgecolors="darkred",
                linewidths=1.2,
                label=f"cheap ask > {ARGS.large_edge:.1f}",
                zorder=6,
            )
        if not large_rich.empty:
            ax.scatter(
                large_rich["timestamp"],
                large_rich["bid_price_1"],
                s=70,
                facecolors="none",
                edgecolors="darkgreen",
                linewidths=1.2,
                marker="^",
                label=f"rich bid > {ARGS.large_edge:.1f}",
                zorder=6,
            )

        if ARGS.scan_method == "hybrid":
            cheap_count = int(group["cheap_ask_any"].sum())
            rich_count = int(group["rich_bid_any"].sum())
            cheap_vol = float(group.loc[group["cheap_ask_any"], "ask_volume_1"].abs().sum())
            rich_vol = float(group.loc[group["rich_bid_any"], "bid_volume_1"].abs().sum())
            title_suffix = (
                f"cheap any: {cheap_count} ({cheap_vol:.0f} lots) | "
                f"rich any: {rich_count} ({rich_vol:.0f} lots) | "
                f"local z>{ARGS.local_z_threshold:.1f}, edge>={ARGS.local_edge_min:.1f}"
            )
        else:
            cheap_vol = float(group.loc[group["cheap_ask"], "ask_volume_1"].abs().sum())
            rich_vol = float(group.loc[group["rich_bid"], "bid_volume_1"].abs().sum())
            title_suffix = (
                f"cheap asks: {int(group['cheap_ask'].sum())} ({cheap_vol:.0f} lots) | "
                f"rich bids: {int(group['rich_bid'].sum())} ({rich_vol:.0f} lots)"
            )

        ax.set_title(
            f"VEV_4000 | day {day} | fair={ARGS.fair_mode} | {title_suffix} | "
            f"max cheap edge: {group['ask_edge'].max():.2f} | max rich edge: {group['bid_edge'].max():.2f}"
        )
        ax.set_xlabel("timestamp")
        ax.set_ylabel("price")
        ax.legend(loc="upper left", ncol=2, fontsize=8)
        ax.grid(True, alpha=0.25)

    fig.suptitle(f"VEV_4000 anomaly overlay vs {ARGS.fair_mode} fair", y=1.02, fontsize=14)
    fig.tight_layout()
    return fig


def main() -> None:
    prices = load_prices(ARGS.days)
    if ARGS.fair_mode == "regression":
        frame = build_regression_frame(prices, days=ARGS.days)
    elif ARGS.fair_mode == "ewm":
        frame = build_ewm_frame(prices, days=ARGS.days)
    else:
        frame = build_vev4000_frame(prices, days=ARGS.days)
    if ARGS.scan_method == "hybrid":
        frame = attach_local_anomaly_scan(frame)
    fig = plot_overlay(frame, days=ARGS.days)

    if ARGS.scan_method == "hybrid":
        cheap_new = int(frame["cheap_ask_local_only"].sum())
        rich_new = int(frame["rich_bid_local_only"].sum())
        print(
            f"hybrid scan ({ARGS.fair_mode} fair):",
            f"cheap union={int(frame['cheap_ask_any'].sum())} (+{cheap_new} local-only),",
            f"rich union={int(frame['rich_bid_any'].sum())} (+{rich_new} local-only)",
        )

    if ARGS.save:
        out = Path(ARGS.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160, bbox_inches="tight")
        print(f"saved {out}")
        return

    plt.show()


if __name__ == "__main__":
    main()
