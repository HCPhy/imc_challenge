#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.round3.velv.archived import velv_theory_sweep as theory


DEFAULT_OUT_ROOT = ROOT / "outputs" / "velv_core_smile_diagnostics"
ANCHOR_STRIKE_MAX = 4000
LEFT_FIT_STRIKE = 4500
LEFT_X_MIN = theory.PAST_BIN_MIN_M
LEFT_X_MAX = -0.95
CORE_X_MIN = -0.50
CORE_X_MAX = 0.50
WING_X_MIN = 0.95
LEFT_BIN_COUNT = 6
CORE_BIN_COUNT = 10
WING_BIN_COUNT = 6
WING_BIN_MAX = theory.PAST_BIN_MAX_M


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute standalone core/ATM smile diagnostics for the VELV chain."
    )
    parser.add_argument("--day", type=int, default=2, help="Round-3 day to analyze.")
    parser.add_argument(
        "--plot-timestamp",
        type=int,
        default=499000,
        help="Preferred timestamp for the cross-sectional smile plot.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Root directory for the generated diagnostics artifacts.",
    )
    return parser.parse_args()


def load_day_arrays(day: int) -> dict:
    prices = theory.read_prices(day)
    vel = theory.product_frame(prices, "VELVETFRUIT_EXTRACT").rename(
        columns={
            "bid_price_1": "vel_bid",
            "bid_volume_1": "vel_bid_volume",
            "ask_price_1": "vel_ask",
            "ask_volume_1": "vel_ask_volume",
            "mid_price": "vel_mid",
        }
    )

    option_bid = np.zeros((len(theory.STRIKES), len(vel)), dtype=np.float64)
    option_bid_volume = np.zeros((len(theory.STRIKES), len(vel)), dtype=np.int64)
    option_ask = np.zeros((len(theory.STRIKES), len(vel)), dtype=np.float64)
    option_ask_volume = np.zeros((len(theory.STRIKES), len(vel)), dtype=np.int64)
    option_mid = np.zeros((len(theory.STRIKES), len(vel)), dtype=np.float64)
    for i, product in enumerate(theory.PRODUCTS):
        frame = theory.product_frame(prices, product)
        option_bid[i] = frame["bid_price_1"].to_numpy(dtype=np.float64)
        option_bid_volume[i] = frame["bid_volume_1"].to_numpy(dtype=np.int64)
        option_ask[i] = frame["ask_price_1"].to_numpy(dtype=np.float64)
        option_ask_volume[i] = frame["ask_volume_1"].to_numpy(dtype=np.int64)
        option_mid[i] = frame["mid_price"].to_numpy(dtype=np.float64)

    return {
        "timestamps": vel["timestamp"].to_numpy(dtype=np.int64),
        "spot_mid": vel["vel_mid"].to_numpy(dtype=np.float64),
        "option_bid": option_bid,
        "option_bid_volume": option_bid_volume,
        "option_ask": option_ask,
        "option_ask_volume": option_ask_volume,
        "option_mid": option_mid,
    }


@njit(cache=True)
def fit_line(xs: np.ndarray, ys: np.ndarray, count: int) -> tuple[float, float, bool]:
    if count < 2:
        return 0.0, 0.0, False

    s0 = float(count)
    s1 = 0.0
    s2 = 0.0
    t0 = 0.0
    t1 = 0.0
    for i in range(count):
        x = xs[i]
        y = ys[i]
        s1 += x
        s2 += x * x
        t0 += y
        t1 += x * y

    det = s0 * s2 - s1 * s1
    if abs(det) < 1e-12:
        return 0.0, 0.0, False

    slope = (s0 * t1 - s1 * t0) / det
    intercept = (t0 - slope * s1) / s0
    return slope, intercept, True


@njit(cache=True)
def line_eval(slope: float, intercept: float, x_value: float) -> float:
    return slope * x_value + intercept


@njit(cache=True)
def piecewise_eval(
    x_value: float,
    left_slope: float,
    left_intercept: float,
    left_ok: bool,
    core_slope: float,
    core_intercept: float,
    core_ok: bool,
    wing_slope: float,
    wing_intercept: float,
    wing_ok: bool,
) -> float:
    if left_ok and x_value <= LEFT_X_MAX:
        return line_eval(left_slope, left_intercept, x_value)
    if core_ok and x_value <= CORE_X_MAX and x_value >= CORE_X_MIN:
        return line_eval(core_slope, core_intercept, x_value)
    if wing_ok and x_value >= WING_X_MIN:
        return line_eval(wing_slope, wing_intercept, x_value)
    if left_ok and core_ok and x_value < CORE_X_MIN:
        left_value = line_eval(left_slope, left_intercept, LEFT_X_MAX)
        right_value = line_eval(core_slope, core_intercept, CORE_X_MIN)
        weight = (x_value - LEFT_X_MAX) / max(CORE_X_MIN - LEFT_X_MAX, 1e-12)
        if weight < 0.0:
            weight = 0.0
        elif weight > 1.0:
            weight = 1.0
        return (1.0 - weight) * left_value + weight * right_value
    if core_ok and wing_ok:
        left_value = line_eval(core_slope, core_intercept, CORE_X_MAX)
        right_value = line_eval(wing_slope, wing_intercept, WING_X_MIN)
        weight = (x_value - CORE_X_MAX) / max(WING_X_MIN - CORE_X_MAX, 1e-12)
        if weight < 0.0:
            weight = 0.0
        elif weight > 1.0:
            weight = 1.0
        return (1.0 - weight) * left_value + weight * right_value
    if left_ok:
        return line_eval(left_slope, left_intercept, x_value)
    if core_ok:
        return line_eval(core_slope, core_intercept, x_value)
    if wing_ok:
        return line_eval(wing_slope, wing_intercept, x_value)
    return math.nan


@njit(cache=True)
def compute_core_smile_diagnostics(
    spot_mid: np.ndarray,
    option_mid: np.ndarray,
    strikes: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    tte = theory.TTE_DAYS / 365.0
    sqrt_tte = math.sqrt(tte)
    n_strikes = strikes.shape[0]
    n_ticks = spot_mid.shape[0]

    iv_mid = np.full((n_strikes, n_ticks), np.nan, dtype=np.float64)
    effective_m = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    intrinsic = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    fair_pchip = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    sigma_pchip = np.full((n_strikes, n_ticks), np.nan, dtype=np.float64)
    fair_quad = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    sigma_quad = np.full((n_strikes, n_ticks), np.nan, dtype=np.float64)
    fair_piecewise = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    sigma_piecewise = np.full((n_strikes, n_ticks), np.nan, dtype=np.float64)

    fit_count_hist = np.zeros(n_ticks, dtype=np.int64)
    fit_x_hist = np.full((n_ticks, theory.PAST_BIN_COUNT), np.nan, dtype=np.float64)
    fit_y_hist = np.full((n_ticks, theory.PAST_BIN_COUNT), np.nan, dtype=np.float64)
    left_fit_count_hist = np.zeros(n_ticks, dtype=np.int64)
    left_fit_x_hist = np.full((n_ticks, LEFT_BIN_COUNT), np.nan, dtype=np.float64)
    left_fit_y_hist = np.full((n_ticks, LEFT_BIN_COUNT), np.nan, dtype=np.float64)
    core_fit_count_hist = np.zeros(n_ticks, dtype=np.int64)
    core_fit_x_hist = np.full((n_ticks, CORE_BIN_COUNT), np.nan, dtype=np.float64)
    core_fit_y_hist = np.full((n_ticks, CORE_BIN_COUNT), np.nan, dtype=np.float64)
    wing_fit_count_hist = np.zeros(n_ticks, dtype=np.int64)
    wing_fit_x_hist = np.full((n_ticks, WING_BIN_COUNT), np.nan, dtype=np.float64)
    wing_fit_y_hist = np.full((n_ticks, WING_BIN_COUNT), np.nan, dtype=np.float64)

    previous_sigma_pchip = np.empty(n_strikes, dtype=np.float64)
    previous_time_value = np.zeros(n_strikes, dtype=np.float64)
    initial_spot = spot_mid[0]
    for k in range(n_strikes):
        strike = float(strikes[k])
        previous_sigma_pchip[k] = theory.BASE_SIGMA
        if strike <= theory.ITM_MAX_STRIKE:
            intrinsic0 = initial_spot - strike
            if intrinsic0 < 0.0:
                intrinsic0 = 0.0
            base_fair = theory.bs_call_price(initial_spot, strike, tte, theory.BASE_SIGMA)
            time_value = base_fair - intrinsic0
            if time_value < 0.0:
                time_value = 0.0
            previous_time_value[k] = time_value

    bin_count = np.zeros(theory.PAST_BIN_COUNT, dtype=np.int64)
    bin_x = np.zeros(theory.PAST_BIN_COUNT, dtype=np.float64)
    bin_y = np.zeros(theory.PAST_BIN_COUNT, dtype=np.float64)
    fit_x = np.empty(theory.PAST_BIN_COUNT, dtype=np.float64)
    fit_y = np.empty(theory.PAST_BIN_COUNT, dtype=np.float64)
    left_bin_count = np.zeros(LEFT_BIN_COUNT, dtype=np.int64)
    left_bin_x = np.zeros(LEFT_BIN_COUNT, dtype=np.float64)
    left_bin_y = np.zeros(LEFT_BIN_COUNT, dtype=np.float64)
    core_bin_count = np.zeros(CORE_BIN_COUNT, dtype=np.int64)
    core_bin_x = np.zeros(CORE_BIN_COUNT, dtype=np.float64)
    core_bin_y = np.zeros(CORE_BIN_COUNT, dtype=np.float64)
    wing_bin_count = np.zeros(WING_BIN_COUNT, dtype=np.int64)
    wing_bin_x = np.zeros(WING_BIN_COUNT, dtype=np.float64)
    wing_bin_y = np.zeros(WING_BIN_COUNT, dtype=np.float64)
    left_fit_x = np.empty(LEFT_BIN_COUNT, dtype=np.float64)
    left_fit_y = np.empty(LEFT_BIN_COUNT, dtype=np.float64)
    core_fit_x = np.empty(CORE_BIN_COUNT, dtype=np.float64)
    core_fit_y = np.empty(CORE_BIN_COUNT, dtype=np.float64)
    wing_fit_x = np.empty(WING_BIN_COUNT, dtype=np.float64)
    wing_fit_y = np.empty(WING_BIN_COUNT, dtype=np.float64)
    width = (theory.PAST_BIN_MAX_M - theory.PAST_BIN_MIN_M) / float(theory.PAST_BIN_COUNT)
    left_width = (LEFT_X_MAX - LEFT_X_MIN) / float(LEFT_BIN_COUNT)
    core_width = (CORE_X_MAX - CORE_X_MIN) / float(CORE_BIN_COUNT)
    wing_width = (WING_BIN_MAX - WING_X_MIN) / float(WING_BIN_COUNT)

    for t in range(n_ticks):
        spot = spot_mid[t]

        fit_count = 0
        for b in range(theory.PAST_BIN_COUNT):
            if bin_count[b] > 0:
                fit_x[fit_count] = bin_x[b]
                fit_y[fit_count] = bin_y[b]
                fit_x_hist[t, fit_count] = bin_x[b]
                fit_y_hist[t, fit_count] = bin_y[b]
                fit_count += 1
        theory.sort_xy_inplace(fit_x, fit_y, fit_count)
        fit_count_hist[t] = fit_count
        for j in range(fit_count):
            fit_x_hist[t, j] = fit_x[j]
            fit_y_hist[t, j] = fit_y[j]

        qa, qb, qc, quad_ok = theory.solve_quadratic_fit(fit_x, fit_y, fit_count)

        left_fit_count = 0
        for b in range(LEFT_BIN_COUNT):
            if left_bin_count[b] > 0:
                left_fit_x[left_fit_count] = left_bin_x[b]
                left_fit_y[left_fit_count] = left_bin_y[b]
                left_fit_count += 1
        theory.sort_xy_inplace(left_fit_x, left_fit_y, left_fit_count)
        left_fit_count_hist[t] = left_fit_count
        for j in range(left_fit_count):
            left_fit_x_hist[t, j] = left_fit_x[j]
            left_fit_y_hist[t, j] = left_fit_y[j]

        core_fit_count = 0
        for b in range(CORE_BIN_COUNT):
            if core_bin_count[b] > 0:
                core_fit_x[core_fit_count] = core_bin_x[b]
                core_fit_y[core_fit_count] = core_bin_y[b]
                core_fit_count += 1
        theory.sort_xy_inplace(core_fit_x, core_fit_y, core_fit_count)
        core_fit_count_hist[t] = core_fit_count
        for j in range(core_fit_count):
            core_fit_x_hist[t, j] = core_fit_x[j]
            core_fit_y_hist[t, j] = core_fit_y[j]

        wing_fit_count = 0
        for b in range(WING_BIN_COUNT):
            if wing_bin_count[b] > 0:
                wing_fit_x[wing_fit_count] = wing_bin_x[b]
                wing_fit_y[wing_fit_count] = wing_bin_y[b]
                wing_fit_count += 1
        theory.sort_xy_inplace(wing_fit_x, wing_fit_y, wing_fit_count)
        wing_fit_count_hist[t] = wing_fit_count
        for j in range(wing_fit_count):
            wing_fit_x_hist[t, j] = wing_fit_x[j]
            wing_fit_y_hist[t, j] = wing_fit_y[j]

        left_slope, left_intercept, left_ok = fit_line(left_fit_x, left_fit_y, left_fit_count)
        core_slope, core_intercept, core_ok = fit_line(core_fit_x, core_fit_y, core_fit_count)
        wing_slope, wing_intercept, wing_ok = fit_line(wing_fit_x, wing_fit_y, wing_fit_count)

        for k in range(n_strikes):
            strike = float(strikes[k])
            option_value = option_mid[k, t]
            raw_iv = theory.implied_vol_call(spot, strike, tte, option_value)
            if raw_iv > 0.0 and math.isfinite(raw_iv):
                iv_mid[k, t] = raw_iv

            x_target = math.log(strike / spot) / sqrt_tte
            effective_m[k, t] = x_target

            intrinsic_value = spot - strike
            if intrinsic_value < 0.0:
                intrinsic_value = 0.0
            intrinsic[k, t] = intrinsic_value

            if strike <= ANCHOR_STRIKE_MAX:
                anchor_fair = intrinsic_value + previous_time_value[k]
                fair_pchip[k, t] = anchor_fair
                fair_quad[k, t] = anchor_fair
                fair_piecewise[k, t] = anchor_fair
                continue

            raw_sigma = previous_sigma_pchip[k]
            if fit_count >= 3:
                raw_sigma = theory.pchip_eval_single(fit_x, fit_y, fit_count, x_target)
            raw_sigma = theory.clip_sigma(raw_sigma)
            sigma_p = theory.VOL_ALPHA * raw_sigma + (1.0 - theory.VOL_ALPHA) * previous_sigma_pchip[k]
            sigma_p = theory.clip_sigma(sigma_p)
            previous_sigma_pchip[k] = sigma_p

            sigma_pchip[k, t] = sigma_p
            fair_pchip[k, t] = theory.bs_call_price(spot, strike, tte, sigma_p)

            raw_quad = sigma_p
            if quad_ok:
                raw_quad = qa + qb * x_target + qc * x_target * x_target
            sigma_q = theory.clip_sigma(raw_quad)
            sigma_quad[k, t] = sigma_q
            fair_quad[k, t] = theory.bs_call_price(spot, strike, tte, sigma_q)

            raw_piece = piecewise_eval(
                x_target,
                left_slope,
                left_intercept,
                left_ok,
                core_slope,
                core_intercept,
                core_ok,
                wing_slope,
                wing_intercept,
                wing_ok,
            )
            if not math.isfinite(raw_piece):
                raw_piece = sigma_p
            sigma_pw = theory.clip_sigma(raw_piece)
            sigma_piecewise[k, t] = sigma_pw
            fair_piecewise[k, t] = theory.bs_call_price(spot, strike, tte, sigma_pw)

        for k in range(n_strikes):
            strike = float(strikes[k])
            if strike <= ANCHOR_STRIKE_MAX:
                time_value = option_mid[k, t] - intrinsic[k, t]
                if math.isfinite(time_value):
                    if time_value < 0.0:
                        time_value = 0.0
                    previous_time_value[k] = (
                        theory.TIME_VALUE_ALPHA * time_value
                        + (1.0 - theory.TIME_VALUE_ALPHA) * previous_time_value[k]
                    )
                continue

            if not theory.segmented_update_allowed(strike, 1):
                continue
            update_iv = iv_mid[k, t]
            if update_iv > theory.IV_FIT_MIN and math.isfinite(update_iv):
                x_value = effective_m[k, t]
                raw_bin = int(math.floor((x_value - theory.PAST_BIN_MIN_M) / width))
                if raw_bin < 0:
                    raw_bin = 0
                elif raw_bin >= theory.PAST_BIN_COUNT:
                    raw_bin = theory.PAST_BIN_COUNT - 1
                count = bin_count[raw_bin]
                bin_count[raw_bin] = count + 1
                bin_x[raw_bin] += (x_value - bin_x[raw_bin]) / float(count + 1)
                clipped_iv = theory.clip_sigma(update_iv)
                bin_y[raw_bin] += (clipped_iv - bin_y[raw_bin]) / float(count + 1)

                if strike == LEFT_FIT_STRIKE and x_value >= LEFT_X_MIN and x_value <= LEFT_X_MAX:
                    left_raw_bin = int(math.floor((x_value - LEFT_X_MIN) / left_width))
                    if left_raw_bin < 0:
                        left_raw_bin = 0
                    elif left_raw_bin >= LEFT_BIN_COUNT:
                        left_raw_bin = LEFT_BIN_COUNT - 1
                    left_count = left_bin_count[left_raw_bin]
                    left_bin_count[left_raw_bin] = left_count + 1
                    left_bin_x[left_raw_bin] += (x_value - left_bin_x[left_raw_bin]) / float(left_count + 1)
                    left_bin_y[left_raw_bin] += (clipped_iv - left_bin_y[left_raw_bin]) / float(left_count + 1)

                if strike >= theory.CORE_MIN_STRIKE and strike <= theory.CORE_MAX_STRIKE:
                    if x_value >= CORE_X_MIN and x_value <= CORE_X_MAX:
                        core_raw_bin = int(math.floor((x_value - CORE_X_MIN) / core_width))
                        if core_raw_bin < 0:
                            core_raw_bin = 0
                        elif core_raw_bin >= CORE_BIN_COUNT:
                            core_raw_bin = CORE_BIN_COUNT - 1
                        core_count = core_bin_count[core_raw_bin]
                        core_bin_count[core_raw_bin] = core_count + 1
                        core_bin_x[core_raw_bin] += (x_value - core_bin_x[core_raw_bin]) / float(core_count + 1)
                        core_bin_y[core_raw_bin] += (clipped_iv - core_bin_y[core_raw_bin]) / float(core_count + 1)

                if strike > theory.CORE_MAX_STRIKE and x_value >= WING_X_MIN:
                    wing_raw_bin = int(math.floor((x_value - WING_X_MIN) / wing_width))
                    if wing_raw_bin < 0:
                        wing_raw_bin = 0
                    elif wing_raw_bin >= WING_BIN_COUNT:
                        wing_raw_bin = WING_BIN_COUNT - 1
                    wing_count = wing_bin_count[wing_raw_bin]
                    wing_bin_count[wing_raw_bin] = wing_count + 1
                    wing_bin_x[wing_raw_bin] += (x_value - wing_bin_x[wing_raw_bin]) / float(wing_count + 1)
                    wing_bin_y[wing_raw_bin] += (clipped_iv - wing_bin_y[wing_raw_bin]) / float(wing_count + 1)

    return (
        iv_mid,
        effective_m,
        intrinsic,
        fair_pchip,
        sigma_pchip,
        fair_quad,
        sigma_quad,
        fair_piecewise,
        sigma_piecewise,
        fit_count_hist,
        fit_x_hist,
        fit_y_hist,
        left_fit_count_hist,
        left_fit_x_hist,
        left_fit_y_hist,
        core_fit_count_hist,
        core_fit_x_hist,
        core_fit_y_hist,
        wing_fit_count_hist,
        wing_fit_x_hist,
        wing_fit_y_hist,
    )


def build_meta(
    day: int,
    plot_timestamp: int,
    timestamps: np.ndarray,
    out_dir: Path,
    timings: dict[str, float],
) -> dict:
    nearest_idx = int(np.abs(timestamps - plot_timestamp).argmin())
    selected_timestamp = int(timestamps[nearest_idx])
    return {
        "day": int(day),
        "plot_timestamp_requested": int(plot_timestamp),
        "selected_timestamp": selected_timestamp,
        "tte_years": theory.TTE_DAYS / 365.0,
        "strikes": [int(value) for value in theory.STRIKES.tolist()],
        "products": list(theory.PRODUCTS),
        "itm_strikes": [4000],
        "marginal_fit_strikes": [4500],
        "fit_strikes": [5000, 5100, 5200, 5300, 5400, 5500],
        "plot_strikes": [4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500],
        "piecewise_left_region": [LEFT_X_MIN, LEFT_X_MAX],
        "piecewise_core_region": [CORE_X_MIN, CORE_X_MAX],
        "piecewise_wing_min": WING_X_MIN,
        "out_dir": str(out_dir),
        "timings_seconds": timings,
    }


def main() -> None:
    args = parse_args()
    out_dir = args.out_root / f"day_{args.day}"
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    day_data = load_day_arrays(args.day)
    loaded = time.perf_counter()

    (
        iv_mid,
        effective_m,
        intrinsic,
        fair_pchip,
        sigma_pchip,
        fair_quad,
        sigma_quad,
        fair_piecewise,
        sigma_piecewise,
        fit_count_hist,
        fit_x_hist,
        fit_y_hist,
        left_fit_count_hist,
        left_fit_x_hist,
        left_fit_y_hist,
        core_fit_count_hist,
        core_fit_x_hist,
        core_fit_y_hist,
        wing_fit_count_hist,
        wing_fit_x_hist,
        wing_fit_y_hist,
    ) = compute_core_smile_diagnostics(
        day_data["spot_mid"],
        day_data["option_mid"],
        theory.STRIKES,
    )
    computed = time.perf_counter()

    artifact_path = out_dir / "core_smile_diag.npz"
    np.savez_compressed(
        artifact_path,
        timestamps=day_data["timestamps"],
        strikes=theory.STRIKES.astype(np.int64),
        spot_mid=day_data["spot_mid"],
        option_bid=day_data["option_bid"],
        option_bid_volume=day_data["option_bid_volume"],
        option_ask=day_data["option_ask"],
        option_ask_volume=day_data["option_ask_volume"],
        option_mid=day_data["option_mid"],
        iv_mid=iv_mid,
        effective_moneyness=effective_m,
        intrinsic=intrinsic,
        fair_seg_core=fair_pchip,
        iv_fit_seg_core=sigma_pchip,
        fair_seg_core_quad=fair_quad,
        iv_fit_seg_core_quad=sigma_quad,
        fair_seg_core_piecewise=fair_piecewise,
        iv_fit_seg_core_piecewise=sigma_piecewise,
        fit_count=fit_count_hist,
        fit_x=fit_x_hist,
        fit_y=fit_y_hist,
        left_fit_count=left_fit_count_hist,
        left_fit_x=left_fit_x_hist,
        left_fit_y=left_fit_y_hist,
        core_fit_count=core_fit_count_hist,
        core_fit_x=core_fit_x_hist,
        core_fit_y=core_fit_y_hist,
        wing_fit_count=wing_fit_count_hist,
        wing_fit_x=wing_fit_x_hist,
        wing_fit_y=wing_fit_y_hist,
    )
    saved = time.perf_counter()

    meta = build_meta(
        day=args.day,
        plot_timestamp=args.plot_timestamp,
        timestamps=day_data["timestamps"],
        out_dir=out_dir,
        timings={
            "load": round(loaded - started, 4),
            "compute": round(computed - loaded, 4),
            "save": round(saved - computed, 4),
            "total": round(saved - started, 4),
        },
    )
    meta_path = out_dir / "core_smile_diag_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Wrote diagnostics arrays to {artifact_path}")
    print(f"Wrote metadata to {meta_path}")
    print(
        "timing "
        f"load={meta['timings_seconds']['load']:.2f}s "
        f"compute={meta['timings_seconds']['compute']:.2f}s "
        f"save={meta['timings_seconds']['save']:.2f}s "
        f"total={meta['timings_seconds']['total']:.2f}s"
    )


if __name__ == "__main__":
    main()
