#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from numba import get_num_threads, njit, prange, set_num_threads


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "rounds" / "ROUND_3"
DEFAULT_OUT = ROOT / "outputs" / "velv_bs_sweep" / "theory_summary.csv"

STRIKES = np.array([4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500], dtype=np.int64)
PRODUCTS = tuple(f"VEV_{int(strike)}" for strike in STRIKES)
MODEL_NAMES = (
    "flat_core",
    "smile_eff",
    "blend_eff_roll",
    "quad_all",
    "poly4_loo",
    "pchip_loo",
    "blend_pchip_loo_roll",
    "past_poly4_bins",
    "past_pchip_bins",
    "seg_no_itm_pchip",
    "seg_core_pchip",
)

CORE_FIT_INDICES = np.array([2, 3, 4, 5, 7], dtype=np.int64)  # 5000, 5100, 5200, 5300, 5500
LIQUID_FIT_INDICES = np.array([2, 3, 4, 5, 6, 7], dtype=np.int64)  # also include 5400

TTE_DAYS = 5.0
BASE_SIGMA = 0.235
MIN_SIGMA = 0.12
MAX_SIGMA = 0.60
VOL_ALPHA = 0.35
ROLLING_IV_ALPHA = 0.08
BLEND_SMILE_WEIGHT = 0.65
ACTIVE_UNDERLYING_LIMIT = 185
HEDGE_ORDER_SIZE = 30
IV_FIT_MIN = 0.15
MAX_POLY_DEGREE = 4
PAST_BIN_COUNT = 18
PAST_BIN_MIN_M = -2.40
PAST_BIN_MAX_M = 2.00
ITM_MAX_STRIKE = 4500
CORE_MIN_STRIKE = 5000
CORE_MAX_STRIKE = 5500
TIME_VALUE_ALPHA = 0.08


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep option-theory VELV overlays: singles, verticals, and butterflies."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top", type=int, default=40)
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=None,
        help=f"Restrict the sweep to a subset of models. Available: {', '.join(MODEL_NAMES)}",
    )
    parser.add_argument(
        "--all-butterflies",
        action="store_true",
        help="Sweep every strike triple instead of the default local/equal-gap butterflies.",
    )
    parser.add_argument(
        "--wide-grid",
        action="store_true",
        help="Use the larger exploratory grid. Default is a faster targeted grid.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="Numba worker threads for replay. Use 0 for Numba's default.",
    )
    return parser.parse_args()


@njit(cache=True)
def norm_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


@njit(cache=True)
def bs_call_price(spot: float, strike: float, tte: float, sigma: float) -> float:
    if tte <= 0.0 or sigma <= 0.0:
        intrinsic = spot - strike
        return intrinsic if intrinsic > 0.0 else 0.0
    vol_time = sigma * math.sqrt(tte)
    if vol_time <= 0.0:
        intrinsic = spot - strike
        return intrinsic if intrinsic > 0.0 else 0.0
    d1 = (math.log(spot / strike) + 0.5 * sigma * sigma * tte) / vol_time
    d2 = d1 - vol_time
    return spot * norm_cdf(d1) - strike * norm_cdf(d2)


@njit(cache=True)
def bs_delta(spot: float, strike: float, tte: float, sigma: float) -> float:
    if tte <= 0.0 or sigma <= 0.0:
        return 1.0 if spot > strike else 0.0
    vol_time = sigma * math.sqrt(tte)
    if vol_time <= 0.0:
        return 1.0 if spot > strike else 0.0
    d1 = (math.log(spot / strike) + 0.5 * sigma * sigma * tte) / vol_time
    return norm_cdf(d1)


@njit(cache=True)
def implied_vol_call(spot: float, strike: float, tte: float, option_price: float) -> float:
    intrinsic = spot - strike
    if intrinsic < 0.0:
        intrinsic = 0.0
    if option_price < intrinsic - 1e-9:
        return -1.0
    if option_price <= intrinsic + 1e-9:
        return MIN_SIGMA

    low = 1e-6
    high = MAX_SIGMA
    high_price = bs_call_price(spot, strike, tte, high)
    while high_price < option_price and high < 5.0:
        high *= 2.0
        high_price = bs_call_price(spot, strike, tte, high)

    for _ in range(48):
        mid = 0.5 * (low + high)
        if bs_call_price(spot, strike, tte, mid) < option_price:
            low = mid
        else:
            high = mid
    value = 0.5 * (low + high)
    if value < MIN_SIGMA:
        return MIN_SIGMA
    if value > MAX_SIGMA:
        return MAX_SIGMA
    return value


@njit(cache=True)
def median_insert(values: np.ndarray, count: int, value: float) -> int:
    idx = count
    while idx > 0 and values[idx - 1] > value:
        values[idx] = values[idx - 1]
        idx -= 1
    values[idx] = value
    return count + 1


@njit(cache=True)
def median_value(values: np.ndarray, count: int) -> float:
    if count <= 0:
        return BASE_SIGMA
    mid = count // 2
    if count % 2 == 1:
        return values[mid]
    return 0.5 * (values[mid - 1] + values[mid])


@njit(cache=True)
def solve_quadratic_fit(xs: np.ndarray, ys: np.ndarray, count: int) -> tuple[float, float, float, bool]:
    if count < 3:
        return BASE_SIGMA, 0.0, 0.0, False

    s0 = float(count)
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    t0 = 0.0
    t1 = 0.0
    t2 = 0.0
    for i in range(count):
        x = xs[i]
        y = ys[i]
        x2 = x * x
        s1 += x
        s2 += x2
        s3 += x2 * x
        s4 += x2 * x2
        t0 += y
        t1 += y * x
        t2 += y * x2

    det = s0 * (s2 * s4 - s3 * s3) - s1 * (s1 * s4 - s3 * s2) + s2 * (s1 * s3 - s2 * s2)
    if abs(det) < 1e-14:
        return median_value(ys, count), 0.0, 0.0, False

    det_a = t0 * (s2 * s4 - s3 * s3) - s1 * (t1 * s4 - s3 * t2) + s2 * (t1 * s3 - s2 * t2)
    det_b = s0 * (t1 * s4 - s3 * t2) - t0 * (s1 * s4 - s3 * s2) + s2 * (s1 * t2 - t1 * s2)
    det_c = s0 * (s2 * t2 - t1 * s3) - s1 * (s1 * t2 - t1 * s2) + t0 * (s1 * s3 - s2 * s2)
    return det_a / det, det_b / det, det_c / det, True


@njit(cache=True)
def clip_sigma(value: float) -> float:
    if value < MIN_SIGMA:
        return MIN_SIGMA
    if value > MAX_SIGMA:
        return MAX_SIGMA
    return value


@njit(cache=True)
def sort_xy_inplace(xs: np.ndarray, ys: np.ndarray, count: int) -> None:
    for i in range(1, count):
        x_value = xs[i]
        y_value = ys[i]
        j = i - 1
        while j >= 0 and xs[j] > x_value:
            xs[j + 1] = xs[j]
            ys[j + 1] = ys[j]
            j -= 1
        xs[j + 1] = x_value
        ys[j + 1] = y_value


@njit(cache=True)
def sort_xy_idx_inplace(xs: np.ndarray, ys: np.ndarray, indices: np.ndarray, count: int) -> None:
    for i in range(1, count):
        x_value = xs[i]
        y_value = ys[i]
        idx_value = indices[i]
        j = i - 1
        while j >= 0 and xs[j] > x_value:
            xs[j + 1] = xs[j]
            ys[j + 1] = ys[j]
            indices[j + 1] = indices[j]
            j -= 1
        xs[j + 1] = x_value
        ys[j + 1] = y_value
        indices[j + 1] = idx_value


@njit(cache=True)
def poly_eval(coefs: np.ndarray, degree: int, x: float) -> float:
    value = 0.0
    power = 1.0
    for i in range(degree + 1):
        value += coefs[i] * power
        power *= x
    return value


@njit(cache=True)
def solve_poly_fit(xs: np.ndarray, ys: np.ndarray, count: int, requested_degree: int) -> tuple[np.ndarray, int, bool]:
    coefs = np.zeros(MAX_POLY_DEGREE + 1, dtype=np.float64)
    if count <= 0:
        coefs[0] = BASE_SIGMA
        return coefs, 0, False

    degree = requested_degree
    if degree > MAX_POLY_DEGREE:
        degree = MAX_POLY_DEGREE
    if degree > count - 1:
        degree = count - 1
    if degree <= 0:
        coefs[0] = median_value(ys, count)
        return coefs, 0, count > 0

    m = degree + 1
    normal = np.zeros((MAX_POLY_DEGREE + 1, MAX_POLY_DEGREE + 2), dtype=np.float64)
    sum_x = np.zeros(2 * MAX_POLY_DEGREE + 1, dtype=np.float64)
    sum_yx = np.zeros(MAX_POLY_DEGREE + 1, dtype=np.float64)

    for i in range(count):
        x = xs[i]
        y = ys[i]
        powers = np.empty(2 * MAX_POLY_DEGREE + 1, dtype=np.float64)
        powers[0] = 1.0
        for p in range(1, 2 * MAX_POLY_DEGREE + 1):
            powers[p] = powers[p - 1] * x
        for p in range(2 * degree + 1):
            sum_x[p] += powers[p]
        for p in range(degree + 1):
            sum_yx[p] += y * powers[p]

    for row in range(m):
        for col in range(m):
            normal[row, col] = sum_x[row + col]
        normal[row, m] = sum_yx[row]

    for col in range(m):
        pivot = col
        pivot_abs = abs(normal[col, col])
        for row in range(col + 1, m):
            value_abs = abs(normal[row, col])
            if value_abs > pivot_abs:
                pivot = row
                pivot_abs = value_abs
        if pivot_abs < 1e-12:
            coefs[0] = median_value(ys, count)
            return coefs, 0, False
        if pivot != col:
            for j in range(col, m + 1):
                tmp = normal[col, j]
                normal[col, j] = normal[pivot, j]
                normal[pivot, j] = tmp

        pivot_value = normal[col, col]
        for j in range(col, m + 1):
            normal[col, j] /= pivot_value
        for row in range(m):
            if row == col:
                continue
            factor = normal[row, col]
            if factor == 0.0:
                continue
            for j in range(col, m + 1):
                normal[row, j] -= factor * normal[col, j]

    for row in range(m):
        coefs[row] = normal[row, m]
    return coefs, degree, True


@njit(cache=True)
def pchip_edge_derivative(h0: float, h1: float, delta0: float, delta1: float) -> float:
    derivative = ((2.0 * h0 + h1) * delta0 - h0 * delta1) / (h0 + h1)
    if derivative * delta0 <= 0.0:
        return 0.0
    if delta0 * delta1 < 0.0 and abs(derivative) > abs(3.0 * delta0):
        return 3.0 * delta0
    return derivative


@njit(cache=True)
def pchip_eval_single(xs: np.ndarray, ys: np.ndarray, count: int, x: float) -> float:
    if count <= 0:
        return BASE_SIGMA
    if count == 1:
        return ys[0]
    if count == 2:
        x0 = xs[0]
        x1 = xs[1]
        if abs(x1 - x0) < 1e-12:
            return 0.5 * (ys[0] + ys[1])
        slope = (ys[1] - ys[0]) / (x1 - x0)
        return ys[0] + slope * (x - x0)

    h = np.empty(PAST_BIN_COUNT, dtype=np.float64)
    slopes = np.empty(PAST_BIN_COUNT, dtype=np.float64)
    derivatives = np.zeros(PAST_BIN_COUNT + 1, dtype=np.float64)
    for i in range(count - 1):
        h[i] = xs[i + 1] - xs[i]
        if abs(h[i]) < 1e-12:
            slopes[i] = 0.0
        else:
            slopes[i] = (ys[i + 1] - ys[i]) / h[i]

    derivatives[0] = pchip_edge_derivative(h[0], h[1], slopes[0], slopes[1])
    derivatives[count - 1] = pchip_edge_derivative(h[count - 2], h[count - 3], slopes[count - 2], slopes[count - 3])
    for i in range(1, count - 1):
        if slopes[i - 1] == 0.0 or slopes[i] == 0.0 or slopes[i - 1] * slopes[i] < 0.0:
            derivatives[i] = 0.0
        else:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            derivatives[i] = (w1 + w2) / (w1 / slopes[i - 1] + w2 / slopes[i])

    interval = count - 2
    if x <= xs[0]:
        interval = 0
    elif x >= xs[count - 1]:
        interval = count - 2
    else:
        for i in range(count - 1):
            if x <= xs[i + 1]:
                interval = i
                break

    h_interval = xs[interval + 1] - xs[interval]
    if abs(h_interval) < 1e-12:
        return ys[interval]
    s = (x - xs[interval]) / h_interval
    s2 = s * s
    s3 = s2 * s
    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2
    return (
        h00 * ys[interval]
        + h10 * h_interval * derivatives[interval]
        + h01 * ys[interval + 1]
        + h11 * h_interval * derivatives[interval + 1]
    )


@njit(cache=True)
def compute_surface_model(
    spot_mid: np.ndarray,
    option_mid: np.ndarray,
    strikes: np.ndarray,
    fit_indices: np.ndarray,
    model_kind: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tte = TTE_DAYS / 365.0
    sqrt_tte = math.sqrt(tte)
    n_strikes = strikes.shape[0]
    n_ticks = spot_mid.shape[0]
    fair = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    delta = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    sigma_path = np.zeros((n_strikes, n_ticks), dtype=np.float64)

    previous_flat = BASE_SIGMA
    previous_by_strike = np.empty(n_strikes, dtype=np.float64)
    for k in range(n_strikes):
        previous_by_strike[k] = BASE_SIGMA

    sorted_ivs = np.empty(fit_indices.shape[0], dtype=np.float64)
    xs = np.empty(fit_indices.shape[0], dtype=np.float64)
    ys = np.empty(fit_indices.shape[0], dtype=np.float64)

    for t in range(n_ticks):
        spot = spot_mid[t]
        count = 0
        sorted_count = 0
        for j in range(fit_indices.shape[0]):
            k = int(fit_indices[j])
            iv = implied_vol_call(spot, float(strikes[k]), tte, option_mid[k, t])
            if iv > 0.0 and math.isfinite(iv):
                sorted_count = median_insert(sorted_ivs, sorted_count, iv)
                xs[count] = math.log(float(strikes[k]) / spot) / sqrt_tte
                ys[count] = iv
                count += 1

        flat_raw = median_value(sorted_ivs, sorted_count)
        flat_sigma = VOL_ALPHA * flat_raw + (1.0 - VOL_ALPHA) * previous_flat
        if flat_sigma < MIN_SIGMA:
            flat_sigma = MIN_SIGMA
        elif flat_sigma > MAX_SIGMA:
            flat_sigma = MAX_SIGMA
        previous_flat = flat_sigma

        a, b, c, ok = solve_quadratic_fit(xs, ys, count)

        for k in range(n_strikes):
            if model_kind == 0 or not ok:
                sigma = flat_sigma
            else:
                x = math.log(float(strikes[k]) / spot) / sqrt_tte
                raw_sigma = a + b * x + c * x * x
                if raw_sigma < MIN_SIGMA:
                    raw_sigma = MIN_SIGMA
                elif raw_sigma > MAX_SIGMA:
                    raw_sigma = MAX_SIGMA
                sigma = VOL_ALPHA * raw_sigma + (1.0 - VOL_ALPHA) * previous_by_strike[k]
                if sigma < MIN_SIGMA:
                    sigma = MIN_SIGMA
                elif sigma > MAX_SIGMA:
                    sigma = MAX_SIGMA
                previous_by_strike[k] = sigma

            sigma_path[k, t] = sigma
            fair[k, t] = bs_call_price(spot, float(strikes[k]), tte, sigma)
            delta[k, t] = bs_delta(spot, float(strikes[k]), tte, sigma)

    return fair, delta, sigma_path


@njit(cache=True)
def compute_flexible_surface_model(
    spot_mid: np.ndarray,
    option_mid: np.ndarray,
    strikes: np.ndarray,
    model_kind: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tte = TTE_DAYS / 365.0
    sqrt_tte = math.sqrt(tte)
    n_strikes = strikes.shape[0]
    n_ticks = spot_mid.shape[0]
    fair = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    delta = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    sigma_path = np.zeros((n_strikes, n_ticks), dtype=np.float64)

    previous_by_strike = np.empty(n_strikes, dtype=np.float64)
    for k in range(n_strikes):
        previous_by_strike[k] = BASE_SIGMA

    all_x = np.empty(n_strikes, dtype=np.float64)
    all_y = np.empty(n_strikes, dtype=np.float64)
    all_idx = np.empty(n_strikes, dtype=np.int64)
    loo_x = np.empty(n_strikes, dtype=np.float64)
    loo_y = np.empty(n_strikes, dtype=np.float64)

    for t in range(n_ticks):
        spot = spot_mid[t]
        count = 0
        for k in range(n_strikes):
            iv = implied_vol_call(spot, float(strikes[k]), tte, option_mid[k, t])
            if iv > IV_FIT_MIN and math.isfinite(iv):
                all_x[count] = math.log(float(strikes[k]) / spot) / sqrt_tte
                all_y[count] = clip_sigma(iv)
                all_idx[count] = k
                count += 1
        sort_xy_idx_inplace(all_x, all_y, all_idx, count)

        all_coefs, all_degree, all_ok = solve_poly_fit(all_x, all_y, count, 2)

        for k in range(n_strikes):
            x_target = math.log(float(strikes[k]) / spot) / sqrt_tte
            raw_sigma = BASE_SIGMA
            ok = False

            if model_kind == 0:
                if all_ok:
                    raw_sigma = poly_eval(all_coefs, all_degree, x_target)
                    ok = True
            else:
                loo_count = 0
                for i in range(count):
                    if all_idx[i] != k:
                        loo_x[loo_count] = all_x[i]
                        loo_y[loo_count] = all_y[i]
                        loo_count += 1
                if loo_count < 3:
                    loo_count = count
                    for i in range(count):
                        loo_x[i] = all_x[i]
                        loo_y[i] = all_y[i]

                if model_kind == 1:
                    coefs, degree, poly_ok = solve_poly_fit(loo_x, loo_y, loo_count, 4)
                    if poly_ok:
                        raw_sigma = poly_eval(coefs, degree, x_target)
                        ok = True
                else:
                    if loo_count >= 3:
                        sort_xy_inplace(loo_x, loo_y, loo_count)
                        raw_sigma = pchip_eval_single(loo_x, loo_y, loo_count, x_target)
                        ok = True

            if not ok:
                raw_sigma = previous_by_strike[k]
            raw_sigma = clip_sigma(raw_sigma)
            sigma = VOL_ALPHA * raw_sigma + (1.0 - VOL_ALPHA) * previous_by_strike[k]
            sigma = clip_sigma(sigma)
            previous_by_strike[k] = sigma

            sigma_path[k, t] = sigma
            fair[k, t] = bs_call_price(spot, float(strikes[k]), tte, sigma)
            delta[k, t] = bs_delta(spot, float(strikes[k]), tte, sigma)

    return fair, delta, sigma_path


@njit(cache=True)
def compute_past_bin_surface_model(
    spot_mid: np.ndarray,
    option_mid: np.ndarray,
    strikes: np.ndarray,
    model_kind: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tte = TTE_DAYS / 365.0
    sqrt_tte = math.sqrt(tte)
    n_strikes = strikes.shape[0]
    n_ticks = spot_mid.shape[0]
    fair = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    delta = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    sigma_path = np.zeros((n_strikes, n_ticks), dtype=np.float64)

    previous_by_strike = np.empty(n_strikes, dtype=np.float64)
    for k in range(n_strikes):
        previous_by_strike[k] = BASE_SIGMA

    bin_count = np.zeros(PAST_BIN_COUNT, dtype=np.int64)
    bin_x = np.zeros(PAST_BIN_COUNT, dtype=np.float64)
    bin_y = np.zeros(PAST_BIN_COUNT, dtype=np.float64)
    fit_x = np.empty(PAST_BIN_COUNT, dtype=np.float64)
    fit_y = np.empty(PAST_BIN_COUNT, dtype=np.float64)
    width = (PAST_BIN_MAX_M - PAST_BIN_MIN_M) / float(PAST_BIN_COUNT)

    for t in range(n_ticks):
        spot = spot_mid[t]

        fit_count = 0
        for b in range(PAST_BIN_COUNT):
            if bin_count[b] > 0:
                fit_x[fit_count] = bin_x[b]
                fit_y[fit_count] = bin_y[b]
                fit_count += 1
        sort_xy_inplace(fit_x, fit_y, fit_count)

        coefs, degree, poly_ok = solve_poly_fit(fit_x, fit_y, fit_count, 4)
        for k in range(n_strikes):
            x_target = math.log(float(strikes[k]) / spot) / sqrt_tte
            raw_sigma = previous_by_strike[k]
            ok = False
            if fit_count >= 3:
                if model_kind == 0 and poly_ok:
                    raw_sigma = poly_eval(coefs, degree, x_target)
                    ok = True
                elif model_kind == 1:
                    raw_sigma = pchip_eval_single(fit_x, fit_y, fit_count, x_target)
                    ok = True
            if not ok:
                raw_sigma = previous_by_strike[k]
            raw_sigma = clip_sigma(raw_sigma)
            sigma = VOL_ALPHA * raw_sigma + (1.0 - VOL_ALPHA) * previous_by_strike[k]
            sigma = clip_sigma(sigma)
            previous_by_strike[k] = sigma

            sigma_path[k, t] = sigma
            fair[k, t] = bs_call_price(spot, float(strikes[k]), tte, sigma)
            delta[k, t] = bs_delta(spot, float(strikes[k]), tte, sigma)

        # Update after pricing the tick, so this model is past-only.
        for k in range(n_strikes):
            iv = implied_vol_call(spot, float(strikes[k]), tte, option_mid[k, t])
            if iv > IV_FIT_MIN and math.isfinite(iv):
                x_value = math.log(float(strikes[k]) / spot) / sqrt_tte
                raw_bin = int(math.floor((x_value - PAST_BIN_MIN_M) / width))
                if raw_bin < 0:
                    raw_bin = 0
                elif raw_bin >= PAST_BIN_COUNT:
                    raw_bin = PAST_BIN_COUNT - 1
                count = bin_count[raw_bin]
                bin_count[raw_bin] = count + 1
                bin_x[raw_bin] += (x_value - bin_x[raw_bin]) / float(count + 1)
                bin_y[raw_bin] += (clip_sigma(iv) - bin_y[raw_bin]) / float(count + 1)

    return fair, delta, sigma_path


@njit(cache=True)
def segmented_update_allowed(strike: float, update_mode: int) -> bool:
    if update_mode == 0:
        return strike >= CORE_MIN_STRIKE
    return strike >= CORE_MIN_STRIKE and strike <= CORE_MAX_STRIKE


@njit(cache=True)
def compute_segmented_pchip_surface_model(
    spot_mid: np.ndarray,
    option_mid: np.ndarray,
    strikes: np.ndarray,
    update_mode: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tte = TTE_DAYS / 365.0
    sqrt_tte = math.sqrt(tte)
    n_strikes = strikes.shape[0]
    n_ticks = spot_mid.shape[0]
    fair = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    delta = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    sigma_path = np.zeros((n_strikes, n_ticks), dtype=np.float64)

    previous_sigma = np.empty(n_strikes, dtype=np.float64)
    previous_time_value = np.zeros(n_strikes, dtype=np.float64)
    initial_spot = spot_mid[0]
    for k in range(n_strikes):
        strike = float(strikes[k])
        previous_sigma[k] = BASE_SIGMA
        if strike <= ITM_MAX_STRIKE:
            intrinsic = initial_spot - strike
            if intrinsic < 0.0:
                intrinsic = 0.0
            base_fair = bs_call_price(initial_spot, strike, tte, BASE_SIGMA)
            time_value = base_fair - intrinsic
            if time_value < 0.0:
                time_value = 0.0
            previous_time_value[k] = time_value

    bin_count = np.zeros(PAST_BIN_COUNT, dtype=np.int64)
    bin_x = np.zeros(PAST_BIN_COUNT, dtype=np.float64)
    bin_y = np.zeros(PAST_BIN_COUNT, dtype=np.float64)
    fit_x = np.empty(PAST_BIN_COUNT, dtype=np.float64)
    fit_y = np.empty(PAST_BIN_COUNT, dtype=np.float64)
    width = (PAST_BIN_MAX_M - PAST_BIN_MIN_M) / float(PAST_BIN_COUNT)

    for t in range(n_ticks):
        spot = spot_mid[t]

        fit_count = 0
        for b in range(PAST_BIN_COUNT):
            if bin_count[b] > 0:
                fit_x[fit_count] = bin_x[b]
                fit_y[fit_count] = bin_y[b]
                fit_count += 1
        sort_xy_inplace(fit_x, fit_y, fit_count)

        for k in range(n_strikes):
            strike = float(strikes[k])
            if strike <= ITM_MAX_STRIKE:
                intrinsic = spot - strike
                if intrinsic < 0.0:
                    intrinsic = 0.0
                fair[k, t] = intrinsic + previous_time_value[k]
                delta[k, t] = 1.0 if spot > strike else 0.0
                sigma_path[k, t] = previous_sigma[k]
            else:
                x_target = math.log(strike / spot) / sqrt_tte
                raw_sigma = previous_sigma[k]
                if fit_count >= 3:
                    raw_sigma = pchip_eval_single(fit_x, fit_y, fit_count, x_target)
                raw_sigma = clip_sigma(raw_sigma)
                sigma = VOL_ALPHA * raw_sigma + (1.0 - VOL_ALPHA) * previous_sigma[k]
                sigma = clip_sigma(sigma)
                previous_sigma[k] = sigma

                sigma_path[k, t] = sigma
                fair[k, t] = bs_call_price(spot, strike, tte, sigma)
                delta[k, t] = bs_delta(spot, strike, tte, sigma)

        # Update after pricing the tick, so both ITM anchors and vol bins are past-only.
        for k in range(n_strikes):
            strike = float(strikes[k])
            if strike <= ITM_MAX_STRIKE:
                intrinsic = spot - strike
                if intrinsic < 0.0:
                    intrinsic = 0.0
                time_value = option_mid[k, t] - intrinsic
                if math.isfinite(time_value):
                    if time_value < 0.0:
                        time_value = 0.0
                    previous_time_value[k] = (
                        TIME_VALUE_ALPHA * time_value
                        + (1.0 - TIME_VALUE_ALPHA) * previous_time_value[k]
                    )
                continue

            if not segmented_update_allowed(strike, update_mode):
                continue
            iv = implied_vol_call(spot, strike, tte, option_mid[k, t])
            if iv > IV_FIT_MIN and math.isfinite(iv):
                x_value = math.log(strike / spot) / sqrt_tte
                raw_bin = int(math.floor((x_value - PAST_BIN_MIN_M) / width))
                if raw_bin < 0:
                    raw_bin = 0
                elif raw_bin >= PAST_BIN_COUNT:
                    raw_bin = PAST_BIN_COUNT - 1
                count = bin_count[raw_bin]
                bin_count[raw_bin] = count + 1
                bin_x[raw_bin] += (x_value - bin_x[raw_bin]) / float(count + 1)
                bin_y[raw_bin] += (clip_sigma(iv) - bin_y[raw_bin]) / float(count + 1)

    return fair, delta, sigma_path


@njit(cache=True)
def compute_rolling_previous_iv(
    spot_mid: np.ndarray,
    option_mid: np.ndarray,
    strikes: np.ndarray,
) -> np.ndarray:
    tte = TTE_DAYS / 365.0
    n_strikes = strikes.shape[0]
    n_ticks = spot_mid.shape[0]
    rolling_prev = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    previous = np.empty(n_strikes, dtype=np.float64)
    for k in range(n_strikes):
        previous[k] = BASE_SIGMA

    for t in range(n_ticks):
        spot = spot_mid[t]
        for k in range(n_strikes):
            rolling_prev[k, t] = previous[k]
            iv = implied_vol_call(spot, float(strikes[k]), tte, option_mid[k, t])
            if iv > 0.0 and math.isfinite(iv):
                if iv < MIN_SIGMA:
                    iv = MIN_SIGMA
                elif iv > MAX_SIGMA:
                    iv = MAX_SIGMA
                previous[k] = ROLLING_IV_ALPHA * iv + (1.0 - ROLLING_IV_ALPHA) * previous[k]

    return rolling_prev


@njit(cache=True)
def price_from_sigma_path(
    spot_mid: np.ndarray,
    strikes: np.ndarray,
    sigma_path: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    tte = TTE_DAYS / 365.0
    n_strikes = strikes.shape[0]
    n_ticks = spot_mid.shape[0]
    fair = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    delta = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    for k in range(n_strikes):
        strike = float(strikes[k])
        for t in range(n_ticks):
            sigma = sigma_path[k, t]
            if sigma < MIN_SIGMA:
                sigma = MIN_SIGMA
            elif sigma > MAX_SIGMA:
                sigma = MAX_SIGMA
            fair[k, t] = bs_call_price(spot_mid[t], strike, tte, sigma)
            delta[k, t] = bs_delta(spot_mid[t], strike, tte, sigma)
    return fair, delta


def read_prices(day: int) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"prices_round_3_day_{day}.csv", sep=";")


def product_frame(prices: pd.DataFrame, product: str) -> pd.DataFrame:
    frame = prices.loc[prices["product"].eq(product)].copy()
    frame = frame[
        [
            "timestamp",
            "bid_price_1",
            "bid_volume_1",
            "ask_price_1",
            "ask_volume_1",
            "mid_price",
        ]
    ].sort_values("timestamp")
    return frame.reset_index(drop=True)


def load_day(day: int) -> dict:
    prices = read_prices(day)
    vel = product_frame(prices, "VELVETFRUIT_EXTRACT").rename(
        columns={
            "bid_price_1": "vel_bid",
            "bid_volume_1": "vel_bid_volume",
            "ask_price_1": "vel_ask",
            "ask_volume_1": "vel_ask_volume",
            "mid_price": "vel_mid",
        }
    )

    option_bid = np.zeros((len(STRIKES), len(vel)), dtype=np.float64)
    option_bid_volume = np.zeros((len(STRIKES), len(vel)), dtype=np.int64)
    option_ask = np.zeros((len(STRIKES), len(vel)), dtype=np.float64)
    option_ask_volume = np.zeros((len(STRIKES), len(vel)), dtype=np.int64)
    option_mid = np.zeros((len(STRIKES), len(vel)), dtype=np.float64)
    final_mid = np.zeros(len(STRIKES), dtype=np.float64)

    for i, product in enumerate(PRODUCTS):
        frame = product_frame(prices, product)
        option_bid[i] = frame["bid_price_1"].to_numpy(dtype=np.float64)
        option_bid_volume[i] = frame["bid_volume_1"].to_numpy(dtype=np.int64)
        option_ask[i] = frame["ask_price_1"].to_numpy(dtype=np.float64)
        option_ask_volume[i] = frame["ask_volume_1"].to_numpy(dtype=np.int64)
        option_mid[i] = frame["mid_price"].to_numpy(dtype=np.float64)
        final_mid[i] = float(frame["mid_price"].iat[-1])

    spot_mid = vel["vel_mid"].to_numpy(dtype=np.float64)
    models = {}
    fair, delta, sigma = compute_surface_model(spot_mid, option_mid, STRIKES, CORE_FIT_INDICES, 0)
    models["flat_core"] = {"fair": fair, "delta": delta, "sigma": sigma}
    fair, delta, sigma = compute_surface_model(spot_mid, option_mid, STRIKES, CORE_FIT_INDICES, 1)
    models["smile_eff"] = {"fair": fair, "delta": delta, "sigma": sigma}

    rolling_prev = compute_rolling_previous_iv(spot_mid, option_mid, STRIKES)
    blend_sigma = BLEND_SMILE_WEIGHT * sigma + (1.0 - BLEND_SMILE_WEIGHT) * rolling_prev
    fair, delta = price_from_sigma_path(spot_mid, STRIKES, blend_sigma)
    models["blend_eff_roll"] = {"fair": fair, "delta": delta, "sigma": blend_sigma}

    fair, delta, sigma = compute_flexible_surface_model(spot_mid, option_mid, STRIKES, 0)
    models["quad_all"] = {"fair": fair, "delta": delta, "sigma": sigma}

    fair, delta, sigma = compute_flexible_surface_model(spot_mid, option_mid, STRIKES, 1)
    models["poly4_loo"] = {"fair": fair, "delta": delta, "sigma": sigma}

    fair, delta, sigma = compute_flexible_surface_model(spot_mid, option_mid, STRIKES, 2)
    models["pchip_loo"] = {"fair": fair, "delta": delta, "sigma": sigma}
    blend_sigma = BLEND_SMILE_WEIGHT * sigma + (1.0 - BLEND_SMILE_WEIGHT) * rolling_prev
    fair, delta = price_from_sigma_path(spot_mid, STRIKES, blend_sigma)
    models["blend_pchip_loo_roll"] = {"fair": fair, "delta": delta, "sigma": blend_sigma}

    fair, delta, sigma = compute_past_bin_surface_model(spot_mid, option_mid, STRIKES, 0)
    models["past_poly4_bins"] = {"fair": fair, "delta": delta, "sigma": sigma}

    fair, delta, sigma = compute_past_bin_surface_model(spot_mid, option_mid, STRIKES, 1)
    models["past_pchip_bins"] = {"fair": fair, "delta": delta, "sigma": sigma}

    fair, delta, sigma = compute_segmented_pchip_surface_model(spot_mid, option_mid, STRIKES, 0)
    models["seg_no_itm_pchip"] = {"fair": fair, "delta": delta, "sigma": sigma}

    fair, delta, sigma = compute_segmented_pchip_surface_model(spot_mid, option_mid, STRIKES, 1)
    models["seg_core_pchip"] = {"fair": fair, "delta": delta, "sigma": sigma}

    return {
        "models": models,
        "vel_bid": vel["vel_bid"].to_numpy(dtype=np.float64),
        "vel_bid_volume": vel["vel_bid_volume"].to_numpy(dtype=np.int64),
        "vel_ask": vel["vel_ask"].to_numpy(dtype=np.float64),
        "vel_ask_volume": vel["vel_ask_volume"].to_numpy(dtype=np.int64),
        "final_vel_mid": float(vel["vel_mid"].iat[-1]),
        "bid": option_bid,
        "bid_volume": option_bid_volume,
        "ask": option_ask,
        "ask_volume": option_ask_volume,
        "mid": option_mid,
        "final_mid": final_mid,
    }


def default_butterflies(all_butterflies: bool) -> list[tuple[int, int, int]]:
    if all_butterflies:
        return list(combinations(range(len(STRIKES)), 3))

    triples = set()
    for i in range(len(STRIKES) - 2):
        triples.add((i, i + 1, i + 2))
    strike_to_idx = {int(strike): idx for idx, strike in enumerate(STRIKES)}
    for low, mid, high in (
        (5000, 5200, 5400),
        (5100, 5300, 5500),
        (5200, 5400, 6000),
        (5300, 5500, 6500),
        (5000, 5250, 5500),  # skipped because 5250 is absent
    ):
        if low in strike_to_idx and mid in strike_to_idx and high in strike_to_idx:
            triples.add((strike_to_idx[low], strike_to_idx[mid], strike_to_idx[high]))
    return sorted(triples)


def build_variants(all_butterflies: bool, wide_grid: bool, models: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    if wide_grid:
        active_limits = (80, 120, 160, 240, 300)
        sizes = (3, 5, 8, 13, 21)
        edges = (1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0)
        hedge_deadbands = (6.0, 12.0, 24.0)
    else:
        active_limits = (160, 300)
        sizes = (5, 13, 21)
        edges = (1.0, 3.0, 5.0, 8.0, 13.0)
        hedge_deadbands = (6.0, 12.0)

    for model in models:
        for k, strike in enumerate(STRIKES):
            if strike in (4000, 6500):
                continue
            for side in ("long", "short"):
                for active_limit in active_limits:
                    for size in sizes:
                        for edge in edges:
                            for hedge_deadband in hedge_deadbands:
                                rows.append(
                                    {
                                        "family": "single",
                                        "model": model,
                                        "low_idx": k,
                                        "mid_idx": -1,
                                        "high_idx": -1,
                                        "low_strike": int(strike),
                                        "mid_strike": -1,
                                        "high_strike": -1,
                                        "side": side,
                                        "ACTIVE_VOUCHER_LIMIT": active_limit,
                                        "ORDER_SIZE": size,
                                        "EDGE": edge,
                                        "HEDGE_DEADBAND": hedge_deadband,
                                    }
                                )

        for low, high in combinations(range(len(STRIKES)), 2):
            if STRIKES[low] == 4000:
                continue
            for side in ("long", "short"):
                for active_limit in active_limits:
                    for size in sizes:
                        for edge in edges:
                            for hedge_deadband in hedge_deadbands:
                                rows.append(
                                    {
                                        "family": "vertical",
                                        "model": model,
                                        "low_idx": low,
                                        "mid_idx": -1,
                                        "high_idx": high,
                                        "low_strike": int(STRIKES[low]),
                                        "mid_strike": -1,
                                        "high_strike": int(STRIKES[high]),
                                        "side": side,
                                        "ACTIVE_VOUCHER_LIMIT": active_limit,
                                        "ORDER_SIZE": size,
                                        "EDGE": edge,
                                        "HEDGE_DEADBAND": hedge_deadband,
                                    }
                                )

        for low, mid, high in default_butterflies(all_butterflies):
            if STRIKES[low] == 4000:
                continue
            for side in ("long", "short"):
                for active_limit in active_limits:
                    for size in sizes:
                        for edge in edges:
                            for hedge_deadband in hedge_deadbands:
                                rows.append(
                                    {
                                        "family": "butterfly",
                                        "model": model,
                                        "low_idx": low,
                                        "mid_idx": mid,
                                        "high_idx": high,
                                        "low_strike": int(STRIKES[low]),
                                        "mid_strike": int(STRIKES[mid]),
                                        "high_strike": int(STRIKES[high]),
                                        "side": side,
                                        "ACTIVE_VOUCHER_LIMIT": active_limit,
                                        "ORDER_SIZE": size,
                                        "EDGE": edge,
                                        "HEDGE_DEADBAND": hedge_deadband,
                                    }
                                )

    return pd.DataFrame(rows)


@njit(cache=True, parallel=True)
def simulate_variant_grid(
    fair_models: np.ndarray,
    delta_models: np.ndarray,
    option_bid: np.ndarray,
    option_bid_volume: np.ndarray,
    option_ask: np.ndarray,
    option_ask_volume: np.ndarray,
    final_mid: np.ndarray,
    vel_bid: np.ndarray,
    vel_bid_volume: np.ndarray,
    vel_ask: np.ndarray,
    vel_ask_volume: np.ndarray,
    final_vel_mid: float,
    family_codes: np.ndarray,
    model_codes: np.ndarray,
    low_indices: np.ndarray,
    mid_indices: np.ndarray,
    high_indices: np.ndarray,
    side_codes: np.ndarray,
    active_limits: np.ndarray,
    order_sizes: np.ndarray,
    edges: np.ndarray,
    hedge_deadbands: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_variants = family_codes.shape[0]
    n_strikes = option_bid.shape[0]
    n_ticks = option_bid.shape[1]
    equities = np.zeros(n_variants, dtype=np.float64)
    fills = np.zeros(n_variants, dtype=np.int64)

    for v in prange(n_variants):
        model = int(model_codes[v])
        family = int(family_codes[v])
        low = int(low_indices[v])
        mid = int(mid_indices[v])
        high = int(high_indices[v])
        is_short = int(side_codes[v]) == 1
        active_limit = int(active_limits[v])
        order_size = int(order_sizes[v])
        edge_threshold = float(edges[v])
        hedge_deadband = float(hedge_deadbands[v])

        positions = np.zeros(n_strikes, dtype=np.int64)
        pos_vel = 0
        cash = 0.0
        fill_count = 0

        for t in range(n_ticks):
            if family == 0:
                if not is_short:
                    raw_edge = fair_models[model, low, t] - option_ask[low, t]
                    if raw_edge >= edge_threshold:
                        qty = order_size
                        cap = active_limit - positions[low]
                        if cap < qty:
                            qty = cap
                        volume = int(option_ask_volume[low, t])
                        if volume < qty:
                            qty = volume
                        if qty > 0:
                            positions[low] += qty
                            cash -= qty * option_ask[low, t]
                            fill_count += 1
                else:
                    raw_edge = option_bid[low, t] - fair_models[model, low, t]
                    if raw_edge >= edge_threshold:
                        qty = order_size
                        cap = active_limit + positions[low]
                        if cap < qty:
                            qty = cap
                        volume = int(option_bid_volume[low, t])
                        if volume < qty:
                            qty = volume
                        if qty > 0:
                            positions[low] -= qty
                            cash += qty * option_bid[low, t]
                            fill_count += 1

            elif family == 1:
                fair_spread = fair_models[model, low, t] - fair_models[model, high, t]
                if not is_short:
                    raw_edge = fair_spread - (option_ask[low, t] - option_bid[high, t])
                    if raw_edge >= edge_threshold:
                        qty = order_size
                        cap = active_limit - positions[low]
                        if cap < qty:
                            qty = cap
                        cap = active_limit + positions[high]
                        if cap < qty:
                            qty = cap
                        volume = int(option_ask_volume[low, t])
                        if volume < qty:
                            qty = volume
                        volume = int(option_bid_volume[high, t])
                        if volume < qty:
                            qty = volume
                        if qty > 0:
                            positions[low] += qty
                            positions[high] -= qty
                            cash -= qty * option_ask[low, t]
                            cash += qty * option_bid[high, t]
                            fill_count += 2
                else:
                    raw_edge = option_bid[low, t] - option_ask[high, t] - fair_spread
                    if raw_edge >= edge_threshold:
                        qty = order_size
                        cap = active_limit + positions[low]
                        if cap < qty:
                            qty = cap
                        cap = active_limit - positions[high]
                        if cap < qty:
                            qty = cap
                        volume = int(option_bid_volume[low, t])
                        if volume < qty:
                            qty = volume
                        volume = int(option_ask_volume[high, t])
                        if volume < qty:
                            qty = volume
                        if qty > 0:
                            positions[low] -= qty
                            positions[high] += qty
                            cash += qty * option_bid[low, t]
                            cash -= qty * option_ask[high, t]
                            fill_count += 2

            else:
                fair_fly = (
                    fair_models[model, low, t]
                    - 2.0 * fair_models[model, mid, t]
                    + fair_models[model, high, t]
                )
                if not is_short:
                    market_cost = option_ask[low, t] - 2.0 * option_bid[mid, t] + option_ask[high, t]
                    raw_edge = fair_fly - market_cost
                    if raw_edge >= edge_threshold:
                        qty = order_size
                        cap = active_limit - positions[low]
                        if cap < qty:
                            qty = cap
                        cap = (active_limit + positions[mid]) // 2
                        if cap < qty:
                            qty = cap
                        cap = active_limit - positions[high]
                        if cap < qty:
                            qty = cap
                        volume = int(option_ask_volume[low, t])
                        if volume < qty:
                            qty = volume
                        volume = int(option_bid_volume[mid, t]) // 2
                        if volume < qty:
                            qty = volume
                        volume = int(option_ask_volume[high, t])
                        if volume < qty:
                            qty = volume
                        if qty > 0:
                            positions[low] += qty
                            positions[mid] -= 2 * qty
                            positions[high] += qty
                            cash -= qty * option_ask[low, t]
                            cash += 2.0 * qty * option_bid[mid, t]
                            cash -= qty * option_ask[high, t]
                            fill_count += 3
                else:
                    market_value = option_bid[low, t] - 2.0 * option_ask[mid, t] + option_bid[high, t]
                    raw_edge = market_value - fair_fly
                    if raw_edge >= edge_threshold:
                        qty = order_size
                        cap = active_limit + positions[low]
                        if cap < qty:
                            qty = cap
                        cap = (active_limit - positions[mid]) // 2
                        if cap < qty:
                            qty = cap
                        cap = active_limit + positions[high]
                        if cap < qty:
                            qty = cap
                        volume = int(option_bid_volume[low, t])
                        if volume < qty:
                            qty = volume
                        volume = int(option_ask_volume[mid, t]) // 2
                        if volume < qty:
                            qty = volume
                        volume = int(option_bid_volume[high, t])
                        if volume < qty:
                            qty = volume
                        if qty > 0:
                            positions[low] -= qty
                            positions[mid] += 2 * qty
                            positions[high] -= qty
                            cash += qty * option_bid[low, t]
                            cash -= 2.0 * qty * option_ask[mid, t]
                            cash += qty * option_bid[high, t]
                            fill_count += 3

            option_delta = 0.0
            for k in range(n_strikes):
                if positions[k] != 0:
                    option_delta += positions[k] * delta_models[model, k, t]

            raw_target = -option_delta
            if raw_target >= 0.0:
                target_vel = int(math.floor(raw_target + 0.5))
            else:
                target_vel = int(math.ceil(raw_target - 0.5))
            if target_vel > ACTIVE_UNDERLYING_LIMIT:
                target_vel = ACTIVE_UNDERLYING_LIMIT
            elif target_vel < -ACTIVE_UNDERLYING_LIMIT:
                target_vel = -ACTIVE_UNDERLYING_LIMIT

            hedge_gap = target_vel - pos_vel
            if hedge_gap >= hedge_deadband:
                qty = HEDGE_ORDER_SIZE
                if hedge_gap < qty:
                    qty = hedge_gap
                volume = int(vel_ask_volume[t])
                if volume < qty:
                    qty = volume
                cap = 200 - pos_vel
                if cap < qty:
                    qty = cap
                if qty > 0:
                    pos_vel += qty
                    cash -= qty * vel_ask[t]
                    fill_count += 1
            elif hedge_gap <= -hedge_deadband:
                qty = HEDGE_ORDER_SIZE
                if -hedge_gap < qty:
                    qty = -hedge_gap
                volume = int(vel_bid_volume[t])
                if volume < qty:
                    qty = volume
                cap = 200 + pos_vel
                if cap < qty:
                    qty = cap
                if qty > 0:
                    pos_vel -= qty
                    cash += qty * vel_bid[t]
                    fill_count += 1

        equity = cash + pos_vel * final_vel_mid
        for k in range(n_strikes):
            if positions[k] != 0:
                equity += positions[k] * final_mid[k]
        equities[v] = equity
        fills[v] = fill_count

    return equities, fills


def apply_delta_hedge(
    option_delta: np.ndarray,
    pos_vel: np.ndarray,
    cash: np.ndarray,
    fills: np.ndarray,
    day_data: dict,
    t: int,
    hedge_deadbands: np.ndarray,
) -> None:
    target = np.rint(-option_delta).astype(np.int64)
    target = np.clip(target, -ACTIVE_UNDERLYING_LIMIT, ACTIVE_UNDERLYING_LIMIT)
    hedge_gap = target - pos_vel

    buy_mask = hedge_gap >= hedge_deadbands
    if np.any(buy_mask):
        qty = np.minimum(HEDGE_ORDER_SIZE, hedge_gap)
        qty = np.minimum(qty, int(day_data["vel_ask_volume"][t]))
        qty = np.minimum(qty, 200 - pos_vel)
        qty = np.where(buy_mask, np.maximum(0, qty), 0)
        pos_vel += qty
        cash -= qty * float(day_data["vel_ask"][t])
        fills += np.where(qty > 0, 1, 0)

    sell_mask = hedge_gap <= -hedge_deadbands
    if np.any(sell_mask):
        qty = np.minimum(HEDGE_ORDER_SIZE, -hedge_gap)
        qty = np.minimum(qty, int(day_data["vel_bid_volume"][t]))
        qty = np.minimum(qty, 200 + pos_vel)
        qty = np.where(sell_mask, np.maximum(0, qty), 0)
        pos_vel -= qty
        cash += qty * float(day_data["vel_bid"][t])
        fills += np.where(qty > 0, 1, 0)


def simulate_single_group(day_data: dict, group: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n = len(group)
    model = group["model"].iat[0]
    k = int(group["low_idx"].iat[0])
    is_long = group["side"].iat[0] == "long"

    fair = day_data["models"][model]["fair"]
    delta = day_data["models"][model]["delta"]
    active_limits = group["ACTIVE_VOUCHER_LIMIT"].to_numpy(dtype=np.int64)
    order_sizes = group["ORDER_SIZE"].to_numpy(dtype=np.int64)
    edges = group["EDGE"].to_numpy(dtype=np.float64)
    hedge_deadbands = group["HEDGE_DEADBAND"].to_numpy(dtype=np.float64)

    pos = np.zeros(n, dtype=np.int64)
    pos_vel = np.zeros(n, dtype=np.int64)
    cash = np.zeros(n, dtype=np.float64)
    fills = np.zeros(n, dtype=np.int64)

    for t in range(day_data["bid"].shape[1]):
        if is_long:
            raw_edge = fair[k, t] - day_data["ask"][k, t]
            qty = np.minimum(order_sizes, np.maximum(0, active_limits - pos))
            qty = np.minimum(qty, int(day_data["ask_volume"][k, t]))
            qty = np.where(raw_edge >= edges, qty, 0)
            if np.any(qty > 0):
                pos += qty
                cash -= qty * float(day_data["ask"][k, t])
                fills += np.where(qty > 0, 1, 0)
        else:
            raw_edge = day_data["bid"][k, t] - fair[k, t]
            qty = np.minimum(order_sizes, np.maximum(0, active_limits + pos))
            qty = np.minimum(qty, int(day_data["bid_volume"][k, t]))
            qty = np.where(raw_edge >= edges, qty, 0)
            if np.any(qty > 0):
                pos -= qty
                cash += qty * float(day_data["bid"][k, t])
                fills += np.where(qty > 0, 1, 0)

        option_delta = pos * float(delta[k, t])
        apply_delta_hedge(option_delta, pos_vel, cash, fills, day_data, t, hedge_deadbands)

    equity = cash + pos * float(day_data["final_mid"][k]) + pos_vel * float(day_data["final_vel_mid"])
    return equity, fills


def simulate_vertical_group(day_data: dict, group: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n = len(group)
    model = group["model"].iat[0]
    low = int(group["low_idx"].iat[0])
    high = int(group["high_idx"].iat[0])
    is_long = group["side"].iat[0] == "long"

    fair = day_data["models"][model]["fair"]
    delta = day_data["models"][model]["delta"]
    active_limits = group["ACTIVE_VOUCHER_LIMIT"].to_numpy(dtype=np.int64)
    order_sizes = group["ORDER_SIZE"].to_numpy(dtype=np.int64)
    edges = group["EDGE"].to_numpy(dtype=np.float64)
    hedge_deadbands = group["HEDGE_DEADBAND"].to_numpy(dtype=np.float64)

    pos_low = np.zeros(n, dtype=np.int64)
    pos_high = np.zeros(n, dtype=np.int64)
    pos_vel = np.zeros(n, dtype=np.int64)
    cash = np.zeros(n, dtype=np.float64)
    fills = np.zeros(n, dtype=np.int64)

    for t in range(day_data["bid"].shape[1]):
        fair_spread = fair[low, t] - fair[high, t]
        if is_long:
            raw_edge = fair_spread - (day_data["ask"][low, t] - day_data["bid"][high, t])
            qty = np.minimum(order_sizes, np.maximum(0, active_limits - pos_low))
            qty = np.minimum(qty, np.maximum(0, active_limits + pos_high))
            qty = np.minimum(qty, int(day_data["ask_volume"][low, t]))
            qty = np.minimum(qty, int(day_data["bid_volume"][high, t]))
            qty = np.where(raw_edge >= edges, qty, 0)
            if np.any(qty > 0):
                pos_low += qty
                pos_high -= qty
                cash -= qty * float(day_data["ask"][low, t])
                cash += qty * float(day_data["bid"][high, t])
                fills += np.where(qty > 0, 2, 0)
        else:
            raw_edge = day_data["bid"][low, t] - day_data["ask"][high, t] - fair_spread
            qty = np.minimum(order_sizes, np.maximum(0, active_limits + pos_low))
            qty = np.minimum(qty, np.maximum(0, active_limits - pos_high))
            qty = np.minimum(qty, int(day_data["bid_volume"][low, t]))
            qty = np.minimum(qty, int(day_data["ask_volume"][high, t]))
            qty = np.where(raw_edge >= edges, qty, 0)
            if np.any(qty > 0):
                pos_low -= qty
                pos_high += qty
                cash += qty * float(day_data["bid"][low, t])
                cash -= qty * float(day_data["ask"][high, t])
                fills += np.where(qty > 0, 2, 0)

        option_delta = pos_low * float(delta[low, t]) + pos_high * float(delta[high, t])
        apply_delta_hedge(option_delta, pos_vel, cash, fills, day_data, t, hedge_deadbands)

    equity = (
        cash
        + pos_low * float(day_data["final_mid"][low])
        + pos_high * float(day_data["final_mid"][high])
        + pos_vel * float(day_data["final_vel_mid"])
    )
    return equity, fills


def simulate_butterfly_group(day_data: dict, group: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n = len(group)
    model = group["model"].iat[0]
    low = int(group["low_idx"].iat[0])
    mid = int(group["mid_idx"].iat[0])
    high = int(group["high_idx"].iat[0])
    is_long = group["side"].iat[0] == "long"

    fair = day_data["models"][model]["fair"]
    delta = day_data["models"][model]["delta"]
    active_limits = group["ACTIVE_VOUCHER_LIMIT"].to_numpy(dtype=np.int64)
    order_sizes = group["ORDER_SIZE"].to_numpy(dtype=np.int64)
    edges = group["EDGE"].to_numpy(dtype=np.float64)
    hedge_deadbands = group["HEDGE_DEADBAND"].to_numpy(dtype=np.float64)

    pos_low = np.zeros(n, dtype=np.int64)
    pos_mid = np.zeros(n, dtype=np.int64)
    pos_high = np.zeros(n, dtype=np.int64)
    pos_vel = np.zeros(n, dtype=np.int64)
    cash = np.zeros(n, dtype=np.float64)
    fills = np.zeros(n, dtype=np.int64)

    for t in range(day_data["bid"].shape[1]):
        fair_fly = fair[low, t] - 2.0 * fair[mid, t] + fair[high, t]
        if is_long:
            market_cost = day_data["ask"][low, t] - 2.0 * day_data["bid"][mid, t] + day_data["ask"][high, t]
            raw_edge = fair_fly - market_cost
            qty = np.minimum(order_sizes, np.maximum(0, active_limits - pos_low))
            qty = np.minimum(qty, np.maximum(0, (active_limits + pos_mid) // 2))
            qty = np.minimum(qty, np.maximum(0, active_limits - pos_high))
            qty = np.minimum(qty, int(day_data["ask_volume"][low, t]))
            qty = np.minimum(qty, int(day_data["bid_volume"][mid, t]) // 2)
            qty = np.minimum(qty, int(day_data["ask_volume"][high, t]))
            qty = np.where(raw_edge >= edges, qty, 0)
            if np.any(qty > 0):
                pos_low += qty
                pos_mid -= 2 * qty
                pos_high += qty
                cash -= qty * float(day_data["ask"][low, t])
                cash += 2.0 * qty * float(day_data["bid"][mid, t])
                cash -= qty * float(day_data["ask"][high, t])
                fills += np.where(qty > 0, 3, 0)
        else:
            market_value = day_data["bid"][low, t] - 2.0 * day_data["ask"][mid, t] + day_data["bid"][high, t]
            raw_edge = market_value - fair_fly
            qty = np.minimum(order_sizes, np.maximum(0, active_limits + pos_low))
            qty = np.minimum(qty, np.maximum(0, (active_limits - pos_mid) // 2))
            qty = np.minimum(qty, np.maximum(0, active_limits + pos_high))
            qty = np.minimum(qty, int(day_data["bid_volume"][low, t]))
            qty = np.minimum(qty, int(day_data["ask_volume"][mid, t]) // 2)
            qty = np.minimum(qty, int(day_data["bid_volume"][high, t]))
            qty = np.where(raw_edge >= edges, qty, 0)
            if np.any(qty > 0):
                pos_low -= qty
                pos_mid += 2 * qty
                pos_high -= qty
                cash += qty * float(day_data["bid"][low, t])
                cash -= 2.0 * qty * float(day_data["ask"][mid, t])
                cash += qty * float(day_data["bid"][high, t])
                fills += np.where(qty > 0, 3, 0)

        option_delta = (
            pos_low * float(delta[low, t])
            + pos_mid * float(delta[mid, t])
            + pos_high * float(delta[high, t])
        )
        apply_delta_hedge(option_delta, pos_vel, cash, fills, day_data, t, hedge_deadbands)

    equity = (
        cash
        + pos_low * float(day_data["final_mid"][low])
        + pos_mid * float(day_data["final_mid"][mid])
        + pos_high * float(day_data["final_mid"][high])
        + pos_vel * float(day_data["final_vel_mid"])
    )
    return equity, fills


def simulate_day(day_data: dict, variants: pd.DataFrame, models: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    family_codes = variants["family"].map({"single": 0, "vertical": 1, "butterfly": 2}).to_numpy(dtype=np.int64)
    model_codes = variants["model"].map({name: idx for idx, name in enumerate(models)}).to_numpy(dtype=np.int64)
    fair_models = np.ascontiguousarray(
        np.stack([day_data["models"][name]["fair"] for name in models]).astype(np.float64)
    )
    delta_models = np.ascontiguousarray(
        np.stack([day_data["models"][name]["delta"] for name in models]).astype(np.float64)
    )
    return simulate_variant_grid(
        fair_models,
        delta_models,
        np.ascontiguousarray(day_data["bid"].astype(np.float64)),
        np.ascontiguousarray(day_data["bid_volume"].astype(np.int64)),
        np.ascontiguousarray(day_data["ask"].astype(np.float64)),
        np.ascontiguousarray(day_data["ask_volume"].astype(np.int64)),
        np.ascontiguousarray(day_data["final_mid"].astype(np.float64)),
        np.ascontiguousarray(day_data["vel_bid"].astype(np.float64)),
        np.ascontiguousarray(day_data["vel_bid_volume"].astype(np.int64)),
        np.ascontiguousarray(day_data["vel_ask"].astype(np.float64)),
        np.ascontiguousarray(day_data["vel_ask_volume"].astype(np.int64)),
        float(day_data["final_vel_mid"]),
        np.ascontiguousarray(family_codes),
        np.ascontiguousarray(model_codes),
        np.ascontiguousarray(variants["low_idx"].to_numpy(dtype=np.int64)),
        np.ascontiguousarray(variants["mid_idx"].to_numpy(dtype=np.int64)),
        np.ascontiguousarray(variants["high_idx"].to_numpy(dtype=np.int64)),
        np.ascontiguousarray(variants["side"].map({"long": 0, "short": 1}).to_numpy(dtype=np.int64)),
        np.ascontiguousarray(variants["ACTIVE_VOUCHER_LIMIT"].to_numpy(dtype=np.int64)),
        np.ascontiguousarray(variants["ORDER_SIZE"].to_numpy(dtype=np.int64)),
        np.ascontiguousarray(variants["EDGE"].to_numpy(dtype=np.float64)),
        np.ascontiguousarray(variants["HEDGE_DEADBAND"].to_numpy(dtype=np.float64)),
    )


def main() -> None:
    args = parse_args()
    if int(args.threads) > 0:
        set_num_threads(int(args.threads))

    if args.models is None:
        selected_models = MODEL_NAMES
    else:
        unknown = sorted(set(args.models) - set(MODEL_NAMES))
        if unknown:
            raise ValueError(f"Unknown model(s): {unknown}. Available: {MODEL_NAMES}")
        selected_models = tuple(dict.fromkeys(args.models))

    started = time.perf_counter()
    variants = build_variants(
        all_butterflies=bool(args.all_butterflies),
        wide_grid=bool(args.wide_grid),
        models=selected_models,
    )
    results = variants.copy()
    total_equity = np.zeros(len(variants), dtype=np.float64)
    total_fills = np.zeros(len(variants), dtype=np.int64)

    print(f"Variants: {len(variants)}", flush=True)
    print(f"Models: {selected_models}", flush=True)
    print(f"Numba replay threads: {get_num_threads()}", flush=True)
    for day in (0, 1, 2):
        day_start = time.perf_counter()
        day_data = load_day(day)
        equity, fills = simulate_day(day_data, variants, selected_models)
        results[f"day{day}_equity"] = equity
        results[f"day{day}_fills"] = fills
        total_equity += equity
        total_fills += fills
        print(f"day {day}: {time.perf_counter() - day_start:.2f}s", flush=True)

    day_cols = [f"day{day}_equity" for day in (0, 1, 2)]
    results["total_equity"] = total_equity
    results["mean_equity"] = total_equity / 3.0
    results["min_day_equity"] = results[day_cols].min(axis=1)
    results["total_fills"] = total_fills
    results = results.sort_values(
        ["total_equity", "min_day_equity", "total_fills"],
        ascending=[False, False, True],
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)

    elapsed = time.perf_counter() - started
    print(f"Wrote: {args.out}", flush=True)
    print(f"Elapsed: {elapsed:.2f}s ({elapsed / max(len(variants), 1):.5f}s/variant)", flush=True)
    print(results.head(int(args.top)).to_string(index=False), flush=True)
    print("\nBest by family:", flush=True)
    print(results.groupby("family", sort=False).head(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
