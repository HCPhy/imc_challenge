#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import get_num_threads, njit, prange, set_num_threads


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "rounds" / "ROUND_3"
DEFAULT_OUT = ROOT / "outputs" / "velv_6000_wing_spread" / "summary.csv"

STRIKES = np.array([5000, 5100, 5200, 5300, 5500, 6000], dtype=np.int64)
FIT_INDICES = np.array([0, 1, 2, 3, 4], dtype=np.int64)
LOW_CHOICES = np.array([1, 4], dtype=np.int64)  # 5100, 5500
HIGH_INDEX = 5  # 6000

PRODUCTS = tuple(f"VEV_{int(strike)}" for strike in STRIKES)
FIT_MODE_NAMES = ("quad", "pchip")
RV_WINDOWS = np.array([100, 500, 2000], dtype=np.int64)
ANNUAL_STEPS = 365.0 * 10000.0
BASE_SIGMA = 0.235
MIN_SIGMA = 0.12
MAX_SIGMA = 0.60
ACTIVE_UNDERLYING_LIMIT = 185
HEDGE_ORDER_SIZE = 30

DAY_TO_TTE = {
    0: 8.0,
    1: 7.0,
    2: 6.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep a 6000-wing spread strategy that trades core-vs-wing IV mispricing "
            "using a long call spread with RV and IV-surface gates."
        )
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument(
        "--days",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="Historical days to include. Default: 0 1 2",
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
def clip_sigma(value: float) -> float:
    if value < MIN_SIGMA:
        return MIN_SIGMA
    if value > MAX_SIGMA:
        return MAX_SIGMA
    return value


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
        return BASE_SIGMA, 0.0, 0.0, False

    det_a = t0 * (s2 * s4 - s3 * s3) - s1 * (t1 * s4 - s3 * t2) + s2 * (t1 * s3 - s2 * t2)
    det_b = s0 * (t1 * s4 - s3 * t2) - t0 * (s1 * s4 - s3 * s2) + s2 * (s1 * t2 - t1 * s2)
    det_c = s0 * (s2 * t2 - t1 * s3) - s1 * (s1 * t2 - t1 * s2) + t0 * (s1 * s3 - s2 * s2)
    return det_a / det, det_b / det, det_c / det, True


@njit(cache=True)
def pchip_edge_derivative(h0: float, h1: float, delta0: float, delta1: float) -> float:
    derivative = ((2.0 * h0 + h1) * delta0 - h0 * delta1) / (h0 + h1)
    if derivative * delta0 <= 0.0:
        return 0.0
    if delta0 * delta1 < 0.0 and abs(derivative) > abs(3.0 * delta0):
        return 3.0 * delta0
    return derivative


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
def pchip_eval_single(xs: np.ndarray, ys: np.ndarray, count: int, x_value: float) -> float:
    if count <= 0:
        return BASE_SIGMA
    if count == 1:
        return ys[0]
    if count == 2:
        x0 = xs[0]
        x1 = xs[1]
        y0 = ys[0]
        y1 = ys[1]
        if abs(x1 - x0) < 1e-12:
            return 0.5 * (y0 + y1)
        slope = (y1 - y0) / (x1 - x0)
        return y0 + slope * (x_value - x0)

    h = np.zeros(count - 1, dtype=np.float64)
    slopes = np.zeros(count - 1, dtype=np.float64)
    for i in range(count - 1):
        h[i] = xs[i + 1] - xs[i]
        slopes[i] = 0.0 if abs(h[i]) < 1e-12 else (ys[i + 1] - ys[i]) / h[i]

    derivatives = np.zeros(count, dtype=np.float64)
    derivatives[0] = pchip_edge_derivative(h[0], h[1], slopes[0], slopes[1])
    derivatives[count - 1] = pchip_edge_derivative(h[count - 2], h[count - 3], slopes[count - 2], slopes[count - 3])
    for i in range(1, count - 1):
        left = slopes[i - 1]
        right = slopes[i]
        if left == 0.0 or right == 0.0 or left * right < 0.0:
            derivatives[i] = 0.0
        else:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            derivatives[i] = (w1 + w2) / (w1 / left + w2 / right)

    interval = 0
    if x_value <= xs[0]:
        interval = 0
    elif x_value >= xs[count - 1]:
        interval = count - 2
    else:
        for i in range(count - 1):
            if x_value <= xs[i + 1]:
                interval = i
                break

    width = xs[interval + 1] - xs[interval]
    if abs(width) < 1e-12:
        return ys[interval]
    s = (x_value - xs[interval]) / width
    s2 = s * s
    s3 = s2 * s
    return (
        (2.0 * s3 - 3.0 * s2 + 1.0) * ys[interval]
        + (s3 - 2.0 * s2 + s) * width * derivatives[interval]
        + (-2.0 * s3 + 3.0 * s2) * ys[interval + 1]
        + (s3 - s2) * width * derivatives[interval + 1]
    )


@njit(cache=True)
def compute_surface_paths(
    spot_mid: np.ndarray,
    option_mid: np.ndarray,
    fit_indices: np.ndarray,
    alpha: float,
    fit_mode: int,
    tte_days: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tte = tte_days / 365.0
    sqrt_tte = math.sqrt(tte)
    n_strikes = option_mid.shape[0]
    n_ticks = option_mid.shape[1]
    fair = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    delta = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    sigma = np.zeros((n_strikes, n_ticks), dtype=np.float64)
    raw_iv = np.zeros((n_strikes, n_ticks), dtype=np.float64)

    previous_sigma = np.empty(n_strikes, dtype=np.float64)
    for k in range(n_strikes):
        previous_sigma[k] = BASE_SIGMA

    fit_x = np.empty(len(fit_indices), dtype=np.float64)
    fit_y = np.empty(len(fit_indices), dtype=np.float64)

    for t in range(n_ticks):
        spot = spot_mid[t]
        fit_count = 0
        for j in range(len(fit_indices)):
            k = fit_indices[j]
            strike = float(STRIKES[k])
            iv = implied_vol_call(spot, strike, tte, option_mid[k, t])
            raw_iv[k, t] = iv
            if iv > 0.15 and math.isfinite(iv):
                fit_x[fit_count] = math.log(strike / spot) / sqrt_tte
                fit_y[fit_count] = clip_sigma(iv)
                fit_count += 1

        sort_xy_inplace(fit_x, fit_y, fit_count)
        quad_a = BASE_SIGMA
        quad_b = 0.0
        quad_c = 0.0
        quad_ok = False
        if fit_mode == 0:
            quad_a, quad_b, quad_c, quad_ok = solve_quadratic_fit(fit_x, fit_y, fit_count)

        for k in range(n_strikes):
            strike = float(STRIKES[k])
            if raw_iv[k, t] == 0.0:
                raw_iv[k, t] = implied_vol_call(spot, strike, tte, option_mid[k, t])
            x_target = math.log(strike / spot) / sqrt_tte
            if fit_mode == 0:
                if quad_ok:
                    raw_sigma = quad_a + quad_b * x_target + quad_c * x_target * x_target
                else:
                    raw_sigma = previous_sigma[k]
            else:
                if fit_count >= 3:
                    raw_sigma = pchip_eval_single(fit_x, fit_y, fit_count, x_target)
                else:
                    raw_sigma = previous_sigma[k]
            raw_sigma = clip_sigma(raw_sigma)
            smooth_sigma = alpha * raw_sigma + (1.0 - alpha) * previous_sigma[k]
            smooth_sigma = clip_sigma(smooth_sigma)
            previous_sigma[k] = smooth_sigma
            sigma[k, t] = smooth_sigma
            fair[k, t] = bs_call_price(spot, strike, tte, smooth_sigma)
            delta[k, t] = bs_delta(spot, strike, tte, smooth_sigma)

    return fair, delta, sigma, raw_iv


def compute_rv_paths(spot_mid: np.ndarray) -> np.ndarray:
    returns = np.diff(np.log(spot_mid), prepend=np.nan)
    series = pd.Series(returns)
    rv_paths = []
    scale = math.sqrt(ANNUAL_STEPS)
    for window in RV_WINDOWS:
        rv = series.rolling(int(window)).std() * scale
        rv = rv.bfill().fillna(BASE_SIGMA).clip(lower=MIN_SIGMA, upper=MAX_SIGMA)
        rv_paths.append(rv.to_numpy(dtype=np.float64))
    return np.ascontiguousarray(np.vstack(rv_paths))


def read_prices(day: int) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"prices_round_3_day_{day}.csv", sep=";")


def product_frame(prices: pd.DataFrame, product: str) -> pd.DataFrame:
    return (
        prices.loc[prices["product"].eq(product), ["timestamp", "bid_price_1", "bid_volume_1", "ask_price_1", "ask_volume_1", "mid_price"]]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def load_day(day: int, alpha: float, fit_mode: int) -> dict[str, np.ndarray | float]:
    prices = read_prices(day)
    vel = product_frame(prices, "VELVETFRUIT_EXTRACT")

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

    spot_mid = vel["mid_price"].to_numpy(dtype=np.float64)
    fair, delta, sigma, raw_iv = compute_surface_paths(
        np.ascontiguousarray(spot_mid),
        np.ascontiguousarray(option_mid),
        FIT_INDICES,
        float(alpha),
        int(fit_mode),
        float(DAY_TO_TTE[int(day)]),
    )
    rv_paths = compute_rv_paths(spot_mid)
    wing_gap = raw_iv[HIGH_INDEX] - sigma[HIGH_INDEX]
    rv_gaps = raw_iv[HIGH_INDEX][None, :] - rv_paths

    return {
        "fair": fair,
        "delta": delta,
        "sigma": sigma,
        "raw_iv": raw_iv,
        "wing_gap": np.ascontiguousarray(wing_gap),
        "rv_gaps": rv_gaps,
        "bid": option_bid,
        "bid_volume": option_bid_volume,
        "ask": option_ask,
        "ask_volume": option_ask_volume,
        "mid": option_mid,
        "final_mid": final_mid,
        "vel_bid": vel["bid_price_1"].to_numpy(dtype=np.float64),
        "vel_bid_volume": vel["bid_volume_1"].to_numpy(dtype=np.int64),
        "vel_ask": vel["ask_price_1"].to_numpy(dtype=np.float64),
        "vel_ask_volume": vel["ask_volume_1"].to_numpy(dtype=np.int64),
        "final_vel_mid": float(vel["mid_price"].iat[-1]),
    }


@njit(cache=True, parallel=True)
def simulate_filtered_vertical_grid(
    fair: np.ndarray,
    delta: np.ndarray,
    wing_gap: np.ndarray,
    rv_gaps: np.ndarray,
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
    low_indices: np.ndarray,
    rv_window_indices: np.ndarray,
    active_limits: np.ndarray,
    order_sizes: np.ndarray,
    edges: np.ndarray,
    hedge_deadbands: np.ndarray,
    wing_gap_mins: np.ndarray,
    rv_gap_mins: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_variants = len(low_indices)
    n_ticks = wing_gap.shape[0]
    equities = np.zeros(n_variants, dtype=np.float64)
    fills = np.zeros(n_variants, dtype=np.int64)
    final_positions = np.zeros(n_variants, dtype=np.int64)

    for v in prange(n_variants):
        low = int(low_indices[v])
        rv_idx = int(rv_window_indices[v])
        active_limit = int(active_limits[v])
        order_size = int(order_sizes[v])
        edge_threshold = float(edges[v])
        hedge_deadband = float(hedge_deadbands[v])
        wing_gap_min = float(wing_gap_mins[v])
        rv_gap_min = float(rv_gap_mins[v])

        pos_low = 0
        pos_high = 0
        pos_vel = 0
        cash = 0.0
        fill_count = 0

        for t in range(n_ticks):
            fair_spread = fair[low, t] - fair[HIGH_INDEX, t]
            market_cost = option_ask[low, t] - option_bid[HIGH_INDEX, t]
            raw_edge = fair_spread - market_cost

            if raw_edge >= edge_threshold and wing_gap[t] >= wing_gap_min and rv_gaps[rv_idx, t] >= rv_gap_min:
                qty = order_size
                cap = active_limit - pos_low
                if cap < qty:
                    qty = cap
                cap = active_limit + pos_high
                if cap < qty:
                    qty = cap
                volume = int(option_ask_volume[low, t])
                if volume < qty:
                    qty = volume
                volume = int(option_bid_volume[HIGH_INDEX, t])
                if volume < qty:
                    qty = volume
                if qty > 0:
                    pos_low += qty
                    pos_high -= qty
                    cash -= qty * option_ask[low, t]
                    cash += qty * option_bid[HIGH_INDEX, t]
                    fill_count += 2

            option_delta = pos_low * delta[low, t] + pos_high * delta[HIGH_INDEX, t]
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

        equity = cash + pos_low * final_mid[low] + pos_high * final_mid[HIGH_INDEX] + pos_vel * final_vel_mid
        equities[v] = equity
        fills[v] = fill_count
        final_positions[v] = pos_low

    return equities, fills, final_positions


def build_variants() -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for fit_mode_idx, fit_mode_name in enumerate(FIT_MODE_NAMES):
        for low_idx in LOW_CHOICES:
            for rv_idx, rv_window in enumerate(RV_WINDOWS):
                for active_limit in (100, 200, 300):
                    for order_size in (3, 5, 8):
                        for edge in (0.5, 1.0, 1.5, 2.0):
                            for hedge_deadband in (6.0, 12.0):
                                for wing_gap_min in (0.00, 0.05, 0.10, 0.15):
                                    for rv_gap_min in (-0.15, -0.10, -0.05, 0.0, 0.05):
                                        rows.append(
                                            {
                                                "fit_mode_idx": fit_mode_idx,
                                                "fit_mode": fit_mode_name,
                                                "alpha": 0.35,
                                                "low_idx": int(low_idx),
                                                "low_strike": int(STRIKES[int(low_idx)]),
                                                "high_idx": int(HIGH_INDEX),
                                                "high_strike": int(STRIKES[int(HIGH_INDEX)]),
                                                "rv_window_idx": int(rv_idx),
                                                "rv_window": int(rv_window),
                                                "ACTIVE_VOUCHER_LIMIT": int(active_limit),
                                                "ORDER_SIZE": int(order_size),
                                                "EDGE": float(edge),
                                                "HEDGE_DEADBAND": float(hedge_deadband),
                                                "WING_GAP_MIN": float(wing_gap_min),
                                                "RV_GAP_MIN": float(rv_gap_min),
                                            }
                                        )
    return pd.DataFrame(rows)


def simulate_day(day_data_by_mode: dict[int, dict[str, np.ndarray | float]], variants: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total_equity = np.zeros(len(variants), dtype=np.float64)
    total_fills = np.zeros(len(variants), dtype=np.int64)
    total_pos = np.zeros(len(variants), dtype=np.int64)
    for fit_mode_idx in sorted(day_data_by_mode):
        mask = variants["fit_mode_idx"].to_numpy(dtype=np.int64) == int(fit_mode_idx)
        if not np.any(mask):
            continue
        group = variants.loc[mask].copy()
        day_data = day_data_by_mode[int(fit_mode_idx)]
        equity, fills, final_pos = simulate_filtered_vertical_grid(
            fair=np.ascontiguousarray(day_data["fair"]),
            delta=np.ascontiguousarray(day_data["delta"]),
            wing_gap=np.ascontiguousarray(day_data["wing_gap"]),
            rv_gaps=np.ascontiguousarray(day_data["rv_gaps"]),
            option_bid=np.ascontiguousarray(day_data["bid"]),
            option_bid_volume=np.ascontiguousarray(day_data["bid_volume"]),
            option_ask=np.ascontiguousarray(day_data["ask"]),
            option_ask_volume=np.ascontiguousarray(day_data["ask_volume"]),
            final_mid=np.ascontiguousarray(day_data["final_mid"]),
            vel_bid=np.ascontiguousarray(day_data["vel_bid"]),
            vel_bid_volume=np.ascontiguousarray(day_data["vel_bid_volume"]),
            vel_ask=np.ascontiguousarray(day_data["vel_ask"]),
            vel_ask_volume=np.ascontiguousarray(day_data["vel_ask_volume"]),
            final_vel_mid=float(day_data["final_vel_mid"]),
            low_indices=np.ascontiguousarray(group["low_idx"].to_numpy(dtype=np.int64)),
            rv_window_indices=np.ascontiguousarray(group["rv_window_idx"].to_numpy(dtype=np.int64)),
            active_limits=np.ascontiguousarray(group["ACTIVE_VOUCHER_LIMIT"].to_numpy(dtype=np.int64)),
            order_sizes=np.ascontiguousarray(group["ORDER_SIZE"].to_numpy(dtype=np.int64)),
            edges=np.ascontiguousarray(group["EDGE"].to_numpy(dtype=np.float64)),
            hedge_deadbands=np.ascontiguousarray(group["HEDGE_DEADBAND"].to_numpy(dtype=np.float64)),
            wing_gap_mins=np.ascontiguousarray(group["WING_GAP_MIN"].to_numpy(dtype=np.float64)),
            rv_gap_mins=np.ascontiguousarray(group["RV_GAP_MIN"].to_numpy(dtype=np.float64)),
        )
        total_equity[mask] = equity
        total_fills[mask] = fills
        total_pos[mask] = final_pos
    return total_equity, total_fills, total_pos


def main() -> None:
    args = parse_args()
    if int(args.threads) > 0:
        set_num_threads(int(args.threads))

    variants = build_variants()
    results = variants.copy()
    total_equity = np.zeros(len(variants), dtype=np.float64)
    total_fills = np.zeros(len(variants), dtype=np.int64)

    started = time.perf_counter()
    print(f"Variants: {len(variants)}", flush=True)
    print(f"Numba replay threads: {get_num_threads()}", flush=True)

    for day in args.days:
        day_start = time.perf_counter()
        day_data_by_mode: dict[int, dict[str, np.ndarray | float]] = {}
        for fit_mode_idx in range(len(FIT_MODE_NAMES)):
            day_data_by_mode[fit_mode_idx] = load_day(int(day), alpha=0.35, fit_mode=int(fit_mode_idx))
        equity, fills, final_pos = simulate_day(day_data_by_mode, variants)
        results[f"day{int(day)}_equity"] = equity
        results[f"day{int(day)}_fills"] = fills
        results[f"day{int(day)}_final_pos"] = final_pos
        total_equity += equity
        total_fills += fills
        print(f"day {int(day)}: {time.perf_counter() - day_start:.2f}s", flush=True)

    n_days = max(len(args.days), 1)
    day_cols = [f"day{int(day)}_equity" for day in args.days]
    results["total_equity"] = total_equity
    results["mean_equity"] = total_equity / float(n_days)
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
    print(f"Elapsed: {elapsed:.2f}s", flush=True)
    print(results.head(int(args.top)).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
