#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "rounds" / "ROUND_3"
DEFAULT_OUT = ROOT / "outputs" / "velv_bs_sweep" / "fast_all_vertical_summary.csv"

STRIKES = (4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500)
FIT_STRIKES = (5000, 5100, 5200, 5300, 5500)
TTE_DAYS = 5.0
BASE_SIGMA = 0.235
MIN_SIGMA = 0.12
MAX_SIGMA = 0.60
VOL_ALPHA = 0.35
ACTIVE_UNDERLYING_LIMIT = 185
HEDGE_ORDER_SIZE = 30
HEDGE_DEADBAND = 6.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast NumPy sweep for all VEV vertical spreads.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top", type=int, default=30)
    return parser.parse_args()


def norm_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(float(value) / math.sqrt(2.0)))


def norm_cdf_array(values: np.ndarray) -> np.ndarray:
    return np.array([norm_cdf(float(value)) for value in values], dtype=float)


def bs_call_price(spot: float, strike: float, tte: float, sigma: float) -> float:
    if tte <= 0.0 or sigma <= 0.0:
        return max(float(spot) - float(strike), 0.0)
    vol_time = float(sigma) * math.sqrt(float(tte))
    if vol_time <= 0.0:
        return max(float(spot) - float(strike), 0.0)
    d1 = (math.log(float(spot) / float(strike)) + 0.5 * sigma * sigma * tte) / vol_time
    d2 = d1 - vol_time
    return float(spot) * norm_cdf(d1) - float(strike) * norm_cdf(d2)


def implied_vol_call(spot: float, strike: float, tte: float, option_price: float) -> float | None:
    lower_bound = max(float(spot) - float(strike), 0.0)
    if option_price < lower_bound - 1e-9:
        return None
    if option_price <= lower_bound + 1e-9:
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
    return 0.5 * (low + high)


def bs_call_array(spot: np.ndarray, strike: float, tte: float, sigma: np.ndarray) -> np.ndarray:
    vol_time = sigma * math.sqrt(tte)
    d1 = (np.log(spot / float(strike)) + 0.5 * sigma * sigma * tte) / vol_time
    d2 = d1 - vol_time
    return spot * norm_cdf_array(d1) - float(strike) * norm_cdf_array(d2)


def bs_delta_array(spot: np.ndarray, strike: float, tte: float, sigma: np.ndarray) -> np.ndarray:
    vol_time = sigma * math.sqrt(tte)
    d1 = (np.log(spot / float(strike)) + 0.5 * sigma * sigma * tte) / vol_time
    return norm_cdf_array(d1)


def load_day(day: int) -> pd.DataFrame:
    prices = pd.read_csv(DATA_DIR / f"prices_round_3_day_{day}.csv", sep=";")
    rows = []
    for product in ("VELVETFRUIT_EXTRACT", *(f"VEV_{strike}" for strike in STRIKES)):
        frame = prices.loc[prices["product"].eq(product)].copy()
        prefix = "VEL" if product == "VELVETFRUIT_EXTRACT" else product
        frame = frame[
            [
                "timestamp",
                "bid_price_1",
                "bid_volume_1",
                "ask_price_1",
                "ask_volume_1",
                "mid_price",
            ]
        ].rename(
            columns={
                "bid_price_1": f"{prefix}_bid",
                "bid_volume_1": f"{prefix}_bid_volume",
                "ask_price_1": f"{prefix}_ask",
                "ask_volume_1": f"{prefix}_ask_volume",
                "mid_price": f"{prefix}_mid",
            }
        )
        rows.append(frame)

    merged = rows[0]
    for frame in rows[1:]:
        merged = merged.merge(frame, on="timestamp", how="inner")
    return merged.sort_values("timestamp").reset_index(drop=True)


def precompute_day(day: int) -> dict:
    df = load_day(day)
    spot = df["VEL_mid"].to_numpy(dtype=float)
    tte = TTE_DAYS / 365.0

    sigma_path = np.empty(len(df), dtype=float)
    previous_sigma = BASE_SIGMA
    for i, spot_value in enumerate(spot):
        estimates = []
        for strike in FIT_STRIKES:
            sigma = implied_vol_call(
                float(spot_value),
                float(strike),
                tte,
                float(df[f"VEV_{strike}_mid"].iat[i]),
            )
            if sigma is not None and math.isfinite(sigma):
                estimates.append(max(MIN_SIGMA, min(MAX_SIGMA, sigma)))
        if len(estimates) >= 3:
            sigma_est = sorted(estimates)[len(estimates) // 2]
            sigma = VOL_ALPHA * sigma_est + (1.0 - VOL_ALPHA) * previous_sigma
        else:
            sigma = previous_sigma
        sigma = max(MIN_SIGMA, min(MAX_SIGMA, sigma))
        sigma_path[i] = sigma
        previous_sigma = sigma

    data = {
        "vel_bid": df["VEL_bid"].to_numpy(float),
        "vel_bid_volume": df["VEL_bid_volume"].to_numpy(float),
        "vel_ask": df["VEL_ask"].to_numpy(float),
        "vel_ask_volume": df["VEL_ask_volume"].to_numpy(float),
        "final_vel_mid": float(df["VEL_mid"].iat[-1]),
        "fair": {},
        "delta": {},
        "bid": {},
        "bid_volume": {},
        "ask": {},
        "ask_volume": {},
        "final_mid": {},
    }
    for strike in STRIKES:
        product = f"VEV_{strike}"
        data["fair"][strike] = bs_call_array(spot, strike, tte, sigma_path)
        data["delta"][strike] = bs_delta_array(spot, strike, tte, sigma_path)
        data["bid"][strike] = df[f"{product}_bid"].to_numpy(float)
        data["bid_volume"][strike] = df[f"{product}_bid_volume"].to_numpy(float)
        data["ask"][strike] = df[f"{product}_ask"].to_numpy(float)
        data["ask_volume"][strike] = df[f"{product}_ask_volume"].to_numpy(float)
        data["final_mid"][strike] = float(df[f"{product}_mid"].iat[-1])
    return data


def build_variants() -> pd.DataFrame:
    rows = []
    for i, low in enumerate(STRIKES[:-1]):
        for high in STRIKES[i + 1 :]:
            for side in ("long", "short"):
                for active_limit in (40, 80, 120, 160, 240, 300):
                    for size in (1, 2, 3, 5, 8, 13, 21):
                        for edge in (1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 13.0, 21.0):
                            rows.append(
                                {
                                    "low_strike": low,
                                    "high_strike": high,
                                    "side": side,
                                    "ACTIVE_VOUCHER_LIMIT": active_limit,
                                    "SPREAD_ORDER_SIZE": size,
                                    "EDGE": edge,
                                }
                            )
    return pd.DataFrame(rows)


def simulate_group(day_data: dict, variants: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n = len(variants)
    low = int(variants["low_strike"].iat[0])
    high = int(variants["high_strike"].iat[0])
    is_long = variants["side"].iat[0] == "long"

    active_limits = variants["ACTIVE_VOUCHER_LIMIT"].to_numpy(dtype=int)
    order_sizes = variants["SPREAD_ORDER_SIZE"].to_numpy(dtype=int)
    edge_thresholds = variants["EDGE"].to_numpy(dtype=float)

    positions = {strike: np.zeros(n, dtype=int) for strike in (low, high)}
    pos_vel = np.zeros(n, dtype=int)
    cash = np.zeros(n, dtype=float)
    fills = np.zeros(n, dtype=int)

    if is_long:
        edge_path = day_data["fair"][low] - day_data["fair"][high] - (
            day_data["ask"][low] - day_data["bid"][high]
        )
    else:
        edge_path = day_data["bid"][low] - day_data["ask"][high] - (
            day_data["fair"][low] - day_data["fair"][high]
        )

    for t, edge_value in enumerate(edge_path):
        if is_long:
            buy_capacity = np.maximum(0, active_limits - positions[low])
            sell_capacity = np.maximum(0, active_limits + positions[high])
            qty = np.minimum(order_sizes, buy_capacity)
            qty = np.minimum(qty, sell_capacity)
            qty = np.minimum(qty, int(day_data["ask_volume"][low][t]))
            qty = np.minimum(qty, int(day_data["bid_volume"][high][t]))
            qty = np.where(edge_value >= edge_thresholds, qty, 0)
            if np.any(qty > 0):
                positions[low] += qty
                positions[high] -= qty
                cash -= qty * float(day_data["ask"][low][t])
                cash += qty * float(day_data["bid"][high][t])
                fills += np.where(qty > 0, 2, 0)
        else:
            sell_capacity = np.maximum(0, active_limits + positions[low])
            buy_capacity = np.maximum(0, active_limits - positions[high])
            qty = np.minimum(order_sizes, sell_capacity)
            qty = np.minimum(qty, buy_capacity)
            qty = np.minimum(qty, int(day_data["bid_volume"][low][t]))
            qty = np.minimum(qty, int(day_data["ask_volume"][high][t]))
            qty = np.where(edge_value >= edge_thresholds, qty, 0)
            if np.any(qty > 0):
                positions[low] -= qty
                positions[high] += qty
                cash += qty * float(day_data["bid"][low][t])
                cash -= qty * float(day_data["ask"][high][t])
                fills += np.where(qty > 0, 2, 0)

        option_delta = (
            positions[low] * float(day_data["delta"][low][t])
            + positions[high] * float(day_data["delta"][high][t])
        )
        target_vel = np.rint(-option_delta).astype(int)
        target_vel = np.clip(target_vel, -ACTIVE_UNDERLYING_LIMIT, ACTIVE_UNDERLYING_LIMIT)
        hedge_gap = target_vel - pos_vel

        buy_hedge = hedge_gap >= HEDGE_DEADBAND
        if np.any(buy_hedge):
            hedge_qty = np.minimum(HEDGE_ORDER_SIZE, hedge_gap)
            hedge_qty = np.minimum(hedge_qty, int(day_data["vel_ask_volume"][t]))
            hedge_qty = np.minimum(hedge_qty, 200 - pos_vel)
            hedge_qty = np.where(buy_hedge, np.maximum(0, hedge_qty), 0)
            pos_vel += hedge_qty
            cash -= hedge_qty * float(day_data["vel_ask"][t])
            fills += np.where(hedge_qty > 0, 1, 0)

        sell_hedge = hedge_gap <= -HEDGE_DEADBAND
        if np.any(sell_hedge):
            hedge_qty = np.minimum(HEDGE_ORDER_SIZE, -hedge_gap)
            hedge_qty = np.minimum(hedge_qty, int(day_data["vel_bid_volume"][t]))
            hedge_qty = np.minimum(hedge_qty, 200 + pos_vel)
            hedge_qty = np.where(sell_hedge, np.maximum(0, hedge_qty), 0)
            pos_vel -= hedge_qty
            cash += hedge_qty * float(day_data["vel_bid"][t])
            fills += np.where(hedge_qty > 0, 1, 0)

    equity = cash + pos_vel * float(day_data["final_vel_mid"])
    for strike, pos in positions.items():
        equity += pos * float(day_data["final_mid"][strike])
    return equity, fills


def simulate_day(day_data: dict, variants: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    equity = np.zeros(len(variants), dtype=float)
    fills = np.zeros(len(variants), dtype=int)
    for _, index in variants.groupby(["low_strike", "high_strike", "side"]).groups.items():
        group = variants.loc[index]
        group_equity, group_fills = simulate_group(day_data, group)
        equity[group.index.to_numpy()] = group_equity
        fills[group.index.to_numpy()] = group_fills
    return equity, fills


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    variants = build_variants()
    results = variants.copy()
    total_equity = np.zeros(len(variants), dtype=float)
    total_fills = np.zeros(len(variants), dtype=int)

    for day in (0, 1, 2):
        day_data = precompute_day(day)
        equity, fills = simulate_day(day_data, variants)
        results[f"day{day}_equity"] = equity
        results[f"day{day}_fills"] = fills
        total_equity += equity
        total_fills += fills

    results["total_equity"] = total_equity
    results["mean_equity"] = total_equity / 3.0
    results["min_day_equity"] = results[[f"day{day}_equity" for day in (0, 1, 2)]].min(axis=1)
    results["total_fills"] = total_fills
    results = results.sort_values(["total_equity", "min_day_equity", "total_fills"], ascending=[False, False, True])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)

    elapsed = time.perf_counter() - started
    print(f"Variants: {len(variants)}")
    print(f"Wrote: {args.out}")
    print(f"Elapsed: {elapsed:.2f}s ({elapsed / max(len(variants), 1):.5f}s/variant)")
    print(results.head(int(args.top)).to_string(index=False))


if __name__ == "__main__":
    main()
