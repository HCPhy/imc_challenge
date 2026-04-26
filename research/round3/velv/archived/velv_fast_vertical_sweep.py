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
DEFAULT_OUT = ROOT / "outputs" / "velv_bs_sweep" / "fast_vertical_summary.csv"

FIT_STRIKES = (5000, 5100, 5200, 5300, 5500)
LOW_STRIKE = 5400
HIGH_STRIKE = 5500
TTE_DAYS = 5.0
BASE_SIGMA = 0.235
MIN_SIGMA = 0.12
MAX_SIGMA = 0.60
VOL_ALPHA = 0.35
ACTIVE_UNDERLYING_LIMIT = 185
HEDGE_ORDER_SIZE = 30
HEDGE_DEADBAND = 6.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast NumPy sweep for the VEV_5400-VEV_5500 vertical.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top", type=int, default=25)
    return parser.parse_args()


def norm_cdf_array(values: np.ndarray) -> np.ndarray:
    erf_values = np.fromiter((math.erf(float(x) / math.sqrt(2.0)) for x in values), dtype=float)
    return 0.5 * (1.0 + erf_values)


def norm_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(float(value) / math.sqrt(2.0)))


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
    for product in ("VELVETFRUIT_EXTRACT", *(f"VEV_{strike}" for strike in set(FIT_STRIKES + (LOW_STRIKE, HIGH_STRIKE)))):
        product_rows = prices.loc[prices["product"].eq(product)].copy()
        prefix = "VEL" if product == "VELVETFRUIT_EXTRACT" else product
        product_rows = product_rows[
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
        rows.append(product_rows)

    merged = rows[0]
    for frame in rows[1:]:
        merged = merged.merge(frame, on="timestamp", how="inner")
    return merged.sort_values("timestamp").reset_index(drop=True)


def precompute_day(day: int) -> dict[str, np.ndarray | float]:
    df = load_day(day)
    spot = df["VEL_mid"].to_numpy(dtype=float)
    tte = TTE_DAYS / 365.0

    sigma_path = np.empty(len(df), dtype=float)
    previous_sigma = BASE_SIGMA
    for i, spot_value in enumerate(spot):
        estimates = []
        for strike in FIT_STRIKES:
            price = float(df[f"VEV_{strike}_mid"].iat[i])
            sigma = implied_vol_call(float(spot_value), float(strike), tte, price)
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

    fair_low = bs_call_array(spot, LOW_STRIKE, tte, sigma_path)
    fair_high = bs_call_array(spot, HIGH_STRIKE, tte, sigma_path)
    delta_low = bs_delta_array(spot, LOW_STRIKE, tte, sigma_path)
    delta_high = bs_delta_array(spot, HIGH_STRIKE, tte, sigma_path)

    final = df.iloc[-1]
    return {
        "edge": fair_low - fair_high - (df[f"VEV_{LOW_STRIKE}_ask"].to_numpy(float) - df[f"VEV_{HIGH_STRIKE}_bid"].to_numpy(float)),
        "low_ask": df[f"VEV_{LOW_STRIKE}_ask"].to_numpy(float),
        "low_ask_volume": df[f"VEV_{LOW_STRIKE}_ask_volume"].to_numpy(float),
        "high_bid": df[f"VEV_{HIGH_STRIKE}_bid"].to_numpy(float),
        "high_bid_volume": df[f"VEV_{HIGH_STRIKE}_bid_volume"].to_numpy(float),
        "vel_bid": df["VEL_bid"].to_numpy(float),
        "vel_bid_volume": df["VEL_bid_volume"].to_numpy(float),
        "vel_ask": df["VEL_ask"].to_numpy(float),
        "vel_ask_volume": df["VEL_ask_volume"].to_numpy(float),
        "delta_low": delta_low,
        "delta_high": delta_high,
        "final_low_mid": float(final[f"VEV_{LOW_STRIKE}_mid"]),
        "final_high_mid": float(final[f"VEV_{HIGH_STRIKE}_mid"]),
        "final_vel_mid": float(final["VEL_mid"]),
    }


def build_variants() -> pd.DataFrame:
    rows = []
    for active_limit in (20, 40, 80, 120, 160):
        for size in (1, 2, 3, 4, 5, 6, 8, 10):
            for edge in (2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2):
                rows.append(
                    {
                        "ACTIVE_VOUCHER_LIMIT": active_limit,
                        "SPREAD_ORDER_SIZE": size,
                        "LONG_5400_5500_EDGE": edge,
                    }
                )
    return pd.DataFrame(rows)


def simulate_day(day_data: dict[str, np.ndarray | float], variants: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n = len(variants)
    active_limits = variants["ACTIVE_VOUCHER_LIMIT"].to_numpy(dtype=int)
    order_sizes = variants["SPREAD_ORDER_SIZE"].to_numpy(dtype=int)
    edge_thresholds = variants["LONG_5400_5500_EDGE"].to_numpy(dtype=float)

    pos_low = np.zeros(n, dtype=int)
    pos_high = np.zeros(n, dtype=int)
    pos_vel = np.zeros(n, dtype=int)
    cash = np.zeros(n, dtype=float)
    fills = np.zeros(n, dtype=int)

    edge = day_data["edge"]
    for i in range(len(edge)):
        buy_capacity = np.maximum(0, active_limits - pos_low)
        sell_capacity = np.maximum(0, active_limits + pos_high)
        qty = np.minimum(order_sizes, buy_capacity)
        qty = np.minimum(qty, sell_capacity)
        qty = np.minimum(qty, int(day_data["low_ask_volume"][i]))
        qty = np.minimum(qty, int(day_data["high_bid_volume"][i]))
        qty = np.where(edge[i] >= edge_thresholds, qty, 0)

        active = qty > 0
        if np.any(active):
            pos_low += qty
            pos_high -= qty
            cash -= qty * float(day_data["low_ask"][i])
            cash += qty * float(day_data["high_bid"][i])
            fills += np.where(active, 2, 0)

        option_delta = pos_low * float(day_data["delta_low"][i]) + pos_high * float(day_data["delta_high"][i])
        target_vel = np.rint(-option_delta).astype(int)
        target_vel = np.clip(target_vel, -ACTIVE_UNDERLYING_LIMIT, ACTIVE_UNDERLYING_LIMIT)
        hedge_gap = target_vel - pos_vel

        buy_hedge = hedge_gap >= HEDGE_DEADBAND
        if np.any(buy_hedge):
            hedge_qty = np.minimum(HEDGE_ORDER_SIZE, hedge_gap)
            hedge_qty = np.minimum(hedge_qty, int(day_data["vel_ask_volume"][i]))
            hedge_qty = np.minimum(hedge_qty, 200 - pos_vel)
            hedge_qty = np.where(buy_hedge, np.maximum(0, hedge_qty), 0)
            pos_vel += hedge_qty
            cash -= hedge_qty * float(day_data["vel_ask"][i])
            fills += np.where(hedge_qty > 0, 1, 0)

        sell_hedge = hedge_gap <= -HEDGE_DEADBAND
        if np.any(sell_hedge):
            hedge_qty = np.minimum(HEDGE_ORDER_SIZE, -hedge_gap)
            hedge_qty = np.minimum(hedge_qty, int(day_data["vel_bid_volume"][i]))
            hedge_qty = np.minimum(hedge_qty, 200 + pos_vel)
            hedge_qty = np.where(sell_hedge, np.maximum(0, hedge_qty), 0)
            pos_vel -= hedge_qty
            cash += hedge_qty * float(day_data["vel_bid"][i])
            fills += np.where(hedge_qty > 0, 1, 0)

    equity = (
        cash
        + pos_low * float(day_data["final_low_mid"])
        + pos_high * float(day_data["final_high_mid"])
        + pos_vel * float(day_data["final_vel_mid"])
    )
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
    print(f"Elapsed: {elapsed:.2f}s ({elapsed / max(len(variants), 1):.4f}s/variant)")
    print(results.head(int(args.top)).to_string(index=False))


if __name__ == "__main__":
    main()
