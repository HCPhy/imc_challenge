#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

try:
    import polars as pl
except Exception:  # pragma: no cover - optional fast loader
    pl = None


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "rounds" / "ROUND_3"
DEFAULT_OUT_DIR = ROOT / "outputs" / "velv_inventory_erf_sweep"

PRODUCTS = ("VELVETFRUIT_EXTRACT", "VEV_4000", "VEV_4500")
STRIKES = np.array([0, 4000, 4500], dtype=np.int64)
POSITION_LIMITS = np.array([200, 300, 300], dtype=np.int64)
N_PRODUCTS = len(PRODUCTS)

DAY_ARRAYS = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="High-performance staged sweep for VELV + ITM ERF inventory market-making."
    )
    parser.add_argument("--stage", choices=["erf", "mm"], default="erf")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--chunk-size", type=int, default=512)

    parser.add_argument("--seed-csv", type=Path, default=None)
    parser.add_argument("--seed-top", type=int, default=5)

    parser.add_argument("--velv-centers", type=float, nargs="+", default=[5244.0, 5250.0, 5256.0])
    parser.add_argument("--velv-widths", type=float, nargs="+", default=[18.0, 24.0, 30.0, 36.0])
    parser.add_argument("--velv-scales", type=int, nargs="+", default=[60, 100, 140])
    parser.add_argument("--velv-tail-abs", type=float, nargs="+", default=[0.85, 0.95])

    parser.add_argument("--itm-centers", type=float, nargs="+", default=[-0.25, 0.0, 0.25])
    parser.add_argument("--itm-widths", type=float, nargs="+", default=[0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--itm-scales", type=int, nargs="+", default=[40, 80, 120])
    parser.add_argument("--itm-tail-abs", type=float, nargs="+", default=[0.85, 0.95])

    parser.add_argument("--velv-fair-spans", type=int, nargs="+", default=[12, 20, 30])
    parser.add_argument("--velv-quote-widths", type=float, nargs="+", default=[1.5, 2.0, 2.5])
    parser.add_argument("--velv-order-sizes", type=int, nargs="+", default=[10, 15, 20])
    parser.add_argument("--velv-target-skews", type=float, nargs="+", default=[0.03, 0.05])
    parser.add_argument("--velv-active-limits", type=int, nargs="+", default=[80, 120, 160])
    parser.add_argument("--velv-max-target-shifts", type=float, nargs="+", default=[10.0])
    parser.add_argument("--velv-take-edges", type=float, nargs="+", default=[0.5])
    parser.add_argument("--velv-take-gaps", type=int, nargs="+", default=[20])

    parser.add_argument("--itm-fair-spans", type=int, nargs="+", default=[8, 12, 20])
    parser.add_argument("--itm-quote-widths", type=float, nargs="+", default=[6.0, 7.5, 9.0])
    parser.add_argument("--itm-order-sizes", type=int, nargs="+", default=[3, 5, 8])
    parser.add_argument("--itm-target-skews", type=float, nargs="+", default=[0.06, 0.10])
    parser.add_argument("--itm-active-limits", type=int, nargs="+", default=[60, 100, 140])
    parser.add_argument("--itm-max-target-shifts", type=float, nargs="+", default=[12.0])
    parser.add_argument("--itm-take-edges", type=float, nargs="+", default=[0.5])
    parser.add_argument("--itm-take-gaps", type=int, nargs="+", default=[10])
    return parser.parse_args()


def read_csv(path: Path):
    if pl is not None:
        return pl.read_csv(path, separator=";")
    return pd.read_csv(path, sep=";")


def filter_product(frame, product: str):
    if pl is not None:
        return frame.filter(pl.col("product") == product).sort("timestamp")
    return frame.loc[frame["product"].eq(product)].sort_values("timestamp").reset_index(drop=True)


def filter_symbol(frame, symbol: str):
    if pl is not None:
        return frame.filter(pl.col("symbol") == symbol).sort("timestamp")
    return frame.loc[frame["symbol"].eq(symbol)].sort_values("timestamp").reset_index(drop=True)


def column_to_numpy(frame, column: str, dtype) -> np.ndarray:
    if pl is not None:
        return frame[column].to_numpy().astype(dtype, copy=False)
    return frame[column].to_numpy(dtype=dtype)


def int_column_to_numpy(frame, column: str) -> np.ndarray:
    values = column_to_numpy(frame, column, np.float64)
    return np.nan_to_num(values, nan=0.0).astype(np.int64)


def build_day_arrays(day: int) -> dict[str, np.ndarray]:
    prices = read_csv(DATA_DIR / f"prices_round_3_day_{day}.csv")
    trades = read_csv(DATA_DIR / f"trades_round_3_day_{day}.csv")

    first_product = filter_product(prices, PRODUCTS[0])
    timestamps = column_to_numpy(first_product, "timestamp", np.int64)
    n = len(timestamps)
    ts_to_index = {int(ts): idx for idx, ts in enumerate(timestamps)}

    bid_prices = np.zeros((N_PRODUCTS, n, 3), dtype=np.int64)
    bid_volumes = np.zeros((N_PRODUCTS, n, 3), dtype=np.int64)
    ask_prices = np.zeros((N_PRODUCTS, n, 3), dtype=np.int64)
    ask_volumes = np.zeros((N_PRODUCTS, n, 3), dtype=np.int64)
    mids = np.zeros((N_PRODUCTS, n), dtype=np.float64)
    trade_prices = np.zeros((N_PRODUCTS, n), dtype=np.int64)
    trade_quantities = np.zeros((N_PRODUCTS, n), dtype=np.int64)

    for product_idx, product in enumerate(PRODUCTS):
        product_prices = filter_product(prices, product)
        mids[product_idx] = column_to_numpy(product_prices, "mid_price", np.float64)
        for level in range(3):
            bid_prices[product_idx, :, level] = int_column_to_numpy(product_prices, f"bid_price_{level + 1}")
            bid_volumes[product_idx, :, level] = int_column_to_numpy(product_prices, f"bid_volume_{level + 1}")
            ask_prices[product_idx, :, level] = int_column_to_numpy(product_prices, f"ask_price_{level + 1}")
            ask_volumes[product_idx, :, level] = int_column_to_numpy(product_prices, f"ask_volume_{level + 1}")

        product_trades = filter_symbol(trades, product)
        if len(product_trades) == 0:
            continue
        trade_ts = column_to_numpy(product_trades, "timestamp", np.int64)
        trade_px = column_to_numpy(product_trades, "price", np.float64).astype(np.int64)
        trade_qty = column_to_numpy(product_trades, "quantity", np.float64).astype(np.int64)
        for ts, px, qty in zip(trade_ts, trade_px, trade_qty):
            idx = ts_to_index.get(int(ts))
            if idx is None:
                continue
            if trade_quantities[product_idx, idx] == 0:
                trade_prices[product_idx, idx] = int(px)
            trade_quantities[product_idx, idx] += int(qty)

    return {
        "bid_prices": bid_prices,
        "bid_volumes": bid_volumes,
        "ask_prices": ask_prices,
        "ask_volumes": ask_volumes,
        "mids": mids,
        "trade_prices": trade_prices,
        "trade_quantities": trade_quantities,
        "final_mids": mids[:, -1].copy(),
    }


def stack_day_data(day_data: list[dict[str, np.ndarray]]):
    return (
        np.stack([d["bid_prices"] for d in day_data]),
        np.stack([d["bid_volumes"] for d in day_data]),
        np.stack([d["ask_prices"] for d in day_data]),
        np.stack([d["ask_volumes"] for d in day_data]),
        np.stack([d["mids"] for d in day_data]),
        np.stack([d["trade_prices"] for d in day_data]),
        np.stack([d["trade_quantities"] for d in day_data]),
        np.stack([d["final_mids"] for d in day_data]),
    )


def build_erf_variants(args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for velv_center in args.velv_centers:
        for velv_width in args.velv_widths:
            for velv_scale in args.velv_scales:
                for velv_tail_abs in args.velv_tail_abs:
                    for itm_center in args.itm_centers:
                        for itm_width in args.itm_widths:
                            for itm_scale in args.itm_scales:
                                for itm_tail_abs in args.itm_tail_abs:
                                    rows.append(
                                        {
                                            "velv_erf_center": float(velv_center),
                                            "velv_erf_width": float(velv_width),
                                            "velv_erf_target_scale": int(velv_scale),
                                            "velv_erf_tail_abs": float(velv_tail_abs),
                                            "itm_tv_center": float(itm_center),
                                            "itm_tv_width": float(itm_width),
                                            "itm_tv_target_scale": int(itm_scale),
                                            "itm_tv_tail_abs": float(itm_tail_abs),
                                            "velv_fair_span": 20,
                                            "velv_quote_width": 2.0,
                                            "velv_order_size": 15,
                                            "velv_active_limit": 120,
                                            "velv_target_skew": 0.04,
                                            "velv_max_target_shift": 10.0,
                                            "velv_take_edge": 0.5,
                                            "velv_take_gap": 20,
                                            "itm_fair_span": 12,
                                            "itm_quote_width": 7.5,
                                            "itm_order_size": 5,
                                            "itm_active_limit": 100,
                                            "itm_target_skew": 0.08,
                                            "itm_max_target_shift": 12.0,
                                            "itm_take_edge": 0.5,
                                            "itm_take_gap": 10,
                                        }
                                    )
    return pd.DataFrame(rows)


def build_mm_variants(args: argparse.Namespace) -> pd.DataFrame:
    if args.seed_csv is None:
        raise ValueError("--seed-csv is required for --stage mm")

    seeds = pd.read_csv(args.seed_csv)
    if seeds.empty:
        raise ValueError(f"Seed CSV is empty: {args.seed_csv}")
    seeds = seeds.head(int(args.seed_top)).copy()

    rows = []
    for _, seed in seeds.iterrows():
        for velv_fair_span in args.velv_fair_spans:
            for velv_quote_width in args.velv_quote_widths:
                for velv_order_size in args.velv_order_sizes:
                    for velv_target_skew in args.velv_target_skews:
                        for velv_active_limit in args.velv_active_limits:
                            for velv_max_target_shift in args.velv_max_target_shifts:
                                for velv_take_edge in args.velv_take_edges:
                                    for velv_take_gap in args.velv_take_gaps:
                                        for itm_fair_span in args.itm_fair_spans:
                                            for itm_quote_width in args.itm_quote_widths:
                                                for itm_order_size in args.itm_order_sizes:
                                                    for itm_target_skew in args.itm_target_skews:
                                                        for itm_active_limit in args.itm_active_limits:
                                                            for itm_max_target_shift in args.itm_max_target_shifts:
                                                                for itm_take_edge in args.itm_take_edges:
                                                                    for itm_take_gap in args.itm_take_gaps:
                                                                        rows.append(
                                                                            {
                                                                                "seed_rank": int(seed.get("rank", 0)),
                                                                                "seed_total_equity": float(seed.get("total_equity", 0.0)),
                                                                                "velv_erf_center": float(seed["velv_erf_center"]),
                                                                                "velv_erf_width": float(seed["velv_erf_width"]),
                                                                                "velv_erf_target_scale": int(seed["velv_erf_target_scale"]),
                                                                                "velv_erf_tail_abs": float(seed["velv_erf_tail_abs"]),
                                                                                "itm_tv_center": float(seed["itm_tv_center"]),
                                                                                "itm_tv_width": float(seed["itm_tv_width"]),
                                                                                "itm_tv_target_scale": int(seed["itm_tv_target_scale"]),
                                                                                "itm_tv_tail_abs": float(seed["itm_tv_tail_abs"]),
                                                                                "velv_fair_span": int(velv_fair_span),
                                                                                "velv_quote_width": float(velv_quote_width),
                                                                                "velv_order_size": int(velv_order_size),
                                                                                "velv_active_limit": int(velv_active_limit),
                                                                                "velv_target_skew": float(velv_target_skew),
                                                                                "velv_max_target_shift": float(velv_max_target_shift),
                                                                                "velv_take_edge": float(velv_take_edge),
                                                                                "velv_take_gap": int(velv_take_gap),
                                                                                "itm_fair_span": int(itm_fair_span),
                                                                                "itm_quote_width": float(itm_quote_width),
                                                                                "itm_order_size": int(itm_order_size),
                                                                                "itm_active_limit": int(itm_active_limit),
                                                                                "itm_target_skew": float(itm_target_skew),
                                                                                "itm_max_target_shift": float(itm_max_target_shift),
                                                                                "itm_take_edge": float(itm_take_edge),
                                                                                "itm_take_gap": int(itm_take_gap),
                                                                            }
                                                                        )
    return pd.DataFrame(rows)


@njit(cache=True)
def floor_int(value: float) -> int:
    return int(np.floor(value))


@njit(cache=True)
def ceil_int(value: float) -> int:
    return int(np.ceil(value))


@njit(cache=True)
def clip_float(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


@njit(cache=True)
def clip_int(value: int, low: int, high: int) -> int:
    if value < low:
        return low
    if value > high:
        return high
    return value


@njit(cache=True)
def execute_buy(
    order_price: int,
    quantity: int,
    product_idx: int,
    timestamp_idx: int,
    bid_prices: np.ndarray,
    bid_volumes: np.ndarray,
    ask_prices: np.ndarray,
    ask_volumes: np.ndarray,
    trade_prices: np.ndarray,
    trade_quantities_left: np.ndarray,
) -> tuple[int, float, int]:
    remaining = quantity
    cash_delta = 0.0
    filled = 0

    for level in range(3):
        ask_price = ask_prices[product_idx, timestamp_idx, level]
        ask_qty = ask_volumes[product_idx, timestamp_idx, level]
        if remaining <= 0:
            break
        if ask_price <= 0 or ask_qty <= 0 or ask_price > order_price:
            continue
        fill_qty = min(remaining, ask_qty)
        remaining -= fill_qty
        filled += fill_qty
        cash_delta -= ask_price * fill_qty

    if remaining > 0:
        tape_price = trade_prices[product_idx, timestamp_idx]
        tape_qty = trade_quantities_left[product_idx, timestamp_idx]
        if tape_qty > 0 and tape_price > 0 and tape_price <= order_price:
            fill_qty = min(remaining, tape_qty)
            remaining -= fill_qty
            filled += fill_qty
            cash_delta -= order_price * fill_qty
            trade_quantities_left[product_idx, timestamp_idx] -= fill_qty

    return filled, cash_delta, 1 if filled > 0 else 0


@njit(cache=True)
def execute_sell(
    order_price: int,
    quantity: int,
    product_idx: int,
    timestamp_idx: int,
    bid_prices: np.ndarray,
    bid_volumes: np.ndarray,
    ask_prices: np.ndarray,
    ask_volumes: np.ndarray,
    trade_prices: np.ndarray,
    trade_quantities_left: np.ndarray,
) -> tuple[int, float, int]:
    remaining = quantity
    cash_delta = 0.0
    filled = 0

    for level in range(3):
        bid_price = bid_prices[product_idx, timestamp_idx, level]
        bid_qty = bid_volumes[product_idx, timestamp_idx, level]
        if remaining <= 0:
            break
        if bid_price <= 0 or bid_qty <= 0 or bid_price < order_price:
            continue
        fill_qty = min(remaining, bid_qty)
        remaining -= fill_qty
        filled += fill_qty
        cash_delta += bid_price * fill_qty

    if remaining > 0:
        tape_price = trade_prices[product_idx, timestamp_idx]
        tape_qty = trade_quantities_left[product_idx, timestamp_idx]
        if tape_qty > 0 and tape_price > 0 and tape_price >= order_price:
            fill_qty = min(remaining, tape_qty)
            remaining -= fill_qty
            filled += fill_qty
            cash_delta += order_price * fill_qty
            trade_quantities_left[product_idx, timestamp_idx] -= fill_qty

    return filled, cash_delta, 1 if filled > 0 else 0


@njit(cache=True)
def smooth_target(
    position: int,
    raw_target: int,
    limit: int,
    is_tail: int,
    normal_step: int,
    tail_step: int,
    over_limit_step: int,
) -> int:
    step = tail_step if is_tail == 1 else normal_step
    if abs(position) > limit:
        step = max(step, over_limit_step)
    target = position + clip_int(raw_target - position, -step, step)
    return clip_int(target, -limit, limit)


@njit(cache=True)
def simulate_one_variant(
    bid_prices: np.ndarray,
    bid_volumes: np.ndarray,
    ask_prices: np.ndarray,
    ask_volumes: np.ndarray,
    mids: np.ndarray,
    trade_prices: np.ndarray,
    trade_quantities: np.ndarray,
    final_mids: np.ndarray,
    velv_erf_center: float,
    velv_erf_width: float,
    velv_erf_target_scale: int,
    velv_erf_tail_abs: float,
    itm_tv_center: float,
    itm_tv_width: float,
    itm_tv_target_scale: int,
    itm_tv_tail_abs: float,
    velv_fair_span: int,
    velv_quote_width: float,
    velv_order_size: int,
    velv_active_limit: int,
    velv_target_skew: float,
    velv_max_target_shift: float,
    velv_take_edge: float,
    velv_take_gap: int,
    itm_fair_span: int,
    itm_quote_width: float,
    itm_order_size: int,
    itm_active_limit: int,
    itm_target_skew: float,
    itm_max_target_shift: float,
    itm_take_edge: float,
    itm_take_gap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions = np.zeros(N_PRODUCTS, dtype=np.int64)
    cash = np.zeros(N_PRODUCTS, dtype=np.float64)
    fair_state = np.zeros(N_PRODUCTS, dtype=np.float64)
    fair_initialized = np.zeros(N_PRODUCTS, dtype=np.int64)
    max_abs_positions = np.zeros(N_PRODUCTS, dtype=np.int64)
    fills = np.zeros(N_PRODUCTS, dtype=np.int64)
    trade_quantities_left = trade_quantities.copy()

    velv_alpha = 2.0 / (float(velv_fair_span) + 1.0)
    itm_alpha = 2.0 / (float(itm_fair_span) + 1.0)

    n_ticks = mids.shape[1]
    for t in range(n_ticks):
        spot_mid = mids[0, t]
        if spot_mid <= 0.0:
            continue

        for p in range(N_PRODUCTS):
            best_bid = bid_prices[p, t, 0]
            best_ask = ask_prices[p, t, 0]
            if best_bid <= 0 or best_ask <= 0:
                continue

            mid = 0.5 * (best_bid + best_ask)
            signal_value = mid
            quote_offset = 0.0
            erf_center = velv_erf_center
            erf_width = velv_erf_width
            erf_target_scale = velv_erf_target_scale
            erf_tail_abs = velv_erf_tail_abs
            alpha = velv_alpha
            quote_width = velv_quote_width
            order_size = velv_order_size
            active_limit = min(velv_active_limit, POSITION_LIMITS[p])
            target_skew = velv_target_skew
            max_target_shift = velv_max_target_shift
            take_edge = velv_take_edge
            take_gap = velv_take_gap
            normal_step = max(order_size * 2, 10)
            tail_step = max(order_size * 4, 20)
            over_limit_step = max(order_size * 3, 15)

            if p > 0:
                intrinsic = max(0.0, spot_mid - float(STRIKES[p]))
                signal_value = mid - intrinsic
                quote_offset = intrinsic
                erf_center = itm_tv_center
                erf_width = itm_tv_width
                erf_target_scale = itm_tv_target_scale
                erf_tail_abs = itm_tv_tail_abs
                alpha = itm_alpha
                quote_width = itm_quote_width
                order_size = itm_order_size
                active_limit = min(itm_active_limit, POSITION_LIMITS[p])
                target_skew = itm_target_skew
                max_target_shift = itm_max_target_shift
                take_edge = itm_take_edge
                take_gap = itm_take_gap
                normal_step = max(order_size * 2, 6)
                tail_step = max(order_size * 4, 12)
                over_limit_step = max(order_size * 3, 9)

            if fair_initialized[p] == 0:
                fair_signal = signal_value
                fair_initialized[p] = 1
            else:
                fair_signal = alpha * signal_value + (1.0 - alpha) * fair_state[p]
            fair_state[p] = fair_signal
            fair_price = quote_offset + fair_signal

            width = erf_width
            if width < 1e-9:
                width = 1e-9
            erf_value = math.erf((signal_value - erf_center) / width)
            raw_target = int(np.round(-float(erf_target_scale) * erf_value))
            raw_target = clip_int(raw_target, -active_limit, active_limit)
            is_tail = 1 if abs(erf_value) >= erf_tail_abs else 0

            effective_position = positions[p]
            execution_target = smooth_target(
                effective_position,
                raw_target,
                active_limit,
                is_tail,
                normal_step,
                tail_step,
                over_limit_step,
            )

            ask_qty = ask_volumes[p, t, 0]
            bid_qty = bid_volumes[p, t, 0]

            buy_gap = execution_target - effective_position
            if (
                order_size > 0
                and buy_gap >= take_gap
                and best_ask <= fair_price - take_edge
                and effective_position < active_limit
            ):
                buy_take_qty = min(ask_qty, order_size, buy_gap, active_limit - effective_position)
                if buy_take_qty > 0:
                    filled, cash_delta, fill_count = execute_buy(
                        best_ask,
                        buy_take_qty,
                        p,
                        t,
                        bid_prices,
                        bid_volumes,
                        ask_prices,
                        ask_volumes,
                        trade_prices,
                        trade_quantities_left,
                    )
                    positions[p] += filled
                    effective_position += filled
                    cash[p] += cash_delta
                    fills[p] += fill_count

            sell_gap = effective_position - execution_target
            if (
                order_size > 0
                and sell_gap >= take_gap
                and best_bid >= fair_price + take_edge
                and effective_position > -active_limit
            ):
                sell_take_qty = min(bid_qty, order_size, sell_gap, active_limit + effective_position)
                if sell_take_qty > 0:
                    filled, cash_delta, fill_count = execute_sell(
                        best_bid,
                        sell_take_qty,
                        p,
                        t,
                        bid_prices,
                        bid_volumes,
                        ask_prices,
                        ask_volumes,
                        trade_prices,
                        trade_quantities_left,
                    )
                    positions[p] -= filled
                    effective_position -= filled
                    cash[p] += cash_delta
                    fills[p] += fill_count

            target_gap = effective_position - execution_target
            target_shift = clip_float(-target_skew * target_gap, -max_target_shift, max_target_shift)
            reservation_price = fair_price + target_shift

            passive_bid = floor_int(reservation_price - quote_width)
            passive_ask = ceil_int(reservation_price + quote_width)
            passive_bid = min(passive_bid, best_ask - 1)
            passive_ask = max(passive_ask, best_bid + 1)
            if passive_bid >= passive_ask:
                passive_bid = floor_int(mid - 1.0)
                passive_ask = ceil_int(mid + 1.0)

            passive_buy_qty = 0
            if execution_target >= effective_position:
                passive_buy_qty = min(order_size, max(0, active_limit - effective_position))
            passive_sell_qty = 0
            if execution_target <= effective_position:
                passive_sell_qty = min(order_size, max(0, active_limit + effective_position))

            if passive_buy_qty > 0 and passive_bid > 0:
                filled, cash_delta, fill_count = execute_buy(
                    passive_bid,
                    passive_buy_qty,
                    p,
                    t,
                    bid_prices,
                    bid_volumes,
                    ask_prices,
                    ask_volumes,
                    trade_prices,
                    trade_quantities_left,
                )
                positions[p] += filled
                cash[p] += cash_delta
                fills[p] += fill_count

            if passive_sell_qty > 0 and passive_ask > 0:
                filled, cash_delta, fill_count = execute_sell(
                    passive_ask,
                    passive_sell_qty,
                    p,
                    t,
                    bid_prices,
                    bid_volumes,
                    ask_prices,
                    ask_volumes,
                    trade_prices,
                    trade_quantities_left,
                )
                positions[p] -= filled
                cash[p] += cash_delta
                fills[p] += fill_count

            max_abs_positions[p] = max(max_abs_positions[p], abs(positions[p]))

    equity = np.zeros(N_PRODUCTS, dtype=np.float64)
    for p in range(N_PRODUCTS):
        equity[p] = cash[p] + positions[p] * final_mids[p]
    return equity, fills, max_abs_positions


@njit(cache=True)
def simulate_batch(
    bid_prices_by_day: np.ndarray,
    bid_volumes_by_day: np.ndarray,
    ask_prices_by_day: np.ndarray,
    ask_volumes_by_day: np.ndarray,
    mids_by_day: np.ndarray,
    trade_prices_by_day: np.ndarray,
    trade_quantities_by_day: np.ndarray,
    final_mids_by_day: np.ndarray,
    velv_erf_center: np.ndarray,
    velv_erf_width: np.ndarray,
    velv_erf_target_scale: np.ndarray,
    velv_erf_tail_abs: np.ndarray,
    itm_tv_center: np.ndarray,
    itm_tv_width: np.ndarray,
    itm_tv_target_scale: np.ndarray,
    itm_tv_tail_abs: np.ndarray,
    velv_fair_span: np.ndarray,
    velv_quote_width: np.ndarray,
    velv_order_size: np.ndarray,
    velv_active_limit: np.ndarray,
    velv_target_skew: np.ndarray,
    velv_max_target_shift: np.ndarray,
    velv_take_edge: np.ndarray,
    velv_take_gap: np.ndarray,
    itm_fair_span: np.ndarray,
    itm_quote_width: np.ndarray,
    itm_order_size: np.ndarray,
    itm_active_limit: np.ndarray,
    itm_target_skew: np.ndarray,
    itm_max_target_shift: np.ndarray,
    itm_take_edge: np.ndarray,
    itm_take_gap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_variants = velv_erf_center.shape[0]
    n_days = bid_prices_by_day.shape[0]
    equities = np.zeros((n_variants, n_days, N_PRODUCTS), dtype=np.float64)
    fills = np.zeros((n_variants, n_days, N_PRODUCTS), dtype=np.int64)
    max_abs_positions = np.zeros((n_variants, n_days, N_PRODUCTS), dtype=np.int64)

    for v in range(n_variants):
        for d in range(n_days):
            day_equity, day_fills, day_max_abs = simulate_one_variant(
                bid_prices_by_day[d],
                bid_volumes_by_day[d],
                ask_prices_by_day[d],
                ask_volumes_by_day[d],
                mids_by_day[d],
                trade_prices_by_day[d],
                trade_quantities_by_day[d],
                final_mids_by_day[d],
                float(velv_erf_center[v]),
                float(velv_erf_width[v]),
                int(velv_erf_target_scale[v]),
                float(velv_erf_tail_abs[v]),
                float(itm_tv_center[v]),
                float(itm_tv_width[v]),
                int(itm_tv_target_scale[v]),
                float(itm_tv_tail_abs[v]),
                int(velv_fair_span[v]),
                float(velv_quote_width[v]),
                int(velv_order_size[v]),
                int(velv_active_limit[v]),
                float(velv_target_skew[v]),
                float(velv_max_target_shift[v]),
                float(velv_take_edge[v]),
                int(velv_take_gap[v]),
                int(itm_fair_span[v]),
                float(itm_quote_width[v]),
                int(itm_order_size[v]),
                int(itm_active_limit[v]),
                float(itm_target_skew[v]),
                float(itm_max_target_shift[v]),
                float(itm_take_edge[v]),
                int(itm_take_gap[v]),
            )
            equities[v, d] = day_equity
            fills[v, d] = day_fills
            max_abs_positions[v, d] = day_max_abs

    return equities, fills, max_abs_positions


def init_worker(day_arrays) -> None:
    global DAY_ARRAYS
    DAY_ARRAYS = day_arrays


def chunk_dataframe(frame: pd.DataFrame, chunk_size: int) -> list[pd.DataFrame]:
    return [frame.iloc[start : start + chunk_size].copy() for start in range(0, len(frame), chunk_size)]


def simulate_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    arrays = DAY_ARRAYS
    equities, fills, max_abs_positions = simulate_batch(
        *arrays,
        chunk["velv_erf_center"].to_numpy(np.float64),
        chunk["velv_erf_width"].to_numpy(np.float64),
        chunk["velv_erf_target_scale"].to_numpy(np.int64),
        chunk["velv_erf_tail_abs"].to_numpy(np.float64),
        chunk["itm_tv_center"].to_numpy(np.float64),
        chunk["itm_tv_width"].to_numpy(np.float64),
        chunk["itm_tv_target_scale"].to_numpy(np.int64),
        chunk["itm_tv_tail_abs"].to_numpy(np.float64),
        chunk["velv_fair_span"].to_numpy(np.int64),
        chunk["velv_quote_width"].to_numpy(np.float64),
        chunk["velv_order_size"].to_numpy(np.int64),
        chunk["velv_active_limit"].to_numpy(np.int64),
        chunk["velv_target_skew"].to_numpy(np.float64),
        chunk["velv_max_target_shift"].to_numpy(np.float64),
        chunk["velv_take_edge"].to_numpy(np.float64),
        chunk["velv_take_gap"].to_numpy(np.int64),
        chunk["itm_fair_span"].to_numpy(np.int64),
        chunk["itm_quote_width"].to_numpy(np.float64),
        chunk["itm_order_size"].to_numpy(np.int64),
        chunk["itm_active_limit"].to_numpy(np.int64),
        chunk["itm_target_skew"].to_numpy(np.float64),
        chunk["itm_max_target_shift"].to_numpy(np.float64),
        chunk["itm_take_edge"].to_numpy(np.float64),
        chunk["itm_take_gap"].to_numpy(np.int64),
    )

    out = chunk.copy().reset_index(drop=True)
    product_labels = ("velv", "vev4000", "vev4500")
    for day in range(equities.shape[1]):
        total_day_equity = equities[:, day, :].sum(axis=1)
        total_day_fills = fills[:, day, :].sum(axis=1)
        out[f"day{day}_equity"] = total_day_equity
        out[f"day{day}_fills"] = total_day_fills
        for product_idx, label in enumerate(product_labels):
            out[f"{label}_day{day}_equity"] = equities[:, day, product_idx]
            out[f"{label}_day{day}_fills"] = fills[:, day, product_idx]
            out[f"{label}_day{day}_max_abs_pos"] = max_abs_positions[:, day, product_idx]

    day_equity_cols = [f"day{day}_equity" for day in range(equities.shape[1])]
    day_fill_cols = [f"day{day}_fills" for day in range(equities.shape[1])]
    out["total_equity"] = out[day_equity_cols].sum(axis=1)
    out["mean_day_equity"] = out[day_equity_cols].mean(axis=1)
    out["min_day_equity"] = out[day_equity_cols].min(axis=1)
    out["std_day_equity"] = out[day_equity_cols].std(axis=1, ddof=0)
    out["robust_score"] = out["min_day_equity"] + 0.35 * out["mean_day_equity"] - 0.15 * out["std_day_equity"]
    out["total_fills"] = out[day_fill_cols].sum(axis=1)
    out["velv_total_equity"] = out[[f"velv_day{day}_equity" for day in range(equities.shape[1])]].sum(axis=1)
    out["itm_total_equity"] = out[[f"vev4000_day{day}_equity" for day in range(equities.shape[1])]].sum(axis=1)
    out["itm_total_equity"] += out[[f"vev4500_day{day}_equity" for day in range(equities.shape[1])]].sum(axis=1)
    out["max_abs_position"] = out[
        [f"{label}_day{day}_max_abs_pos" for label in product_labels for day in range(equities.shape[1])]
    ].max(axis=1)
    return out


def resolve_output_path(args: argparse.Namespace) -> Path:
    if args.out is not None:
        return args.out
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    stage_name = "erf" if args.stage == "erf" else "mm"
    return DEFAULT_OUT_DIR / f"{stamp}_{stage_name}.csv"


def run_variants(variants: pd.DataFrame, jobs: int, chunk_size: int) -> pd.DataFrame:
    if variants.empty:
        return variants.copy()

    chunks = chunk_dataframe(variants, max(1, int(chunk_size)))
    if jobs <= 1 or len(chunks) == 1:
        init_worker(DAY_ARRAYS)
        completed = [simulate_chunk(chunk) for chunk in chunks]
        return pd.concat(completed, ignore_index=True)

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=jobs, initializer=init_worker, initargs=(DAY_ARRAYS,)) as pool:
        completed = list(pool.imap_unordered(simulate_chunk, chunks))
    return pd.concat(completed, ignore_index=True)


def main() -> None:
    args = parse_args()
    started = time.perf_counter()

    if args.stage == "erf":
        variants = build_erf_variants(args)
    else:
        variants = build_mm_variants(args)

    jobs = int(args.jobs) if int(args.jobs) > 0 else min(os.cpu_count() or 1, max(1, len(variants)))
    jobs = max(1, min(jobs, len(variants)))

    day_data = [build_day_arrays(day) for day in (0, 1, 2)]
    global DAY_ARRAYS
    DAY_ARRAYS = stack_day_data(day_data)
    loaded = time.perf_counter()

    results = run_variants(variants, jobs=jobs, chunk_size=int(args.chunk_size))
    simulated = time.perf_counter()

    results = results.sort_values(
        ["robust_score", "total_equity", "min_day_equity", "total_fills"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    results.insert(0, "rank", np.arange(1, len(results) + 1))

    out_path = resolve_output_path(args)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    finished = time.perf_counter()

    print(f"Loader: {'polars' if pl is not None else 'pandas'}")
    print(f"Stage: {args.stage}")
    print(f"Variants: {len(variants):,}")
    print(f"Jobs: {jobs}")
    print(f"Wrote: {out_path}")
    print(
        f"Elapsed: {finished - started:.2f}s "
        f"(load {loaded - started:.2f}s, simulate {simulated - loaded:.2f}s)"
    )

    cols = [
        "rank",
        "robust_score",
        "total_equity",
        "min_day_equity",
        "mean_day_equity",
        "velv_total_equity",
        "itm_total_equity",
        "total_fills",
        "max_abs_position",
        "velv_erf_center",
        "velv_erf_width",
        "velv_erf_target_scale",
        "velv_erf_tail_abs",
        "itm_tv_center",
        "itm_tv_width",
        "itm_tv_target_scale",
        "itm_tv_tail_abs",
        "velv_fair_span",
        "velv_quote_width",
        "velv_order_size",
        "velv_active_limit",
        "velv_target_skew",
        "itm_fair_span",
        "itm_quote_width",
        "itm_order_size",
        "itm_active_limit",
        "itm_target_skew",
    ]
    display_cols = [column for column in cols if column in results.columns]
    print(results[display_cols].head(int(args.top)).to_string(index=False))


if __name__ == "__main__":
    main()
