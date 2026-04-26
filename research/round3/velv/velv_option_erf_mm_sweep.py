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
DEFAULT_OUT_DIR = ROOT / "outputs" / "velv_option_erf_mm_sweep"
UNDERLYING = "VELVETFRUIT_EXTRACT"
POSITION_LIMIT = 300

PRODUCT_SPECS = {
    "VEV_4000": {
        "strike": 4000,
        "tv_centers": [-0.25, 0.0, 0.25, 0.5],
        "tv_widths": [0.25, 0.40, 0.60, 0.80],
        "tv_scales": [40, 80, 120, 160],
        "tv_tail_abs": [0.80, 0.85, 0.95],
        "fair_spans": [8, 12, 20, 30],
        "quote_widths": [6.0, 7.5, 9.0, 12.0],
        "order_sizes": [3, 5, 8],
        "target_skews": [0.04, 0.06, 0.08, 0.10],
        "active_limits": [60, 100, 140],
        "max_target_shifts": [12.0],
        "take_edges": [0.5, 1.0],
        "take_gaps": [5, 10, 15],
        "baseline": {
            "tv_center": 0.25,
            "tv_width": 0.40,
            "tv_target_scale": 120,
            "tv_tail_abs": 0.85,
            "fair_span": 20,
            "quote_width": 9.0,
            "order_size": 5,
            "active_limit": 100,
            "target_skew": 0.06,
            "max_target_shift": 12.0,
            "take_edge": 0.5,
            "take_gap": 10,
        },
    },
    "VEV_4500": {
        "strike": 4500,
        "tv_centers": [-0.50, -0.25, 0.0, 0.25, 0.5],
        "tv_widths": [0.25, 0.40, 0.60, 0.80, 1.00],
        "tv_scales": [40, 80, 120, 160],
        "tv_tail_abs": [0.80, 0.85, 0.95],
        "fair_spans": [8, 12, 20, 30],
        "quote_widths": [6.0, 8.0, 10.0, 12.0],
        "order_sizes": [2, 3, 5, 8],
        "target_skews": [0.02, 0.04, 0.06, 0.08],
        "active_limits": [40, 80, 120],
        "max_target_shifts": [12.0],
        "take_edges": [0.5, 1.0],
        "take_gaps": [5, 10, 15],
        "baseline": {
            "tv_center": 0.0,
            "tv_width": 0.50,
            "tv_target_scale": 120,
            "tv_tail_abs": 0.85,
            "fair_span": 20,
            "quote_width": 9.0,
            "order_size": 5,
            "active_limit": 100,
            "target_skew": 0.06,
            "max_target_shift": 12.0,
            "take_edge": 0.5,
            "take_gap": 10,
        },
    },
}


DAY_ARRAYS = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="High-performance staged ERF/MM sweep for a single VELV option market-making bot."
    )
    parser.add_argument("--product", choices=sorted(PRODUCT_SPECS), required=True)
    parser.add_argument("--stage", choices=["erf", "mm"], default="erf")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--chunk-size", type=int, default=512)

    parser.add_argument("--seed-csv", type=Path, default=None)
    parser.add_argument("--seed-top", type=int, default=5)

    parser.add_argument("--tv-centers", type=float, nargs="+", default=None)
    parser.add_argument("--tv-widths", type=float, nargs="+", default=None)
    parser.add_argument("--tv-scales", type=int, nargs="+", default=None)
    parser.add_argument("--tv-tail-abs", type=float, nargs="+", default=None)

    parser.add_argument("--fair-spans", type=int, nargs="+", default=None)
    parser.add_argument("--quote-widths", type=float, nargs="+", default=None)
    parser.add_argument("--order-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--target-skews", type=float, nargs="+", default=None)
    parser.add_argument("--active-limits", type=int, nargs="+", default=None)
    parser.add_argument("--max-target-shifts", type=float, nargs="+", default=None)
    parser.add_argument("--take-edges", type=float, nargs="+", default=None)
    parser.add_argument("--take-gaps", type=int, nargs="+", default=None)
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


def resolve_grid(args: argparse.Namespace, spec: dict, name: str):
    cli_name = name.replace("_", "-")
    _ = cli_name  # quiet linters; just used for readability when matching names
    value = getattr(args, name)
    if value is not None:
        return value
    return spec[name]


def build_day_arrays(day: int, product: str, strike: int) -> dict[str, np.ndarray]:
    prices = read_csv(DATA_DIR / f"prices_round_3_day_{day}.csv")
    trades = read_csv(DATA_DIR / f"trades_round_3_day_{day}.csv")

    spot = filter_product(prices, UNDERLYING)
    option = filter_product(prices, product)
    timestamps = column_to_numpy(spot, "timestamp", np.int64)
    n = len(timestamps)
    ts_to_index = {int(ts): idx for idx, ts in enumerate(timestamps)}

    bid_prices = np.zeros((n, 3), dtype=np.int64)
    bid_volumes = np.zeros((n, 3), dtype=np.int64)
    ask_prices = np.zeros((n, 3), dtype=np.int64)
    ask_volumes = np.zeros((n, 3), dtype=np.int64)
    for level in range(3):
        bid_prices[:, level] = int_column_to_numpy(option, f"bid_price_{level + 1}")
        bid_volumes[:, level] = int_column_to_numpy(option, f"bid_volume_{level + 1}")
        ask_prices[:, level] = int_column_to_numpy(option, f"ask_price_{level + 1}")
        ask_volumes[:, level] = int_column_to_numpy(option, f"ask_volume_{level + 1}")

    trade_prices = np.zeros(n, dtype=np.int64)
    trade_quantities = np.zeros(n, dtype=np.int64)
    option_trades = filter_symbol(trades, product)
    if len(option_trades) > 0:
        trade_ts = column_to_numpy(option_trades, "timestamp", np.int64)
        trade_px = column_to_numpy(option_trades, "price", np.float64).astype(np.int64)
        trade_qty = column_to_numpy(option_trades, "quantity", np.float64).astype(np.int64)
        for ts, px, qty in zip(trade_ts, trade_px, trade_qty):
            idx = ts_to_index.get(int(ts))
            if idx is None:
                continue
            if trade_quantities[idx] == 0:
                trade_prices[idx] = int(px)
            trade_quantities[idx] += int(qty)

    spot_mid = column_to_numpy(spot, "mid_price", np.float64)
    option_mid = column_to_numpy(option, "mid_price", np.float64)
    intrinsic = np.maximum(spot_mid - float(strike), 0.0)
    time_value = option_mid - intrinsic

    return {
        "spot_mid": spot_mid,
        "bid_prices": bid_prices,
        "bid_volumes": bid_volumes,
        "ask_prices": ask_prices,
        "ask_volumes": ask_volumes,
        "trade_prices": trade_prices,
        "trade_quantities": trade_quantities,
        "final_mid": float(option_mid[-1]),
        "time_value": time_value,
    }


def stack_day_data(day_data: list[dict[str, np.ndarray]]):
    return (
        np.stack([d["spot_mid"] for d in day_data]),
        np.stack([d["bid_prices"] for d in day_data]),
        np.stack([d["bid_volumes"] for d in day_data]),
        np.stack([d["ask_prices"] for d in day_data]),
        np.stack([d["ask_volumes"] for d in day_data]),
        np.stack([d["trade_prices"] for d in day_data]),
        np.stack([d["trade_quantities"] for d in day_data]),
        np.array([d["final_mid"] for d in day_data], dtype=np.float64),
    )


def build_erf_variants(args: argparse.Namespace, spec: dict) -> pd.DataFrame:
    baseline = spec["baseline"]
    rows = []
    for center in resolve_grid(args, spec, "tv_centers"):
        for width in resolve_grid(args, spec, "tv_widths"):
            for scale in resolve_grid(args, spec, "tv_scales"):
                for tail_abs in resolve_grid(args, spec, "tv_tail_abs"):
                    rows.append(
                        {
                            "tv_center": float(center),
                            "tv_width": float(width),
                            "tv_target_scale": int(scale),
                            "tv_tail_abs": float(tail_abs),
                            "fair_span": int(baseline["fair_span"]),
                            "quote_width": float(baseline["quote_width"]),
                            "order_size": int(baseline["order_size"]),
                            "active_limit": int(baseline["active_limit"]),
                            "target_skew": float(baseline["target_skew"]),
                            "max_target_shift": float(baseline["max_target_shift"]),
                            "take_edge": float(baseline["take_edge"]),
                            "take_gap": int(baseline["take_gap"]),
                        }
                    )
    return pd.DataFrame(rows)


def build_mm_variants(args: argparse.Namespace, spec: dict) -> pd.DataFrame:
    if args.seed_csv is None:
        raise ValueError("--seed-csv is required for --stage mm")

    seeds = pd.read_csv(args.seed_csv)
    if seeds.empty:
        raise ValueError(f"Seed CSV is empty: {args.seed_csv}")
    seeds = seeds.head(int(args.seed_top)).copy()

    rows = []
    for _, seed in seeds.iterrows():
        for fair_span in resolve_grid(args, spec, "fair_spans"):
            for quote_width in resolve_grid(args, spec, "quote_widths"):
                for order_size in resolve_grid(args, spec, "order_sizes"):
                    for target_skew in resolve_grid(args, spec, "target_skews"):
                        for active_limit in resolve_grid(args, spec, "active_limits"):
                            for max_target_shift in resolve_grid(args, spec, "max_target_shifts"):
                                for take_edge in resolve_grid(args, spec, "take_edges"):
                                    for take_gap in resolve_grid(args, spec, "take_gaps"):
                                        rows.append(
                                            {
                                                "seed_rank": int(seed.get("rank", 0)),
                                                "seed_total_equity": float(seed.get("total_equity", 0.0)),
                                                "tv_center": float(seed["tv_center"]),
                                                "tv_width": float(seed["tv_width"]),
                                                "tv_target_scale": int(seed["tv_target_scale"]),
                                                "tv_tail_abs": float(seed["tv_tail_abs"]),
                                                "fair_span": int(fair_span),
                                                "quote_width": float(quote_width),
                                                "order_size": int(order_size),
                                                "active_limit": int(active_limit),
                                                "target_skew": float(target_skew),
                                                "max_target_shift": float(max_target_shift),
                                                "take_edge": float(take_edge),
                                                "take_gap": int(take_gap),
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
        ask_price = ask_prices[timestamp_idx, level]
        ask_qty = ask_volumes[timestamp_idx, level]
        if remaining <= 0:
            break
        if ask_price <= 0 or ask_qty <= 0 or ask_price > order_price:
            continue
        fill_qty = min(remaining, ask_qty)
        remaining -= fill_qty
        filled += fill_qty
        cash_delta -= ask_price * fill_qty

    if remaining > 0:
        tape_price = trade_prices[timestamp_idx]
        tape_qty = trade_quantities_left[timestamp_idx]
        if tape_qty > 0 and tape_price > 0 and tape_price <= order_price:
            fill_qty = min(remaining, tape_qty)
            remaining -= fill_qty
            filled += fill_qty
            cash_delta -= order_price * fill_qty
            trade_quantities_left[timestamp_idx] -= fill_qty

    return filled, cash_delta, 1 if filled > 0 else 0


@njit(cache=True)
def execute_sell(
    order_price: int,
    quantity: int,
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
        bid_price = bid_prices[timestamp_idx, level]
        bid_qty = bid_volumes[timestamp_idx, level]
        if remaining <= 0:
            break
        if bid_price <= 0 or bid_qty <= 0 or bid_price < order_price:
            continue
        fill_qty = min(remaining, bid_qty)
        remaining -= fill_qty
        filled += fill_qty
        cash_delta += bid_price * fill_qty

    if remaining > 0:
        tape_price = trade_prices[timestamp_idx]
        tape_qty = trade_quantities_left[timestamp_idx]
        if tape_qty > 0 and tape_price > 0 and tape_price >= order_price:
            fill_qty = min(remaining, tape_qty)
            remaining -= fill_qty
            filled += fill_qty
            cash_delta += order_price * fill_qty
            trade_quantities_left[timestamp_idx] -= fill_qty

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
    spot_mid: np.ndarray,
    bid_prices: np.ndarray,
    bid_volumes: np.ndarray,
    ask_prices: np.ndarray,
    ask_volumes: np.ndarray,
    trade_prices: np.ndarray,
    trade_quantities: np.ndarray,
    final_mid: float,
    strike: int,
    tv_center: float,
    tv_width: float,
    tv_target_scale: int,
    tv_tail_abs: float,
    fair_span: int,
    quote_width: float,
    order_size: int,
    active_limit: int,
    target_skew: float,
    max_target_shift: float,
    take_edge: float,
    take_gap: int,
) -> tuple[float, int, int]:
    position = 0
    cash = 0.0
    fair_signal = 0.0
    fair_initialized = 0
    max_abs_position = 0
    fills = 0
    trade_quantities_left = trade_quantities.copy()

    hard_limit = min(int(active_limit), POSITION_LIMIT)
    alpha = 2.0 / (float(fair_span) + 1.0)
    normal_step = max(order_size * 2, 6)
    tail_step = max(order_size * 4, 12)
    over_limit_step = max(order_size * 3, 9)

    n_ticks = spot_mid.shape[0]
    for t in range(n_ticks):
        best_bid = bid_prices[t, 0]
        best_ask = ask_prices[t, 0]
        if best_bid <= 0 or best_ask <= 0 or spot_mid[t] <= 0.0:
            continue

        mid = 0.5 * (best_bid + best_ask)
        intrinsic = max(0.0, spot_mid[t] - float(strike))
        signal_value = mid - intrinsic

        if fair_initialized == 0:
            fair_signal = signal_value
            fair_initialized = 1
        else:
            fair_signal = alpha * signal_value + (1.0 - alpha) * fair_signal
        fair_price = intrinsic + fair_signal

        width = tv_width
        if width < 1e-9:
            width = 1e-9
        erf_value = math.erf((signal_value - tv_center) / width)
        raw_target = int(np.round(-float(tv_target_scale) * erf_value))
        raw_target = clip_int(raw_target, -hard_limit, hard_limit)
        is_tail = 1 if abs(erf_value) >= tv_tail_abs else 0

        effective_position = position
        execution_target = smooth_target(
            effective_position,
            raw_target,
            hard_limit,
            is_tail,
            normal_step,
            tail_step,
            over_limit_step,
        )

        ask_qty = ask_volumes[t, 0]
        bid_qty = bid_volumes[t, 0]

        buy_gap = execution_target - effective_position
        if (
            order_size > 0
            and buy_gap >= take_gap
            and best_ask <= fair_price - take_edge
            and effective_position < hard_limit
        ):
            buy_take_qty = min(ask_qty, order_size, buy_gap, hard_limit - effective_position)
            if buy_take_qty > 0:
                filled, cash_delta, fill_count = execute_buy(
                    best_ask,
                    buy_take_qty,
                    t,
                    bid_prices,
                    bid_volumes,
                    ask_prices,
                    ask_volumes,
                    trade_prices,
                    trade_quantities_left,
                )
                position += filled
                effective_position += filled
                cash += cash_delta
                fills += fill_count

        sell_gap = effective_position - execution_target
        if (
            order_size > 0
            and sell_gap >= take_gap
            and best_bid >= fair_price + take_edge
            and effective_position > -hard_limit
        ):
            sell_take_qty = min(bid_qty, order_size, sell_gap, hard_limit + effective_position)
            if sell_take_qty > 0:
                filled, cash_delta, fill_count = execute_sell(
                    best_bid,
                    sell_take_qty,
                    t,
                    bid_prices,
                    bid_volumes,
                    ask_prices,
                    ask_volumes,
                    trade_prices,
                    trade_quantities_left,
                )
                position -= filled
                effective_position -= filled
                cash += cash_delta
                fills += fill_count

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
            passive_buy_qty = min(order_size, max(0, hard_limit - effective_position))
        passive_sell_qty = 0
        if execution_target <= effective_position:
            passive_sell_qty = min(order_size, max(0, hard_limit + effective_position))

        if passive_buy_qty > 0 and passive_bid > 0:
            filled, cash_delta, fill_count = execute_buy(
                passive_bid,
                passive_buy_qty,
                t,
                bid_prices,
                bid_volumes,
                ask_prices,
                ask_volumes,
                trade_prices,
                trade_quantities_left,
            )
            position += filled
            cash += cash_delta
            fills += fill_count

        if passive_sell_qty > 0 and passive_ask > 0:
            filled, cash_delta, fill_count = execute_sell(
                passive_ask,
                passive_sell_qty,
                t,
                bid_prices,
                bid_volumes,
                ask_prices,
                ask_volumes,
                trade_prices,
                trade_quantities_left,
            )
            position -= filled
            cash += cash_delta
            fills += fill_count

        if abs(position) > max_abs_position:
            max_abs_position = abs(position)

    equity = cash + position * final_mid
    return equity, fills, max_abs_position


@njit(cache=True)
def simulate_batch(
    spot_mid_by_day: np.ndarray,
    bid_prices_by_day: np.ndarray,
    bid_volumes_by_day: np.ndarray,
    ask_prices_by_day: np.ndarray,
    ask_volumes_by_day: np.ndarray,
    trade_prices_by_day: np.ndarray,
    trade_quantities_by_day: np.ndarray,
    final_mid_by_day: np.ndarray,
    strike: int,
    tv_center: np.ndarray,
    tv_width: np.ndarray,
    tv_target_scale: np.ndarray,
    tv_tail_abs: np.ndarray,
    fair_span: np.ndarray,
    quote_width: np.ndarray,
    order_size: np.ndarray,
    active_limit: np.ndarray,
    target_skew: np.ndarray,
    max_target_shift: np.ndarray,
    take_edge: np.ndarray,
    take_gap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_variants = tv_center.shape[0]
    n_days = spot_mid_by_day.shape[0]
    equities = np.zeros((n_variants, n_days), dtype=np.float64)
    fills = np.zeros((n_variants, n_days), dtype=np.int64)
    max_abs_positions = np.zeros((n_variants, n_days), dtype=np.int64)

    for v in range(n_variants):
        for d in range(n_days):
            day_equity, day_fills, day_max_abs = simulate_one_variant(
                spot_mid_by_day[d],
                bid_prices_by_day[d],
                bid_volumes_by_day[d],
                ask_prices_by_day[d],
                ask_volumes_by_day[d],
                trade_prices_by_day[d],
                trade_quantities_by_day[d],
                float(final_mid_by_day[d]),
                strike,
                float(tv_center[v]),
                float(tv_width[v]),
                int(tv_target_scale[v]),
                float(tv_tail_abs[v]),
                int(fair_span[v]),
                float(quote_width[v]),
                int(order_size[v]),
                int(active_limit[v]),
                float(target_skew[v]),
                float(max_target_shift[v]),
                float(take_edge[v]),
                int(take_gap[v]),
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


def simulate_chunk(payload: tuple[pd.DataFrame, int]) -> pd.DataFrame:
    chunk, strike = payload
    arrays = DAY_ARRAYS
    equities, fills, max_abs_positions = simulate_batch(
        *arrays,
        int(strike),
        chunk["tv_center"].to_numpy(np.float64),
        chunk["tv_width"].to_numpy(np.float64),
        chunk["tv_target_scale"].to_numpy(np.int64),
        chunk["tv_tail_abs"].to_numpy(np.float64),
        chunk["fair_span"].to_numpy(np.int64),
        chunk["quote_width"].to_numpy(np.float64),
        chunk["order_size"].to_numpy(np.int64),
        chunk["active_limit"].to_numpy(np.int64),
        chunk["target_skew"].to_numpy(np.float64),
        chunk["max_target_shift"].to_numpy(np.float64),
        chunk["take_edge"].to_numpy(np.float64),
        chunk["take_gap"].to_numpy(np.int64),
    )

    out = chunk.copy().reset_index(drop=True)
    for day in range(equities.shape[1]):
        out[f"day{day}_equity"] = equities[:, day]
        out[f"day{day}_fills"] = fills[:, day]
        out[f"day{day}_max_abs_pos"] = max_abs_positions[:, day]

    day_equity_cols = [f"day{day}_equity" for day in range(equities.shape[1])]
    day_fill_cols = [f"day{day}_fills" for day in range(equities.shape[1])]
    out["total_equity"] = out[day_equity_cols].sum(axis=1)
    out["mean_day_equity"] = out[day_equity_cols].mean(axis=1)
    out["min_day_equity"] = out[day_equity_cols].min(axis=1)
    out["std_day_equity"] = out[day_equity_cols].std(axis=1, ddof=0)
    out["robust_score"] = out["min_day_equity"] + 0.35 * out["mean_day_equity"] - 0.15 * out["std_day_equity"]
    out["total_fills"] = out[day_fill_cols].sum(axis=1)
    out["max_abs_position"] = out[[f"day{day}_max_abs_pos" for day in range(equities.shape[1])]].max(axis=1)
    return out


def resolve_output_path(args: argparse.Namespace) -> Path:
    if args.out is not None:
        return args.out
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    return DEFAULT_OUT_DIR / f"{stamp}_{args.product.lower()}_{args.stage}.csv"


def run_variants(variants: pd.DataFrame, strike: int, jobs: int, chunk_size: int) -> pd.DataFrame:
    if variants.empty:
        return variants.copy()

    chunks = chunk_dataframe(variants, max(1, int(chunk_size)))
    payloads = [(chunk, strike) for chunk in chunks]
    if jobs <= 1 or len(chunks) == 1:
        init_worker(DAY_ARRAYS)
        completed = [simulate_chunk(payload) for payload in payloads]
        return pd.concat(completed, ignore_index=True)

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=jobs, initializer=init_worker, initargs=(DAY_ARRAYS,)) as pool:
        completed = list(pool.imap_unordered(simulate_chunk, payloads))
    return pd.concat(completed, ignore_index=True)


def main() -> None:
    args = parse_args()
    spec = PRODUCT_SPECS[args.product]
    started = time.perf_counter()

    if args.stage == "erf":
        variants = build_erf_variants(args, spec)
    else:
        variants = build_mm_variants(args, spec)

    jobs = int(args.jobs) if int(args.jobs) > 0 else min(os.cpu_count() or 1, max(1, len(variants)))
    jobs = max(1, min(jobs, len(variants)))

    strike = int(spec["strike"])
    day_data = [build_day_arrays(day, args.product, strike) for day in (0, 1, 2)]
    global DAY_ARRAYS
    DAY_ARRAYS = stack_day_data(day_data)
    loaded = time.perf_counter()

    results = run_variants(variants, strike=strike, jobs=jobs, chunk_size=int(args.chunk_size))
    simulated = time.perf_counter()

    results.insert(0, "product", args.product)
    results.insert(1, "strike", strike)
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
    print(f"Product: {args.product}")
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
        "std_day_equity",
        "day0_equity",
        "day1_equity",
        "day2_equity",
        "total_fills",
        "max_abs_position",
        "tv_center",
        "tv_width",
        "tv_target_scale",
        "tv_tail_abs",
        "fair_span",
        "quote_width",
        "order_size",
        "active_limit",
        "target_skew",
        "max_target_shift",
        "take_edge",
        "take_gap",
    ]
    print(results[cols].head(int(args.top)).to_string(index=False))


if __name__ == "__main__":
    main()
