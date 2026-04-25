#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

try:
    import polars as pl
except Exception:  # pragma: no cover - optional speed path
    pl = None


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "rounds" / "ROUND_3"
DEFAULT_OUT = ROOT / "outputs" / "velv_bs_sweep" / "mm_summary_numba.csv"

PRODUCTS = ("VEV_5000", "VEV_5100", "VEV_5200", "VEV_5300")
N_PRODUCTS = len(PRODUCTS)

# Current independent VEV_5400-VEV_5500 vertical layer, added so the fast
# results are directly comparable to velv_black_scholes_mm.py.
VERTICAL_EQUITY_BY_DAY = np.array([168.0, 133.0, 325.0], dtype=np.float64)
VERTICAL_FILLS_BY_DAY = np.array([34, 36, 36], dtype=np.int64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="High-performance Numba sweep for core VELV voucher market-making."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument(
        "--no-vertical-baseline",
        action="store_true",
        help="Report only the core MM layer, without the fixed 5400-5500 vertical layer.",
    )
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
            # Core VEV products have at most one tape row per timestamp in this
            # dataset; aggregate defensively if that changes.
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


def build_variants() -> pd.DataFrame:
    rows = []
    for active_limit in (40, 60, 80, 100, 120, 160):
        for order_size in (3, 5, 8, 10, 13, 15, 21):
            for quote_width in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
                for take_edge in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                    for fair_span in (8, 10, 14, 20, 28, 35, 50):
                        for inventory_skew in (0.02, 0.03, 0.05, 0.08, 0.12):
                            rows.append(
                                {
                                    "VOUCHER_MM_ACTIVE_LIMIT": active_limit,
                                    "VOUCHER_MM_ORDER_SIZE": order_size,
                                    "VOUCHER_MM_QUOTE_WIDTH": quote_width,
                                    "VOUCHER_MM_TAKE_EDGE": take_edge,
                                    "VOUCHER_MM_FAIR_SPAN": fair_span,
                                    "VOUCHER_MM_INVENTORY_SKEW": inventory_skew,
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
def execute_buy(
    order_price: int,
    quantity: int,
    product_idx: int,
    timestamp_idx: int,
    bids_prices: np.ndarray,
    bids_volumes: np.ndarray,
    asks_prices: np.ndarray,
    asks_volumes: np.ndarray,
    trade_prices: np.ndarray,
    trade_quantities_left: np.ndarray,
) -> tuple[int, float, int]:
    remaining = quantity
    cash_delta = 0.0
    filled = 0

    for level in range(3):
        ask_price = asks_prices[product_idx, timestamp_idx, level]
        ask_qty = asks_volumes[product_idx, timestamp_idx, level]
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
    bids_prices: np.ndarray,
    bids_volumes: np.ndarray,
    asks_prices: np.ndarray,
    asks_volumes: np.ndarray,
    trade_prices: np.ndarray,
    trade_quantities_left: np.ndarray,
) -> tuple[int, float, int]:
    remaining = quantity
    cash_delta = 0.0
    filled = 0

    for level in range(3):
        bid_price = bids_prices[product_idx, timestamp_idx, level]
        bid_qty = bids_volumes[product_idx, timestamp_idx, level]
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
def simulate_one_variant(
    bid_prices: np.ndarray,
    bid_volumes: np.ndarray,
    ask_prices: np.ndarray,
    ask_volumes: np.ndarray,
    mids: np.ndarray,
    trade_prices: np.ndarray,
    trade_quantities: np.ndarray,
    final_mids: np.ndarray,
    active_limit: int,
    order_size: int,
    quote_width: float,
    take_edge: float,
    fair_span: int,
    inventory_skew: float,
) -> tuple[float, int]:
    n_products = mids.shape[0]
    n_ticks = mids.shape[1]
    alpha = 2.0 / (fair_span + 1.0)

    positions = np.zeros(n_products, dtype=np.int64)
    cash = np.zeros(n_products, dtype=np.float64)
    fairs = np.zeros(n_products, dtype=np.float64)
    fair_initialized = np.zeros(n_products, dtype=np.int64)
    num_fills = 0
    trade_quantities_left = trade_quantities.copy()

    for t in range(n_ticks):
        for p in range(n_products):
            best_bid = bid_prices[p, t, 0]
            best_ask = ask_prices[p, t, 0]
            if best_bid <= 0 or best_ask <= 0:
                continue

            mid = 0.5 * (best_bid + best_ask)
            if fair_initialized[p] == 0:
                fair = mid
                fair_initialized[p] = 1
            else:
                fair = alpha * mid + (1.0 - alpha) * fairs[p]
            fairs[p] = fair

            effective_position = positions[p]

            buy_aggressive_qty = 0
            sell_aggressive_qty = 0
            if best_ask < fair - take_edge and effective_position < active_limit:
                buy_aggressive_qty = min(ask_volumes[p, t, 0], order_size, active_limit - effective_position)
                if buy_aggressive_qty > 0:
                    effective_position += buy_aggressive_qty

            if best_bid > fair + take_edge and effective_position > -active_limit:
                sell_aggressive_qty = min(bid_volumes[p, t, 0], order_size, active_limit + effective_position)
                if sell_aggressive_qty > 0:
                    effective_position -= sell_aggressive_qty

            reservation_price = fair - inventory_skew * effective_position
            passive_bid = floor_int(reservation_price - quote_width)
            passive_ask = ceil_int(reservation_price + quote_width)
            passive_bid = min(passive_bid, best_ask - 1)
            passive_ask = max(passive_ask, best_bid + 1)
            if passive_bid >= passive_ask:
                passive_bid = floor_int(reservation_price - 1.0)
                passive_ask = ceil_int(reservation_price + 1.0)

            passive_buy_qty = min(order_size, max(0, active_limit - effective_position))
            passive_sell_qty = min(order_size, max(0, active_limit + effective_position))

            total_buy = buy_aggressive_qty + passive_buy_qty
            total_sell = sell_aggressive_qty + passive_sell_qty
            if positions[p] + total_buy > 300 or positions[p] - total_sell < -300:
                continue

            if buy_aggressive_qty > 0:
                filled, cash_delta, fill_count = execute_buy(
                    best_ask,
                    buy_aggressive_qty,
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
                num_fills += fill_count

            if sell_aggressive_qty > 0:
                filled, cash_delta, fill_count = execute_sell(
                    best_bid,
                    sell_aggressive_qty,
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
                num_fills += fill_count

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
                num_fills += fill_count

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
                num_fills += fill_count

    equity = 0.0
    for p in range(n_products):
        equity += cash[p] + positions[p] * final_mids[p]
    return equity, num_fills


@njit(cache=True)
def simulate_grid(
    bid_prices_by_day: np.ndarray,
    bid_volumes_by_day: np.ndarray,
    ask_prices_by_day: np.ndarray,
    ask_volumes_by_day: np.ndarray,
    mids_by_day: np.ndarray,
    trade_prices_by_day: np.ndarray,
    trade_quantities_by_day: np.ndarray,
    final_mids_by_day: np.ndarray,
    active_limits: np.ndarray,
    order_sizes: np.ndarray,
    quote_widths: np.ndarray,
    take_edges: np.ndarray,
    fair_spans: np.ndarray,
    inventory_skews: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_variants = active_limits.shape[0]
    n_days = bid_prices_by_day.shape[0]
    equities = np.zeros((n_variants, n_days), dtype=np.float64)
    fills = np.zeros((n_variants, n_days), dtype=np.int64)

    for v in range(n_variants):
        for d in range(n_days):
            equity, num_fills = simulate_one_variant(
                bid_prices_by_day[d],
                bid_volumes_by_day[d],
                ask_prices_by_day[d],
                ask_volumes_by_day[d],
                mids_by_day[d],
                trade_prices_by_day[d],
                trade_quantities_by_day[d],
                final_mids_by_day[d],
                int(active_limits[v]),
                int(order_sizes[v]),
                float(quote_widths[v]),
                float(take_edges[v]),
                int(fair_spans[v]),
                float(inventory_skews[v]),
            )
            equities[v, d] = equity
            fills[v, d] = num_fills

    return equities, fills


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


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    day_data = [build_day_arrays(day) for day in (0, 1, 2)]
    loaded = time.perf_counter()
    variants = build_variants()

    arrays = stack_day_data(day_data)
    active_limits = variants["VOUCHER_MM_ACTIVE_LIMIT"].to_numpy(np.int64)
    order_sizes = variants["VOUCHER_MM_ORDER_SIZE"].to_numpy(np.int64)
    quote_widths = variants["VOUCHER_MM_QUOTE_WIDTH"].to_numpy(np.float64)
    take_edges = variants["VOUCHER_MM_TAKE_EDGE"].to_numpy(np.float64)
    fair_spans = variants["VOUCHER_MM_FAIR_SPAN"].to_numpy(np.int64)
    inventory_skews = variants["VOUCHER_MM_INVENTORY_SKEW"].to_numpy(np.float64)

    equities, fills = simulate_grid(
        *arrays,
        active_limits,
        order_sizes,
        quote_widths,
        take_edges,
        fair_spans,
        inventory_skews,
    )
    simulated = time.perf_counter()

    results = variants.copy()
    for day in (0, 1, 2):
        results[f"mm_day{day}_equity"] = equities[:, day]
        results[f"mm_day{day}_fills"] = fills[:, day]
        if args.no_vertical_baseline:
            results[f"day{day}_equity"] = equities[:, day]
            results[f"day{day}_fills"] = fills[:, day]
        else:
            results[f"day{day}_equity"] = equities[:, day] + VERTICAL_EQUITY_BY_DAY[day]
            results[f"day{day}_fills"] = fills[:, day] + VERTICAL_FILLS_BY_DAY[day]

    day_equity_cols = [f"day{day}_equity" for day in (0, 1, 2)]
    day_fill_cols = [f"day{day}_fills" for day in (0, 1, 2)]
    results["mm_total_equity"] = equities.sum(axis=1)
    results["total_equity"] = results[day_equity_cols].sum(axis=1)
    results["mean_equity"] = results["total_equity"] / 3.0
    results["min_day_equity"] = results[day_equity_cols].min(axis=1)
    results["total_fills"] = results[day_fill_cols].sum(axis=1)
    results = results.sort_values(
        ["total_equity", "min_day_equity", "total_fills"],
        ascending=[False, False, True],
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    finished = time.perf_counter()

    print(f"Loader: {'polars' if pl is not None else 'pandas'}")
    print(f"Variants: {len(variants):,}")
    print(f"Wrote: {args.out}")
    print(
        f"Elapsed: {finished - started:.2f}s "
        f"(load {loaded - started:.2f}s, simulate {simulated - loaded:.2f}s, "
        f"{(simulated - loaded) / max(len(variants), 1):.5f}s/variant)"
    )
    print(results.head(int(args.top)).to_string(index=False))


if __name__ == "__main__":
    main()
