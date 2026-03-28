#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

sys.path.append(str(Path(__file__).parent.parent / "schemas"))
from datamodel import Order, OrderDepth, Trade, TradingState



DEFAULT_POSITION_LIMITS = {
    "EMERALDS": 20,
    "TOMATOES": 20,
}


class BacktestError(RuntimeError):
    pass


def load_trader_class(bot_path: Path):
    spec = importlib.util.spec_from_file_location("user_trader_module", bot_path)
    if spec is None or spec.loader is None:
        raise BacktestError(f"Could not import bot from {bot_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["user_trader_module"] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "Trader"):
        raise BacktestError("Bot script must define a Trader class")
    return module.Trader


def clean_int(v):
    if pd.isna(v):
        return None
    return int(v)


def build_order_depth(row: pd.Series) -> OrderDepth:
    depth = OrderDepth()
    for level in (1, 2, 3):
        bp = clean_int(row.get(f"bid_price_{level}"))
        bv = clean_int(row.get(f"bid_volume_{level}"))
        ap = clean_int(row.get(f"ask_price_{level}"))
        av = clean_int(row.get(f"ask_volume_{level}"))
        if bp is not None and bv is not None and bv > 0:
            depth.buy_orders[bp] = bv
        if ap is not None and av is not None and av > 0:
            depth.sell_orders[ap] = -av
    return depth


def get_mid_from_row(row: pd.Series) -> float:
    mid = row.get("mid_price")
    if pd.notna(mid):
        return float(mid)
    bid = clean_int(row.get("bid_price_1"))
    ask = clean_int(row.get("ask_price_1"))
    if bid is not None and ask is not None:
        return (bid + ask) / 2.0
    if bid is not None:
        return float(bid)
    if ask is not None:
        return float(ask)
    return math.nan


def normalize_run_output(run_output):
    if isinstance(run_output, tuple):
        if len(run_output) == 3:
            orders, conversions, trader_data = run_output
        elif len(run_output) == 2:
            orders, conversions = run_output
            trader_data = ""
        elif len(run_output) == 1:
            orders = run_output[0]
            conversions = 0
            trader_data = ""
        else:
            raise BacktestError("Unsupported return shape from Trader.run")
    else:
        orders = run_output
        conversions = 0
        trader_data = ""
    if trader_data is None:
        trader_data = ""
    return orders, conversions, trader_data


def execute_orders_for_symbol(
    symbol: str,
    orders: List[Order],
    book: OrderDepth,
    position_before: int,
    position_limit: int,
) -> Tuple[int, float, List[dict]]:
    fills: List[dict] = []
    pos = position_before
    cash_delta = 0.0

    asks = sorted([(p, -q) for p, q in book.sell_orders.items()])
    bids = sorted(book.buy_orders.items(), reverse=True)

    for order in orders:
        qty = int(order.quantity)
        price = int(order.price)
        if qty == 0:
            continue

        if qty > 0:
            buy_cap = max(0, position_limit - pos)
            remaining = min(qty, buy_cap)
            if remaining <= 0:
                continue
            new_asks = []
            for ask_price, ask_qty in asks:
                if remaining <= 0:
                    new_asks.append((ask_price, ask_qty))
                    continue
                if ask_price > price:
                    new_asks.append((ask_price, ask_qty))
                    continue
                fill_qty = min(remaining, ask_qty)
                if fill_qty > 0:
                    pos += fill_qty
                    cash_delta -= ask_price * fill_qty
                    remaining -= fill_qty
                    fills.append(
                        {
                            "symbol": symbol,
                            "side": "BUY",
                            "submitted_price": price,
                            "fill_price": ask_price,
                            "quantity": fill_qty,
                        }
                    )
                leftover = ask_qty - fill_qty
                if leftover > 0:
                    new_asks.append((ask_price, leftover))
            asks = new_asks

        else:
            sell_qty_requested = -qty
            sell_cap = max(0, position_limit + pos)
            remaining = min(sell_qty_requested, sell_cap)
            if remaining <= 0:
                continue
            new_bids = []
            for bid_price, bid_qty in bids:
                if remaining <= 0:
                    new_bids.append((bid_price, bid_qty))
                    continue
                if bid_price < price:
                    new_bids.append((bid_price, bid_qty))
                    continue
                fill_qty = min(remaining, bid_qty)
                if fill_qty > 0:
                    pos -= fill_qty
                    cash_delta += bid_price * fill_qty
                    remaining -= fill_qty
                    fills.append(
                        {
                            "symbol": symbol,
                            "side": "SELL",
                            "submitted_price": price,
                            "fill_price": bid_price,
                            "quantity": fill_qty,
                        }
                    )
                leftover = bid_qty - fill_qty
                if leftover > 0:
                    new_bids.append((bid_price, leftover))
            bids = new_bids

    return pos, cash_delta, fills


def detect_csv_separator(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline()
    return ";" if first_line.count(";") >= first_line.count(",") else ","


def read_market_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=detect_csv_separator(path))


def run_backtest_single_dataset(
    prices_path: Path,
    trades_path: Path,
    TraderClass,
    limits: Dict[str, int],
):
    prices = read_market_csv(prices_path).sort_values(["timestamp", "product"]).reset_index(drop=True)
    market_trades = read_market_csv(trades_path).sort_values(["timestamp", "symbol"]).reset_index(drop=True)

    trader = TraderClass()

    timestamps = sorted(prices["timestamp"].unique())
    products = sorted(prices["product"].unique())

    positions = {p: 0 for p in products}
    cash = {p: 0.0 for p in products}
    trader_data = ""
    own_trades_hist = defaultdict(list)
    equity_rows = []
    fill_rows = []

    mt_by_ts = defaultdict(lambda: defaultdict(list))
    for _, row in market_trades.iterrows():
        trade = Trade(
            symbol=row["symbol"],
            price=int(row["price"]),
            quantity=int(row["quantity"]),
            buyer=None if pd.isna(row.get("buyer")) else str(row.get("buyer")),
            seller=None if pd.isna(row.get("seller")) else str(row.get("seller")),
            timestamp=int(row["timestamp"]),
        )
        mt_by_ts[int(row["timestamp"] )][row["symbol"]].append(trade)

    for ts in timestamps:
        slice_df = prices[prices["timestamp"] == ts]
        order_depths = {}
        mid_prices = {}
        for _, row in slice_df.iterrows():
            product = row["product"]
            order_depths[product] = build_order_depth(row)
            mid_prices[product] = get_mid_from_row(row)

        state = TradingState(
            traderData=trader_data,
            timestamp=int(ts),
            listings={},
            order_depths=order_depths,
            own_trades={p: list(own_trades_hist[p]) for p in products},
            market_trades={p: list(mt_by_ts[ts].get(p, [])) for p in products},
            position=dict(positions),
            observations={},
        )

        run_output = trader.run(state)
        orders_by_symbol, conversions, trader_data = normalize_run_output(run_output)
        _ = conversions

        ts_fill_count = 0
        for product in products:
            orders = list(orders_by_symbol.get(product, [])) if orders_by_symbol else []
            new_pos, cash_delta, fills = execute_orders_for_symbol(
                product,
                orders,
                order_depths[product],
                positions[product],
                limits.get(product, 20),
            )
            positions[product] = new_pos
            cash[product] += cash_delta
            for fill in fills:
                ts_fill_count += 1
                trade_obj = Trade(
                    symbol=product,
                    price=fill["fill_price"],
                    quantity=fill["quantity"] if fill["side"] == "BUY" else -fill["quantity"],
                    buyer="SUBMISSION" if fill["side"] == "BUY" else "MARKET",
                    seller="MARKET" if fill["side"] == "BUY" else "SUBMISSION",
                    timestamp=int(ts),
                )
                own_trades_hist[product].append(trade_obj)
                fill_rows.append(
                    {
                        "timestamp": ts,
                        **fill,
                        "position_after": positions[product],
                        "cash_after_symbol": cash[product],
                    }
                )

        total_equity = 0.0
        row = {"timestamp": ts, "fills_this_tick": ts_fill_count}
        for product in products:
            mtm = cash[product] + positions[product] * mid_prices[product]
            row[f"position_{product}"] = positions[product]
            row[f"cash_{product}"] = cash[product]
            row[f"mid_{product}"] = mid_prices[product]
            row[f"equity_{product}"] = mtm
            total_equity += mtm
        row["total_equity"] = total_equity
        equity_rows.append(row)

    equity_df = pd.DataFrame(equity_rows)
    fills_df = pd.DataFrame(fill_rows)
    summary = {
        "prices_file": str(prices_path),
        "trades_file": str(trades_path),
        "num_timestamps": int(len(timestamps)),
        "products": products,
        "final_positions": positions,
        "final_cash": cash,
        "final_total_equity": float(equity_df.iloc[-1]["total_equity"] if len(equity_df) else 0.0),
        "num_fills": int(len(fills_df)),
        "position_limits": limits,
    }
    return summary, equity_df, fills_df


def parse_day_from_name(path: Path) -> int:
    m = re.search(r"day_(-?\d+)", path.name)
    if not m:
        return 10**9
    return int(m.group(1))


def find_round_datasets(data_root: Path, round_numbers: List[int] | None = None) -> List[Tuple[int, Path, Path]]:
    datasets = []
    round_dirs = sorted(data_root.glob("*round_*")) + sorted(data_root.glob("*ROUND_*"))
    for round_dir in round_dirs:
        if not round_dir.is_dir():
            continue
        m = re.search(r"(?i)ROUND_(\d+)", round_dir.name)
        if not m:
            continue
        round_no = int(m.group(1))
        if round_numbers is not None and round_no not in round_numbers:
            continue

        data_dir = round_dir / "data"
        if data_dir.is_dir():
            target_dir = data_dir
        else:
            target_dir = round_dir

        price_files = sorted(target_dir.glob("prices*.csv"), key=parse_day_from_name)
        trade_files = sorted(target_dir.glob("trades*.csv"), key=parse_day_from_name)
        trade_map = {parse_day_from_name(p): p for p in trade_files}

        for price_file in price_files:
            day = parse_day_from_name(price_file)
            trades_file = trade_map.get(day)
            if trades_file is None:
                continue
            datasets.append((round_no, price_file, trades_file))

    if not datasets:
        raise BacktestError(f"No matching datasets found under {data_root}")
    return datasets


def write_single_run_output(output_dir: Path, summary: dict, equity_df: pd.DataFrame, fills_df: pd.DataFrame):
    output_dir.mkdir(parents=True, exist_ok=True)
    equity_df.to_csv(output_dir / "equity_curve.csv", index=False)
    fills_df.to_csv(output_dir / "fills.csv", index=False)
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def run_many(datasets, bot_path: Path, output_root: Path, limits: Dict[str, int]):
    TraderClass = load_trader_class(bot_path)
    aggregate_rows = []

    for round_no, prices_path, trades_path in datasets:
        dataset_name = f"ROUND_{round_no}_{prices_path.stem.replace('prices_', '')}"
        out_dir = output_root / dataset_name
        summary, equity_df, fills_df = run_backtest_single_dataset(
            prices_path=prices_path,
            trades_path=trades_path,
            TraderClass=TraderClass,
            limits=limits,
        )
        summary["bot_file"] = str(bot_path)
        summary["round"] = round_no
        summary["dataset_name"] = dataset_name
        summary["notes"] = [
            "Immediate fills only against the visible top-3 book.",
            "Passive quotes are ignored, so this is conservative for market-making bots.",
            "PnL is marked to historical mid-price at each timestamp.",
        ]
        write_single_run_output(out_dir, summary, equity_df, fills_df)
        aggregate_rows.append(
            {
                "dataset_name": dataset_name,
                "round": round_no,
                "prices_file": str(prices_path),
                "trades_file": str(trades_path),
                "products": ",".join(summary["products"]),
                "num_timestamps": summary["num_timestamps"],
                "num_fills": summary["num_fills"],
                "final_total_equity": summary["final_total_equity"],
            }
        )

    aggregate_df = pd.DataFrame(aggregate_rows).sort_values(["round", "dataset_name"]).reset_index(drop=True)
    output_root.mkdir(parents=True, exist_ok=True)
    aggregate_df.to_csv(output_root / "aggregate_summary.csv", index=False)

    grand_summary = {
        "bot_file": str(bot_path),
        "num_datasets": int(len(aggregate_df)),
        "rounds": sorted(aggregate_df["round"].unique().tolist()) if not aggregate_df.empty else [],
        "total_final_equity_sum": float(aggregate_df["final_total_equity"].sum()) if not aggregate_df.empty else 0.0,
    }
    with open(output_root / "grand_summary.json", "w") as f:
        json.dump(grand_summary, f, indent=2)

    return aggregate_df, grand_summary


def main():
    parser = argparse.ArgumentParser(description="Simple local backtester for IMC-style bots")
    parser.add_argument("--bot", required=True, help="Path to trader bot python file")
    parser.add_argument("--out", default="data/results", help="Output directory")
    parser.add_argument("--data-root", default="data/rounds", help="Root folder containing round_* subfolders")
    parser.add_argument("--prices", help="Optional single prices csv path")
    parser.add_argument("--trades", help="Optional single trades csv path")
    parser.add_argument("--round", type=int, action="append", help="Optional round number to test; can be passed multiple times")
    parser.add_argument(
        "--limits",
        default="",
        help='Optional position limits like "EMERALDS=20,TOMATOES=20"',
    )
    args = parser.parse_args()

    limits = dict(DEFAULT_POSITION_LIMITS)
    if args.limits.strip():
        for piece in args.limits.split(","):
            k, v = piece.split("=")
            limits[k.strip()] = int(v.strip())

    bot_path = Path(args.bot)
    
    if args.out in ("data/results", "results"):
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        args.out = f"data/results/{timestamp}_{bot_path.stem}"

    out_root = Path(args.out)

    if args.prices or args.trades:
        if not (args.prices and args.trades):
            raise BacktestError("If you pass one of --prices/--trades, you must pass both.")
        TraderClass = load_trader_class(bot_path)
        summary, equity_df, fills_df = run_backtest_single_dataset(
            prices_path=Path(args.prices),
            trades_path=Path(args.trades),
            TraderClass=TraderClass,
            limits=limits,
        )
        summary["bot_file"] = str(bot_path)
        summary["notes"] = [
            "Immediate fills only against the visible top-3 book.",
            "Passive quotes are ignored, so this is conservative for market-making bots.",
            "PnL is marked to historical mid-price at each timestamp.",
        ]
        write_single_run_output(out_root, summary, equity_df, fills_df)
        print("=== Backtest complete (single dataset) ===")
        print(f"Bot: {summary['bot_file']}")
        print(f"Products: {', '.join(summary['products'])}")
        print(f"Final total equity: {summary['final_total_equity']:.2f}")
        print(f"Final positions: {summary['final_positions']}")
        print(f"Number of fills: {summary['num_fills']}")
        print(f"Wrote: {out_root / 'summary.json'}")
        return

    datasets = find_round_datasets(Path(args.data_root), args.round)
    aggregate_df, grand_summary = run_many(datasets, bot_path, out_root, limits)

    print("=== Backtest complete (multi dataset) ===")
    print(f"Bot: {bot_path}")
    print(f"Rounds tested: {grand_summary['rounds']}")
    print(f"Number of datasets: {grand_summary['num_datasets']}")
    print(f"Total final equity sum: {grand_summary['total_final_equity_sum']:.2f}")
    print(f"Wrote: {out_root / 'aggregate_summary.csv'}")
    print(f"Wrote: {out_root / 'grand_summary.json'}")
    if not aggregate_df.empty:
        print("\nPer-dataset results:")
        print(aggregate_df.to_string(index=False))


if __name__ == "__main__":
    main()
