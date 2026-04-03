from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtester.backtester import (  # noqa: E402
    DEFAULT_POSITION_LIMITS,
    BacktestError,
    build_order_depth,
    execute_orders_for_symbol,
    find_round_datasets,
    get_mid_from_row,
    load_trader_class,
    normalize_run_output,
    orders_respect_limit,
    read_market_csv,
)
from datamodel import Trade, TradingState  # noqa: E402


def repo_relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_round_number_from_path(path: Path) -> int | None:
    match = re.search(r"round_(\d+)", path.as_posix(), re.IGNORECASE)
    if match is None:
        return None
    return int(match.group(1))


def dataset_name_for(round_no: int, prices_path: Path) -> str:
    return f"ROUND_{round_no}_{prices_path.stem.replace('prices_', '')}"


def serialize_order(order: Any) -> Dict[str, int | str]:
    if not all(hasattr(order, attr) for attr in ("symbol", "price", "quantity")):
        raise BacktestError("Each order must expose symbol, price, and quantity")

    try:
        symbol = str(order.symbol)
        price = int(order.price)
        quantity = int(order.quantity)
    except Exception as exc:
        raise BacktestError("Order fields must be coercible to symbol/price/quantity") from exc

    return {
        "symbol": symbol,
        "price": price,
        "quantity": quantity,
    }


def discover_round_bots() -> List[Path]:
    return sorted(
        round_dir / "bot.py"
        for round_dir in ROOT.joinpath("rounds").glob("round_*")
        if (round_dir / "bot.py").is_file()
    )


def discover_latest_bot() -> Path:
    bots = discover_round_bots()
    if not bots:
        raise BacktestError("No rounds/round_X/bot.py files were found.")
    return max(bots, key=lambda path: parse_round_number_from_path(path) or -1)


def infer_limits(trader: Any) -> Dict[str, int]:
    limits: Dict[str, int] = {}

    for candidate in (
        getattr(trader, "POSITION_LIMITS", None),
        getattr(getattr(trader, "params", {}), "get", lambda *_: None)("POSITION_LIMITS"),
    ):
        if not isinstance(candidate, dict):
            continue
        for product, limit in candidate.items():
            if not isinstance(product, str):
                continue
            try:
                limits[product] = int(limit)
            except Exception:
                continue

    return limits or dict(DEFAULT_POSITION_LIMITS)


def format_orders_for_print(tick_orders: Dict[str, List[Dict[str, int | str]]]) -> List[str]:
    lines: List[str] = []
    for symbol in sorted(tick_orders):
        parts = []
        for order in tick_orders[symbol]:
            side = "BUY" if int(order["quantity"]) > 0 else "SELL"
            parts.append(f"{side} {abs(int(order['quantity']))} @ {int(order['price'])}")
        if parts:
            lines.append(f"  {symbol}: " + " | ".join(parts))
    return lines


def capture_output_lines(text: str, tail_size: int = 20) -> tuple[int, List[str]]:
    lines = text.splitlines()
    return len(lines), lines[-tail_size:]


def build_reference_payload(report: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "bot_file": report["bot_file"],
        "round": report["round"],
        "max_timestamps": report["max_timestamps"],
        "datasets": [
            {
                "dataset_name": dataset["dataset_name"],
                "ticks_run": dataset["ticks_run"],
                "products": dataset["products"],
                "position_limits": dataset["position_limits"],
                "final_positions": dataset["final_positions"],
                "final_cash": dataset["final_cash"],
                "final_total_equity": dataset["final_total_equity"],
                "num_order_events": dataset["num_order_events"],
                "num_fills": dataset["num_fills"],
                "order_trace": dataset["order_trace"],
                "failures": dataset["failures"],
            }
            for dataset in report["datasets"]
        ],
    }


def build_reference_fixture(report: Dict[str, Any]) -> Dict[str, Any]:
    payload = build_reference_payload(report)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    report_hash = hashlib.sha256(canonical.encode()).hexdigest()

    return {
        "bot_file": payload["bot_file"],
        "round": payload["round"],
        "max_timestamps": payload["max_timestamps"],
        "report_hash": report_hash,
        "datasets": {
            dataset["dataset_name"]: {
                "ticks_run": dataset["ticks_run"],
                "products": dataset["products"],
                "position_limits": dataset["position_limits"],
                "final_positions": dataset["final_positions"],
                "final_cash": dataset["final_cash"],
                "final_total_equity": dataset["final_total_equity"],
                "num_order_events": dataset["num_order_events"],
                "num_fills": dataset["num_fills"],
            }
            for dataset in payload["datasets"]
        },
    }


def require_official_run_output_shape(run_output: Any) -> None:
    if not isinstance(run_output, tuple) or len(run_output) != 3:
        raise BacktestError(
            "Official IMC compatibility requires Trader.run to return "
            "(orders, conversions, traderData)."
        )


def run_first_ticks_for_dataset(
    *,
    bot_path: Path,
    round_no: int,
    prices_path: Path,
    trades_path: Path,
    max_timestamps: int,
    print_orders: bool = False,
    log_fn: Callable[[str], None] = print,
) -> Dict[str, Any]:
    trader_class = load_trader_class(bot_path)
    trader = trader_class()
    limits = infer_limits(trader)

    prices = read_market_csv(prices_path).sort_values(["timestamp", "product"]).reset_index(drop=True)
    market_trades = read_market_csv(trades_path).sort_values(["timestamp", "symbol"]).reset_index(drop=True)

    timestamps = sorted(prices["timestamp"].unique())[:max_timestamps]
    products = sorted(prices["product"].unique())
    limits = {product: limits.get(product, DEFAULT_POSITION_LIMITS.get(product, 20)) for product in products}

    positions = {product: 0 for product in products}
    cash = {product: 0.0 for product in products}
    trader_data = ""
    own_trades_last_tick = defaultdict(list)
    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()

    mt_by_ts = defaultdict(lambda: defaultdict(list))
    for _, row in market_trades.iterrows():
        trade = Trade(
            symbol=row["symbol"],
            price=int(row["price"]),
            quantity=int(row["quantity"]),
            buyer=None if getattr(row, "get", None) is None or row.get("buyer") != row.get("buyer") else str(row.get("buyer")),
            seller=None if getattr(row, "get", None) is None or row.get("seller") != row.get("seller") else str(row.get("seller")),
            timestamp=int(row["timestamp"]),
        )
        mt_by_ts[int(row["timestamp"])][row["symbol"]].append(trade)

    order_trace = []
    fill_count = 0
    failures: List[str] = []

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
            own_trades={product: list(own_trades_last_tick[product]) for product in products},
            market_trades={product: list(mt_by_ts[ts].get(product, [])) for product in products},
            position=dict(positions),
            observations={},
        )

        with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(stderr_buffer):
            run_output = trader.run(state)
        require_official_run_output_shape(run_output)
        orders_by_symbol, conversions, trader_data = normalize_run_output(run_output)

        unknown_symbols = sorted(set(orders_by_symbol) - set(products))
        if unknown_symbols:
            failures.append(f"timestamp {ts}: returned unknown symbols {unknown_symbols}")

        own_trades_next_tick = defaultdict(list)
        tick_orders: Dict[str, List[Dict[str, int | str]]] = {}
        tick_fill_count = 0

        for product in products:
            raw_orders = list(orders_by_symbol.get(product, [])) if orders_by_symbol else []
            serialized_orders = [serialize_order(order) for order in raw_orders]

            if not orders_respect_limit(positions[product], raw_orders, limits[product]):
                failures.append(
                    f"timestamp {ts} {product}: submitted orders exceed position limit "
                    f"from position {positions[product]} with limit {limits[product]}"
                )

            if serialized_orders:
                tick_orders[product] = serialized_orders

            new_pos, cash_delta, fills = execute_orders_for_symbol(
                symbol=product,
                orders=raw_orders,
                book=order_depths[product],
                market_trades_for_symbol=mt_by_ts[ts].get(product, []),
                position_before=positions[product],
                position_limit=limits[product],
            )
            positions[product] = new_pos
            cash[product] += cash_delta

            for fill in fills:
                tick_fill_count += 1
                fill_count += 1
                trade_obj = Trade(
                    symbol=product,
                    price=int(fill["fill_price"]),
                    quantity=int(fill["quantity"]),
                    buyer="SUBMISSION" if fill["side"] == "BUY" else "MARKET",
                    seller="MARKET" if fill["side"] == "BUY" else "SUBMISSION",
                    timestamp=int(ts),
                )
                own_trades_next_tick[product].append(trade_obj)

        if tick_orders:
            tick_summary = {
                "timestamp": int(ts),
                "conversions": int(conversions),
                "orders": tick_orders,
                "positions_before": dict(state.position),
                "positions_after": dict(positions),
                "fills_this_tick": tick_fill_count,
            }
            order_trace.append(tick_summary)
            if print_orders:
                log_fn(f"timestamp {ts} | fills={tick_fill_count} | conversions={int(conversions)}")
                for line in format_orders_for_print(tick_orders):
                    log_fn(line)

        own_trades_last_tick = own_trades_next_tick

    final_total_equity = 0.0
    for product in products:
        last_mid = 0.0
        if timestamps:
            last_rows = prices[(prices["timestamp"] == timestamps[-1]) & (prices["product"] == product)]
            if not last_rows.empty:
                last_mid = get_mid_from_row(last_rows.iloc[0])
        final_total_equity += cash[product] + positions[product] * last_mid

    stdout_line_count, stdout_tail = capture_output_lines(stdout_buffer.getvalue())
    stderr_line_count, stderr_tail = capture_output_lines(stderr_buffer.getvalue())

    return {
        "bot_file": repo_relative(bot_path),
        "round": round_no,
        "dataset_name": dataset_name_for(round_no, prices_path),
        "prices_file": repo_relative(prices_path),
        "trades_file": repo_relative(trades_path),
        "ticks_run": len(timestamps),
        "products": products,
        "position_limits": limits,
        "final_positions": positions,
        "final_cash": cash,
        "final_total_equity": float(final_total_equity),
        "order_trace": order_trace,
        "num_order_events": len(order_trace),
        "num_fills": fill_count,
        "failures": failures,
        "stdout_line_count": stdout_line_count,
        "stdout_tail": stdout_tail,
        "stderr_line_count": stderr_line_count,
        "stderr_tail": stderr_tail,
    }


def run_first_ticks_for_bot(
    *,
    bot_path: Path,
    max_timestamps: int = 100,
    dataset_limit: int | None = None,
    print_orders: bool = False,
    log_fn: Callable[[str], None] = print,
) -> Dict[str, Any]:
    round_no = parse_round_number_from_path(bot_path)
    if round_no is None:
        raise BacktestError(f"Could not infer round number from {repo_relative(bot_path)}")

    datasets = find_round_datasets(ROOT / "data" / "rounds", [round_no])
    if dataset_limit is not None:
        datasets = datasets[:dataset_limit]

    dataset_reports = []
    all_failures: List[str] = []

    for dataset_round, prices_path, trades_path in datasets:
        report = run_first_ticks_for_dataset(
            bot_path=bot_path,
            round_no=dataset_round,
            prices_path=prices_path,
            trades_path=trades_path,
            max_timestamps=max_timestamps,
            print_orders=print_orders,
            log_fn=log_fn,
        )
        dataset_reports.append(report)
        all_failures.extend(f"{report['dataset_name']}: {failure}" for failure in report["failures"])

    return {
        "bot_file": repo_relative(bot_path),
        "round": round_no,
        "max_timestamps": max_timestamps,
        "datasets": dataset_reports,
        "failures": all_failures,
    }


def write_report(path: Path, report: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
