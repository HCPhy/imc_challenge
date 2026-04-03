#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import contextlib
import importlib.util
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_ROOT = ROOT / "schemas"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCHEMAS_ROOT))

from datamodel import OrderDepth, Trade, TradingState  # noqa: E402


DEFAULT_POSITION_LIMIT = 20
FALLBACK_PRODUCTS = ["EMERALDS", "TOMATOES"]
REFERENCE_BOT = ROOT / "rounds" / "round_0" / "example.py"
REFERENCE_EXPECTED = ROOT / "tests" / "fixtures" / "reference_synthetic_outputs.json"
SMOKE_CASES = ["startup_balanced", "stateful_followup", "sparse_books"]
REFERENCE_CASES = ["startup_balanced", "stateful_followup"]
BASE_PRICES = {
    "AMETHYSTS": 10000,
    "BANANAS": 5000,
    "CHOCOLATE": 8000,
    "COCONUT": 10000,
    "COCONUT_COUPON": 600,
    "EMERALDS": 10000,
    "GIFT_BASKET": 70000,
    "ORCHIDS": 1000,
    "PEARLS": 10000,
    "ROSES": 15000,
    "STARFRUIT": 5000,
    "STRAWBERRIES": 4000,
    "TOMATOES": 5000,
}


class SmokeCheckError(RuntimeError):
    pass


def repo_relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_trader_class(bot_path: Path):
    module_name = f"ci_loaded_{bot_path.stem}_{abs(hash(str(bot_path.resolve())))}"
    spec = importlib.util.spec_from_file_location(module_name, bot_path)
    if spec is None or spec.loader is None:
        raise SmokeCheckError(f"Could not import bot from {repo_relative(bot_path)}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    sys.path.insert(0, str(bot_path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        try:
            sys.path.remove(str(bot_path.parent))
        except ValueError:
            pass

    if not hasattr(module, "Trader"):
        raise SmokeCheckError(f"{repo_relative(bot_path)} must define a Trader class")
    return module.Trader


def normalize_run_output(run_output):
    if isinstance(run_output, tuple):
        if len(run_output) == 3:
            orders_by_symbol, conversions, trader_data = run_output
        elif len(run_output) == 2:
            orders_by_symbol, conversions = run_output
            trader_data = ""
        elif len(run_output) == 1:
            orders_by_symbol = run_output[0]
            conversions = 0
            trader_data = ""
        else:
            raise SmokeCheckError("Unsupported return shape from Trader.run")
    else:
        orders_by_symbol = run_output
        conversions = 0
        trader_data = ""

    if orders_by_symbol is None:
        orders_by_symbol = {}
    if trader_data is None:
        trader_data = ""

    if not isinstance(orders_by_symbol, dict):
        raise SmokeCheckError("Trader.run must return orders as a dict keyed by symbol")
    if not isinstance(trader_data, str):
        raise SmokeCheckError("Trader.run must return traderData as a string")

    try:
        conversions = int(conversions)
    except Exception as exc:
        raise SmokeCheckError("Trader.run must return conversions as an int-like value") from exc

    normalized_orders = {}
    for symbol, orders in orders_by_symbol.items():
        if orders is None:
            normalized_orders[str(symbol)] = []
            continue
        if not isinstance(orders, (list, tuple)):
            raise SmokeCheckError(f"Orders for {symbol} must be a list or tuple")
        normalized_orders[str(symbol)] = list(orders)

    return normalized_orders, conversions, trader_data


def capture_output_lines(text: str, tail_size: int = 20) -> tuple[int, List[str]]:
    lines = text.splitlines()
    return len(lines), lines[-tail_size:]


def is_product_name(value: str) -> bool:
    return any(ch.isalpha() for ch in value) and all(ch.isupper() or ch.isdigit() or ch == "_" for ch in value)


def extract_products_from_source(bot_path: Path) -> List[str]:
    try:
        source = bot_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except Exception:
        return []

    products = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if (
                    isinstance(key, ast.Constant)
                    and key.value == "POSITION_LIMITS"
                    and isinstance(value, ast.Dict)
                ):
                    for nested_key in value.keys:
                        if isinstance(nested_key, ast.Constant) and isinstance(nested_key.value, str):
                            if is_product_name(nested_key.value):
                                products.add(nested_key.value)

        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            left = node.left
            right = node.comparators[0]
            if isinstance(node.ops[0], ast.Eq):
                if isinstance(left, ast.Name) and left.id == "product" and isinstance(right, ast.Constant):
                    if isinstance(right.value, str) and is_product_name(right.value):
                        products.add(right.value)
                if isinstance(right, ast.Name) and right.id == "product" and isinstance(left, ast.Constant):
                    if isinstance(left.value, str) and is_product_name(left.value):
                        products.add(left.value)

    return sorted(products)


def infer_limits(trader: Any, bot_path: Path) -> Dict[str, int]:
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

    for product in extract_products_from_source(bot_path):
        limits.setdefault(product, DEFAULT_POSITION_LIMIT)

    if not limits:
        limits = {product: DEFAULT_POSITION_LIMIT for product in FALLBACK_PRODUCTS}

    return dict(sorted(limits.items()))


def base_price_for(product: str, index: int) -> int:
    return BASE_PRICES.get(product, 1000 * (index + 1))


def make_depth(buys: Dict[int, int], sells: Dict[int, int]) -> OrderDepth:
    order_depth = OrderDepth()
    order_depth.buy_orders = {int(price): int(size) for price, size in buys.items()}
    order_depth.sell_orders = {int(price): -abs(int(size)) for price, size in sells.items()}
    return order_depth


def make_trade(symbol: str, price: int, quantity: int, timestamp: int, buyer: str, seller: str) -> Trade:
    return Trade(
        symbol=symbol,
        price=int(price),
        quantity=int(quantity),
        buyer=buyer,
        seller=seller,
        timestamp=int(timestamp),
    )


def build_state(case_name: str, products: List[str], limits: Dict[str, int], trader_data: str) -> TradingState:
    order_depths = {}
    positions = {}
    own_trades = {}
    market_trades = {}

    for index, product in enumerate(products):
        base = base_price_for(product, index)
        limit = max(0, int(limits.get(product, DEFAULT_POSITION_LIMIT)))

        if case_name == "startup_balanced":
            order_depths[product] = make_depth(
                buys={base - 1: 5, base - 2: 4, base - 3: 3},
                sells={base + 1: 6, base + 2: 5, base + 3: 4},
            )
            positions[product] = 0
            own_trades[product] = []
            market_trades[product] = []

        elif case_name == "stateful_followup":
            order_depths[product] = make_depth(
                buys={base + 5: 10, base + 4: 4, base + 3: 4},
                sells={base + 7: 1, base + 8: 4, base + 9: 4},
            )
            signed_position = min(3, limit) if index % 2 == 0 else -min(2, limit)
            positions[product] = signed_position
            own_trades[product] = [
                make_trade(
                    symbol=product,
                    price=base + 1,
                    quantity=1,
                    timestamp=0,
                    buyer="SUBMISSION" if index % 2 == 0 else "MARKET",
                    seller="MARKET" if index % 2 == 0 else "SUBMISSION",
                )
            ]
            market_trades[product] = [
                make_trade(
                    symbol=product,
                    price=base + 6,
                    quantity=2,
                    timestamp=1,
                    buyer="A",
                    seller="B",
                )
            ]

        elif case_name == "sparse_books":
            if index % 2 == 0:
                order_depths[product] = make_depth(buys={base - 1: 2}, sells={})
            else:
                order_depths[product] = make_depth(buys={}, sells={base + 1: 2})
            positions[product] = 0
            own_trades[product] = []
            market_trades[product] = []

        else:
            raise SmokeCheckError(f"Unknown synthetic case: {case_name}")

    timestamp_map = {
        "startup_balanced": 0,
        "stateful_followup": 1,
        "sparse_books": 2,
    }

    return TradingState(
        traderData=trader_data,
        timestamp=timestamp_map[case_name],
        listings={},
        order_depths=order_depths,
        own_trades=own_trades,
        market_trades=market_trades,
        position=positions,
        observations={},
    )


def serialize_order(order: Any) -> Dict[str, int | str]:
    if not all(hasattr(order, attr) for attr in ("symbol", "price", "quantity")):
        raise SmokeCheckError("Each order must expose symbol, price, and quantity")

    try:
        symbol = str(order.symbol)
        price = int(order.price)
        quantity = int(order.quantity)
    except Exception as exc:
        raise SmokeCheckError("Order fields must be coercible to the IMC datamodel types") from exc

    return {
        "symbol": symbol,
        "price": price,
        "quantity": quantity,
    }


def validate_case_output(
    state: TradingState,
    serialized_orders: Dict[str, List[Dict[str, int | str]]],
    limits: Dict[str, int],
    trader_data: str,
) -> List[str]:
    failures: List[str] = []
    symbols_in_state = set(state.order_depths)

    if len(trader_data) > 4096:
        failures.append(f"traderData is too large for a smoke check: {len(trader_data)} bytes")

    for symbol, orders in serialized_orders.items():
        if symbol not in symbols_in_state:
            failures.append(f"Returned orders for unknown symbol {symbol}")
            continue

        total_buy = 0
        total_sell = 0

        for order in orders:
            order_symbol = str(order["symbol"])
            price = int(order["price"])
            quantity = int(order["quantity"])

            if order_symbol != symbol:
                failures.append(f"Order symbol mismatch for {symbol}: got {order_symbol}")
            if price <= 0:
                failures.append(f"{symbol} contains a non-positive price {price}")
            if quantity == 0:
                failures.append(f"{symbol} contains a zero-quantity order")

            if quantity > 0:
                total_buy += quantity
            else:
                total_sell += -quantity

        limit = int(limits.get(symbol, DEFAULT_POSITION_LIMIT))
        position_before = int(state.position.get(symbol, 0))
        if position_before + total_buy > limit:
            failures.append(
                f"{symbol} total buy size would breach the position limit ({position_before + total_buy} > {limit})"
            )
        if position_before - total_sell < -limit:
            failures.append(
                f"{symbol} total sell size would breach the position limit ({position_before - total_sell} < {-limit})"
            )

    return failures


def run_bot_smoke(bot_path: Path) -> Dict[str, Any]:
    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()

    with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(stderr_buffer):
        trader_class = load_trader_class(bot_path)
        trader = trader_class()
        limits = infer_limits(trader, bot_path)
        products = sorted(limits)
        carried_trader_data = ""
        case_results = []
        failures: List[str] = []

        for case_name in SMOKE_CASES:
            state = build_state(case_name, products, limits, carried_trader_data)
            run_output = trader.run(state)
            orders_by_symbol, conversions, trader_data = normalize_run_output(run_output)

            serialized_orders = {
                symbol: [serialize_order(order) for order in orders]
                for symbol, orders in orders_by_symbol.items()
            }
            case_failures = validate_case_output(
                state=state,
                serialized_orders=serialized_orders,
                limits=limits,
                trader_data=trader_data,
            )
            failures.extend(f"{case_name}: {failure}" for failure in case_failures)

            case_results.append(
                {
                    "case": case_name,
                    "input": {
                        "timestamp": state.timestamp,
                        "position": state.position,
                        "traderData": state.traderData,
                        "products": products,
                    },
                    "output": {
                        "orders": serialized_orders,
                        "conversions": conversions,
                        "traderData": trader_data,
                    },
                }
            )
            carried_trader_data = trader_data

    stdout_line_count, stdout_tail = capture_output_lines(stdout_buffer.getvalue())
    stderr_line_count, stderr_tail = capture_output_lines(stderr_buffer.getvalue())

    warnings: List[str] = []
    if stdout_line_count > 0:
        warnings.append(f"Captured {stdout_line_count} stdout lines from the bot.")
    if stderr_line_count > 0:
        warnings.append(f"Captured {stderr_line_count} stderr lines from the bot.")

    return {
        "bot_file": repo_relative(bot_path),
        "products": products,
        "position_limits": limits,
        "cases": case_results,
        "warnings": warnings,
        "failures": failures,
        "stdout_line_count": stdout_line_count,
        "stdout_tail": stdout_tail,
        "stderr_line_count": stderr_line_count,
        "stderr_tail": stderr_tail,
    }


def compare_reference(actual: Dict[str, Any], expected: Dict[str, Any]) -> List[str]:
    failures: List[str] = []

    if actual["bot_file"] != expected["bot_file"]:
        failures.append(f"bot_file mismatch: expected {expected['bot_file']}, got {actual['bot_file']}")

    if actual["products"] != expected["products"]:
        failures.append(f"products mismatch: expected {expected['products']}, got {actual['products']}")

    actual_cases = {case["case"]: case["output"] for case in actual["cases"] if case["case"] in REFERENCE_CASES}
    expected_cases = expected["cases"]

    if set(actual_cases) != set(expected_cases):
        failures.append(
            f"reference cases mismatch: expected {sorted(expected_cases)}, got {sorted(actual_cases)}"
        )
        return failures

    for case_name, expected_output in expected_cases.items():
        actual_output = actual_cases[case_name]
        if actual_output["orders"] != expected_output["orders"]:
            failures.append(
                f"{case_name}.orders mismatch: expected {expected_output['orders']}, got {actual_output['orders']}"
            )
        if actual_output["conversions"] != expected_output["conversions"]:
            failures.append(
                f"{case_name}.conversions mismatch: expected {expected_output['conversions']}, got {actual_output['conversions']}"
            )
        if actual_output["traderData"] != expected_output["traderData"]:
            failures.append(
                f"{case_name}.traderData mismatch: expected {expected_output['traderData']}, got {actual_output['traderData']}"
            )

    return failures


def discover_round_bots() -> List[Path]:
    return sorted(
        round_dir / "bot.py"
        for round_dir in ROOT.joinpath("rounds").glob("round_*")
        if (round_dir / "bot.py").is_file()
    )


def print_result(status: str, label: str, message: str) -> None:
    print(f"[{status}] {label}: {message}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Lightweight synthetic smoke tests for IMC bots")
    parser.add_argument(
        "--report",
        default="",
        help="Optional path to write a JSON report for CI artifacts.",
    )
    args = parser.parse_args()

    if not REFERENCE_EXPECTED.exists():
        raise FileNotFoundError(f"Reference fixture not found: {repo_relative(REFERENCE_EXPECTED)}")

    report: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "success": False,
        "reference": {},
        "smoke_checks": [],
    }
    overall_failures: List[str] = []

    expected_reference = json.loads(REFERENCE_EXPECTED.read_text(encoding="utf-8"))
    reference_result = run_bot_smoke(REFERENCE_BOT)
    reference_failures = compare_reference(reference_result, expected_reference)
    reference_failures.extend(reference_result["failures"])
    report["reference"] = {
        "status": "pass" if not reference_failures else "fail",
        "result": reference_result,
        "failures": reference_failures,
    }

    if reference_failures:
        overall_failures.extend(f"reference: {failure}" for failure in reference_failures)
        print_result("fail", "reference", "; ".join(reference_failures))
    else:
        print_result(
            "pass",
            "reference",
            f"{REFERENCE_BOT.name} matched the expected synthetic outputs on {len(REFERENCE_CASES)} cases.",
        )

    for bot_path in discover_round_bots():
        result = run_bot_smoke(bot_path)
        status = "pass" if not result["failures"] else "fail"
        report["smoke_checks"].append(
            {
                "bot_file": result["bot_file"],
                "status": status,
                "result": result,
                "failures": result["failures"],
            }
        )

        if result["failures"]:
            overall_failures.extend(f"{result['bot_file']}: {failure}" for failure in result["failures"])
            print_result("fail", "smoke", f"{result['bot_file']} - {'; '.join(result['failures'])}")
        else:
            message = (
                f"{result['bot_file']} passed {len(result['cases'])} synthetic cases "
                f"for products {', '.join(result['products'])}."
            )
            if result["warnings"]:
                message += f" {' '.join(result['warnings'])}"
            print_result("pass", "smoke", message)

    report["success"] = not overall_failures

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[info] report: wrote {repo_relative(report_path)}")

    if overall_failures:
        print("\nSynthetic bot smoke checks failed.")
        for failure in overall_failures:
            print(f" - {failure}")
        return 1

    print("\nSynthetic bot smoke checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
