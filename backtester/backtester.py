#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS_ROOT = ROOT / "schemas"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCHEMAS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCHEMAS_ROOT))

from backtester.bot_loader import BotLoadError, load_trader_class as load_standalone_trader_class
from datamodel import Order, OrderDepth, Trade, TradingState
from position_limits import (
    PositionLimitError,
    get_position_limits_for_products,
    get_round_position_limits,
    validate_trader_position_limits,
)


class BacktestError(RuntimeError):
    pass


@dataclass(slots=True)
class TapeTrade:
    price: int
    quantity: int
    buyer: str | None = None
    seller: str | None = None


@dataclass(frozen=True, slots=True)
class TradeTemplate:
    symbol: str
    price: int
    quantity: int
    buyer: str | None
    seller: str | None
    timestamp: int

    def to_trade(self) -> Trade:
        return Trade(
            symbol=self.symbol,
            price=self.price,
            quantity=self.quantity,
            buyer=self.buyer,
            seller=self.seller,
            timestamp=self.timestamp,
        )


@dataclass(frozen=True, slots=True)
class ProductSnapshot:
    product: str
    buy_orders: Tuple[Tuple[int, int], ...]
    sell_orders: Tuple[Tuple[int, int], ...]
    mid_price: float

    def to_order_depth(self) -> OrderDepth:
        return OrderDepth(
            buy_orders=dict(self.buy_orders),
            sell_orders=dict(self.sell_orders),
        )


@dataclass(frozen=True, slots=True)
class PreparedBacktestDataset:
    prices_path: Path
    trades_path: Path
    products: Tuple[str, ...]
    product_filter: Tuple[str, ...] | None
    timestamp_groups: Tuple[Tuple[int, Tuple[ProductSnapshot, ...]], ...]
    market_trades_by_ts: Dict[int, Dict[str, Tuple[TradeTemplate, ...]]]


_PREPARED_DATASET_CACHE: Dict[
    Tuple[Tuple[str, int, int], Tuple[str, int, int], Tuple[str, ...] | None],
    PreparedBacktestDataset,
] = {}


def load_trader_class(bot_path: Path):
    try:
        return load_standalone_trader_class(bot_path)
    except BotLoadError as exc:
        raise BacktestError(str(exc)) from exc


def parse_round_number_from_path(path: Path) -> int | None:
    match = re.search(r"round_(\d+)", path.as_posix(), re.IGNORECASE)
    if match is None:
        return None
    return int(match.group(1))


def infer_round_number(*paths: Path) -> int | None:
    for path in paths:
        round_no = parse_round_number_from_path(path)
        if round_no is not None:
            return round_no
    return None


def extract_day_from_name(path: Path) -> int | None:
    match = re.search(r"day_(-?\d+)", path.name)
    if match is None:
        return None
    return int(match.group(1))


def infer_option_tte_days(*paths: Path) -> float | None:
    for path in paths:
        day = extract_day_from_name(path)
        if day is None:
            continue
        tte_days = 8 - day
        return float(tte_days)
    return None


def _is_tte_config_attr(name: str, value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return "TTE" in name and name.endswith("_DAYS")


def build_dataset_trader_class(
    TraderClass,
    *,
    round_no: int,
    prices_path: Path,
    trades_path: Path,
):
    override_names = tuple(
        name
        for name, value in vars(TraderClass).items()
        if _is_tte_config_attr(name, value)
    )
    if not override_names:
        return TraderClass, None, ()

    tte_days = infer_option_tte_days(prices_path, trades_path)
    if tte_days is None:
        raise BacktestError(
            "Could not infer trading day from dataset filename for trader TTE override. "
            "Expected prices/trades filenames containing day_<n>."
        )

    override_attrs = {name: float(tte_days) for name in override_names}
    dataset_trader_class = type(
        f"{TraderClass.__name__}BacktestTTE_{round_no}_{int(round(tte_days * 1000))}",
        (TraderClass,),
        override_attrs,
    )
    dataset_trader_class.__module__ = TraderClass.__module__
    return dataset_trader_class, float(tte_days), override_names


def resolve_shared_limits_for_trader(trader, round_no: int, products: List[str]) -> Dict[str, int]:
    shared_round_limits = get_round_position_limits(round_no)

    try:
        validate_trader_position_limits(trader, shared_round_limits)
        return get_position_limits_for_products(round_no, products)
    except PositionLimitError as exc:
        raise BacktestError(str(exc)) from exc


def clean_int(v):
    if v is None:
        return None
    try:
        if v != v:
            return None
    except TypeError:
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


def build_order_depth_from_record(rec) -> OrderDepth:
    depth = OrderDepth()
    for bp_raw, bv_raw, ap_raw, av_raw in (
        (rec.bid_price_1, rec.bid_volume_1, rec.ask_price_1, rec.ask_volume_1),
        (rec.bid_price_2, rec.bid_volume_2, rec.ask_price_2, rec.ask_volume_2),
        (rec.bid_price_3, rec.bid_volume_3, rec.ask_price_3, rec.ask_volume_3),
    ):
        bp = clean_int(bp_raw)
        bv = clean_int(bv_raw)
        ap = clean_int(ap_raw)
        av = clean_int(av_raw)
        if bp is not None and bv is not None and bv > 0:
            depth.buy_orders[bp] = bv
        if ap is not None and av is not None and av > 0:
            depth.sell_orders[ap] = -av
    return depth


def get_mid_from_row(row: pd.Series) -> float:
    # Prefer two-sided BBO mid; fall back to a positive mid_price only when
    # no BBO is available.  A zero mid_price is a placeholder for an empty
    # book and must NOT be used for mark-to-market.
    bid = clean_int(row.get("bid_price_1"))
    ask = clean_int(row.get("ask_price_1"))
    if bid is not None and ask is not None:
        return (bid + ask) / 2.0

    mid = row.get("mid_price")
    if pd.notna(mid) and float(mid) > 0:
        return float(mid)

    if bid is not None:
        return float(bid)
    if ask is not None:
        return float(ask)
    return math.nan


def get_mid_from_record(rec) -> float:
    # Prefer two-sided BBO mid; fall back to a positive mid_price only when
    # no BBO is available.  A zero mid_price is a placeholder for an empty
    # book and must NOT be used for mark-to-market.
    bid = clean_int(rec.bid_price_1)
    ask = clean_int(rec.ask_price_1)
    if bid is not None and ask is not None:
        return (bid + ask) / 2.0

    mid = rec.mid_price
    if pd.notna(mid) and float(mid) > 0:
        return float(mid)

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


def detect_csv_separator(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline()
    return ";" if first_line.count(";") >= first_line.count(",") else ","


def read_market_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=detect_csv_separator(path))


def _cache_key_for_path(path: Path) -> Tuple[str, int, int]:
    resolved = path.resolve()
    stat = resolved.stat()
    return str(resolved), int(stat.st_mtime_ns), int(stat.st_size)


def normalize_product_filter(products: Iterable[str] | None) -> Tuple[str, ...] | None:
    if products is None:
        return None
    normalized = tuple(sorted({str(product).strip() for product in products if str(product).strip()}))
    return normalized or None


def build_product_snapshot_from_record(rec) -> ProductSnapshot:
    buy_orders = []
    sell_orders = []
    for bp_raw, bv_raw, ap_raw, av_raw in (
        (rec.bid_price_1, rec.bid_volume_1, rec.ask_price_1, rec.ask_volume_1),
        (rec.bid_price_2, rec.bid_volume_2, rec.ask_price_2, rec.ask_volume_2),
        (rec.bid_price_3, rec.bid_volume_3, rec.ask_price_3, rec.ask_volume_3),
    ):
        bp = clean_int(bp_raw)
        bv = clean_int(bv_raw)
        ap = clean_int(ap_raw)
        av = clean_int(av_raw)
        if bp is not None and bv is not None and bv > 0:
            buy_orders.append((bp, bv))
        if ap is not None and av is not None and av > 0:
            sell_orders.append((ap, -av))
    return ProductSnapshot(
        product=str(rec.product),
        buy_orders=tuple(buy_orders),
        sell_orders=tuple(sell_orders),
        mid_price=get_mid_from_record(rec),
    )


def prepare_backtest_dataset(
    prices_path: Path,
    trades_path: Path,
    *,
    use_cache: bool = True,
    product_filter: Iterable[str] | None = None,
) -> PreparedBacktestDataset:
    prices_path = Path(prices_path)
    trades_path = Path(trades_path)
    normalized_product_filter = normalize_product_filter(product_filter)

    cache_key = (
        _cache_key_for_path(prices_path),
        _cache_key_for_path(trades_path),
        normalized_product_filter,
    )
    if use_cache:
        cached = _PREPARED_DATASET_CACHE.get(cache_key)
        if cached is not None:
            return cached

    prices = read_market_csv(prices_path)
    market_trades = read_market_csv(trades_path)

    if normalized_product_filter is not None:
        requested = set(normalized_product_filter)
        available = {str(product) for product in prices["product"].unique()}
        missing = sorted(requested - available)
        if missing:
            raise BacktestError(
                "Requested product filter contains products missing from "
                f"{prices_path}: {', '.join(missing)}"
            )

        prices = prices[prices["product"].isin(requested)]
        market_trades = market_trades[market_trades["symbol"].isin(requested)]

    prices = prices.sort_values(["timestamp", "product"]).reset_index(drop=True)
    market_trades = market_trades.sort_values(["timestamp", "symbol"]).reset_index(drop=True)

    timestamp_groups = []
    current_ts = None
    current_records = []
    for rec in prices.itertuples(index=False):
        ts = int(rec.timestamp)
        if current_ts is None:
            current_ts = ts
        elif ts != current_ts:
            timestamp_groups.append((current_ts, tuple(current_records)))
            current_ts = ts
            current_records = []
        current_records.append(build_product_snapshot_from_record(rec))
    if current_ts is not None:
        timestamp_groups.append((current_ts, tuple(current_records)))

    products = tuple(sorted(str(product) for product in prices["product"].unique()))

    mt_by_ts: Dict[int, Dict[str, List[TradeTemplate]]] = {}
    for rec in market_trades.itertuples(index=False):
        buyer = getattr(rec, "buyer", None)
        seller = getattr(rec, "seller", None)
        trade = TradeTemplate(
            symbol=str(rec.symbol),
            price=int(rec.price),
            quantity=int(rec.quantity),
            buyer=None if pd.isna(buyer) else str(buyer),
            seller=None if pd.isna(seller) else str(seller),
            timestamp=int(rec.timestamp),
        )
        by_symbol = mt_by_ts.setdefault(trade.timestamp, {})
        by_symbol.setdefault(trade.symbol, []).append(trade)

    dataset = PreparedBacktestDataset(
        prices_path=prices_path,
        trades_path=trades_path,
        products=products,
        product_filter=normalized_product_filter,
        timestamp_groups=tuple(timestamp_groups),
        market_trades_by_ts={
            ts: {symbol: tuple(trades) for symbol, trades in by_symbol.items()}
            for ts, by_symbol in mt_by_ts.items()
        },
    )

    if use_cache:
        _PREPARED_DATASET_CACHE[cache_key] = dataset

    return dataset


def orders_respect_limit(position_before: int, orders: List[Order], limit: int) -> bool:
    total_buy = sum(max(0, int(o.quantity)) for o in orders)
    total_sell = sum(max(0, -int(o.quantity)) for o in orders)
    return (position_before + total_buy <= limit) and (position_before - total_sell >= -limit)


def build_tape_for_symbol(market_trades_for_symbol: List[Trade]) -> List[TapeTrade]:
    return [
        TapeTrade(
            price=int(tr.price),
            quantity=max(0, int(tr.quantity)),
            buyer=tr.buyer,
            seller=tr.seller,
        )
        for tr in market_trades_for_symbol
        if int(tr.quantity) > 0
    ]


def execute_orders_for_symbol(
    symbol: str,
    orders: List[Order],
    book: OrderDepth,
    market_trades_for_symbol: List[Trade],
    position_before: int,
    position_limit: int,
) -> Tuple[int, float, List[dict]]:
    fills: List[dict] = []
    pos = position_before
    cash_delta = 0.0

    if not orders:
        return pos, cash_delta, fills

    # Conservative product-level precheck:
    # if all buys filled, or all sells filled, do we breach the limit?
    if not orders_respect_limit(position_before, orders, position_limit):
        return pos, cash_delta, fills

    asks = sorted([(p, -q) for p, q in book.sell_orders.items()])
    bids = sorted(book.buy_orders.items(), reverse=True)
    tape = build_tape_for_symbol(market_trades_for_symbol)

    for order in orders:
        qty = int(order.quantity)
        order_price = int(order.price)
        if qty == 0:
            continue

        if qty > 0:
            remaining = qty

            # 1) Match visible asks first at book prices.
            new_asks = []
            for ask_price, ask_qty in asks:
                if remaining <= 0:
                    new_asks.append((ask_price, ask_qty))
                    continue
                if ask_price > order_price:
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
                            "submitted_price": order_price,
                            "fill_price": ask_price,
                            "quantity": fill_qty,
                            "fill_type": "BOOK",
                            "counterparty": None,
                        }
                    )

                leftover = ask_qty - fill_qty
                if leftover > 0:
                    new_asks.append((ask_price, leftover))
            asks = new_asks

            # 2) Match leftover against same-timestamp market trades
            #    at the submitted order price. For BUYs we step into the
            #    tape buyer's shoes, so the tape `seller` becomes our
            #    counterparty.
            if remaining > 0:
                for tr in tape:
                    if remaining <= 0:
                        break
                    if tr.quantity <= 0:
                        continue
                    if tr.price > order_price:
                        continue

                    fill_qty = min(remaining, tr.quantity)
                    pos += fill_qty
                    cash_delta -= order_price * fill_qty
                    remaining -= fill_qty
                    tr.quantity -= fill_qty
                    fills.append(
                        {
                            "symbol": symbol,
                            "side": "BUY",
                            "submitted_price": order_price,
                            "fill_price": order_price,
                            "quantity": fill_qty,
                            "fill_type": "TRADE",
                            "counterparty": tr.seller,
                        }
                    )

        else:
            remaining = -qty

            # 1) Match visible bids first at book prices.
            new_bids = []
            for bid_price, bid_qty in bids:
                if remaining <= 0:
                    new_bids.append((bid_price, bid_qty))
                    continue
                if bid_price < order_price:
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
                            "submitted_price": order_price,
                            "fill_price": bid_price,
                            "quantity": fill_qty,
                            "fill_type": "BOOK",
                            "counterparty": None,
                        }
                    )

                leftover = bid_qty - fill_qty
                if leftover > 0:
                    new_bids.append((bid_price, leftover))
            bids = new_bids

            # 2) Match leftover against same-timestamp market trades
            #    at the submitted order price. For SELLs we step into
            #    the tape seller's shoes, so the tape `buyer` becomes
            #    our counterparty.
            if remaining > 0:
                for tr in tape:
                    if remaining <= 0:
                        break
                    if tr.quantity <= 0:
                        continue
                    if tr.price < order_price:
                        continue

                    fill_qty = min(remaining, tr.quantity)
                    pos -= fill_qty
                    cash_delta += order_price * fill_qty
                    remaining -= fill_qty
                    tr.quantity -= fill_qty
                    fills.append(
                        {
                            "symbol": symbol,
                            "side": "SELL",
                            "submitted_price": order_price,
                            "fill_price": order_price,
                            "quantity": fill_qty,
                            "fill_type": "TRADE",
                            "counterparty": tr.buyer,
                        }
                    )

    return pos, cash_delta, fills


def run_backtest_single_dataset(
    prices_path: Path,
    trades_path: Path,
    TraderClass,
    round_no: int,
    *,
    prepared_dataset: PreparedBacktestDataset | None = None,
    use_dataset_cache: bool = True,
    product_filter: Iterable[str] | None = None,
    collect_equity: bool = True,
    collect_fills: bool = True,
):
    normalized_product_filter = normalize_product_filter(product_filter)
    if prepared_dataset is not None and normalized_product_filter is not None:
        requested = set(normalized_product_filter)
        prepared = set(prepared_dataset.products)
        if requested != prepared:
            raise BacktestError(
                "prepared_dataset product set does not match product_filter: "
                f"prepared={sorted(prepared)}, requested={sorted(requested)}"
            )

    dataset = prepared_dataset or prepare_backtest_dataset(
        prices_path,
        trades_path,
        use_cache=use_dataset_cache,
        product_filter=normalized_product_filter,
    )

    EffectiveTraderClass, effective_tte_days, tte_override_attrs = build_dataset_trader_class(
        TraderClass,
        round_no=round_no,
        prices_path=dataset.prices_path,
        trades_path=dataset.trades_path,
    )
    trader = EffectiveTraderClass()
    products = list(dataset.products)
    product_set = set(products)
    limits = resolve_shared_limits_for_trader(trader, round_no, products)

    positions = {p: 0 for p in products}
    cash = {p: 0.0 for p in products}
    last_valid_mid: Dict[str, float] = {}  # forward-fill of last finite, positive mid
    trader_data = ""

    # What the trader sees at timestamp t.
    # We expose only fills from the previous tick.
    own_trades_last_tick: Dict[str, List[Trade]] = {}

    equity_rows = [] if collect_equity else None
    fill_rows = [] if collect_fills else None
    total_fill_count = 0
    final_total_equity = 0.0
    final_equity_by_product = {product: 0.0 for product in products}

    for ts, snapshots in dataset.timestamp_groups:
        order_depths = {}
        mid_prices = {}
        for snapshot in snapshots:
            product = snapshot.product
            order_depths[product] = snapshot.to_order_depth()
            mid_prices[product] = snapshot.mid_price

        market_trade_templates = dataset.market_trades_by_ts.get(ts, {})
        market_trades = {
            product: [template.to_trade() for template in market_trade_templates.get(product, ())]
            for product in products
        }

        state = TradingState(
            traderData=trader_data,
            timestamp=ts,
            listings={},
            order_depths=order_depths,
            own_trades={p: list(own_trades_last_tick.get(p, ())) for p in products},
            market_trades=market_trades,
            position=dict(positions),
            observations={},
        )

        run_output = trader.run(state)
        orders_by_symbol, conversions, trader_data = normalize_run_output(run_output)
        _ = conversions

        own_trades_next_tick: Dict[str, List[Trade]] = {}
        ts_fill_count = 0

        submitted_products = (
            [product for product in orders_by_symbol if product in product_set]
            if orders_by_symbol
            else []
        )
        for product in submitted_products:
            raw_orders = orders_by_symbol.get(product)
            if raw_orders is None:
                continue
            orders = list(raw_orders)
            if not orders:
                continue

            new_pos, cash_delta, fills = execute_orders_for_symbol(
                symbol=product,
                orders=orders,
                book=order_depths[product],
                market_trades_for_symbol=market_trades[product],
                position_before=positions[product],
                position_limit=limits[product],
            )
            positions[product] = new_pos
            cash[product] += cash_delta

            for fill in fills:
                ts_fill_count += 1
                total_fill_count += 1

                # quantity stays positive; side is encoded by buyer/seller.
                # If we matched against a same-timestamp tape entry we know
                # the counterparty's name (e.g. "Mark 14"); for anonymous
                # book fills we fall back to "MARKET".
                counterparty = fill.get("counterparty") or "MARKET"
                if fill["side"] == "BUY":
                    buyer, seller = "SUBMISSION", counterparty
                else:
                    buyer, seller = counterparty, "SUBMISSION"
                trade_obj = Trade(
                    symbol=product,
                    price=int(fill["fill_price"]),
                    quantity=int(fill["quantity"]),
                    buyer=buyer,
                    seller=seller,
                    timestamp=int(ts),
                )
                own_trades_next_tick.setdefault(product, []).append(trade_obj)

                if collect_fills:
                    fill_rows.append(
                        {
                            "timestamp": int(ts),
                            **fill,
                            "position_after": positions[product],
                            "cash_after_symbol": cash[product],
                        }
                    )

        if collect_equity:
            total_equity = 0.0
            row = {"timestamp": int(ts), "fills_this_tick": ts_fill_count}
            for product in products:
                raw_mid = mid_prices[product]
                # Forward-fill: keep last finite, positive mid for equity marking.
                # This prevents zero or NaN mid_price placeholders (empty-book ticks)
                # from collapsing inventory value to zero and spiking the equity curve.
                if math.isfinite(raw_mid) and raw_mid > 0:
                    last_valid_mid[product] = raw_mid
                mark_mid = last_valid_mid.get(product, raw_mid)
                mtm = cash[product] + positions[product] * mark_mid
                final_equity_by_product[product] = mtm
                row[f"position_{product}"] = positions[product]
                row[f"cash_{product}"] = cash[product]
                row[f"mid_{product}"] = mark_mid
                row[f"equity_{product}"] = mtm
                total_equity += mtm
            final_total_equity = total_equity
            row["total_equity"] = total_equity
            equity_rows.append(row)
        else:
            # In summary-only sweeps, avoid marking every product on every tick.
            # Keep marks current for open inventory, and do one full final mark below.
            for product in products:
                if positions[product] == 0:
                    continue
                raw_mid = mid_prices[product]
                if math.isfinite(raw_mid) and raw_mid > 0:
                    last_valid_mid[product] = raw_mid

        own_trades_last_tick = own_trades_next_tick

    if not collect_equity:
        final_total_equity = 0.0
        for product in products:
            if positions[product] == 0:
                mtm = cash[product]
            else:
                mark_mid = last_valid_mid.get(product, math.nan)
                mtm = cash[product] + positions[product] * mark_mid
            final_equity_by_product[product] = mtm
            final_total_equity += mtm

    equity_df = pd.DataFrame(equity_rows) if collect_equity else pd.DataFrame()
    fills_df = pd.DataFrame(fill_rows) if collect_fills else pd.DataFrame()
    summary = {
        "prices_file": str(dataset.prices_path),
        "trades_file": str(dataset.trades_path),
        "num_timestamps": int(len(dataset.timestamp_groups)),
        "products": products,
        "final_positions": positions,
        "final_cash": cash,
        "final_equity_by_product": final_equity_by_product,
        "final_total_equity": float(final_total_equity),
        "num_fills": int(total_fill_count),
        "position_limits": limits,
    }
    if effective_tte_days is not None and tte_override_attrs:
        summary["effective_tte_days"] = float(effective_tte_days)
        summary["trader_tte_override_attrs"] = list(tte_override_attrs)
    return summary, equity_df, fills_df


def parse_day_from_name(path: Path) -> int:
    day = extract_day_from_name(path)
    if day is None:
        return 10**9
    return day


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
        target_dir = data_dir if data_dir.is_dir() else round_dir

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


def run_many(datasets, bot_path: Path, output_root: Path, product_filter: Iterable[str] | None = None):
    TraderClass = load_trader_class(bot_path)
    aggregate_rows = []

    for round_no, prices_path, trades_path in datasets:
        dataset_name = f"ROUND_{round_no}_{prices_path.stem.replace('prices_', '')}"
        out_dir = output_root / dataset_name
        summary, equity_df, fills_df = run_backtest_single_dataset(
            prices_path=prices_path,
            trades_path=trades_path,
            TraderClass=TraderClass,
            round_no=round_no,
            product_filter=product_filter,
        )
        summary["bot_file"] = str(bot_path)
        summary["round"] = round_no
        summary["dataset_name"] = dataset_name
        summary["notes"] = [
            "Orders first match same-timestamp visible order depth.",
            "Remaining quantity can match same-timestamp market trades at the submitted order price.",
            "own_trades only contains fills from the previous tick.",
            "Tape-matched fills carry the real counterparty name (round 4+); book fills use 'MARKET'.",
            "PnL is still marked to historical mid-price at each timestamp.",
            "Conversions and later-round special mechanics are not modeled here.",
        ]
        if "effective_tte_days" in summary:
            summary["notes"].append(
                "Backtester auto-overrode trader *TTE*_DAYS class attributes "
                f"to {summary['effective_tte_days']} using the dataset day/round."
            )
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
    parser.add_argument("--out", default="outputs/backtests", help="Output directory")
    parser.add_argument("--data-root", default="data/rounds", help="Root folder containing round_* subfolders")
    parser.add_argument("--prices", help="Optional single prices csv path")
    parser.add_argument("--trades", help="Optional single trades csv path")
    parser.add_argument("--round", type=int, action="append", help="Optional round number to test; can be passed multiple times")
    parser.add_argument(
        "--products",
        default="",
        help="Optional comma-separated product subset to replay, useful for large Round 5 experiments.",
    )
    parser.add_argument(
        "--limits",
        default="",
        help="Deprecated: shared position limits now live in schemas/position_limits.py",
    )
    args = parser.parse_args()

    if args.limits.strip():
        raise BacktestError(
            "Manual --limits overrides are no longer supported. Update schemas/position_limits.py instead."
        )

    bot_path = Path(args.bot)

    if args.out in ("outputs/backtests", "data/results", "results", "backtests"):
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        args.out = f"outputs/backtests/{timestamp}_{bot_path.stem}"

    out_root = Path(args.out)
    product_filter = normalize_product_filter(args.products.split(",")) if args.products.strip() else None

    if args.prices or args.trades:
        if not (args.prices and args.trades):
            raise BacktestError("If you pass one of --prices/--trades, you must pass both.")
        TraderClass = load_trader_class(bot_path)
        if args.round and len(args.round) > 1:
            raise BacktestError("Pass at most one --round when using a single prices/trades dataset.")
        round_no = args.round[0] if args.round else infer_round_number(Path(args.prices), Path(args.trades), bot_path)
        if round_no is None:
            raise BacktestError(
                "Could not infer the round number for the single-dataset backtest. "
                "Pass --round or keep files under a round_X/ROUND_X path."
            )
        summary, equity_df, fills_df = run_backtest_single_dataset(
            prices_path=Path(args.prices),
            trades_path=Path(args.trades),
            TraderClass=TraderClass,
            round_no=round_no,
            product_filter=product_filter,
        )
        summary["bot_file"] = str(bot_path)
        summary["round"] = round_no
        summary["notes"] = [
            "Orders first match same-timestamp visible order depth.",
            "Remaining quantity can match same-timestamp market trades at the submitted order price.",
            "own_trades only contains fills from the previous tick.",
            "Tape-matched fills carry the real counterparty name (round 4+); book fills use 'MARKET'.",
            "PnL is still marked to historical mid-price at each timestamp.",
            "Conversions and later-round special mechanics are not modeled here.",
        ]
        if "effective_tte_days" in summary:
            summary["notes"].append(
                "Backtester auto-overrode trader *TTE*_DAYS class attributes "
                f"to {summary['effective_tte_days']} using the dataset day/round."
            )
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
    aggregate_df, grand_summary = run_many(datasets, bot_path, out_root, product_filter=product_filter)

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
