"""
Round 4 VEV_4000 final bot: rank-2 SVD signal + EWM anomaly pickup + tick MM.

Layer order:

1. Reserve inventory for the tuned SVD tape signal sleeve.
2. Optionally use the residual inventory book to aggressively capture EWM
   cheap-ask / rich-bid anomalies.
3. Let the existing VEV_4000 tick MM quote around the remaining residual book.

This keeps the strongest sleeve (SVD) protected while still allowing the old
round-1/2 anomaly logic to be toggled on if it proves additive. The tuned
round-4 setting ended up disabling anomaly inventory entirely.
"""

from __future__ import annotations

import json
import math
import sys
from bisect import bisect_right
from pathlib import Path
from typing import Dict, List, Optional, Tuple


CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parents[1]
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datamodel import Order, OrderDepth, TradingState
from rounds.round_4.velv_4000_tick_mm import Trader as TickMMTrader


class Trader(TickMMTrader):
    SYMBOL = "VEV_4000"

    SIGNAL_BUDGET_FRACTION: float = 0.45

    SIGNAL_SCALE: float = 2.2
    SCORE_THRESHOLD: float = 0.0
    ENTRY_ABS_SIGNAL: float = 10.0
    SIGNAL_PER_LOT: float = 8.0
    SIZE_POWER: float = 1.2
    MIN_ACTIVE_SIZE: int = 1
    SIGNAL_MAX_ORDER_SIZE: int = 40

    FAIR_SPAN: int = 41
    EDGE_THRESHOLD: float = 0.5
    ANOMALY_ORDER_SIZE: int = 10
    ANOMALY_CAP: int = 0

    BIN_EDGES = [
        1182.0,
        1192.6667,
        1203.3333,
        1214.0,
        1224.6667,
        1235.3333,
        1246.0,
        1256.6667,
        1267.3333,
        1278.0,
        1288.6667,
        1299.3333,
        1310.0,
    ]

    BUY_ALPHA: Dict[str, List[float]] = {
        "Mark 01": [0.0] * 12,
        "Mark 14": [0.0, 26.2857, 24.5, 15.2917, 15.18, 6.2544, 3.9314, -2.6538, 0.0, 0.0, 0.0, 0.0],
        "Mark 22": [0.0] * 12,
        "Mark 38": [0.0, 0.0, 0.0, 3.4375, 1.5769, -2.6, -5.7727, -12.25, -21.2333, -27.5526, -23.3, 0.0],
        "Mark 49": [0.0] * 12,
        "Mark 55": [0.0] * 12,
        "Mark 67": [0.0] * 12,
    }

    SELL_ALPHA: Dict[str, List[float]] = {
        "Mark 01": [0.0] * 12,
        "Mark 14": [0.0, 0.0, 0.0, -3.4375, -1.0, 2.4138, 5.7727, 12.25, 21.2333, 27.5526, 23.3, 0.0],
        "Mark 22": [0.0] * 12,
        "Mark 38": [0.0, -26.2857, -24.5, -15.2917, -14.6471, -6.2544, -3.9314, 2.6538, 0.0, 0.0, 0.0, 0.0],
        "Mark 49": [0.0] * 12,
        "Mark 55": [0.0] * 12,
        "Mark 67": [0.0] * 12,
    }

    def __init__(self):
        super().__init__()
        self._anomaly_alpha = 2.0 / (float(self.FAIR_SPAN) + 1.0)

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}

        order_depth = state.order_depths.get(self.SYMBOL)
        if order_depth is None:
            return result, 0, self._write_trader_data(trader_data)

        quote = self._quote(order_depth)
        if quote is None:
            return result, 0, self._write_trader_data(trader_data)

        full_limit = int(self.POSITION_LIMITS[self.SYMBOL])
        signal_share = self._clip(float(self.SIGNAL_BUDGET_FRACTION), 0.0, 1.0)
        signal_limit = int(round(signal_share * full_limit))
        residual_limit = max(0, full_limit - signal_limit)

        signal_pos = int(round(trader_data.get("signal_pos", 0.0)))
        tape = state.market_trades.get(self.SYMBOL, [])
        signal_orders, signal_pos = self._signal_orders(
            tape=tape,
            signal_pos=signal_pos,
            signal_limit=signal_limit,
        )

        best_bid, best_ask, mid_bbo = quote
        prev_fair = trader_data.get("ewm_fair")
        fair_price = float(mid_bbo) if prev_fair is None else (
            float(self._anomaly_alpha) * float(mid_bbo)
            + (1.0 - float(self._anomaly_alpha)) * float(prev_fair)
        )

        full_pos = int(state.position.get(self.SYMBOL, 0))
        residual_pos = full_pos - signal_pos
        anomaly_orders, residual_pos = self._anomaly_orders(
            order_depth=order_depth,
            position=residual_pos,
            fair_price=float(fair_price),
            best_bid=int(best_bid),
            best_ask=int(best_ask),
            residual_limit=int(residual_limit),
        )

        spot_mid, spot_drift_estimate = self._update_spot_state(
            order_depth=state.order_depths.get(self.UNDERLYING),
            trader_data=trader_data,
        )
        sigma_context = None
        if spot_mid is not None and bool(self.ITM_ENABLE_BS_DRIFT):
            sigma_context = self._build_itm_sigma_context(
                order_depths=state.order_depths,
                spot_mid=float(spot_mid),
            )

        mm_orders: List[Order] = []
        if spot_mid is not None and residual_limit > 0:
            mm_orders, mm_fair = self._trade_itm_with_limit(
                product=self.SYMBOL,
                order_depth=order_depth,
                spot_mid=float(spot_mid),
                spot_drift_estimate=float(spot_drift_estimate),
                position=int(residual_pos),
                previous_signal_fair=trader_data.get(f"tv_fair_{self.SYMBOL}"),
                sigma_context=sigma_context,
                limit=int(residual_limit),
            )
            if mm_fair is not None:
                trader_data[f"tv_fair_{self.SYMBOL}"] = float(mm_fair)

        trader_data["signal_pos"] = float(signal_pos)
        trader_data["ewm_fair"] = float(fair_price)
        result[self.SYMBOL] = signal_orders + anomaly_orders + mm_orders
        return result, 0, self._write_trader_data(trader_data)

    def _signal_orders(self, tape, signal_pos: int, signal_limit: int) -> Tuple[List[Order], int]:
        if signal_limit <= 0:
            return [], signal_pos

        signal, ref_price = self._signal(tape)
        signed_size = self._size_from_signal(float(self.SIGNAL_SCALE) * float(signal))
        if signed_size == 0 or ref_price <= 0.0:
            return [], signal_pos

        price = int(round(ref_price))
        if signed_size > 0:
            qty = min(int(signed_size), signal_limit - signal_pos)
            if qty > 0:
                return [Order(self.SYMBOL, price, qty)], signal_pos + qty
        else:
            qty = min(int(-signed_size), signal_limit + signal_pos)
            if qty > 0:
                return [Order(self.SYMBOL, price, -qty)], signal_pos - qty
        return [], signal_pos

    def _signal(self, tape) -> Tuple[float, float]:
        net = 0.0
        notional = 0.0
        gross = 0.0

        for trade in tape:
            qty = int(trade.quantity)
            price = float(trade.price)
            bin_index = self._price_bin_index(price)
            if bin_index is None:
                continue

            buyer_alpha = self._alpha(self.BUY_ALPHA, str(trade.buyer), bin_index)
            seller_alpha = self._alpha(self.SELL_ALPHA, str(trade.seller), bin_index)
            score = buyer_alpha - seller_alpha
            if abs(score) < float(self.SCORE_THRESHOLD):
                continue

            contrib = float(qty) * float(score)
            if contrib == 0.0:
                continue

            net += contrib
            notional += abs(contrib) * price
            gross += abs(contrib)

        ref_price = notional / gross if gross else 0.0
        return net, ref_price

    def _size_from_signal(self, signal: float) -> int:
        abs_signal = abs(float(signal))
        if abs_signal <= float(self.ENTRY_ABS_SIGNAL):
            return 0

        base_units = (abs_signal - float(self.ENTRY_ABS_SIGNAL)) / max(float(self.SIGNAL_PER_LOT), 1e-9)
        raw_size = math.ceil(base_units ** float(self.SIZE_POWER))
        raw_size = max(int(self.MIN_ACTIVE_SIZE), raw_size)
        raw_size = min(int(self.SIGNAL_MAX_ORDER_SIZE), raw_size)

        if signal > 0.0:
            return raw_size
        if signal < 0.0:
            return -raw_size
        return 0

    def _anomaly_orders(
        self,
        order_depth: OrderDepth,
        position: int,
        fair_price: float,
        best_bid: int,
        best_ask: int,
        residual_limit: int,
    ) -> Tuple[List[Order], int]:
        if residual_limit <= 0:
            return [], int(position)

        anomaly_cap = min(int(self.ANOMALY_CAP), int(residual_limit))
        orders: List[Order] = []
        effective_position = int(position)

        buy_edge = float(fair_price) - float(best_ask)
        sell_edge = float(best_bid) - float(fair_price)

        if buy_edge > float(self.EDGE_THRESHOLD) and effective_position < anomaly_cap:
            ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))
            buy_qty = min(
                int(self.ANOMALY_ORDER_SIZE),
                ask_volume,
                anomaly_cap - effective_position,
            )
            if buy_qty > 0:
                orders.append(Order(self.SYMBOL, int(best_ask), int(buy_qty)))
                effective_position += int(buy_qty)

        if sell_edge > float(self.EDGE_THRESHOLD) and effective_position > -anomaly_cap:
            bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
            sell_qty = min(
                int(self.ANOMALY_ORDER_SIZE),
                bid_volume,
                anomaly_cap + effective_position,
            )
            if sell_qty > 0:
                orders.append(Order(self.SYMBOL, int(best_bid), -int(sell_qty)))
                effective_position -= int(sell_qty)

        return orders, effective_position

    def _price_bin_index(self, price: float):
        if price < self.BIN_EDGES[0] or price > self.BIN_EDGES[-1]:
            return None
        idx = bisect_right(self.BIN_EDGES, float(price)) - 1
        return max(0, min(len(self.BIN_EDGES) - 2, idx))

    def _alpha(self, alpha_map: Dict[str, List[float]], trader: str, bin_index: int) -> float:
        values = alpha_map.get(trader)
        if values is None:
            return 0.0
        return float(values[bin_index])

    def _trade_itm_with_limit(
        self,
        product: str,
        order_depth: OrderDepth,
        spot_mid: float,
        spot_drift_estimate: float,
        position: int,
        previous_signal_fair,
        sigma_context,
        limit: int,
    ) -> Tuple[List[Order], Optional[float]]:
        quote = self._quote(order_depth)
        if quote is None or limit <= 0:
            return [], previous_signal_fair

        best_bid, best_ask, option_mid = quote
        bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
        ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))

        strike = int(self.STRIKES[product])
        intrinsic = max(0.0, float(spot_mid) - float(strike))
        raw_time_value = float(option_mid) - intrinsic
        clipped_update = self._clip(
            raw_time_value,
            float(self.TICK_MM_TV_UPDATE_MIN),
            float(self.TICK_MM_TV_UPDATE_MAX),
        )
        if previous_signal_fair is None:
            signal_fair = clipped_update
        else:
            signal_fair = (
                float(self._tick_tv_alpha) * clipped_update
                + (1.0 - float(self._tick_tv_alpha)) * float(previous_signal_fair)
            )

        fair_adjustment = 0.0
        if bool(self.ITM_ENABLE_BS_DRIFT):
            fair_adjustment = self._itm_bs_drift_adjustment(
                spot_mid=float(spot_mid),
                strike=float(strike),
                option_mid=float(option_mid),
                expected_dS=float(spot_drift_estimate),
                sigma_context=sigma_context,
            )

        fair_price = intrinsic + signal_fair + fair_adjustment
        working_limit = min(int(self.TICK_MM_ACTIVE_LIMIT), int(limit))
        effective_position = int(position)
        orders: List[Order] = []

        reservation_price = self._reservation_price(fair_price, effective_position)
        if best_ask <= reservation_price - float(self.TICK_MM_TAKE_EDGE) and effective_position < working_limit:
            buy_qty = min(
                ask_volume,
                int(self.TICK_MM_TAKE_SIZE),
                working_limit - effective_position,
            )
            if buy_qty > 0:
                orders.append(Order(product, best_ask, buy_qty))
                effective_position += buy_qty

        reservation_price = self._reservation_price(fair_price, effective_position)
        if best_bid >= reservation_price + float(self.TICK_MM_TAKE_EDGE) and effective_position > -working_limit:
            sell_qty = min(
                bid_volume,
                int(self.TICK_MM_TAKE_SIZE),
                working_limit + effective_position,
            )
            if sell_qty > 0:
                orders.append(Order(product, best_bid, -sell_qty))
                effective_position -= sell_qty

        reservation_price = self._reservation_price(fair_price, effective_position)
        bid_price, ask_price = self._tick_quotes(
            order_depth=order_depth,
            reservation_price=reservation_price,
        )

        buy_capacity = min(int(self.TICK_MM_ORDER_SIZE), max(0, working_limit - effective_position))
        sell_capacity = min(int(self.TICK_MM_ORDER_SIZE), max(0, working_limit + effective_position))
        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(product, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(product, ask_price, -sell_capacity))

        return orders, signal_fair

    def _read_trader_data(self, raw: str) -> Dict[str, float]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except Exception:
            return {}
        if not isinstance(parsed, dict):
            return {}

        compact: Dict[str, float] = {}
        allowed_base_keys = {
            "signal_pos",
            "ewm_fair",
            "velv_fair",
            "prev_spot_mid",
            "spot_drift_ema",
        }
        for key, value in parsed.items():
            key_str = str(key)
            if key_str not in allowed_base_keys and not key_str.startswith("tv_fair_"):
                continue
            numeric = self._sanitize_number(value, default=None)
            if numeric is not None:
                compact[key_str] = numeric
        return compact

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact: Dict[str, float] = {}
        for key, value in trader_data.items():
            numeric = self._sanitize_number(value, default=None)
            if numeric is None:
                continue
            compact[str(key)] = numeric
        return json.dumps(compact, separators=(",", ":"))

    def _sanitize_number(self, value, default: Optional[float]):
        try:
            number = float(value)
        except Exception:
            return default
        if number != number:
            return default
        return number
