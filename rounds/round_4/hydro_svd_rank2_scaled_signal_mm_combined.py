"""
Combined HYDROGEL_PACK bot: rank-2 SVD(A) signal sleeve + ERF inventory MM.

The product looks mostly driftless, so the MM remains the baseline earner.
The SVD sleeve is layered on top with its own reserved sub-budget so it can
lean into high-confidence trader-flow states without crowding out the MM.
"""
import json
import math
from bisect import bisect_right
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
    SYMBOL = "HYDROGEL_PACK"

    # ---- sleeve split ----
    # 0.0 = pure MM, 1.0 = pure signal.
    SIGNAL_BUDGET_FRACTION: float = 0.05

    # ---- SVD signal sleeve ----
    SIGNAL_SCALE: float = 0.75
    SCORE_THRESHOLD: float = 0.0
    ENTRY_ABS_SIGNAL: float = 0.0
    SIGNAL_PER_LOT: float = 13.0
    SIZE_POWER: float = 0.9
    MIN_ACTIVE_SIZE: int = 7
    SIGNAL_MAX_ORDER_SIZE: int = 60

    POSITION_LIMITS = {
        "HYDROGEL_PACK": 200,
        "VELVETFRUIT_EXTRACT": 200,
        "VEV_4000": 300,
        "VEV_4500": 300,
        "VEV_5000": 300,
        "VEV_5100": 300,
        "VEV_5200": 300,
        "VEV_5300": 300,
        "VEV_5400": 300,
        "VEV_5500": 300,
        "VEV_6000": 300,
        "VEV_6500": 300,
    }

    BIN_EDGES = [
        9890.0,
        9906.3333,
        9922.6667,
        9939.0,
        9955.3333,
        9971.6667,
        9988.0,
        10004.3333,
        10020.6667,
        10037.0,
        10053.3333,
        10069.6667,
        10086.0,
    ]

    BUY_ALPHA: Dict[str, List[float]] = {
        "Mark 01": [0.0] * 12,
        "Mark 14": [61.3329, 47.6360, 33.8258, 25.8069, 27.9068, 12.1193, 10.5952, -5.6130, -6.4576, -30.1762, -26.8498, 0.0],
        "Mark 22": [0.0] * 12,
        "Mark 38": [0.0, 38.7500, 36.8928, 13.9500, 5.6087, 12.7417, -5.2422, -6.6970, -18.4875, -24.2300, -37.2222, -44.5000],
        "Mark 49": [0.0] * 12,
        "Mark 55": [0.0] * 12,
        "Mark 67": [0.0] * 12,
    }
    SELL_ALPHA: Dict[str, List[float]] = {
        "Mark 01": [0.0] * 12,
        "Mark 14": [0.0, -38.7497, -37.5766, -13.9499, -6.0146, -12.7416, 5.2422, 7.4138, 18.9745, 24.2298, 37.2219, 44.4997],
        "Mark 22": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0940, 0.0, 0.0, 0.0, 0.0],
        "Mark 38": [-61.3333, -47.6363, -33.8261, -25.8071, -28.3556, -10.8478, -10.7430, 5.3201, 6.9098, 30.1764, 27.4091, 0.0],
        "Mark 49": [0.0] * 12,
        "Mark 55": [0.0] * 12,
        "Mark 67": [0.0] * 12,
    }

    # ---- ERF MM params ----
    HYDR_FAIR_SPAN = 15
    HYDR_QUOTE_WIDTH = 7.0
    HYDR_ORDER_SIZE = 10
    HYDR_TARGET_SKEW = 0.03
    HYDR_MAX_TARGET_SHIFT = 12.0
    HYDR_ERF_CENTER = 9997.0
    HYDR_ERF_WIDTH = 32.0
    HYDR_ERF_TARGET_SCALE = 400
    HYDR_ERF_TAIL_ABS = 0.95
    HYDR_TAKE_LOW_PRICE = 9948.0
    HYDR_TAKE_HIGH_PRICE = 10018.0
    HYDR_TAKE_EDGE = 0.0
    HYDR_TAKE_SIZE = 10
    HYDR_TAKE_TARGET_GAP = 20
    HYDR_NORMAL_MAX_STEP = 40
    HYDR_TAIL_MAX_STEP = 80
    HYDR_OVER_LIMIT_UNWIND_STEP = 40
    HYDR_TAIL_TAKE_SIZE = 30

    def __init__(self):
        self._hydr_alpha = 2.0 / (float(self.HYDR_FAIR_SPAN) + 1.0)

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        signal_pos = int(trader_data.get("signal_pos", 0))

        full_limit = int(self.POSITION_LIMITS[self.SYMBOL])
        signal_fraction = self._clip(float(self.SIGNAL_BUDGET_FRACTION), 0.0, 1.0)
        signal_limit = int(round(signal_fraction * full_limit))
        mm_limit = full_limit - signal_limit

        signal_orders, signal_pos = self._signal_orders(
            tape=state.market_trades.get(self.SYMBOL, []),
            signal_pos=signal_pos,
            signal_limit=signal_limit,
        )

        mm_orders: List[Order] = []
        order_depth = state.order_depths.get(self.SYMBOL)
        if order_depth is not None and mm_limit > 0:
            full_position = int(state.position.get(self.SYMBOL, 0))
            mm_position = full_position - signal_pos
            mm_orders, fair = self._trade_hydr(
                order_depth=order_depth,
                position=mm_position,
                previous_fair=trader_data.get("hydr_fair"),
                limit=mm_limit,
            )
            if fair is not None:
                trader_data["hydr_fair"] = fair

        trader_data["signal_pos"] = signal_pos
        result: Dict[str, List[Order]] = {self.SYMBOL: signal_orders + mm_orders}
        return result, 0, self._write_trader_data(trader_data)

    # ----- signal sleeve -----
    def _signal_orders(
        self,
        tape,
        signal_pos: int,
        signal_limit: int,
    ) -> Tuple[List[Order], int]:
        if signal_limit <= 0:
            return [], signal_pos

        signal, ref_price = self._signal(tape)
        signed_size = self._size_from_signal(float(self.SIGNAL_SCALE) * float(signal))
        if signed_size == 0 or ref_price <= 0.0:
            return [], signal_pos

        price = int(round(ref_price))
        if signed_size > 0:
            quantity = min(signed_size, signal_limit - signal_pos)
            if quantity > 0:
                return [Order(self.SYMBOL, price, quantity)], signal_pos + quantity
        else:
            quantity = min(-signed_size, signal_limit + signal_pos)
            if quantity > 0:
                return [Order(self.SYMBOL, price, -quantity)], signal_pos - quantity
        return [], signal_pos

    def _signal(self, tape) -> Tuple[float, float]:
        net = 0.0
        notional = 0.0
        gross = 0.0

        for trade in tape:
            quantity = int(trade.quantity)
            price = float(trade.price)
            bin_index = self._price_bin_index(price)
            if bin_index is None:
                continue

            buyer_alpha = self._alpha(self.BUY_ALPHA, str(trade.buyer), bin_index)
            seller_alpha = self._alpha(self.SELL_ALPHA, str(trade.seller), bin_index)
            score = buyer_alpha - seller_alpha
            if abs(score) < float(self.SCORE_THRESHOLD):
                continue

            contrib = float(quantity) * float(score)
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

    # ----- ERF MM -----
    def _trade_hydr(
        self,
        order_depth: OrderDepth,
        position: int,
        previous_fair: Optional[float],
        limit: int,
    ) -> Tuple[List[Order], Optional[float]]:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return [], previous_fair

        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        bid_volume = max(0, int(order_depth.buy_orders[best_bid]))
        ask_volume = max(0, -int(order_depth.sell_orders[best_ask]))
        mid = 0.5 * (best_bid + best_ask)

        if previous_fair is None:
            fair = mid
        else:
            fair = self._hydr_alpha * mid + (1.0 - self._hydr_alpha) * float(previous_fair)

        is_tail = self._is_hydr_tail(mid)

        full_limit = int(self.POSITION_LIMITS[self.SYMBOL])
        scale = float(limit) / float(full_limit) if full_limit > 0 else 0.0
        raw_target = int(round(self._erf_target_inventory(mid) * scale))
        raw_target = max(-limit, min(limit, raw_target))

        effective_position = int(position)
        execution_target = self._smooth_hydr_target(
            position=effective_position,
            raw_target=raw_target,
            limit=limit,
            is_tail=is_tail,
        )
        orders: List[Order] = []

        visible_ask_left = ask_volume
        visible_bid_left = bid_volume
        take_size = int(self.HYDR_TAIL_TAKE_SIZE if is_tail else self.HYDR_TAKE_SIZE)
        take_edge = float(self.HYDR_TAKE_EDGE)
        take_gap = max(0, int(self.HYDR_TAKE_TARGET_GAP))

        buy_gap = execution_target - effective_position
        if (
            take_size > 0
            and buy_gap >= take_gap
            and best_ask <= float(self.HYDR_TAKE_LOW_PRICE) - take_edge
            and effective_position < limit
        ):
            quantity = min(visible_ask_left, take_size, buy_gap, limit - effective_position)
            if quantity > 0:
                orders.append(Order(self.SYMBOL, best_ask, quantity))
                effective_position += quantity
                visible_ask_left -= quantity

        sell_gap = effective_position - execution_target
        if (
            take_size > 0
            and sell_gap >= take_gap
            and best_bid >= float(self.HYDR_TAKE_HIGH_PRICE) + take_edge
            and effective_position > -limit
        ):
            quantity = min(visible_bid_left, take_size, sell_gap, limit + effective_position)
            if quantity > 0:
                orders.append(Order(self.SYMBOL, best_bid, -quantity))
                effective_position -= quantity
                visible_bid_left -= quantity

        target_gap = effective_position - execution_target
        target_shift = self._clip(
            -float(self.HYDR_TARGET_SKEW) * target_gap,
            -float(self.HYDR_MAX_TARGET_SHIFT),
            float(self.HYDR_MAX_TARGET_SHIFT),
        )
        reservation_price = fair + target_shift

        bid_price, ask_price = self._passive_quotes(
            order_depth=order_depth,
            reservation_price=reservation_price,
            quote_width=float(self.HYDR_QUOTE_WIDTH),
        )

        buy_capacity = 0
        if execution_target >= effective_position:
            buy_capacity = min(int(self.HYDR_ORDER_SIZE), max(0, limit - effective_position))

        sell_capacity = 0
        if execution_target <= effective_position:
            sell_capacity = min(int(self.HYDR_ORDER_SIZE), max(0, limit + effective_position))

        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(self.SYMBOL, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(self.SYMBOL, ask_price, -sell_capacity))

        return orders, fair

    def _erf_target_inventory(self, mid: float) -> int:
        return int(round(-float(self.HYDR_ERF_TARGET_SCALE) * self._hydr_erf_value(mid)))

    def _is_hydr_tail(self, mid: float) -> bool:
        return abs(self._hydr_erf_value(mid)) >= float(self.HYDR_ERF_TAIL_ABS)

    def _hydr_erf_value(self, mid: float) -> float:
        width = max(1e-9, float(self.HYDR_ERF_WIDTH))
        z = (mid - float(self.HYDR_ERF_CENTER)) / width
        return math.erf(z)

    def _smooth_hydr_target(self, position: int, raw_target: int, limit: int, is_tail: bool) -> int:
        step = int(self.HYDR_TAIL_MAX_STEP if is_tail else self.HYDR_NORMAL_MAX_STEP)
        if abs(position) > limit:
            step = max(step, int(self.HYDR_OVER_LIMIT_UNWIND_STEP))
        target = position + int(self._clip(raw_target - position, -step, step))
        return max(-limit, min(limit, target))

    def _passive_quotes(
        self,
        order_depth: OrderDepth,
        reservation_price: float,
        quote_width: float,
    ) -> Tuple[int, int]:
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)

        bid_price = int(math.floor(reservation_price - quote_width))
        ask_price = int(math.ceil(reservation_price + quote_width))

        bid_price = min(bid_price, best_ask - 1)
        ask_price = max(ask_price, best_bid + 1)

        if bid_price >= ask_price:
            mid = 0.5 * (best_bid + best_ask)
            bid_price = int(math.floor(mid - 1.0))
            ask_price = int(math.ceil(mid + 1.0))

        return bid_price, ask_price

    # ----- traderData -----
    def _read_trader_data(self, raw: str) -> Dict[str, float]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except Exception:
            return {}
        if not isinstance(parsed, dict):
            return {}

        output: Dict[str, float] = {}
        for key in ("hydr_fair", "signal_pos"):
            value = parsed.get(key)
            if value is None:
                continue
            numeric_value = self._sanitize_number(value, default=None)
            if numeric_value is not None:
                output[key] = numeric_value
        return output

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact = {}
        fair = self._sanitize_number(trader_data.get("hydr_fair"), default=None)
        if fair is not None:
            compact["hydr_fair"] = round(fair, 6)
        signal_pos = self._sanitize_number(trader_data.get("signal_pos"), default=None)
        if signal_pos is not None:
            compact["signal_pos"] = int(round(signal_pos))
        return json.dumps(compact, separators=(",", ":"))

    def _sanitize_number(self, value, default):
        try:
            numeric = float(value)
        except Exception:
            return default
        if not math.isfinite(numeric):
            return default
        return numeric

    def _clip(self, value: float, low: float, high: float) -> float:
        return max(low, min(high, float(value)))
