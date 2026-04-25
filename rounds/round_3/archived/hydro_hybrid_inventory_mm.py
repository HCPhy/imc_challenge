import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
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

    HYDR_PRODUCT = "HYDROGEL_PACK"

    HYDR_FAIR_SPAN = 30
    HYDR_QUOTE_WIDTH = 9.0
    HYDR_ORDER_SIZE = 10
    HYDR_ACTIVE_LIMIT = 200
    HYDR_TARGET_SKEW = 0.04
    HYDR_MAX_TARGET_SHIFT = 12.0

    HYDR_LINEAR_LOW_TAIL_PRICE = 9942.0
    HYDR_LINEAR_LOW_ANCHOR_PRICE = 9966.0
    HYDR_LINEAR_SPLIT_PRICE = 9994.0
    HYDR_LINEAR_HIGH_ANCHOR_PRICE = 10006.0
    HYDR_LINEAR_HIGH_TAIL_PRICE = 10046.0

    HYDR_LINEAR_LOW_TAIL_TARGET = 200
    HYDR_LINEAR_LOW_ANCHOR_TARGET = 120
    HYDR_LINEAR_SPLIT_TARGET = 0
    HYDR_LINEAR_HIGH_ANCHOR_TARGET = -120
    HYDR_LINEAR_HIGH_TAIL_TARGET = -200

    HYDR_LINEAR_TAKE_LOW_PRICE = 9954.0
    HYDR_LINEAR_TAKE_HIGH_PRICE = 10013.0
    HYDR_LINEAR_TAKE_EDGE = 0.0
    HYDR_LINEAR_TAKE_SIZE = 15
    HYDR_LINEAR_TAKE_TARGET_GAP = 30

    # p = fraction of the 200-lot inventory budget reserved for the small
    # bid/ask directional signal. The linear price-regime target gets 1 - p.
    HYDR_DIRECTIONAL_INVENTORY_FRACTION = 0.0
    HYDR_DIRECTIONAL_TARGET_SKEW = 0.03

    HYDR_SMALL_VOL_THRESHOLD = 9
    HYDR_HUGE_VOL_THRESHOLD = 15
    HYDR_SMALL_SIGNAL_SHIFT = 4.0
    HYDR_COMBO_BONUS = 0.0
    HYDR_NON_SMALL_IMB_MULT = 0.0
    HYDR_SIGNAL_DECAY = 0.8
    HYDR_MAX_SIGNAL_SHIFT = 8.0

    def __init__(self):
        self._hydr_alpha = 2.0 / (float(self.HYDR_FAIR_SPAN) + 1.0)

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}

        order_depth = state.order_depths.get(self.HYDR_PRODUCT)
        if order_depth is None:
            return result, 0, self._write_trader_data(trader_data)

        orders, fair, signal_state = self._trade_hydr(
            order_depth=order_depth,
            position=state.position.get(self.HYDR_PRODUCT, 0),
            previous_fair=trader_data.get("hydr_fair"),
            previous_signal=trader_data.get("hydr_signal"),
        )
        result[self.HYDR_PRODUCT] = orders

        if fair is not None:
            trader_data["hydr_fair"] = fair
        trader_data["hydr_signal"] = signal_state

        return result, 0, self._write_trader_data(trader_data)

    def _trade_hydr(
        self,
        order_depth: OrderDepth,
        position: int,
        previous_fair: Optional[float],
        previous_signal: Optional[float],
    ) -> Tuple[List[Order], Optional[float], float]:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return [], previous_fair, self._sanitize_number(previous_signal, default=0.0)

        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        bid_volume = max(0, int(order_depth.buy_orders[best_bid]))
        ask_volume = max(0, -int(order_depth.sell_orders[best_ask]))
        mid = 0.5 * (best_bid + best_ask)

        if previous_fair is None:
            fair = mid
        else:
            fair = self._hydr_alpha * mid + (1.0 - self._hydr_alpha) * float(previous_fair)

        instantaneous_signal = self._instantaneous_signal(bid_volume, ask_volume)
        decayed_signal = float(self.HYDR_SIGNAL_DECAY) * self._sanitize_number(previous_signal, default=0.0)
        signal_state = self._clip(
            decayed_signal + instantaneous_signal,
            -float(self.HYDR_MAX_SIGNAL_SHIFT),
            float(self.HYDR_MAX_SIGNAL_SHIFT),
        )

        active_limit = min(int(self.HYDR_ACTIVE_LIMIT), int(self.POSITION_LIMITS[self.HYDR_PRODUCT]))
        target_inventory = self._hybrid_hydr_target(mid=mid, signal_state=signal_state, active_limit=active_limit)
        effective_position = int(position)
        orders: List[Order] = []

        visible_ask_left = ask_volume
        visible_bid_left = bid_volume
        take_size = int(self.HYDR_LINEAR_TAKE_SIZE)
        take_edge = float(self.HYDR_LINEAR_TAKE_EDGE)
        take_gap = max(0, int(self.HYDR_LINEAR_TAKE_TARGET_GAP))

        if (
            take_size > 0
            and best_ask <= float(self.HYDR_LINEAR_TAKE_LOW_PRICE) - take_edge
            and target_inventory - effective_position >= take_gap
            and effective_position < active_limit
        ):
            quantity = min(visible_ask_left, take_size, active_limit - effective_position)
            if quantity > 0:
                orders.append(Order(self.HYDR_PRODUCT, best_ask, quantity))
                effective_position += quantity
                visible_ask_left -= quantity

        if (
            take_size > 0
            and best_bid >= float(self.HYDR_LINEAR_TAKE_HIGH_PRICE) + take_edge
            and effective_position - target_inventory >= take_gap
            and effective_position > -active_limit
        ):
            quantity = min(visible_bid_left, take_size, active_limit + effective_position)
            if quantity > 0:
                orders.append(Order(self.HYDR_PRODUCT, best_bid, -quantity))
                effective_position -= quantity
                visible_bid_left -= quantity

        target_gap = effective_position - target_inventory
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

        buy_capacity = min(int(self.HYDR_ORDER_SIZE), max(0, active_limit - effective_position))
        sell_capacity = min(int(self.HYDR_ORDER_SIZE), max(0, active_limit + effective_position))

        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(self.HYDR_PRODUCT, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(self.HYDR_PRODUCT, ask_price, -sell_capacity))

        return orders, fair, signal_state

    def _hybrid_hydr_target(self, mid: float, signal_state: float, active_limit: int) -> int:
        directional_fraction = self._clip(float(self.HYDR_DIRECTIONAL_INVENTORY_FRACTION), 0.0, 1.0)
        linear_fraction = 1.0 - directional_fraction

        linear_target = linear_fraction * float(self._linear_hydr_target(mid))

        directional_budget = directional_fraction * float(active_limit)
        directional_skew = max(1e-9, abs(float(self.HYDR_DIRECTIONAL_TARGET_SKEW)))
        directional_raw = float(signal_state) / directional_skew
        directional_target = self._clip(directional_raw, -directional_budget, directional_budget)

        target = linear_target + directional_target
        return int(round(self._clip(target, -float(active_limit), float(active_limit))))

    def _linear_hydr_target(self, mid: float) -> int:
        anchors = [
            (float(self.HYDR_LINEAR_LOW_TAIL_PRICE), float(self.HYDR_LINEAR_LOW_TAIL_TARGET)),
            (float(self.HYDR_LINEAR_LOW_ANCHOR_PRICE), float(self.HYDR_LINEAR_LOW_ANCHOR_TARGET)),
            (float(self.HYDR_LINEAR_SPLIT_PRICE), float(self.HYDR_LINEAR_SPLIT_TARGET)),
            (float(self.HYDR_LINEAR_HIGH_ANCHOR_PRICE), float(self.HYDR_LINEAR_HIGH_ANCHOR_TARGET)),
            (float(self.HYDR_LINEAR_HIGH_TAIL_PRICE), float(self.HYDR_LINEAR_HIGH_TAIL_TARGET)),
        ]
        anchors.sort(key=lambda item: item[0])

        if mid <= anchors[0][0]:
            return int(round(anchors[0][1]))
        if mid >= anchors[-1][0]:
            return int(round(anchors[-1][1]))

        for (left_price, left_target), (right_price, right_target) in zip(anchors, anchors[1:]):
            if left_price <= mid <= right_price:
                if right_price == left_price:
                    return int(round(right_target))
                weight = (mid - left_price) / (right_price - left_price)
                target = left_target + weight * (right_target - left_target)
                return int(round(target))

        return int(round(float(self.HYDR_LINEAR_SPLIT_TARGET)))

    def _instantaneous_signal(self, bid_volume: int, ask_volume: int) -> float:
        small_threshold = int(self.HYDR_SMALL_VOL_THRESHOLD)
        huge_threshold = int(self.HYDR_HUGE_VOL_THRESHOLD)

        small_bid = bid_volume <= small_threshold
        small_ask = ask_volume <= small_threshold
        huge_bid = bid_volume >= huge_threshold
        huge_ask = ask_volume >= huge_threshold

        if small_ask and not small_bid:
            signal = float(self.HYDR_SMALL_SIGNAL_SHIFT)
            if huge_bid:
                signal += float(self.HYDR_COMBO_BONUS)
            return signal

        if small_bid and not small_ask:
            signal = -float(self.HYDR_SMALL_SIGNAL_SHIFT)
            if huge_ask:
                signal -= float(self.HYDR_COMBO_BONUS)
            return signal

        depth = bid_volume + ask_volume
        if depth <= 0 or bid_volume == ask_volume:
            return 0.0

        top_imbalance = (bid_volume - ask_volume) / float(depth)
        return float(self.HYDR_NON_SMALL_IMB_MULT) * top_imbalance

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
        for key in ("hydr_fair", "hydr_signal"):
            value = parsed.get(key)
            if value is None:
                continue
            numeric_value = self._sanitize_number(value, default=None)
            if numeric_value is not None:
                output[key] = numeric_value
        return output

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact = {}
        for key in ("hydr_fair", "hydr_signal"):
            value = trader_data.get(key)
            numeric_value = self._sanitize_number(value, default=None)
            if numeric_value is not None:
                compact[key] = round(numeric_value, 6)
        return json.dumps(compact, separators=(",", ":"))

    def _sanitize_number(self, value, default):
        try:
            numeric_value = float(value)
        except Exception:
            return default
        if not math.isfinite(numeric_value):
            return default
        return numeric_value

    def _clip(self, value: float, low: float, high: float) -> float:
        return max(low, min(high, float(value)))
