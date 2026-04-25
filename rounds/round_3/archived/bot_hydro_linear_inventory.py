from typing import List, Optional, Tuple

from bot_hydro_regime_inventory import Trader as BaseTrader
from datamodel import Order, OrderDepth


class Trader(BaseTrader):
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

    def _trade_hydr(
        self,
        order_depth: OrderDepth,
        position: int,
        previous_fair: Optional[float],
        previous_signal: Optional[float],
    ) -> Tuple[List[Order], Optional[float], float]:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return [], previous_fair, self._sanitize_number(previous_signal, default=-1.0)

        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        bid_volume = max(0, int(order_depth.buy_orders[best_bid]))
        ask_volume = max(0, -int(order_depth.sell_orders[best_ask]))
        mid = 0.5 * (best_bid + best_ask)

        if previous_fair is None:
            fair = mid
        else:
            fair = self._hydr_alpha * mid + (1.0 - self._hydr_alpha) * float(previous_fair)

        active_limit = min(int(self.HYDR_ACTIVE_LIMIT), int(self.POSITION_LIMITS[self.HYDR_PRODUCT]))
        target_inventory = self._linear_hydr_target(mid)
        target_inventory = max(-active_limit, min(active_limit, int(target_inventory)))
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

        bid_price, ask_price = self._passive_hydr_target_quotes(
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

        return orders, fair, 1.0 if target_inventory < 0 else -1.0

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
