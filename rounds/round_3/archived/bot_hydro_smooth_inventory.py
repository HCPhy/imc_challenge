from typing import List, Optional, Tuple

from bot_hydro_linear_inventory import Trader as BaseTrader
from datamodel import Order, OrderDepth


class Trader(BaseTrader):
    HYDR_LINEAR_TAKE_TARGET_GAP = 20

    HYDR_CORE_LIMIT = 200
    HYDR_TAIL_ACTIVE_LIMIT = 200
    HYDR_NORMAL_MAX_STEP = 40
    HYDR_TAIL_MAX_STEP = 80
    HYDR_OVER_LIMIT_UNWIND_STEP = 40
    HYDR_TAIL_TAKE_SIZE = 30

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

        hard_limit = min(int(self.HYDR_ACTIVE_LIMIT), int(self.POSITION_LIMITS[self.HYDR_PRODUCT]))
        is_tail = self._is_hydr_tail(mid)
        local_limit = min(
            hard_limit,
            int(self.HYDR_TAIL_ACTIVE_LIMIT if is_tail else self.HYDR_CORE_LIMIT),
        )

        raw_target = self._linear_hydr_target(mid)
        raw_target = max(-hard_limit, min(hard_limit, int(raw_target)))
        if not is_tail:
            raw_target = max(-local_limit, min(local_limit, raw_target))

        effective_position = int(position)
        execution_target = self._smooth_hydr_target(
            position=effective_position,
            raw_target=raw_target,
            local_limit=local_limit,
            is_tail=is_tail,
        )
        orders: List[Order] = []

        visible_ask_left = ask_volume
        visible_bid_left = bid_volume
        take_size = int(self.HYDR_TAIL_TAKE_SIZE if is_tail else self.HYDR_LINEAR_TAKE_SIZE)
        take_edge = float(self.HYDR_LINEAR_TAKE_EDGE)
        take_gap = max(0, int(self.HYDR_LINEAR_TAKE_TARGET_GAP))

        buy_gap = execution_target - effective_position
        if (
            take_size > 0
            and buy_gap >= take_gap
            and best_ask <= float(self.HYDR_LINEAR_TAKE_LOW_PRICE) - take_edge
            and effective_position < hard_limit
        ):
            quantity = min(visible_ask_left, take_size, buy_gap, hard_limit - effective_position)
            if quantity > 0:
                orders.append(Order(self.HYDR_PRODUCT, best_ask, quantity))
                effective_position += quantity
                visible_ask_left -= quantity

        sell_gap = effective_position - execution_target
        if (
            take_size > 0
            and sell_gap >= take_gap
            and best_bid >= float(self.HYDR_LINEAR_TAKE_HIGH_PRICE) + take_edge
            and effective_position > -hard_limit
        ):
            quantity = min(visible_bid_left, take_size, sell_gap, hard_limit + effective_position)
            if quantity > 0:
                orders.append(Order(self.HYDR_PRODUCT, best_bid, -quantity))
                effective_position -= quantity
                visible_bid_left -= quantity

        target_gap = effective_position - execution_target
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

        add_long_limit = local_limit if execution_target >= effective_position else min(local_limit, effective_position)
        add_short_limit = local_limit if execution_target <= effective_position else min(local_limit, -effective_position)
        buy_capacity = min(int(self.HYDR_ORDER_SIZE), max(0, add_long_limit - effective_position))
        sell_capacity = min(int(self.HYDR_ORDER_SIZE), max(0, add_short_limit + effective_position))

        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(self.HYDR_PRODUCT, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(self.HYDR_PRODUCT, ask_price, -sell_capacity))

        return orders, fair, 1.0 if raw_target < 0 else -1.0

    def _smooth_hydr_target(self, position: int, raw_target: int, local_limit: int, is_tail: bool) -> int:
        step = int(self.HYDR_TAIL_MAX_STEP if is_tail else self.HYDR_NORMAL_MAX_STEP)
        if abs(position) > local_limit:
            step = max(step, int(self.HYDR_OVER_LIMIT_UNWIND_STEP))

        target = position + int(self._clip(raw_target - position, -step, step))
        hard_limit = int(self.POSITION_LIMITS[self.HYDR_PRODUCT])
        return max(-hard_limit, min(hard_limit, target))

    def _is_hydr_tail(self, mid: float) -> bool:
        return (
            mid <= float(self.HYDR_LINEAR_LOW_TAIL_PRICE)
            or mid >= float(self.HYDR_LINEAR_HIGH_TAIL_PRICE)
        )
