from typing import List, Optional, Tuple

from bot_hydro_regime_inventory import Trader as BaseTrader
from datamodel import Order, OrderDepth


class Trader(BaseTrader):
    HYDR_FAIR_SPAN = 30
    HYDR_QUOTE_WIDTH = 9.0
    HYDR_ORDER_SIZE = 10
    HYDR_ACTIVE_LIMIT = 180
    HYDR_REGIME_BUFFER = 5.0
    HYDR_LOW_TARGET = 100
    HYDR_HIGH_TARGET = -100
    HYDR_TARGET_SKEW = 0.04

    # First-two-day most-probable prices on each side of the 9994 median split.
    HYDR_LOW_MODE_PRICE = 9993.0
    HYDR_HIGH_MODE_PRICE = 10006.0

    # Outside the two mode anchors, push inventory harder in the mean-reversion
    # direction. For example, below the low mode we want a larger long target.
    HYDR_OUTER_TARGET_PER_TICK = 1.5
    HYDR_OUTER_TARGET_CAP = 40

    # Aggressive crossing only when the touch itself is outside the mode region.
    HYDR_OUTER_TAKE_EDGE = 2.0
    HYDR_OUTER_TAKE_SIZE = 15

    # Tail regime from first-two-day 5/95 pct-ish levels. These parameters let
    # the strategy reserve capacity for true extremes instead of spending all of
    # it in the ordinary low/high branches.
    HYDR_ULTRA_LOW_PRICE = 9942.0
    HYDR_ULTRA_HIGH_PRICE = 10046.0
    HYDR_ULTRA_ACTIVE_LIMIT = 200
    HYDR_ULTRA_TARGET_PER_TICK = 4.0
    HYDR_ULTRA_TARGET_CAP = 80
    HYDR_ULTRA_TAKE_EDGE = 0.0
    HYDR_ULTRA_TAKE_SIZE = 15
    HYDR_ULTRA_QUOTE_WIDTH = 9.0

    def _trade_hydr(
        self,
        order_depth: OrderDepth,
        position: int,
        previous_fair: Optional[float],
        previous_signal: Optional[float],
    ) -> Tuple[List[Order], Optional[float], float]:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            previous_branch_value = self._sanitize_number(previous_signal, default=-1.0)
            return [], previous_fair, 1.0 if previous_branch_value > 0 else -1.0

        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        bid_volume = max(0, int(order_depth.buy_orders[best_bid]))
        ask_volume = max(0, -int(order_depth.sell_orders[best_ask]))
        mid = 0.5 * (best_bid + best_ask)

        if previous_fair is None:
            fair = mid
        else:
            fair = self._hydr_alpha * mid + (1.0 - self._hydr_alpha) * float(previous_fair)

        previous_branch = "high" if self._sanitize_number(previous_signal, default=-1.0) > 0 else "low"
        branch = self._update_hydr_branch(mid=mid, previous_branch=previous_branch)

        base_target = int(self.HYDR_LOW_TARGET if branch == "low" else self.HYDR_HIGH_TARGET)
        target_inventory = base_target + self._outer_inventory_bias(mid)

        active_limit_setting = self.HYDR_ULTRA_ACTIVE_LIMIT if self._is_ultra_tail(mid) else self.HYDR_ACTIVE_LIMIT
        active_limit = min(int(active_limit_setting), int(self.POSITION_LIMITS[self.HYDR_PRODUCT]))
        target_inventory = max(-active_limit, min(active_limit, int(target_inventory)))
        effective_position = int(position)
        orders: List[Order] = []

        take_size = int(self.HYDR_OUTER_TAKE_SIZE)
        take_edge = float(self.HYDR_OUTER_TAKE_EDGE)
        low_mode = float(self.HYDR_LOW_MODE_PRICE)
        high_mode = float(self.HYDR_HIGH_MODE_PRICE)
        visible_ask_left = ask_volume
        visible_bid_left = bid_volume

        if take_size > 0 and best_ask <= low_mode - take_edge and effective_position < active_limit:
            quantity = min(visible_ask_left, take_size, active_limit - effective_position)
            if quantity > 0:
                orders.append(Order(self.HYDR_PRODUCT, best_ask, quantity))
                effective_position += quantity
                visible_ask_left -= quantity

        if take_size > 0 and best_bid >= high_mode + take_edge and effective_position > -active_limit:
            quantity = min(visible_bid_left, take_size, active_limit + effective_position)
            if quantity > 0:
                orders.append(Order(self.HYDR_PRODUCT, best_bid, -quantity))
                effective_position -= quantity
                visible_bid_left -= quantity

        ultra_take_size = int(self.HYDR_ULTRA_TAKE_SIZE)
        ultra_take_edge = float(self.HYDR_ULTRA_TAKE_EDGE)
        ultra_low = float(self.HYDR_ULTRA_LOW_PRICE)
        ultra_high = float(self.HYDR_ULTRA_HIGH_PRICE)

        if ultra_take_size > 0 and best_ask <= ultra_low - ultra_take_edge and effective_position < active_limit:
            quantity = min(visible_ask_left, ultra_take_size, active_limit - effective_position)
            if quantity > 0:
                orders.append(Order(self.HYDR_PRODUCT, best_ask, quantity))
                effective_position += quantity
                visible_ask_left -= quantity

        if ultra_take_size > 0 and best_bid >= ultra_high + ultra_take_edge and effective_position > -active_limit:
            quantity = min(visible_bid_left, ultra_take_size, active_limit + effective_position)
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
        quote_width = float(self.HYDR_ULTRA_QUOTE_WIDTH if self._is_ultra_tail(mid) else self.HYDR_QUOTE_WIDTH)

        bid_price, ask_price = self._passive_hydr_target_quotes(
            order_depth=order_depth,
            reservation_price=reservation_price,
            quote_width=quote_width,
        )

        buy_capacity = min(int(self.HYDR_ORDER_SIZE), max(0, active_limit - effective_position))
        sell_capacity = min(int(self.HYDR_ORDER_SIZE), max(0, active_limit + effective_position))

        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(self.HYDR_PRODUCT, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(self.HYDR_PRODUCT, ask_price, -sell_capacity))

        return orders, fair, 1.0 if branch == "high" else -1.0

    def _outer_inventory_bias(self, mid: float) -> int:
        low_mode = float(self.HYDR_LOW_MODE_PRICE)
        high_mode = float(self.HYDR_HIGH_MODE_PRICE)
        ultra_low = float(self.HYDR_ULTRA_LOW_PRICE)
        ultra_high = float(self.HYDR_ULTRA_HIGH_PRICE)
        per_tick = max(0.0, float(self.HYDR_OUTER_TARGET_PER_TICK))
        cap = max(0, int(self.HYDR_OUTER_TARGET_CAP))
        ultra_per_tick = max(0.0, float(self.HYDR_ULTRA_TARGET_PER_TICK))
        ultra_cap = max(0, int(self.HYDR_ULTRA_TARGET_CAP))

        if mid < low_mode:
            regular_distance = low_mode - max(mid, ultra_low)
            bias = min(cap, int(round(per_tick * regular_distance)))
            if mid < ultra_low:
                bias += min(ultra_cap, int(round(ultra_per_tick * (ultra_low - mid))))
            return bias
        if mid > high_mode:
            regular_distance = min(mid, ultra_high) - high_mode
            bias = min(cap, int(round(per_tick * regular_distance)))
            if mid > ultra_high:
                bias += min(ultra_cap, int(round(ultra_per_tick * (mid - ultra_high))))
            return -bias
        return 0

    def _is_ultra_tail(self, mid: float) -> bool:
        return mid <= float(self.HYDR_ULTRA_LOW_PRICE) or mid >= float(self.HYDR_ULTRA_HIGH_PRICE)
