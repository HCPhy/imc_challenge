from typing import List, Optional, Tuple

from datamodel import Order, OrderDepth
from hydro_erf_z_inventory_mm import Trader as ErfZTrader


class RecycleBandMixin:
    # Variant B: keep the tuned erf + tiny z inventory target, then recycle
    # a little inventory when the live touch is stretched versus rolling fair.
    HYDR_RECYCLE_BAND = 8.0
    HYDR_RECYCLE_SIZE = 15
    HYDR_RECYCLE_TARGET_ROOM = 10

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

        self._hydr_z_overlay = self._compute_hydr_z_overlay(mid)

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

        recycle_size = int(self.HYDR_RECYCLE_SIZE)
        recycle_band = max(0.0, float(self.HYDR_RECYCLE_BAND))
        recycle_room = max(0, int(self.HYDR_RECYCLE_TARGET_ROOM))
        recycle_buy_ceiling = min(hard_limit, local_limit, execution_target + recycle_room)
        recycle_sell_floor = max(-hard_limit, -local_limit, execution_target - recycle_room)

        if (
            recycle_size > 0
            and visible_ask_left > 0
            and best_ask <= fair - recycle_band
            and effective_position < recycle_buy_ceiling
        ):
            quantity = min(visible_ask_left, recycle_size, recycle_buy_ceiling - effective_position)
            if quantity > 0:
                orders.append(Order(self.HYDR_PRODUCT, best_ask, quantity))
                effective_position += quantity
                visible_ask_left -= quantity

        if (
            recycle_size > 0
            and visible_bid_left > 0
            and best_bid >= fair + recycle_band
            and effective_position > recycle_sell_floor
        ):
            quantity = min(visible_bid_left, recycle_size, effective_position - recycle_sell_floor)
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

        bid_price, ask_price = self._hydr_recycle_passive_quotes(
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

        signal = 1.0 if raw_target < 0 else -1.0
        return orders, fair, signal

    def _hydr_recycle_passive_quotes(
        self,
        order_depth: OrderDepth,
        reservation_price: float,
        quote_width: float,
    ) -> Tuple[int, int]:
        quote_fn = getattr(self, "_passive_hydr_target_quotes", None)
        if callable(quote_fn):
            return quote_fn(
                order_depth=order_depth,
                reservation_price=reservation_price,
                quote_width=quote_width,
            )
        return self._passive_quotes(
            order_depth=order_depth,
            reservation_price=reservation_price,
            quote_width=quote_width,
        )


class Trader(RecycleBandMixin, ErfZTrader):
    pass
