from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
    POSITION_LIMITS = {
        "GALAXY_SOUNDS_DARK_MATTER": 10,
        "GALAXY_SOUNDS_BLACK_HOLES": 10,
        "GALAXY_SOUNDS_PLANETARY_RINGS": 10,
        "GALAXY_SOUNDS_SOLAR_WINDS": 10,
        "GALAXY_SOUNDS_SOLAR_FLAMES": 10,
        "SLEEP_POD_SUEDE": 10,
        "SLEEP_POD_LAMB_WOOL": 10,
        "SLEEP_POD_POLYESTER": 10,
        "SLEEP_POD_NYLON": 10,
        "SLEEP_POD_COTTON": 10,
        "MICROCHIP_CIRCLE": 10,
        "MICROCHIP_OVAL": 10,
        "MICROCHIP_SQUARE": 10,
        "MICROCHIP_RECTANGLE": 10,
        "MICROCHIP_TRIANGLE": 10,
        "PEBBLES_XS": 10,
        "PEBBLES_S": 10,
        "PEBBLES_M": 10,
        "PEBBLES_L": 10,
        "PEBBLES_XL": 10,
        "ROBOT_VACUUMING": 10,
        "ROBOT_MOPPING": 10,
        "ROBOT_DISHES": 10,
        "ROBOT_LAUNDRY": 10,
        "ROBOT_IRONING": 10,
        "UV_VISOR_YELLOW": 10,
        "UV_VISOR_AMBER": 10,
        "UV_VISOR_ORANGE": 10,
        "UV_VISOR_RED": 10,
        "UV_VISOR_MAGENTA": 10,
        "TRANSLATOR_SPACE_GRAY": 10,
        "TRANSLATOR_ASTRO_BLACK": 10,
        "TRANSLATOR_ECLIPSE_CHARCOAL": 10,
        "TRANSLATOR_GRAPHITE_MIST": 10,
        "TRANSLATOR_VOID_BLUE": 10,
        "PANEL_1X2": 10,
        "PANEL_2X2": 10,
        "PANEL_1X4": 10,
        "PANEL_2X4": 10,
        "PANEL_4X4": 10,
        "OXYGEN_SHAKE_MORNING_BREATH": 10,
        "OXYGEN_SHAKE_EVENING_BREATH": 10,
        "OXYGEN_SHAKE_MINT": 10,
        "OXYGEN_SHAKE_CHOCOLATE": 10,
        "OXYGEN_SHAKE_GARLIC": 10,
        "SNACKPACK_CHOCOLATE": 10,
        "SNACKPACK_VANILLA": 10,
        "SNACKPACK_PISTACHIO": 10,
        "SNACKPACK_STRAWBERRY": 10,
        "SNACKPACK_RASPBERRY": 10,
    }

    TRANSLATOR_PRODUCTS = (
        "TRANSLATOR_SPACE_GRAY",
        "TRANSLATOR_ASTRO_BLACK",
        "TRANSLATOR_ECLIPSE_CHARCOAL",
        "TRANSLATOR_GRAPHITE_MIST",
        "TRANSLATOR_VOID_BLUE",
    )

    EWM_SPAN = 100
    EWM_WARMUP = 20
    TIGHT_SPREAD = 6
    TAKER_EDGE = 40.0
    TAKER_SIZE = 2
    MICRO_SPREAD: Optional[int] = None
    MICRO_EDGE = 25.0
    MICRO_SIZE = 1
    MICRO_SIDE = "sell"
    HOLD_TICKS = 1000
    TICK_SIZE = 100
    DAY_END_TIMESTAMP = 999_000
    FLATTEN_ORDER_SIZE = 10

    def __init__(self):
        self.ewm_mid: Dict[str, float] = {}
        self.ewm_count: Dict[str, int] = {}
        self.entry_timestamp: Dict[str, int] = {}
        self.last_timestamp: Optional[int] = None

    def run(self, state: TradingState):
        timestamp = int(state.timestamp)
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            self._reset()
        self.last_timestamp = timestamp

        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}
        projected_positions = {
            product: int(state.position.get(product, 0))
            for product in self.TRANSLATOR_PRODUCTS
        }

        for product in self.TRANSLATOR_PRODUCTS:
            order_depth = state.order_depths.get(product)
            quote = self._best_quote(order_depth)
            if quote is None:
                continue

            best_bid, bid_volume, best_ask, ask_volume = quote
            mid = 0.5 * (best_bid + best_ask)
            current_position = int(projected_positions.get(product, 0))

            if timestamp >= int(self.DAY_END_TIMESTAMP):
                orders = self._orders_to_target(
                    product=product,
                    order_depth=order_depth,
                    current_position=current_position,
                    target_position=0,
                    max_order_size=int(self.FLATTEN_ORDER_SIZE),
                )
                if orders:
                    result[product].extend(orders)
                    projected_positions[product] = 0
                self._update_ewm(product, mid)
                continue

            held_long_enough = self._held_long_enough(product, timestamp)
            if current_position != 0 and held_long_enough:
                orders = self._orders_to_target(
                    product=product,
                    order_depth=order_depth,
                    current_position=current_position,
                    target_position=0,
                    max_order_size=int(self.FLATTEN_ORDER_SIZE),
                )
                if orders:
                    result[product].extend(orders)
                    projected_positions[product] = 0
                    current_position = 0
                    self.entry_timestamp.pop(product, None)

            reference = self.ewm_mid.get(product)
            if (
                reference is not None
                and int(self.ewm_count.get(product, 0)) >= int(self.EWM_WARMUP)
                and best_ask - best_bid <= int(self.TIGHT_SPREAD)
            ):
                current_position = int(projected_positions.get(product, 0))
                limit = int(self.POSITION_LIMITS[product])
                buy_edge = float(reference) - float(best_ask)
                sell_edge = float(best_bid) - float(reference)

                spread = int(best_ask) - int(best_bid)
                primary_buy = (
                    spread <= int(self.TIGHT_SPREAD)
                    and buy_edge >= float(self.TAKER_EDGE)
                )
                primary_sell = (
                    spread <= int(self.TIGHT_SPREAD)
                    and sell_edge >= float(self.TAKER_EDGE)
                )
                micro_enabled = self.MICRO_SPREAD is not None
                micro_buy = (
                    micro_enabled
                    and str(self.MICRO_SIDE) in ("both", "buy")
                    and spread <= int(self.MICRO_SPREAD)
                    and buy_edge >= float(self.MICRO_EDGE)
                )
                micro_sell = (
                    micro_enabled
                    and str(self.MICRO_SIDE) in ("both", "sell")
                    and spread <= int(self.MICRO_SPREAD)
                    and sell_edge >= float(self.MICRO_EDGE)
                )

                if (primary_buy or micro_buy) and current_position < limit:
                    order_size = int(self.TAKER_SIZE) if primary_buy else int(self.MICRO_SIZE)
                    quantity = min(
                        order_size,
                        limit - current_position,
                        int(ask_volume),
                    )
                    if quantity > 0:
                        result[product].append(Order(product, int(best_ask), int(quantity)))
                        projected_positions[product] = current_position + quantity
                        self.entry_timestamp.setdefault(product, timestamp)
                elif (primary_sell or micro_sell) and current_position > -limit:
                    order_size = int(self.TAKER_SIZE) if primary_sell else int(self.MICRO_SIZE)
                    quantity = min(
                        order_size,
                        limit + current_position,
                        int(bid_volume),
                    )
                    if quantity > 0:
                        result[product].append(Order(product, int(best_bid), -int(quantity)))
                        projected_positions[product] = current_position - quantity
                        self.entry_timestamp.setdefault(product, timestamp)

            if projected_positions.get(product, 0) == 0:
                self.entry_timestamp.pop(product, None)
            self._update_ewm(product, mid)

        return result, 0, ""

    def _reset(self) -> None:
        self.ewm_mid = {}
        self.ewm_count = {}
        self.entry_timestamp = {}
        self.last_timestamp = None

    def _best_quote(
        self,
        order_depth: Optional[OrderDepth],
    ) -> Optional[Tuple[int, int, int, int]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
        ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))
        if bid_volume <= 0 or ask_volume <= 0:
            return None
        return int(best_bid), int(bid_volume), int(best_ask), int(ask_volume)

    def _held_long_enough(self, product: str, timestamp: int) -> bool:
        entry_timestamp = self.entry_timestamp.get(product)
        if entry_timestamp is None:
            return False
        hold_time = int(self.HOLD_TICKS) * int(self.TICK_SIZE)
        return int(timestamp) - int(entry_timestamp) >= hold_time

    def _update_ewm(self, product: str, mid: float) -> None:
        alpha = 2.0 / (float(self.EWM_SPAN) + 1.0)
        current = self.ewm_mid.get(product)
        if current is None:
            self.ewm_mid[product] = float(mid)
        else:
            self.ewm_mid[product] = current + alpha * (float(mid) - current)
        self.ewm_count[product] = int(self.ewm_count.get(product, 0)) + 1

    def _orders_to_target(
        self,
        *,
        product: str,
        order_depth: OrderDepth,
        current_position: int,
        target_position: int,
        max_order_size: int,
    ) -> List[Order]:
        quote = self._best_quote(order_depth)
        if quote is None:
            return []

        best_bid, bid_volume, best_ask, ask_volume = quote
        limit = int(self.POSITION_LIMITS[product])
        target_position = max(-limit, min(limit, int(target_position)))
        delta = target_position - int(current_position)
        max_order_size = max(1, int(max_order_size))

        if delta > 0:
            quantity = min(delta, limit - int(current_position), max_order_size, ask_volume)
            if quantity > 0:
                return [Order(product, int(best_ask), int(quantity))]
        elif delta < 0:
            quantity = min(-delta, limit + int(current_position), max_order_size, bid_volume)
            if quantity > 0:
                return [Order(product, int(best_bid), -int(quantity))]
        return []
