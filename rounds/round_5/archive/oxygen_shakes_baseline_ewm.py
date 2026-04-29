from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


ROUND5_PRODUCTS = (
    "GALAXY_SOUNDS_DARK_MATTER",
    "GALAXY_SOUNDS_BLACK_HOLES",
    "GALAXY_SOUNDS_PLANETARY_RINGS",
    "GALAXY_SOUNDS_SOLAR_WINDS",
    "GALAXY_SOUNDS_SOLAR_FLAMES",
    "SLEEP_POD_SUEDE",
    "SLEEP_POD_LAMB_WOOL",
    "SLEEP_POD_POLYESTER",
    "SLEEP_POD_NYLON",
    "SLEEP_POD_COTTON",
    "MICROCHIP_CIRCLE",
    "MICROCHIP_OVAL",
    "MICROCHIP_SQUARE",
    "MICROCHIP_RECTANGLE",
    "MICROCHIP_TRIANGLE",
    "PEBBLES_XS",
    "PEBBLES_S",
    "PEBBLES_M",
    "PEBBLES_L",
    "PEBBLES_XL",
    "ROBOT_VACUUMING",
    "ROBOT_MOPPING",
    "ROBOT_DISHES",
    "ROBOT_LAUNDRY",
    "ROBOT_IRONING",
    "UV_VISOR_YELLOW",
    "UV_VISOR_AMBER",
    "UV_VISOR_ORANGE",
    "UV_VISOR_RED",
    "UV_VISOR_MAGENTA",
    "TRANSLATOR_SPACE_GRAY",
    "TRANSLATOR_ASTRO_BLACK",
    "TRANSLATOR_ECLIPSE_CHARCOAL",
    "TRANSLATOR_GRAPHITE_MIST",
    "TRANSLATOR_VOID_BLUE",
    "PANEL_1X2",
    "PANEL_2X2",
    "PANEL_1X4",
    "PANEL_2X4",
    "PANEL_4X4",
    "OXYGEN_SHAKE_MORNING_BREATH",
    "OXYGEN_SHAKE_EVENING_BREATH",
    "OXYGEN_SHAKE_MINT",
    "OXYGEN_SHAKE_CHOCOLATE",
    "OXYGEN_SHAKE_GARLIC",
    "SNACKPACK_CHOCOLATE",
    "SNACKPACK_VANILLA",
    "SNACKPACK_PISTACHIO",
    "SNACKPACK_STRAWBERRY",
    "SNACKPACK_RASPBERRY",
)


class Trader:
    POSITION_LIMITS = {product: 10 for product in ROUND5_PRODUCTS}
    PRODUCTS = (
        "OXYGEN_SHAKE_MORNING_BREATH",
        "OXYGEN_SHAKE_EVENING_BREATH",
        "OXYGEN_SHAKE_MINT",
        "OXYGEN_SHAKE_CHOCOLATE",
        "OXYGEN_SHAKE_GARLIC",
    )

    EWM_SPAN = 300
    EWM_WARMUP = 20
    TAKER_EDGE = 200.0
    TAKER_SIZE = 2
    DAY_END_TIMESTAMP = 999_900
    FLATTEN_ORDER_SIZE = 10

    def __init__(self):
        self.ewm_mid: Dict[str, float] = {}
        self.ewm_count: Dict[str, int] = {}
        self.last_timestamp: Optional[int] = None

    def run(self, state: TradingState):
        timestamp = int(state.timestamp)
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            self._reset()
        self.last_timestamp = timestamp

        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}
        for product in self.PRODUCTS:
            order_depth = state.order_depths.get(product)
            quote = self._best_quote(order_depth)
            if quote is None:
                continue

            best_bid, bid_volume, best_ask, ask_volume = quote
            mid = 0.5 * (best_bid + best_ask)
            position = int(state.position.get(product, 0))

            if timestamp >= int(self.DAY_END_TIMESTAMP):
                orders = self._orders_to_target(
                    product=product,
                    order_depth=order_depth,
                    current_position=position,
                    target_position=0,
                    max_order_size=int(self.FLATTEN_ORDER_SIZE),
                )
                if orders:
                    result[product].extend(orders)
                self._update_ewm(product, mid)
                continue

            reference = self.ewm_mid.get(product)
            if reference is not None and int(self.ewm_count.get(product, 0)) >= int(self.EWM_WARMUP):
                limit = int(self.POSITION_LIMITS[product])
                buy_edge = float(reference) - float(best_ask)
                sell_edge = float(best_bid) - float(reference)
                if buy_edge >= float(self.TAKER_EDGE) and position < limit:
                    quantity = min(int(self.TAKER_SIZE), limit - position, int(ask_volume))
                    if quantity > 0:
                        result[product].append(Order(product, int(best_ask), int(quantity)))
                elif sell_edge >= float(self.TAKER_EDGE) and position > -limit:
                    quantity = min(int(self.TAKER_SIZE), limit + position, int(bid_volume))
                    if quantity > 0:
                        result[product].append(Order(product, int(best_bid), -int(quantity)))

            self._update_ewm(product, mid)

        return result, 0, ""

    def _reset(self) -> None:
        self.ewm_mid = {}
        self.ewm_count = {}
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
