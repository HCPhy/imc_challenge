from __future__ import annotations

import math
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

    SNACKPACK_PRODUCTS = (
        "SNACKPACK_CHOCOLATE",
        "SNACKPACK_VANILLA",
        "SNACKPACK_PISTACHIO",
        "SNACKPACK_STRAWBERRY",
        "SNACKPACK_RASPBERRY",
    )
    PC1_LOADING = {
        "SNACKPACK_CHOCOLATE": -0.007833682770361646,
        "SNACKPACK_VANILLA": 0.022355506705012698,
        "SNACKPACK_PISTACHIO": 0.5698876973288439,
        "SNACKPACK_STRAWBERRY": 0.5894928559438075,
        "SNACKPACK_RASPBERRY": -0.571983435038687,
    }
    RETURN_VOL_PER_TICK = {
        "SNACKPACK_CHOCOLATE": 0.0006684995871005081,
        "SNACKPACK_VANILLA": 0.0006452308762029335,
        "SNACKPACK_PISTACHIO": 0.0005517609856750195,
        "SNACKPACK_STRAWBERRY": 0.0007611571301055583,
        "SNACKPACK_RASPBERRY": 0.0008031489410936553,
    }

    EWM_SPAN = 300
    EWM_WARMUP = 20
    TIGHT_MEDIAN_SPREAD = 10.0
    TAKER_EDGE = 60.0
    TAKER_SIZE = 1
    TAKER_REQUIRES_TIGHT_SPREAD = True
    TARGET_EDGE = 30.0
    TARGET_LIMIT_FRACTION = 0.95
    MIN_TARGET_SCALE_TO_KEEP_TARGET = 0.0
    TARGET_STEP = 2
    PASSIVE_HALF_SPREAD = 11.0
    PASSIVE_ORDER_SIZE = 1
    INVENTORY_SKEW = 1.2
    FLATTEN_ORDER_SIZE = 10
    DAY_END_TIMESTAMP = 999_900

    def __init__(self):
        self.ewm_mid: Dict[str, float] = {}
        self.ewm_count: Dict[str, int] = {}

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}

        quotes = self._snackpack_quotes(state.order_depths)
        tight_market = self._is_tight_market(quotes)
        ready = self._portfolio_ready(quotes)

        if ready and int(state.timestamp) < int(self.DAY_END_TIMESTAMP):
            execution_targets, target_scale = self._pc1_vol_price_neutral_targets(
                quotes=quotes,
                positions=state.position,
            )
            if target_scale < float(self.MIN_TARGET_SCALE_TO_KEEP_TARGET):
                execution_targets = {product: 0 for product in self.SNACKPACK_PRODUCTS}
        else:
            execution_targets = {}

        for product in self.SNACKPACK_PRODUCTS:
            quote = quotes.get(product)
            if quote is None:
                continue

            current_position = int(state.position.get(product, 0))
            reference = self.ewm_mid.get(product)

            if int(state.timestamp) >= int(self.DAY_END_TIMESTAMP):
                orders = self._orders_to_target(
                    product=product,
                    order_depth=state.order_depths[product],
                    current_position=current_position,
                    target_position=0,
                    max_order_size=int(self.FLATTEN_ORDER_SIZE),
                )
            elif ready and reference is not None:
                orders = self._market_make_orders(
                    product=product,
                    order_depth=state.order_depths[product],
                    position=current_position,
                    reference=reference,
                    tight_market=tight_market,
                    execution_target=int(execution_targets.get(product, current_position)),
                )
            else:
                orders = []
            if orders:
                result[product] = orders

        for product, (_, _, mid) in quotes.items():
            self._update_ewm(product, mid)

        return result, 0, ""

    def _snackpack_quotes(
        self,
        order_depths: Dict[str, OrderDepth],
    ) -> Dict[str, Tuple[int, int, float]]:
        quotes: Dict[str, Tuple[int, int, float]] = {}
        for product in self.SNACKPACK_PRODUCTS:
            quote = self._best_quote(order_depths.get(product))
            if quote is None:
                continue
            best_bid, best_ask = quote
            quotes[product] = (best_bid, best_ask, 0.5 * (best_bid + best_ask))
        return quotes

    def _is_tight_market(self, quotes: Dict[str, Tuple[int, int, float]]) -> bool:
        if len(quotes) != len(self.SNACKPACK_PRODUCTS):
            return False
        spreads = sorted(float(best_ask - best_bid) for best_bid, best_ask, _ in quotes.values())
        median_spread = spreads[len(spreads) // 2]
        return median_spread <= float(self.TIGHT_MEDIAN_SPREAD)

    def _portfolio_ready(self, quotes: Dict[str, Tuple[int, int, float]]) -> bool:
        if len(quotes) != len(self.SNACKPACK_PRODUCTS):
            return False
        for product in self.SNACKPACK_PRODUCTS:
            if product not in self.ewm_mid:
                return False
            if int(self.ewm_count.get(product, 0)) < int(self.EWM_WARMUP):
                return False
        return True

    def _pc1_vol_price_neutral_targets(
        self,
        *,
        quotes: Dict[str, Tuple[int, int, float]],
        positions: Dict[str, int],
    ) -> Tuple[Dict[str, int], float]:
        raw_targets: Dict[str, float] = {}
        exposures: Dict[str, float] = {}
        edge = max(1.0, float(self.TARGET_EDGE))

        for product in self.SNACKPACK_PRODUCTS:
            _, _, mid = quotes[product]
            reference = float(self.ewm_mid[product])
            limit = int(self.POSITION_LIMITS[product])
            raw = -(float(mid) - reference) * float(limit) / edge
            raw_targets[product] = raw
            exposures[product] = (
                float(self.PC1_LOADING[product])
                * float(self.RETURN_VOL_PER_TICK[product])
                * float(mid)
            )

        denom = sum(exposures[product] * exposures[product] for product in self.SNACKPACK_PRODUCTS)
        projection = 0.0
        if denom > 1e-12:
            projection = sum(exposures[product] * raw_targets[product] for product in self.SNACKPACK_PRODUCTS) / denom

        neutral_targets: Dict[str, float] = {}
        scale = 1.0
        limit_fraction = max(0.1, min(1.0, float(self.TARGET_LIMIT_FRACTION)))
        for product in self.SNACKPACK_PRODUCTS:
            neutral_target = raw_targets[product] - exposures[product] * projection
            neutral_targets[product] = neutral_target
            abs_target = abs(neutral_target)
            if abs_target > 1e-12:
                effective_limit = limit_fraction * float(self.POSITION_LIMITS[product])
                scale = min(scale, effective_limit / abs_target)

        targets: Dict[str, int] = {}
        for product in self.SNACKPACK_PRODUCTS:
            limit = int(self.POSITION_LIMITS[product])
            neutral_target = neutral_targets[product] * scale
            rounded_target = max(-limit, min(limit, int(round(neutral_target))))
            targets[product] = self._smooth_target(
                position=int(positions.get(product, 0)),
                raw_target=rounded_target,
                limit=limit,
            )
        return targets, scale

    def _market_make_orders(
        self,
        *,
        product: str,
        order_depth: OrderDepth,
        position: int,
        reference: float,
        tight_market: bool,
        execution_target: int,
    ) -> List[Order]:
        quote = self._best_quote(order_depth)
        if quote is None:
            return []

        best_bid, best_ask = quote
        limit = int(self.POSITION_LIMITS[product])
        orders: List[Order] = []

        buy_capacity = max(0, limit - int(position))
        sell_capacity = max(0, limit + int(position))
        effective_position = int(position)

        bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
        ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))

        take_allowed = tight_market or not bool(self.TAKER_REQUIRES_TIGHT_SPREAD)
        buy_edge = float(reference) - float(best_ask)
        sell_edge = float(best_bid) - float(reference)
        buy_gap = execution_target - effective_position

        if take_allowed and buy_gap > 0 and buy_edge >= float(self.TAKER_EDGE) and buy_capacity > 0:
            quantity = min(int(self.TAKER_SIZE), buy_gap, buy_capacity, ask_volume)
            if quantity > 0:
                orders.append(Order(product, best_ask, quantity))
                buy_capacity -= quantity
                effective_position += quantity
                ask_volume -= quantity

        sell_gap = effective_position - execution_target
        if take_allowed and sell_gap > 0 and sell_edge >= float(self.TAKER_EDGE) and sell_capacity > 0:
            quantity = min(int(self.TAKER_SIZE), sell_gap, sell_capacity, bid_volume)
            if quantity > 0:
                orders.append(Order(product, best_bid, -quantity))
                sell_capacity -= quantity
                effective_position -= quantity
                bid_volume -= quantity

        target_gap = effective_position - execution_target
        reservation_price = float(reference) - float(self.INVENTORY_SKEW) * float(target_gap)
        passive_bid, passive_ask = self._passive_quotes(
            order_depth=order_depth,
            reservation_price=reservation_price,
            quote_width=float(self.PASSIVE_HALF_SPREAD),
        )

        passive_size = max(1, int(self.PASSIVE_ORDER_SIZE))
        if execution_target >= effective_position and buy_capacity > 0 and passive_bid > 0:
            orders.append(Order(product, passive_bid, min(passive_size, buy_capacity)))
        if execution_target <= effective_position and sell_capacity > 0 and passive_ask > 0:
            orders.append(Order(product, passive_ask, -min(passive_size, sell_capacity)))

        return orders

    def _smooth_target(self, *, position: int, raw_target: int, limit: int) -> int:
        step = max(1, int(self.TARGET_STEP))
        target = int(position) + int(max(-step, min(step, int(raw_target) - int(position))))
        return max(-limit, min(limit, target))

    def _passive_quotes(
        self,
        *,
        order_depth: OrderDepth,
        reservation_price: float,
        quote_width: float,
    ) -> Tuple[int, int]:
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)

        bid_price = int(math.floor(float(reservation_price) - float(quote_width)))
        ask_price = int(math.ceil(float(reservation_price) + float(quote_width)))

        bid_price = min(bid_price, best_ask - 1)
        ask_price = max(ask_price, best_bid + 1)

        if bid_price >= ask_price:
            mid = 0.5 * (best_bid + best_ask)
            bid_price = int(math.floor(mid - 1.0))
            ask_price = int(math.ceil(mid + 1.0))

        return bid_price, ask_price

    def _update_ewm(self, product: str, mid: float) -> None:
        alpha = 2.0 / (float(self.EWM_SPAN) + 1.0)
        current = self.ewm_mid.get(product)
        if current is None:
            self.ewm_mid[product] = float(mid)
        else:
            self.ewm_mid[product] = current + alpha * (float(mid) - current)
        self.ewm_count[product] = int(self.ewm_count.get(product, 0)) + 1

    def _best_quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        return max(order_depth.buy_orders), min(order_depth.sell_orders)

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

        best_bid, best_ask = quote
        limit = int(self.POSITION_LIMITS[product])
        target_position = max(-limit, min(limit, int(target_position)))
        delta = target_position - int(current_position)

        max_order_size = max(1, int(max_order_size))
        if delta > 0:
            buy_qty = min(delta, limit - current_position, max_order_size)
            if buy_qty > 0:
                return [Order(product, best_ask, buy_qty)]
        elif delta < 0:
            sell_qty = min(-delta, limit + current_position, max_order_size)
            if sell_qty > 0:
                return [Order(product, best_bid, -sell_qty)]
        return []
