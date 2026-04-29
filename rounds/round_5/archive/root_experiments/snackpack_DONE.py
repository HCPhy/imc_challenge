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

    CALIBRATION_STEPS = 250
    LOOKBACK = 250
    POWER_ITERATIONS = 24
    COMPONENT_UNIT_SCALE = 3
    WIDTH_MULT = 1.0
    SKEW_MULT = 0.0
    PASSIVE_LOT_SIZE = 1
    MAX_BASKET_LOTS = 3
    RESIDUAL_HEDGE_THRESHOLD = 4
    HEDGE_ORDER_SIZE = 2
    FLATTEN_ORDER_SIZE = 10
    DAY_END_TIMESTAMP = 999_900
    EWM_SPAN = 300
    EWM_WARMUP = 20
    TIGHT_MEDIAN_SPREAD = 10.0
    TAKER_EDGE = 60.0
    TAKER_SIZE = 2
    TAKER_REQUIRES_TIGHT_SPREAD = True

    def __init__(self):
        self.history: List[Tuple[float, ...]] = []
        self.ewm_mid: Dict[str, float] = {}
        self.ewm_count: Dict[str, int] = {}
        self.loading: Optional[Tuple[float, ...]] = None
        self.basket_units: Optional[Tuple[int, ...]] = None
        self.last_timestamp: Optional[int] = None

    def run(self, state: TradingState):
        if self.last_timestamp is not None and int(state.timestamp) < self.last_timestamp:
            self._reset()
        self.last_timestamp = int(state.timestamp)

        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}
        quotes = self._snackpack_quotes(state.order_depths)
        log_vector = self._log_vector(quotes)
        if log_vector is None:
            return result, 0, ""

        if int(state.timestamp) >= int(self.DAY_END_TIMESTAMP):
            for product in self.SNACKPACK_PRODUCTS:
                order_depth = state.order_depths.get(product)
                if order_depth is None:
                    continue
                orders = self._orders_to_target(
                    product=product,
                    order_depth=order_depth,
                    current_position=int(state.position.get(product, 0)),
                    target_position=0,
                    max_order_size=int(self.FLATTEN_ORDER_SIZE),
                )
                if orders:
                    result[product] = orders
            self._update_history(log_vector)
            self._update_ewm_from_quotes(quotes)
            return result, 0, ""

        if self.basket_units is None:
            self._update_history(log_vector)
            if len(self.history) >= int(self.CALIBRATION_STEPS):
                self._fit_basket_units()
            self._update_ewm_from_quotes(quotes)
            return result, 0, ""

        units = self.basket_units
        positions = {
            product: int(state.position.get(product, 0))
            for product in self.SNACKPACK_PRODUCTS
        }
        positions = self._append_ewm_taker_orders(
            result=result,
            quotes=quotes,
            order_depths=state.order_depths,
            positions=positions,
        )
        basket_mid = self._synthetic_mid(units, quotes)
        natural_bid, natural_ask = self._synthetic_bid_ask(units, quotes)
        natural_half_spread = max(1.0, 0.5 * (natural_ask - natural_bid))
        basket_lots = self._projected_basket_lots(positions, units)

        hedge_orders = self._residual_hedge_orders(
            units=units,
            positions=positions,
            order_depths=state.order_depths,
            basket_lots=basket_lots,
        )
        if hedge_orders:
            for product, orders in hedge_orders.items():
                if orders:
                    result[product] = orders
            self._update_history(log_vector)
            self._update_ewm_from_quotes(quotes)
            return result, 0, ""

        quote_bid = (
            basket_mid
            - float(self.WIDTH_MULT) * natural_half_spread
            - float(self.SKEW_MULT) * natural_half_spread * float(basket_lots)
        )
        quote_ask = (
            basket_mid
            + float(self.WIDTH_MULT) * natural_half_spread
            - float(self.SKEW_MULT) * natural_half_spread * float(basket_lots)
        )

        lot_size = max(1, int(self.PASSIVE_LOT_SIZE))
        max_lots = self._max_basket_lots(units)
        if basket_lots < max_lots and self._can_add_basket(positions, units, lot_size):
            self._append_basket_quote_orders(
                result=result,
                units=units,
                quotes=quotes,
                direction=1,
                lot_size=lot_size,
                edge_total=natural_bid - quote_bid,
            )
        if basket_lots > -max_lots and self._can_add_basket(positions, units, -lot_size):
            self._append_basket_quote_orders(
                result=result,
                units=units,
                quotes=quotes,
                direction=-1,
                lot_size=lot_size,
                edge_total=quote_ask - natural_ask,
            )

        self._update_history(log_vector)
        self._update_ewm_from_quotes(quotes)
        return result, 0, ""

    def _reset(self) -> None:
        self.history = []
        self.ewm_mid = {}
        self.ewm_count = {}
        self.loading = None
        self.basket_units = None
        self.last_timestamp = None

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

    def _best_quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        return max(order_depth.buy_orders), min(order_depth.sell_orders)

    def _log_vector(
        self,
        quotes: Dict[str, Tuple[int, int, float]],
    ) -> Optional[Tuple[float, ...]]:
        values: List[float] = []
        for product in self.SNACKPACK_PRODUCTS:
            quote = quotes.get(product)
            if quote is None:
                return None
            mid = float(quote[2])
            if mid <= 0:
                return None
            values.append(math.log(mid))
        return tuple(values)

    def _update_history(self, log_vector: Tuple[float, ...]) -> None:
        self.history.append(log_vector)
        lookback = max(1, int(self.LOOKBACK))
        if len(self.history) > lookback:
            self.history = self.history[-lookback:]

    def _update_ewm_from_quotes(self, quotes: Dict[str, Tuple[int, int, float]]) -> None:
        alpha = 2.0 / (float(self.EWM_SPAN) + 1.0)
        for product in self.SNACKPACK_PRODUCTS:
            quote = quotes.get(product)
            if quote is None:
                continue
            mid = float(quote[2])
            current = self.ewm_mid.get(product)
            if current is None:
                self.ewm_mid[product] = mid
            else:
                self.ewm_mid[product] = current + alpha * (mid - current)
            self.ewm_count[product] = int(self.ewm_count.get(product, 0)) + 1

    def _ewm_ready(self, quotes: Dict[str, Tuple[int, int, float]]) -> bool:
        if len(quotes) != len(self.SNACKPACK_PRODUCTS):
            return False
        for product in self.SNACKPACK_PRODUCTS:
            if product not in self.ewm_mid:
                return False
            if int(self.ewm_count.get(product, 0)) < int(self.EWM_WARMUP):
                return False
        return True

    def _is_tight_market(self, quotes: Dict[str, Tuple[int, int, float]]) -> bool:
        if len(quotes) != len(self.SNACKPACK_PRODUCTS):
            return False
        spreads = sorted(float(best_ask - best_bid) for best_bid, best_ask, _ in quotes.values())
        median_spread = spreads[len(spreads) // 2]
        return median_spread <= float(self.TIGHT_MEDIAN_SPREAD)

    def _append_ewm_taker_orders(
        self,
        *,
        result: Dict[str, List[Order]],
        quotes: Dict[str, Tuple[int, int, float]],
        order_depths: Dict[str, OrderDepth],
        positions: Dict[str, int],
    ) -> Dict[str, int]:
        if float(self.TAKER_EDGE) >= 9999.0:
            return dict(positions)
        if not self._ewm_ready(quotes):
            return dict(positions)
        if bool(self.TAKER_REQUIRES_TIGHT_SPREAD) and not self._is_tight_market(quotes):
            return dict(positions)

        next_positions = dict(positions)
        size = max(1, int(self.TAKER_SIZE))
        for product in self.SNACKPACK_PRODUCTS:
            order_depth = order_depths.get(product)
            if order_depth is None:
                continue
            best_bid, best_ask, _ = quotes[product]
            reference = float(self.ewm_mid[product])
            limit = int(self.POSITION_LIMITS[product])
            current_position = int(next_positions[product])
            buy_capacity = max(0, limit - current_position)
            sell_capacity = max(0, limit + current_position)
            bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
            ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))

            buy_edge = reference - float(best_ask)
            sell_edge = float(best_bid) - reference
            if buy_edge >= float(self.TAKER_EDGE) and buy_capacity > 0:
                quantity = min(size, buy_capacity, ask_volume)
                if quantity > 0:
                    result.setdefault(product, []).append(Order(product, best_ask, quantity))
                    next_positions[product] = current_position + quantity
            elif sell_edge >= float(self.TAKER_EDGE) and sell_capacity > 0:
                quantity = min(size, sell_capacity, bid_volume)
                if quantity > 0:
                    result.setdefault(product, []).append(Order(product, best_bid, -quantity))
                    next_positions[product] = current_position - quantity
        return next_positions

    def _fit_basket_units(self) -> None:
        window = self.history[-int(self.LOOKBACK):]
        if len(window) < int(self.CALIBRATION_STEPS):
            return

        dim = len(self.SNACKPACK_PRODUCTS)
        n = len(window)
        mean = [sum(row[j] for row in window) / n for j in range(dim)]
        std: List[float] = []
        for j in range(dim):
            var = sum((row[j] - mean[j]) ** 2 for row in window) / max(1, n - 1)
            if var <= 1e-12:
                return
            std.append(math.sqrt(var))

        cov = [[0.0 for _ in range(dim)] for _ in range(dim)]
        for row in window:
            z = [(row[j] - mean[j]) / std[j] for j in range(dim)]
            for j in range(dim):
                for k in range(dim):
                    cov[j][k] += z[j] * z[k]
        scale = 1.0 / max(1, n - 1)
        for j in range(dim):
            for k in range(dim):
                cov[j][k] *= scale

        vector = [1.0 / math.sqrt(dim) for _ in range(dim)]
        for _ in range(int(self.POWER_ITERATIONS)):
            next_vector = [sum(cov[j][k] * vector[k] for k in range(dim)) for j in range(dim)]
            norm = math.sqrt(sum(value * value for value in next_vector))
            if norm <= 1e-12:
                return
            vector = [value / norm for value in next_vector]

        if sum(vector) < 0:
            vector = [-value for value in vector]

        max_abs = max(abs(value) for value in vector)
        if max_abs <= 1e-12:
            return

        unit_scale = max(1, int(self.COMPONENT_UNIT_SCALE))
        units: List[int] = []
        for value in vector:
            raw = value / max_abs * float(unit_scale)
            rounded = int(round(raw))
            if rounded == 0:
                rounded = 1 if raw >= 0 else -1
            units.append(max(-10, min(10, rounded)))

        self.loading = tuple(vector)
        self.basket_units = tuple(units)

    def _synthetic_mid(
        self,
        units: Tuple[int, ...],
        quotes: Dict[str, Tuple[int, int, float]],
    ) -> float:
        return sum(
            float(unit) * float(quotes[product][2])
            for product, unit in zip(self.SNACKPACK_PRODUCTS, units)
        )

    def _synthetic_bid_ask(
        self,
        units: Tuple[int, ...],
        quotes: Dict[str, Tuple[int, int, float]],
    ) -> Tuple[float, float]:
        bid = 0.0
        ask = 0.0
        for product, unit in zip(self.SNACKPACK_PRODUCTS, units):
            best_bid, best_ask, _ = quotes[product]
            if unit >= 0:
                bid += float(unit) * float(best_bid)
                ask += float(unit) * float(best_ask)
            else:
                bid += float(unit) * float(best_ask)
                ask += float(unit) * float(best_bid)
        return bid, ask

    def _projected_basket_lots(self, positions: Dict[str, int], units: Tuple[int, ...]) -> int:
        denom = sum(int(unit) * int(unit) for unit in units)
        if denom <= 0:
            return 0
        raw = sum(int(positions[product]) * int(unit) for product, unit in zip(self.SNACKPACK_PRODUCTS, units)) / denom
        return max(-self._max_basket_lots(units), min(self._max_basket_lots(units), int(round(raw))))

    def _max_basket_lots(self, units: Tuple[int, ...]) -> int:
        max_from_limits = min(
            int(self.POSITION_LIMITS[product]) // max(1, abs(int(unit)))
            for product, unit in zip(self.SNACKPACK_PRODUCTS, units)
        )
        return max(0, min(int(self.MAX_BASKET_LOTS), max_from_limits))

    def _can_add_basket(
        self,
        positions: Dict[str, int],
        units: Tuple[int, ...],
        lot_delta: int,
    ) -> bool:
        for product, unit in zip(self.SNACKPACK_PRODUCTS, units):
            limit = int(self.POSITION_LIMITS[product])
            next_position = int(positions[product]) + int(lot_delta) * int(unit)
            if next_position < -limit or next_position > limit:
                return False
        return True

    def _append_basket_quote_orders(
        self,
        *,
        result: Dict[str, List[Order]],
        units: Tuple[int, ...],
        quotes: Dict[str, Tuple[int, int, float]],
        direction: int,
        lot_size: int,
        edge_total: float,
    ) -> None:
        abs_units = sum(abs(int(unit)) for unit in units)
        if abs_units <= 0:
            return
        edge_per_unit = float(edge_total) / float(abs_units)

        for product, unit in zip(self.SNACKPACK_PRODUCTS, units):
            delta = int(direction) * int(lot_size) * int(unit)
            if delta == 0:
                continue
            best_bid, best_ask, _ = quotes[product]
            if delta > 0:
                price = int(math.floor(float(best_bid) - edge_per_unit))
                price = min(price, int(best_ask) - 1)
                result.setdefault(product, []).append(Order(product, price, delta))
            else:
                price = int(math.ceil(float(best_ask) + edge_per_unit))
                price = max(price, int(best_bid) + 1)
                result.setdefault(product, []).append(Order(product, price, delta))

    def _residual_hedge_orders(
        self,
        *,
        units: Tuple[int, ...],
        positions: Dict[str, int],
        order_depths: Dict[str, OrderDepth],
        basket_lots: int,
    ) -> Dict[str, List[Order]]:
        threshold = int(self.RESIDUAL_HEDGE_THRESHOLD)
        if threshold <= 0:
            threshold = 0
        target = {
            product: int(basket_lots) * int(unit)
            for product, unit in zip(self.SNACKPACK_PRODUCTS, units)
        }
        max_residual = max(abs(int(positions[product]) - int(target[product])) for product in self.SNACKPACK_PRODUCTS)
        if max_residual < threshold:
            return {}

        orders_by_product: Dict[str, List[Order]] = {}
        for product in self.SNACKPACK_PRODUCTS:
            order_depth = order_depths.get(product)
            if order_depth is None:
                continue
            orders = self._orders_to_target(
                product=product,
                order_depth=order_depth,
                current_position=int(positions[product]),
                target_position=int(target[product]),
                max_order_size=int(self.HEDGE_ORDER_SIZE),
            )
            if orders:
                orders_by_product[product] = orders
        return orders_by_product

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
            buy_qty = min(delta, limit - int(current_position), max_order_size)
            if buy_qty > 0:
                return [Order(product, best_ask, buy_qty)]
        elif delta < 0:
            sell_qty = min(-delta, limit + int(current_position), max_order_size)
            if sell_qty > 0:
                return [Order(product, best_bid, -sell_qty)]
        return []
