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

    OXYGEN_PRODUCTS = (
        "OXYGEN_SHAKE_MORNING_BREATH",
        "OXYGEN_SHAKE_EVENING_BREATH",
        "OXYGEN_SHAKE_MINT",
        "OXYGEN_SHAKE_CHOCOLATE",
        "OXYGEN_SHAKE_GARLIC",
    )

    CALIBRATION_STEPS = 300
    LOOKBACK = 900
    REFIT_INTERVAL = 50
    POWER_ITERATIONS = 24

    RESIDUAL_ENTRY_Z = 1.25
    TARGET_SCALE = 2.0
    PASSIVE_EDGE = 6.0
    ACTIVE_EDGE = 9999.0
    PASSIVE_ORDER_SIZE = 1
    ACTIVE_ORDER_SIZE = 2
    REBALANCE_THRESHOLD = 999
    REBALANCE_ORDER_SIZE = 2

    DAY_END_TIMESTAMP = 999_900
    FLATTEN_ORDER_SIZE = 10

    def __init__(self):
        self.history: List[Tuple[float, ...]] = []
        self.factor_mean: Optional[Tuple[float, ...]] = None
        self.factor_std: Optional[Tuple[float, ...]] = None
        self.factor_loading: Optional[Tuple[float, ...]] = None
        self.last_timestamp: Optional[int] = None
        self.tick_count = 0

    def run(self, state: TradingState):
        timestamp = int(state.timestamp)
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            self._reset()
        self.last_timestamp = timestamp
        self.tick_count += 1

        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}
        quotes = self._oxygen_quotes(state.order_depths)
        log_vector = self._log_vector(quotes)
        if log_vector is None:
            return result, 0, ""

        if timestamp >= int(self.DAY_END_TIMESTAMP):
            for product in self.OXYGEN_PRODUCTS:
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
            return result, 0, ""

        self._update_history(log_vector)
        if len(self.history) < int(self.CALIBRATION_STEPS):
            return result, 0, ""
        if self.factor_loading is None or self.tick_count % int(self.REFIT_INTERVAL) == 0:
            self._fit_factor()
        if self.factor_loading is None or self.factor_mean is None or self.factor_std is None:
            return result, 0, ""

        fair_by_product, residuals = self._factor_fairs_and_residuals(log_vector)
        targets = self._target_positions(residuals)
        positions = {
            product: int(state.position.get(product, 0))
            for product in self.OXYGEN_PRODUCTS
        }

        hedge_orders = self._rebalance_orders(
            targets=targets,
            positions=positions,
            order_depths=state.order_depths,
        )
        if hedge_orders:
            for product, orders in hedge_orders.items():
                if orders:
                    result[product] = orders
            return result, 0, ""

        for product in self.OXYGEN_PRODUCTS:
            order_depth = state.order_depths.get(product)
            quote = quotes.get(product)
            fair = fair_by_product.get(product)
            if order_depth is None or quote is None or fair is None:
                continue
            orders = self._residual_market_make_orders(
                product=product,
                order_depth=order_depth,
                quote=quote,
                fair=float(fair),
                current_position=int(positions[product]),
                target_position=int(targets[product]),
            )
            if orders:
                result[product] = orders

        return result, 0, ""

    def _reset(self) -> None:
        self.history = []
        self.factor_mean = None
        self.factor_std = None
        self.factor_loading = None
        self.last_timestamp = None
        self.tick_count = 0

    def _best_quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int, int, int]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
        ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))
        if bid_volume <= 0 or ask_volume <= 0:
            return None
        return int(best_bid), int(best_ask), bid_volume, ask_volume

    def _oxygen_quotes(
        self,
        order_depths: Dict[str, OrderDepth],
    ) -> Dict[str, Tuple[int, int, int, int, float]]:
        quotes: Dict[str, Tuple[int, int, int, int, float]] = {}
        for product in self.OXYGEN_PRODUCTS:
            quote = self._best_quote(order_depths.get(product))
            if quote is None:
                continue
            best_bid, best_ask, bid_volume, ask_volume = quote
            quotes[product] = (
                best_bid,
                best_ask,
                bid_volume,
                ask_volume,
                0.5 * (best_bid + best_ask),
            )
        return quotes

    def _log_vector(
        self,
        quotes: Dict[str, Tuple[int, int, int, int, float]],
    ) -> Optional[Tuple[float, ...]]:
        values: List[float] = []
        for product in self.OXYGEN_PRODUCTS:
            quote = quotes.get(product)
            if quote is None:
                return None
            mid = float(quote[4])
            if mid <= 0:
                return None
            values.append(math.log(mid))
        return tuple(values)

    def _update_history(self, log_vector: Tuple[float, ...]) -> None:
        self.history.append(log_vector)
        lookback = max(1, int(self.LOOKBACK))
        if len(self.history) > lookback:
            self.history = self.history[-lookback:]

    def _fit_factor(self) -> None:
        window = self.history[-int(self.LOOKBACK):]
        if len(window) < int(self.CALIBRATION_STEPS):
            return

        dim = len(self.OXYGEN_PRODUCTS)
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

        self.factor_mean = tuple(mean)
        self.factor_std = tuple(std)
        self.factor_loading = tuple(vector)

    def _factor_fairs_and_residuals(
        self,
        log_vector: Tuple[float, ...],
    ) -> Tuple[Dict[str, float], Tuple[float, ...]]:
        assert self.factor_mean is not None
        assert self.factor_std is not None
        assert self.factor_loading is not None

        z = [
            (float(log_vector[j]) - float(self.factor_mean[j])) / float(self.factor_std[j])
            for j in range(len(self.OXYGEN_PRODUCTS))
        ]
        loading = list(self.factor_loading)
        factor_score = sum(z_j * loading_j for z_j, loading_j in zip(z, loading))
        common = [factor_score * loading_j for loading_j in loading]
        residuals = tuple(z_j - common_j for z_j, common_j in zip(z, common))

        fairs: Dict[str, float] = {}
        for j, product in enumerate(self.OXYGEN_PRODUCTS):
            fair_log = float(self.factor_mean[j]) + float(self.factor_std[j]) * float(common[j])
            fairs[product] = math.exp(fair_log)
        return fairs, residuals

    def _target_positions(self, residuals: Tuple[float, ...]) -> Dict[str, int]:
        assert self.factor_loading is not None

        if max(abs(value) for value in residuals) < float(self.RESIDUAL_ENTRY_Z):
            adjusted = [0.0 for _ in residuals]
        else:
            raw = [-float(self.TARGET_SCALE) * float(value) for value in residuals]
            loading = list(self.factor_loading)
            denom = sum(value * value for value in loading)
            exposure = sum(value * load for value, load in zip(raw, loading)) / max(denom, 1e-12)
            adjusted = [value - exposure * load for value, load in zip(raw, loading)]

        targets: Dict[str, int] = {}
        for product, value in zip(self.OXYGEN_PRODUCTS, adjusted):
            limit = int(self.POSITION_LIMITS[product])
            target = int(round(value))
            targets[product] = max(-limit, min(limit, target))
        return targets

    def _rebalance_orders(
        self,
        *,
        targets: Dict[str, int],
        positions: Dict[str, int],
        order_depths: Dict[str, OrderDepth],
    ) -> Dict[str, List[Order]]:
        threshold = int(self.REBALANCE_THRESHOLD)
        if threshold >= 999:
            return {}
        max_deviation = max(
            abs(int(positions[product]) - int(targets[product]))
            for product in self.OXYGEN_PRODUCTS
        )
        if max_deviation < threshold:
            return {}

        out: Dict[str, List[Order]] = {}
        for product in self.OXYGEN_PRODUCTS:
            order_depth = order_depths.get(product)
            if order_depth is None:
                continue
            orders = self._orders_to_target(
                product=product,
                order_depth=order_depth,
                current_position=int(positions[product]),
                target_position=int(targets[product]),
                max_order_size=int(self.REBALANCE_ORDER_SIZE),
            )
            if orders:
                out[product] = orders
        return out

    def _residual_market_make_orders(
        self,
        *,
        product: str,
        order_depth: OrderDepth,
        quote: Tuple[int, int, int, int, float],
        fair: float,
        current_position: int,
        target_position: int,
    ) -> List[Order]:
        best_bid, best_ask, bid_volume, ask_volume, _ = quote
        limit = int(self.POSITION_LIMITS[product])
        delta = int(target_position) - int(current_position)
        if delta == 0:
            return []

        orders: List[Order] = []
        if delta > 0:
            quantity = min(delta, limit - int(current_position), int(self.ACTIVE_ORDER_SIZE), int(ask_volume))
            if quantity > 0 and float(fair) - float(best_ask) >= float(self.ACTIVE_EDGE):
                orders.append(Order(product, int(best_ask), int(quantity)))
                return orders

            quantity = min(delta, limit - int(current_position), int(self.PASSIVE_ORDER_SIZE))
            max_price = int(math.floor(float(fair) - float(self.PASSIVE_EDGE)))
            if quantity > 0 and max_price >= int(best_bid):
                price = min(int(best_ask) - 1, max(int(best_bid), max_price))
                orders.append(Order(product, int(price), int(quantity)))
        else:
            quantity = min(-delta, limit + int(current_position), int(self.ACTIVE_ORDER_SIZE), int(bid_volume))
            if quantity > 0 and float(best_bid) - float(fair) >= float(self.ACTIVE_EDGE):
                orders.append(Order(product, int(best_bid), -int(quantity)))
                return orders

            quantity = min(-delta, limit + int(current_position), int(self.PASSIVE_ORDER_SIZE))
            min_price = int(math.ceil(float(fair) + float(self.PASSIVE_EDGE)))
            if quantity > 0 and min_price <= int(best_ask):
                price = max(int(best_bid) + 1, min(int(best_ask), min_price))
                orders.append(Order(product, int(price), -int(quantity)))
        return orders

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

        best_bid, best_ask, bid_volume, ask_volume = quote
        limit = int(self.POSITION_LIMITS[product])
        target_position = max(-limit, min(limit, int(target_position)))
        delta = target_position - int(current_position)
        max_order_size = max(1, int(max_order_size))

        if delta > 0:
            quantity = min(delta, limit - int(current_position), max_order_size, int(ask_volume))
            if quantity > 0:
                return [Order(product, int(best_ask), int(quantity))]
        elif delta < 0:
            quantity = min(-delta, limit + int(current_position), max_order_size, int(bid_volume))
            if quantity > 0:
                return [Order(product, int(best_bid), -int(quantity))]
        return []
