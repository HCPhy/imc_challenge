from __future__ import annotations

import math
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

    USE_FACTOR_GUARD = True
    CALIBRATION_STEPS = 300
    LOOKBACK = 600
    REFIT_INTERVAL = 50
    POWER_ITERATIONS = 24
    COMMON_EXPOSURE_LIMIT = 9999.0
    RESIDUAL_ENTRY_Z = 1.25
    RESIDUAL_TARGET_SCALE = 2.0
    RESIDUAL_DEVIATION_LIMIT = 8.0

    def __init__(self):
        self.ewm_mid: Dict[str, float] = {}
        self.ewm_count: Dict[str, int] = {}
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
        if log_vector is not None:
            self._update_history(log_vector)
            if self._factor_ready_to_fit():
                self._fit_factor()

        target_positions = self._guard_target_positions(log_vector)
        projected_positions = {
            product: int(state.position.get(product, 0))
            for product in self.PRODUCTS
        }

        for product in self.PRODUCTS:
            order_depth = state.order_depths.get(product)
            quote = quotes.get(product)
            if order_depth is None or quote is None:
                continue

            best_bid, bid_volume, best_ask, ask_volume, mid = quote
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
                    if quantity > 0 and self._guard_allows(
                        product=product,
                        delta=int(quantity),
                        positions=projected_positions,
                        target_positions=target_positions,
                    ):
                        result[product].append(Order(product, int(best_ask), int(quantity)))
                        projected_positions[product] += int(quantity)
                elif sell_edge >= float(self.TAKER_EDGE) and position > -limit:
                    quantity = min(int(self.TAKER_SIZE), limit + position, int(bid_volume))
                    if quantity > 0 and self._guard_allows(
                        product=product,
                        delta=-int(quantity),
                        positions=projected_positions,
                        target_positions=target_positions,
                    ):
                        result[product].append(Order(product, int(best_bid), -int(quantity)))
                        projected_positions[product] -= int(quantity)

            self._update_ewm(product, mid)

        return result, 0, ""

    def _reset(self) -> None:
        self.ewm_mid = {}
        self.ewm_count = {}
        self.history = []
        self.factor_mean = None
        self.factor_std = None
        self.factor_loading = None
        self.last_timestamp = None
        self.tick_count = 0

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

    def _oxygen_quotes(
        self,
        order_depths: Dict[str, OrderDepth],
    ) -> Dict[str, Tuple[int, int, int, int, float]]:
        quotes: Dict[str, Tuple[int, int, int, int, float]] = {}
        for product in self.PRODUCTS:
            quote = self._best_quote(order_depths.get(product))
            if quote is None:
                continue
            best_bid, bid_volume, best_ask, ask_volume = quote
            quotes[product] = (
                best_bid,
                bid_volume,
                best_ask,
                ask_volume,
                0.5 * (best_bid + best_ask),
            )
        return quotes

    def _log_vector(
        self,
        quotes: Dict[str, Tuple[int, int, int, int, float]],
    ) -> Optional[Tuple[float, ...]]:
        values: List[float] = []
        for product in self.PRODUCTS:
            quote = quotes.get(product)
            if quote is None:
                return None
            mid = float(quote[4])
            if mid <= 0:
                return None
            values.append(math.log(mid))
        return tuple(values)

    def _update_ewm(self, product: str, mid: float) -> None:
        alpha = 2.0 / (float(self.EWM_SPAN) + 1.0)
        current = self.ewm_mid.get(product)
        if current is None:
            self.ewm_mid[product] = float(mid)
        else:
            self.ewm_mid[product] = current + alpha * (float(mid) - current)
        self.ewm_count[product] = int(self.ewm_count.get(product, 0)) + 1

    def _update_history(self, log_vector: Tuple[float, ...]) -> None:
        self.history.append(log_vector)
        lookback = max(1, int(self.LOOKBACK))
        if len(self.history) > lookback:
            self.history = self.history[-lookback:]

    def _factor_ready_to_fit(self) -> bool:
        if not bool(self.USE_FACTOR_GUARD):
            return False
        if len(self.history) < int(self.CALIBRATION_STEPS):
            return False
        return self.factor_loading is None or self.tick_count % int(self.REFIT_INTERVAL) == 0

    def _fit_factor(self) -> None:
        window = self.history[-int(self.LOOKBACK):]
        if len(window) < int(self.CALIBRATION_STEPS):
            return

        dim = len(self.PRODUCTS)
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

    def _guard_target_positions(
        self,
        log_vector: Optional[Tuple[float, ...]],
    ) -> Optional[Dict[str, int]]:
        if (
            not bool(self.USE_FACTOR_GUARD)
            or log_vector is None
            or self.factor_mean is None
            or self.factor_std is None
            or self.factor_loading is None
        ):
            return None

        z = [
            (float(log_vector[j]) - float(self.factor_mean[j])) / float(self.factor_std[j])
            for j in range(len(self.PRODUCTS))
        ]
        loading = list(self.factor_loading)
        score = sum(z_j * load_j for z_j, load_j in zip(z, loading))
        residuals = [z_j - score * load_j for z_j, load_j in zip(z, loading)]

        if max(abs(value) for value in residuals) < float(self.RESIDUAL_ENTRY_Z):
            raw = [0.0 for _ in residuals]
        else:
            raw = [-float(self.RESIDUAL_TARGET_SCALE) * value for value in residuals]

        denom = sum(value * value for value in loading)
        exposure = sum(value * load for value, load in zip(raw, loading)) / max(denom, 1e-12)
        adjusted = [value - exposure * load for value, load in zip(raw, loading)]

        targets: Dict[str, int] = {}
        for product, value in zip(self.PRODUCTS, adjusted):
            limit = int(self.POSITION_LIMITS[product])
            target = int(round(value))
            targets[product] = max(-limit, min(limit, target))
        return targets

    def _common_exposure(self, positions: Dict[str, int]) -> float:
        if self.factor_loading is None:
            return 0.0
        return float(
            sum(
                float(positions[product]) * float(load)
                for product, load in zip(self.PRODUCTS, self.factor_loading)
            )
        )

    def _guard_allows(
        self,
        *,
        product: str,
        delta: int,
        positions: Dict[str, int],
        target_positions: Optional[Dict[str, int]],
    ) -> bool:
        if not bool(self.USE_FACTOR_GUARD) or self.factor_loading is None:
            return True

        next_positions = dict(positions)
        next_positions[product] = int(next_positions.get(product, 0)) + int(delta)

        common_limit = float(self.COMMON_EXPOSURE_LIMIT)
        if common_limit < 999.0:
            current_common = self._common_exposure(positions)
            next_common = self._common_exposure(next_positions)
            if abs(next_common) > common_limit and abs(next_common) > abs(current_common):
                return False

        residual_limit = float(self.RESIDUAL_DEVIATION_LIMIT)
        if target_positions is not None and residual_limit < 999.0:
            current_gap = int(positions[product]) - int(target_positions.get(product, 0))
            next_gap = int(next_positions[product]) - int(target_positions.get(product, 0))
            if abs(next_gap) > residual_limit and abs(next_gap) > abs(current_gap):
                return False

        return True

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
