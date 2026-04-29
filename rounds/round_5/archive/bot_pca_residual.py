import json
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

    LOOKBACK = 600
    MIN_PERIODS = 300
    FIT_INTERVAL = 50
    REBALANCE_INTERVAL = 100
    ENTRY_Z = 2.5
    EXIT_Z = 1.0
    TARGET_SCALE = 3.0
    DAY_END_TIMESTAMP = 999_900
    POWER_ITERATIONS = 24
    TRADERDATA_SCALE = 1_000_000
    TRADERDATA_VERSION = 1

    def __init__(self):
        self.history: List[Tuple[float, ...]] = []
        self.loading: Optional[Tuple[float, ...]] = None
        self.mean: Optional[Tuple[float, ...]] = None
        self.std: Optional[Tuple[float, ...]] = None
        self.tick = 0

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}
        self._load_trader_data(state.traderData)

        log_vector = self._current_log_mid_vector(state.order_depths)
        if log_vector is None:
            return result, 0, self._dump_trader_data()

        if len(self.history) >= int(self.MIN_PERIODS) and (
            self.loading is None or self.tick % int(self.FIT_INTERVAL) == 0
        ):
            self._fit_top_factor()

        targets = self._current_positions(state)
        if state.timestamp >= int(self.DAY_END_TIMESTAMP):
            targets = {product: 0 for product in self.SNACKPACK_PRODUCTS}
        elif (
            self.loading is not None
            and self.mean is not None
            and self.std is not None
            and self.tick % int(self.REBALANCE_INTERVAL) == 0
        ):
            residual_z = self._residual_z(log_vector)
            targets = self._targets_from_residuals(residual_z, targets)

        for product in self.SNACKPACK_PRODUCTS:
            order_depth = state.order_depths.get(product)
            if order_depth is None:
                continue
            orders = self._orders_to_target(
                product=product,
                order_depth=order_depth,
                current_position=int(state.position.get(product, 0)),
                target_position=int(targets.get(product, 0)),
            )
            if orders:
                result[product] = orders

        self.history.append(log_vector)
        if len(self.history) > int(self.LOOKBACK):
            self.history = self.history[-int(self.LOOKBACK):]
        self.tick += 1

        return result, 0, self._dump_trader_data()

    def _reset_state(self) -> None:
        self.history = []
        self.loading = None
        self.mean = None
        self.std = None
        self.tick = 0

    def _load_trader_data(self, trader_data: str) -> None:
        if not trader_data:
            self._reset_state()
            return

        try:
            data = json.loads(trader_data)
        except Exception:
            self._reset_state()
            return

        if int(data.get("v", 0)) != int(self.TRADERDATA_VERSION):
            self._reset_state()
            return

        dim = len(self.SNACKPACK_PRODUCTS)
        scale = float(self.TRADERDATA_SCALE)
        history = []
        for row in data.get("h", [])[-int(self.LOOKBACK):]:
            if not isinstance(row, list) or len(row) != dim:
                continue
            try:
                history.append(tuple(float(value) / scale for value in row))
            except Exception:
                continue

        self.history = history
        self.tick = int(data.get("t", len(history)))
        self.loading = self._load_float_tuple(data.get("l"), dim)
        self.mean = self._load_float_tuple(data.get("m"), dim)
        self.std = self._load_float_tuple(data.get("s"), dim)

    def _load_float_tuple(self, values, dim: int) -> Optional[Tuple[float, ...]]:
        if not isinstance(values, list) or len(values) != dim:
            return None
        try:
            out = tuple(float(value) for value in values)
        except Exception:
            return None
        if not all(math.isfinite(value) for value in out):
            return None
        return out

    def _dump_trader_data(self) -> str:
        scale = int(self.TRADERDATA_SCALE)
        data = {
            "v": int(self.TRADERDATA_VERSION),
            "t": int(self.tick),
            "h": [
                [int(round(value * scale)) for value in row]
                for row in self.history[-int(self.LOOKBACK):]
            ],
        }
        if self.loading is not None:
            data["l"] = list(self.loading)
        if self.mean is not None:
            data["m"] = list(self.mean)
        if self.std is not None:
            data["s"] = list(self.std)
        return json.dumps(data, separators=(",", ":"))

    def _current_positions(self, state: TradingState) -> Dict[str, int]:
        return {
            product: int(state.position.get(product, 0))
            for product in self.SNACKPACK_PRODUCTS
        }

    def _current_log_mid_vector(
        self,
        order_depths: Dict[str, OrderDepth],
    ) -> Optional[Tuple[float, ...]]:
        values: List[float] = []
        for product in self.SNACKPACK_PRODUCTS:
            quote = self._best_quote(order_depths.get(product))
            if quote is None:
                return None
            best_bid, best_ask = quote
            mid = 0.5 * (best_bid + best_ask)
            if mid <= 0:
                return None
            values.append(math.log(mid))
        return tuple(values)

    def _best_quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        return max(order_depth.buy_orders), min(order_depth.sell_orders)

    def _fit_top_factor(self) -> None:
        window = self.history[-int(self.LOOKBACK):]
        if len(window) < int(self.MIN_PERIODS):
            return

        dim = len(self.SNACKPACK_PRODUCTS)
        n = len(window)
        mean = [sum(row[j] for row in window) / n for j in range(dim)]
        std = []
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

        self.loading = tuple(vector)
        self.mean = tuple(mean)
        self.std = tuple(std)

    def _residual_z(self, log_vector: Tuple[float, ...]) -> Tuple[float, ...]:
        assert self.loading is not None
        assert self.mean is not None
        assert self.std is not None

        current_z = [
            (log_vector[j] - self.mean[j]) / self.std[j]
            for j in range(len(self.SNACKPACK_PRODUCTS))
        ]
        factor_score = sum(current_z[j] * self.loading[j] for j in range(len(current_z)))
        return tuple(
            current_z[j] - self.loading[j] * factor_score
            for j in range(len(current_z))
        )

    def _targets_from_residuals(
        self,
        residual_z: Tuple[float, ...],
        current_targets: Dict[str, int],
    ) -> Dict[str, int]:
        assert self.loading is not None

        raw = [
            float(current_targets.get(product, 0))
            for product in self.SNACKPACK_PRODUCTS
        ]
        for idx, score in enumerate(residual_z):
            if abs(score) >= float(self.ENTRY_Z):
                raw[idx] = -float(self.TARGET_SCALE) * score
            elif abs(score) <= float(self.EXIT_Z):
                raw[idx] = 0.0

        factor_exposure = sum(raw[idx] * self.loading[idx] for idx in range(len(raw)))
        neutral = [
            raw[idx] - self.loading[idx] * factor_exposure
            for idx in range(len(raw))
        ]

        limit = int(self.POSITION_LIMITS[self.SNACKPACK_PRODUCTS[0]])
        max_abs = max(abs(value) for value in neutral)
        if max_abs > limit:
            neutral = [value * limit / max_abs for value in neutral]

        targets = {}
        for product, value in zip(self.SNACKPACK_PRODUCTS, neutral):
            clipped = max(-limit, min(limit, int(round(value))))
            targets[product] = clipped
        return targets

    def _orders_to_target(
        self,
        *,
        product: str,
        order_depth: OrderDepth,
        current_position: int,
        target_position: int,
    ) -> List[Order]:
        quote = self._best_quote(order_depth)
        if quote is None:
            return []

        best_bid, best_ask = quote
        limit = int(self.POSITION_LIMITS[product])
        target_position = max(-limit, min(limit, int(target_position)))
        delta = target_position - int(current_position)

        if delta > 0:
            buy_qty = min(delta, limit - current_position)
            if buy_qty > 0:
                return [Order(product, best_ask, buy_qty)]
        elif delta < 0:
            sell_qty = min(-delta, limit + current_position)
            if sell_qty > 0:
                return [Order(product, best_bid, -sell_qty)]
        return []
