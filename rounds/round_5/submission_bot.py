from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState
# Shared helpers from best_moves/portfolio_base.py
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


POSITION_LIMITS = {product: 10 for product in ROUND5_PRODUCTS}


class NoTradePortfolioTrader:
    POSITION_LIMITS = POSITION_LIMITS
    PRODUCTS: Tuple[str, ...] = ()

    def run(self, state: TradingState):
        return {product: [] for product in state.order_depths}, 0, ""


class PortfolioEwmResidualTrader:
    POSITION_LIMITS = POSITION_LIMITS
    PRODUCTS: Tuple[str, ...] = ()

    EWM_SPAN = 300
    EWM_WARMUP = 20
    TAKER_EDGE = 200.0
    TAKER_SIZE = 2
    MAX_SPREAD: Optional[int] = None

    MICRO_SPREAD: Optional[int] = None
    MICRO_EDGE = 25.0
    MICRO_SIZE = 1
    MICRO_SIDE = "both"

    HOLD_TICKS = 0
    TICK_SIZE = 100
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
        self.entry_timestamp: Dict[str, int] = {}
        self.last_timestamp: Optional[int] = None
        self.tick_count = 0

    def run(self, state: TradingState):
        timestamp = int(state.timestamp)
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            self._reset()
        self.last_timestamp = timestamp
        self.tick_count += 1

        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}
        quotes = self._quotes(state.order_depths)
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
            position = int(projected_positions.get(product, state.position.get(product, 0)))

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
                    projected_positions[product] = 0
                self._update_ewm(product, mid)
                continue

            if position != 0 and self._held_long_enough(product, timestamp):
                orders = self._orders_to_target(
                    product=product,
                    order_depth=order_depth,
                    current_position=position,
                    target_position=0,
                    max_order_size=int(self.FLATTEN_ORDER_SIZE),
                )
                if orders:
                    result[product].extend(orders)
                    projected_positions[product] = 0
                    position = 0
                    self.entry_timestamp.pop(product, None)

            reference = self.ewm_mid.get(product)
            if (
                reference is not None
                and int(self.ewm_count.get(product, 0)) >= int(self.EWM_WARMUP)
                and self._spread_allowed(best_bid, best_ask)
            ):
                limit = int(self.POSITION_LIMITS[product])
                spread = int(best_ask) - int(best_bid)
                buy_edge = float(reference) - float(best_ask)
                sell_edge = float(best_bid) - float(reference)
                primary_buy = buy_edge >= float(self.TAKER_EDGE)
                primary_sell = sell_edge >= float(self.TAKER_EDGE)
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

                if (primary_buy or micro_buy) and position < limit:
                    order_size = int(self.TAKER_SIZE) if primary_buy else int(self.MICRO_SIZE)
                    quantity = min(order_size, limit - position, int(ask_volume))
                    if quantity > 0 and self._guard_allows(
                        product=product,
                        delta=int(quantity),
                        positions=projected_positions,
                        target_positions=target_positions,
                    ):
                        result[product].append(Order(product, int(best_ask), int(quantity)))
                        projected_positions[product] = position + int(quantity)
                        self.entry_timestamp.setdefault(product, timestamp)
                elif (primary_sell or micro_sell) and position > -limit:
                    order_size = int(self.TAKER_SIZE) if primary_sell else int(self.MICRO_SIZE)
                    quantity = min(order_size, limit + position, int(bid_volume))
                    if quantity > 0 and self._guard_allows(
                        product=product,
                        delta=-int(quantity),
                        positions=projected_positions,
                        target_positions=target_positions,
                    ):
                        result[product].append(Order(product, int(best_bid), -int(quantity)))
                        projected_positions[product] = position - int(quantity)
                        self.entry_timestamp.setdefault(product, timestamp)

            if projected_positions.get(product, 0) == 0:
                self.entry_timestamp.pop(product, None)
            self._update_ewm(product, mid)

        return result, 0, ""

    def _reset(self) -> None:
        self.ewm_mid = {}
        self.ewm_count = {}
        self.history = []
        self.factor_mean = None
        self.factor_std = None
        self.factor_loading = None
        self.entry_timestamp = {}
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

    def _quotes(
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

    def _spread_allowed(self, best_bid: int, best_ask: int) -> bool:
        if self.MAX_SPREAD is None:
            return True
        return int(best_ask) - int(best_bid) <= int(self.MAX_SPREAD)

    def _held_long_enough(self, product: str, timestamp: int) -> bool:
        if int(self.HOLD_TICKS) <= 0:
            return False
        entry_timestamp = self.entry_timestamp.get(product)
        if entry_timestamp is None:
            return False
        hold_time = int(self.HOLD_TICKS) * int(self.TICK_SIZE)
        return int(timestamp) - int(entry_timestamp) >= hold_time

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


class PortfolioBasketTrader:
    POSITION_LIMITS = POSITION_LIMITS
    PRODUCTS: Tuple[str, ...] = ()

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
        quotes = self._quotes(state.order_depths)
        log_vector = self._log_vector(quotes)
        if log_vector is None:
            return result, 0, ""

        if int(state.timestamp) >= int(self.DAY_END_TIMESTAMP):
            for product in self.PRODUCTS:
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
        positions = {product: int(state.position.get(product, 0)) for product in self.PRODUCTS}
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

    def _best_quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        return max(order_depth.buy_orders), min(order_depth.sell_orders)

    def _quotes(
        self,
        order_depths: Dict[str, OrderDepth],
    ) -> Dict[str, Tuple[int, int, float]]:
        quotes: Dict[str, Tuple[int, int, float]] = {}
        for product in self.PRODUCTS:
            quote = self._best_quote(order_depths.get(product))
            if quote is None:
                continue
            best_bid, best_ask = quote
            quotes[product] = (best_bid, best_ask, 0.5 * (best_bid + best_ask))
        return quotes

    def _log_vector(
        self,
        quotes: Dict[str, Tuple[int, int, float]],
    ) -> Optional[Tuple[float, ...]]:
        values: List[float] = []
        for product in self.PRODUCTS:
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
        for product in self.PRODUCTS:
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
        if len(quotes) != len(self.PRODUCTS):
            return False
        for product in self.PRODUCTS:
            if product not in self.ewm_mid:
                return False
            if int(self.ewm_count.get(product, 0)) < int(self.EWM_WARMUP):
                return False
        return True

    def _is_tight_market(self, quotes: Dict[str, Tuple[int, int, float]]) -> bool:
        if len(quotes) != len(self.PRODUCTS):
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
        for product in self.PRODUCTS:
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
        return sum(float(unit) * float(quotes[product][2]) for product, unit in zip(self.PRODUCTS, units))

    def _synthetic_bid_ask(
        self,
        units: Tuple[int, ...],
        quotes: Dict[str, Tuple[int, int, float]],
    ) -> Tuple[float, float]:
        bid = 0.0
        ask = 0.0
        for product, unit in zip(self.PRODUCTS, units):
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
        raw = sum(int(positions[product]) * int(unit) for product, unit in zip(self.PRODUCTS, units)) / denom
        return max(-self._max_basket_lots(units), min(self._max_basket_lots(units), int(round(raw))))

    def _max_basket_lots(self, units: Tuple[int, ...]) -> int:
        max_from_limits = min(
            int(self.POSITION_LIMITS[product]) // max(1, abs(int(unit)))
            for product, unit in zip(self.PRODUCTS, units)
        )
        return max(0, min(int(self.MAX_BASKET_LOTS), max_from_limits))

    def _can_add_basket(
        self,
        positions: Dict[str, int],
        units: Tuple[int, ...],
        lot_delta: int,
    ) -> bool:
        for product, unit in zip(self.PRODUCTS, units):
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

        for product, unit in zip(self.PRODUCTS, units):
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
        threshold = max(0, int(self.RESIDUAL_HEDGE_THRESHOLD))
        target = {
            product: int(basket_lots) * int(unit)
            for product, unit in zip(self.PRODUCTS, units)
        }
        max_residual = max(abs(int(positions[product]) - int(target[product])) for product in self.PRODUCTS)
        if max_residual < threshold:
            return {}

        orders_by_product: Dict[str, List[Order]] = {}
        for product in self.PRODUCTS:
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


# UVVisors.py
class _UVVisorsTrader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "UV_VISOR_YELLOW",
        "UV_VISOR_AMBER",
        "UV_VISOR_ORANGE",
        "UV_VISOR_RED",
        "UV_VISOR_MAGENTA",
    )

    USE_FACTOR_GUARD = True
    CALIBRATION_STEPS = 400
    LOOKBACK = 800
    REFIT_INTERVAL = 50
    POWER_ITERATIONS = 24

    PC_ENTRY_Z = 1.15
    PC_TARGET_SCALE = 3.0
    PC_ORDER_SIZE = 2
    PC_MIN_TARGET_GAP = 1
    PC_MAX_SPREAD: Optional[int] = 22
    PC_CROSS_SPREAD = False

    THIN_SPREAD_BUY = True
    THIN_SPREAD_MAX = 9
    THIN_CHEAP_ASK_EDGE = 0.0
    THIN_BUY_SIZE = 2

    EWM_SPAN = 300
    EWM_WARMUP = 20
    TAKER_EDGE = 999999.0
    FLATTEN_ORDER_SIZE = 10
    DAY_END_TIMESTAMP = 999_900

    def run(self, state: TradingState):
        timestamp = int(state.timestamp)
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            self._reset()
        self.last_timestamp = timestamp
        self.tick_count += 1

        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}
        quotes = self._quotes(state.order_depths)
        log_vector = self._log_vector(quotes)
        if log_vector is not None:
            self._update_history(log_vector)
            if self._factor_ready_to_fit():
                self._fit_factor()

        target_positions = self._pc_mean_reversion_targets(log_vector)
        projected_positions = {
            product: int(state.position.get(product, 0))
            for product in self.PRODUCTS
        }

        for product in self.PRODUCTS:
            order_depth = state.order_depths.get(product)
            quote = quotes.get(product)
            if order_depth is None or quote is None:
                continue

            best_bid, _, best_ask, _, mid = quote
            current_position = int(projected_positions.get(product, state.position.get(product, 0)))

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
                    projected_positions[product] = current_position + sum(int(order.quantity) for order in orders)
                self._update_ewm(product, mid)
                continue

            if target_positions is None or not self._pc_spread_allowed(best_bid, best_ask):
                self._append_thin_spread_buy(
                    result=result,
                    product=product,
                    current_position=current_position,
                    projected_positions=projected_positions,
                    best_bid=best_bid,
                    best_ask=best_ask,
                    target_position=None,
                )
                self._update_ewm(product, mid)
                continue

            target_position = int(target_positions.get(product, current_position))
            if abs(target_position - current_position) < int(self.PC_MIN_TARGET_GAP):
                self._update_ewm(product, mid)
                continue

            orders = self._pc_orders_to_target(
                product=product,
                order_depth=order_depth,
                current_position=current_position,
                target_position=target_position,
                max_order_size=int(self.PC_ORDER_SIZE),
            )
            if orders:
                delta = sum(int(order.quantity) for order in orders)
                next_position = current_position + delta
                if abs(next_position - target_position) < abs(current_position - target_position):
                    result[product].extend(orders)
                    projected_positions[product] = next_position

            self._append_thin_spread_buy(
                result=result,
                product=product,
                current_position=int(projected_positions.get(product, current_position)),
                projected_positions=projected_positions,
                best_bid=best_bid,
                best_ask=best_ask,
                target_position=target_position,
            )
            self._update_ewm(product, mid)

        return result, 0, ""

    def _pc_mean_reversion_targets(
        self,
        log_vector: Optional[tuple[float, ...]],
    ) -> Optional[Dict[str, int]]:
        if (
            log_vector is None
            or self.factor_mean is None
            or self.factor_std is None
            or self.factor_loading is None
        ):
            return None

        z = [
            (float(log_vector[idx]) - float(self.factor_mean[idx])) / float(self.factor_std[idx])
            for idx in range(len(self.PRODUCTS))
        ]
        loading = list(self.factor_loading)
        score = sum(value * load for value, load in zip(z, loading))

        if abs(score) < float(self.PC_ENTRY_Z):
            raw_targets = [0.0 for _ in loading]
        else:
            raw_targets = [-float(self.PC_TARGET_SCALE) * score * load for load in loading]

        targets: Dict[str, int] = {}
        for product, raw_target in zip(self.PRODUCTS, raw_targets):
            limit = int(self.POSITION_LIMITS[product])
            target = int(round(raw_target))
            targets[product] = max(-limit, min(limit, target))
        return targets

    def _pc_spread_allowed(self, best_bid: int, best_ask: int) -> bool:
        if self.PC_MAX_SPREAD is None:
            return True
        return int(best_ask) - int(best_bid) <= int(self.PC_MAX_SPREAD)

    def _append_thin_spread_buy(
        self,
        *,
        result: Dict[str, List[Order]],
        product: str,
        current_position: int,
        projected_positions: Dict[str, int],
        best_bid: int,
        best_ask: int,
        target_position: Optional[int] = None,
    ) -> None:
        if not bool(self.THIN_SPREAD_BUY):
            return
        if int(best_ask) - int(best_bid) > int(self.THIN_SPREAD_MAX):
            return

        reference = self.ewm_mid.get(product)
        if reference is None or int(self.ewm_count.get(product, 0)) < int(self.EWM_WARMUP):
            return
        if float(reference) - float(best_ask) < float(self.THIN_CHEAP_ASK_EDGE):
            return

        limit = int(self.POSITION_LIMITS[product])
        current_position = int(current_position)
        if target_position is not None and int(target_position) < current_position:
            return
        if current_position >= limit:
            return
        quantity = min(int(self.THIN_BUY_SIZE), limit - current_position)
        if quantity <= 0:
            return

        result[product].append(Order(product, int(best_bid), int(quantity)))
        projected_positions[product] = current_position + int(quantity)

    def _pc_orders_to_target(
        self,
        *,
        product: str,
        order_depth,
        current_position: int,
        target_position: int,
        max_order_size: int,
    ) -> List[Order]:
        quote = self._best_quote(order_depth)
        if quote is None:
            return []

        best_bid, _, best_ask, _ = quote
        limit = int(self.POSITION_LIMITS[product])
        target_position = max(-limit, min(limit, int(target_position)))
        delta = target_position - int(current_position)
        max_order_size = max(1, int(max_order_size))

        if delta > 0:
            quantity = min(delta, limit - int(current_position), max_order_size)
            if quantity > 0:
                price = int(best_ask) if bool(self.PC_CROSS_SPREAD) else int(best_bid)
                return [Order(product, price, int(quantity))]
        elif delta < 0:
            quantity = min(-delta, limit + int(current_position), max_order_size)
            if quantity > 0:
                price = int(best_bid) if bool(self.PC_CROSS_SPREAD) else int(best_ask)
                return [Order(product, price, -int(quantity))]
        return []


class _UVFamilyPremiumTrader:
    POSITION_LIMITS = POSITION_LIMITS

    UV_PRODUCTS = (
        "UV_VISOR_YELLOW",
        "UV_VISOR_AMBER",
        "UV_VISOR_ORANGE",
        "UV_VISOR_RED",
        "UV_VISOR_MAGENTA",
    )

    ENTRY_Z = 1.7
    EXIT_Z = 0.0
    TARGET_POSITION = 10
    DAY_END_TIMESTAMP = 999_900
    FLATTEN_ORDER_SIZE = 10

    # Leave-one-out premium stats fit only on Round 5 train days 2 and 3.
    PREMIUM_CENTER = {
        "UV_VISOR_YELLOW": 1042.0806,
        "UV_VISOR_AMBER": -2301.1239625,
        "UV_VISOR_ORANGE": -50.48430625,
        "UV_VISOR_RED": 543.64894375,
        "UV_VISOR_MAGENTA": 765.878725,
    }

    PREMIUM_SCALE = {
        "UV_VISOR_YELLOW": 642.1285231247231 * 1.15,
        "UV_VISOR_AMBER": 1135.4802404361203 * 1.15,
        "UV_VISOR_ORANGE": 487.4823058821365 * 1.15,
        "UV_VISOR_RED": 388.9204329512805 * 1.15,
        "UV_VISOR_MAGENTA": 649.3152381151118 * 1.15,
    }

    def run(self, state: TradingState):
        if int(state.timestamp) >= int(self.DAY_END_TIMESTAMP):
            return self._flatten_orders(state), 0, ""

        result: Dict[str, List[Order]] = {}
        mids: Dict[str, float] = {}
        for product in self.UV_PRODUCTS:
            order_depth = state.order_depths.get(product)
            best_bid, best_ask = self._best_bid_ask(order_depth)
            if best_bid is None or best_ask is None:
                return result, 0, ""
            mids[product] = 0.5 * (best_bid + best_ask)

        for product in self.UV_PRODUCTS:
            order_depth = state.order_depths.get(product)
            current_position = int(state.position.get(product, 0))
            target_position = self._target_position(product, current_position, mids)
            orders = self._orders_to_target(product, order_depth, current_position, target_position)
            if orders:
                result[product] = orders

        return result, 0, ""

    def _target_position(self, product: str, current_position: int, mids: Dict[str, float]) -> int:
        family_mid = sum(mids[other] for other in self.UV_PRODUCTS if other != product) / 4.0
        premium = float(mids[product]) - family_mid
        scale = float(self.PREMIUM_SCALE[product])
        if scale <= 0:
            return int(current_position)

        z = (premium - float(self.PREMIUM_CENTER[product])) / scale
        target_position = int(current_position)
        if z >= float(self.ENTRY_Z):
            target_position = -int(self.TARGET_POSITION)
        elif z <= -float(self.ENTRY_Z):
            target_position = int(self.TARGET_POSITION)
        elif current_position > 0 and z >= -float(self.EXIT_Z):
            target_position = 0
        elif current_position < 0 and z <= float(self.EXIT_Z):
            target_position = 0

        limit = int(self.POSITION_LIMITS[product])
        return max(-limit, min(limit, target_position))

    def _flatten_orders(self, state: TradingState) -> Dict[str, List[Order]]:
        result: Dict[str, List[Order]] = {}
        for product in self.UV_PRODUCTS:
            order_depth = state.order_depths.get(product)
            current_position = int(state.position.get(product, 0))
            if current_position == 0:
                continue
            orders = self._orders_to_target(
                product,
                order_depth,
                current_position,
                target_position=0,
                max_order_size=int(self.FLATTEN_ORDER_SIZE),
            )
            if orders:
                result[product] = orders
        return result

    def _orders_to_target(
        self,
        product: str,
        order_depth: Optional[OrderDepth],
        current_position: int,
        target_position: int,
        max_order_size: Optional[int] = None,
    ) -> List[Order]:
        if order_depth is None:
            return []
        best_bid, best_ask = self._best_bid_ask(order_depth)
        if best_bid is None or best_ask is None:
            return []

        limit = int(self.POSITION_LIMITS[product])
        target_position = max(-limit, min(limit, int(target_position)))
        delta = target_position - int(current_position)
        max_size = int(max_order_size) if max_order_size is not None else int(self.TARGET_POSITION)
        max_size = max(1, max_size)

        if delta > 0:
            visible_ask_qty = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))
            quantity = min(delta, limit - int(current_position), max_size, visible_ask_qty)
            if quantity > 0:
                return [Order(product, int(best_ask), int(quantity))]
        elif delta < 0:
            visible_bid_qty = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
            quantity = min(-delta, limit + int(current_position), max_size, visible_bid_qty)
            if quantity > 0:
                return [Order(product, int(best_bid), -int(quantity))]
        return []

    def _best_bid_ask(self, order_depth: Optional[OrderDepth]) -> Tuple[Optional[int], Optional[int]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None, None
        return max(order_depth.buy_orders), min(order_depth.sell_orders)


# Galaxy lead-lag strategy from galaxy_bot-xiaoyong.py, adapted to keep
# history on the child instance because the submission combiner discards child traderData.
class _GalaxyLeadLagTrader:
    POSITION_LIMITS = POSITION_LIMITS

    GALAXY_PRODUCTS: Tuple[str, ...] = (
        "GALAXY_SOUNDS_DARK_MATTER",
        "GALAXY_SOUNDS_BLACK_HOLES",
        "GALAXY_SOUNDS_PLANETARY_RINGS",
        "GALAXY_SOUNDS_SOLAR_WINDS",
        "GALAXY_SOUNDS_SOLAR_FLAMES",
    )

    LEAD_LAG_SIGNALS = (
        ("GALAXY_SOUNDS_SOLAR_WINDS", "GALAXY_SOUNDS_DARK_MATTER", 1, -1.0, 1.0),
        ("GALAXY_SOUNDS_SOLAR_FLAMES", "GALAXY_SOUNDS_PLANETARY_RINGS", 3, -1.0, 1.0),
        ("GALAXY_SOUNDS_BLACK_HOLES", "GALAXY_SOUNDS_SOLAR_FLAMES", 4, 1.0, 1.0),
        ("GALAXY_SOUNDS_SOLAR_FLAMES", "GALAXY_SOUNDS_SOLAR_WINDS", 10, -1.0, 1.0),
        ("GALAXY_SOUNDS_BLACK_HOLES", "GALAXY_SOUNDS_SOLAR_WINDS", 2, -1.0, 1.0),
    )

    ACTIVE_LIMIT = 10
    MIN_EDGE_TO_TRADE = 9.0
    SPREAD_EDGE_FRACTION = 0.75
    EDGE_BUFFER = 0.0
    MM_SIZE = 3
    MM_ALPHA_THRESHOLD_FRACTION = 0.5

    def __init__(self):
        self.max_lookback = max(signal[2] for signal in self.LEAD_LAG_SIGNALS)
        self.history_length = self.max_lookback + 2
        self.mids: Dict[str, List[float]] = {
            product: []
            for product in self.GALAXY_PRODUCTS
        }
        self.last_timestamp: Optional[int] = None

    def run(self, state: TradingState):
        timestamp = int(state.timestamp)
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            self._reset()
        self.last_timestamp = timestamp

        for product in self.GALAXY_PRODUCTS:
            quote = self._quote(state.order_depths.get(product))
            if quote is None:
                continue
            _, _, mid = quote
            history = self.mids.setdefault(product, [])
            history.append(float(mid))
            if len(history) > self.history_length:
                del history[: len(history) - self.history_length]

        alphas = self._lead_lag_alphas()
        result: Dict[str, List[Order]] = {}
        for product, alpha in alphas.items():
            order_depth = state.order_depths.get(product)
            quote = self._quote(order_depth)
            if quote is None:
                continue

            best_bid, best_ask, _ = quote
            spread = max(0.0, float(best_ask - best_bid))
            threshold = max(
                float(self.MIN_EDGE_TO_TRADE),
                float(self.SPREAD_EDGE_FRACTION) * spread + float(self.EDGE_BUFFER),
            )
            desired = self._desired_position(product, alpha, threshold)
            position = int(state.position.get(product, 0))
            quantity = int(desired - position)
            if quantity != 0:
                price = int(best_bid if quantity > 0 else best_ask)
                result[product] = [Order(product, price, quantity)]
                continue

            mm_orders = self._market_making_orders(
                product=product,
                best_bid=best_bid,
                best_ask=best_ask,
                position=position,
                alpha=alpha,
                threshold=threshold,
            )
            if mm_orders:
                result[product] = mm_orders

        return result, 0, ""

    def _reset(self) -> None:
        self.mids = {
            product: []
            for product in self.GALAXY_PRODUCTS
        }
        self.last_timestamp = None

    def _lead_lag_alphas(self) -> Dict[str, float]:
        alphas = {product: 0.0 for product in self.GALAXY_PRODUCTS}
        for leader, target, lookback, direction, weight in self.LEAD_LAG_SIGNALS:
            history = self.mids.get(leader, [])
            if len(history) <= int(lookback):
                continue
            leader_change = float(history[-1]) - float(history[-int(lookback) - 1])
            normalized_change = leader_change / math.sqrt(max(1, int(lookback)))
            alphas[target] += float(weight) * float(direction) * normalized_change
        return alphas

    def _desired_position(self, product: str, alpha: float, threshold: float) -> int:
        active_limit = min(
            int(self.ACTIVE_LIMIT),
            int(self.POSITION_LIMITS[product]),
        )
        if float(alpha) > float(threshold):
            return active_limit
        if float(alpha) < -float(threshold):
            return -active_limit
        return 0

    def _market_making_orders(
        self,
        *,
        product: str,
        best_bid: int,
        best_ask: int,
        position: int,
        alpha: float,
        threshold: float,
    ) -> List[Order]:
        if abs(float(alpha)) > float(self.MM_ALPHA_THRESHOLD_FRACTION) * float(threshold):
            return []

        limit = int(self.POSITION_LIMITS[product])
        size = max(1, int(self.MM_SIZE))
        buy_quantity = min(size, limit - int(position))
        sell_quantity = min(size, limit + int(position))

        orders: List[Order] = []
        if buy_quantity > 0:
            orders.append(Order(product, int(best_bid), int(buy_quantity)))
        if sell_quantity > 0:
            orders.append(Order(product, int(best_ask), -int(sell_quantity)))
        return orders

    def _quote(
        self,
        order_depth: Optional[OrderDepth],
    ) -> Optional[Tuple[int, int, float]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        return int(best_bid), int(best_ask), 0.5 * (best_bid + best_ask)


# SleepPods.py
class _SleepPodsTrader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "SLEEP_POD_SUEDE",
        "SLEEP_POD_LAMB_WOOL",
        "SLEEP_POD_POLYESTER",
        "SLEEP_POD_NYLON",
        "SLEEP_POD_COTTON",
    )

    EWM_SPAN = 300
    TAKER_EDGE = 200.0
    TAKER_SIZE = 5
    RESIDUAL_ENTRY_Z = 1.25
    RESIDUAL_TARGET_SCALE = 2.0
    RESIDUAL_DEVIATION_LIMIT = 8.0

    SLOW_ENTRY_Z = 1.6
    SLOW_TARGET_POSITION = 10
    SLOW_CENTER = {
        "SLEEP_POD_SUEDE": 479.78821875,
        "SLEEP_POD_LAMB_WOOL": -88.2786875,
        "SLEEP_POD_POLYESTER": 828.56465625,
        "SLEEP_POD_NYLON": -1656.78003125,
        "SLEEP_POD_COTTON": 436.70584375,
    }
    SLOW_SCALE = {
        "SLEEP_POD_SUEDE": 674.5247064463205,
        "SLEEP_POD_LAMB_WOOL": 666.9839531196311,
        "SLEEP_POD_POLYESTER": 568.5091562641396,
        "SLEEP_POD_NYLON": 618.2493431440164,
        "SLEEP_POD_COTTON": 330.07110069565556,
    }

    def __init__(self):
        super().__init__()
        self.slow_targets = {}

    def run(self, state: TradingState):
        self.slow_targets = self._slow_family_targets(state.order_depths)
        return super().run(state)

    def _guard_allows(
        self,
        *,
        product: str,
        delta: int,
        positions: Dict[str, int],
        target_positions: Optional[Dict[str, int]],
    ) -> bool:
        if not super()._guard_allows(
            product=product,
            delta=delta,
            positions=positions,
            target_positions=target_positions,
        ):
            return False

        target = self.slow_targets.get(product)
        if target is None:
            return True

        current_position = int(positions.get(product, 0))
        if target == current_position:
            return True

        next_position = current_position + int(delta)
        return abs(next_position - target) <= abs(current_position - target)

    def _slow_family_targets(
        self,
        order_depths: Dict[str, OrderDepth],
    ) -> Dict[str, int]:
        quotes = self._quotes(order_depths)
        if len(quotes) != len(self.PRODUCTS):
            return {}

        mids = {product: float(quote[4]) for product, quote in quotes.items()}
        targets: Dict[str, int] = {}
        for product in self.PRODUCTS:
            other_mids = [
                mid
                for other_product, mid in mids.items()
                if other_product != product
            ]
            if len(other_mids) != len(self.PRODUCTS) - 1:
                continue
            family_mid = sum(other_mids) / len(other_mids)
            premium = mids[product] - family_mid
            z_score = (premium - self.SLOW_CENTER[product]) / self.SLOW_SCALE[product]
            if z_score >= float(self.SLOW_ENTRY_Z):
                targets[product] = -int(self.SLOW_TARGET_POSITION)
            elif z_score <= -float(self.SLOW_ENTRY_Z):
                targets[product] = int(self.SLOW_TARGET_POSITION)
        return targets


# Microchips.py
class _MicrochipsTrader:
    POSITION_LIMITS = POSITION_LIMITS
    PRODUCTS: Tuple[str, ...] = (
        "MICROCHIP_CIRCLE",
        "MICROCHIP_OVAL",
        "MICROCHIP_SQUARE",
        "MICROCHIP_RECTANGLE",
        "MICROCHIP_TRIANGLE",
    )

    EWM_SPAN = 300
    EWM_WARMUP = 20
    THIN_SPREAD_MAX = 8
    RICH_BID_EDGE = 5.0
    SELL_SIZE = 2
    FLATTEN_ORDER_SIZE = 2
    DAY_END_TIMESTAMP = 999_500

    def __init__(self):
        self.ewm_mid: Dict[str, float] = {}
        self.ewm_count: Dict[str, int] = {}
        self.last_timestamp: Optional[int] = None

    def run(self, state: TradingState):
        timestamp = int(state.timestamp)
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            self.ewm_mid = {}
            self.ewm_count = {}
        self.last_timestamp = timestamp

        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}

        for product in self.PRODUCTS:
            quote = self._best_quote(state.order_depths.get(product))
            if quote is None:
                continue

            best_bid, best_ask = quote
            mid = 0.5 * (best_bid + best_ask)
            position = int(state.position.get(product, 0))

            if timestamp >= int(self.DAY_END_TIMESTAMP):
                order = self._flatten_order(product, best_bid, best_ask, position)
                if order is not None:
                    result[product].append(order)
                self._update_ewm(product, mid)
                continue

            reference = self.ewm_mid.get(product)
            ready = reference is not None and int(self.ewm_count.get(product, 0)) >= int(self.EWM_WARMUP)
            spread = int(best_ask) - int(best_bid)
            sell_edge = float(best_bid) - float(reference) if reference is not None else 0.0

            if (
                ready
                and spread <= int(self.THIN_SPREAD_MAX)
                and sell_edge >= float(self.RICH_BID_EDGE)
                and position > -int(self.POSITION_LIMITS[product])
            ):
                quantity = min(
                    int(self.SELL_SIZE),
                    int(self.POSITION_LIMITS[product]) + position,
                )
                if quantity > 0:
                    result[product].append(Order(product, int(best_ask), -int(quantity)))

            self._update_ewm(product, mid)

        return result, 0, ""

    def _best_quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        return int(max(order_depth.buy_orders)), int(min(order_depth.sell_orders))

    def _flatten_order(
        self,
        product: str,
        best_bid: int,
        best_ask: int,
        position: int,
    ) -> Optional[Order]:
        quantity = min(abs(int(position)), int(self.FLATTEN_ORDER_SIZE))
        if quantity <= 0:
            return None
        if position > 0:
            return Order(product, int(best_bid), -int(quantity))
        return Order(product, int(best_ask), int(quantity))

    def _update_ewm(self, product: str, mid: float) -> None:
        alpha = 2.0 / (float(self.EWM_SPAN) + 1.0)
        current = self.ewm_mid.get(product)
        if current is None:
            self.ewm_mid[product] = float(mid)
        else:
            self.ewm_mid[product] = current + alpha * (float(mid) - current)
        self.ewm_count[product] = int(self.ewm_count.get(product, 0)) + 1


class _MicrochipPairTrader:
    POSITION_LIMITS = POSITION_LIMITS
    MICROCHIP_PRODUCTS: Tuple[str, ...] = (
        "MICROCHIP_CIRCLE",
        "MICROCHIP_OVAL",
        "MICROCHIP_RECTANGLE",
        "MICROCHIP_SQUARE",
        "MICROCHIP_TRIANGLE",
    )

    PAIR_SPREADS = (
        ("OVAL_RECTANGLE", (("MICROCHIP_OVAL", 1.0), ("MICROCHIP_RECTANGLE", -1.0))),
        ("RECTANGLE_SQUARE_INV", (("MICROCHIP_RECTANGLE", 1.0), ("MICROCHIP_SQUARE", 1.0))),
        ("RECTANGLE_TRIANGLE", (("MICROCHIP_RECTANGLE", 1.0), ("MICROCHIP_TRIANGLE", -1.0))),
        ("SQUARE_TRIANGLE_INV", (("MICROCHIP_SQUARE", 1.0), ("MICROCHIP_TRIANGLE", 1.0))),
    )

    WINDOW = 600
    MIN_OBSERVATIONS = 40
    ENTRY_Z = 2.6
    EXIT_Z = 0.6
    PAIR_UNIT = 10
    MIN_SPREAD_STD = 6.0

    def __init__(self):
        self.mids: Dict[str, List[float]] = {
            product: []
            for product in self.MICROCHIP_PRODUCTS
        }
        self.target: Dict[str, int] = {
            product: 0
            for product in self.MICROCHIP_PRODUCTS
        }
        self.last_timestamp: Optional[int] = None

    def run(self, state: TradingState):
        timestamp = int(state.timestamp)
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            self._reset()
        self.last_timestamp = timestamp

        quotes: Dict[str, Tuple[int, int, float]] = {}
        for product in self.MICROCHIP_PRODUCTS:
            quote = self._quote(state.order_depths.get(product))
            if quote is None:
                continue

            quotes[product] = quote
            history = self.mids.setdefault(product, [])
            history.append(float(quote[2]))
            if len(history) > int(self.WINDOW) + 1:
                del history[: len(history) - int(self.WINDOW) - 1]

        target = self._target_from_spreads(self.target)
        result: Dict[str, List[Order]] = {}

        for product in self.MICROCHIP_PRODUCTS:
            quote = quotes.get(product)
            if quote is None:
                continue

            position = int(state.position.get(product, 0))
            quantity = int(target.get(product, 0)) - position
            if quantity == 0:
                continue

            best_bid, best_ask, _ = quote
            price = best_bid if quantity > 0 else best_ask
            result[product] = [Order(product, int(price), int(quantity))]

        self.target = target
        return result, 0, ""

    def _reset(self) -> None:
        self.mids = {
            product: []
            for product in self.MICROCHIP_PRODUCTS
        }
        self.target = {
            product: 0
            for product in self.MICROCHIP_PRODUCTS
        }
        self.last_timestamp = None

    def _target_from_spreads(self, previous_target: Dict[str, int]) -> Dict[str, int]:
        best_signal: Optional[Tuple[float, Tuple[Tuple[str, float], ...], str]] = None

        for name, legs in self.PAIR_SPREADS:
            spread_history = self._spread_history(legs)
            if len(spread_history) < int(self.MIN_OBSERVATIONS):
                continue

            current = spread_history[-1]
            sample = spread_history[:-1]
            if len(sample) < int(self.MIN_OBSERVATIONS) - 1:
                sample = spread_history

            mean = sum(sample) / len(sample)
            variance = sum((value - mean) * (value - mean) for value in sample) / max(1, len(sample) - 1)
            std = math.sqrt(variance)
            if std < float(self.MIN_SPREAD_STD):
                continue

            z_score = (current - mean) / std
            if best_signal is None or abs(z_score) > abs(best_signal[0]):
                best_signal = (z_score, legs, name)

        flat_target = {product: 0 for product in self.MICROCHIP_PRODUCTS}
        if best_signal is None:
            return flat_target

        z_score, legs, _ = best_signal
        if abs(z_score) >= float(self.ENTRY_Z):
            side = -1 if z_score > 0 else 1
            target = dict(flat_target)
            for product, weight in legs:
                raw_target = int(round(side * float(weight) * int(self.PAIR_UNIT)))
                limit = int(self.POSITION_LIMITS[product])
                target[product] = max(-limit, min(limit, raw_target))
            return target

        if abs(z_score) > float(self.EXIT_Z):
            return {
                product: max(
                    -int(self.POSITION_LIMITS[product]),
                    min(int(self.POSITION_LIMITS[product]), int(previous_target.get(product, 0))),
                )
                for product in self.MICROCHIP_PRODUCTS
            }

        return flat_target

    def _spread_history(
        self,
        legs: Tuple[Tuple[str, float], ...],
    ) -> List[float]:
        length = min((len(self.mids.get(product, [])) for product, _ in legs), default=0)
        length = min(length, int(self.WINDOW))
        values: List[float] = []

        for offset in range(length, 0, -1):
            spread = 0.0
            for product, weight in legs:
                spread += float(weight) * self.mids[product][-offset]
            values.append(spread)

        return values

    def _quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int, float]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None

        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        return int(best_bid), int(best_ask), 0.5 * (best_bid + best_ask)


# Pebbles.py
class _PebblesTrader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "PEBBLES_XS",
        "PEBBLES_S",
        "PEBBLES_M",
        "PEBBLES_L",
        "PEBBLES_XL",
    )

    EWM_SPAN = 600
    TAKER_EDGE = 200.0
    TAKER_SIZE = 2
    RESIDUAL_ENTRY_Z = 1.25
    RESIDUAL_TARGET_SCALE = 2.0
    RESIDUAL_DEVIATION_LIMIT = 8.0


# Robots.py
class _RobotsTrader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "ROBOT_VACUUMING",
        "ROBOT_MOPPING",
        "ROBOT_DISHES",
        "ROBOT_LAUNDRY",
        "ROBOT_IRONING",
    )

    EWM_SPAN = 600
    TAKER_EDGE = 300.0
    TAKER_SIZE = 5
    RESIDUAL_ENTRY_Z = 1.25
    RESIDUAL_TARGET_SCALE = 2.0
    RESIDUAL_DEVIATION_LIMIT = 8.0


# InstantTranslators.py
class _InstantTranslatorsTrader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "TRANSLATOR_SPACE_GRAY",
        "TRANSLATOR_ASTRO_BLACK",
        "TRANSLATOR_ECLIPSE_CHARCOAL",
        "TRANSLATOR_GRAPHITE_MIST",
        "TRANSLATOR_VOID_BLUE",
    )

    EWM_SPAN = 100
    TAKER_EDGE = 40.0
    TAKER_SIZE = 2
    MAX_SPREAD = 5
    MICRO_SPREAD = 4
    MICRO_EDGE = 25.0
    MICRO_SIZE = 1
    MICRO_SIDE = "sell"
    HOLD_TICKS = 1000
    DAY_END_TIMESTAMP = 999_000
    RESIDUAL_ENTRY_Z = 1.25
    RESIDUAL_TARGET_SCALE = 2.0
    RESIDUAL_DEVIATION_LIMIT = 8.0


# ConstructionPanels.py
class _ConstructionPanelsTrader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "PANEL_1X2",
        "PANEL_2X2",
        "PANEL_1X4",
        "PANEL_2X4",
        "PANEL_4X4",
    )

    EWM_SPAN = 50
    TAKER_EDGE = 80.0
    TAKER_SIZE = 2
    RESIDUAL_ENTRY_Z = 1.5
    RESIDUAL_TARGET_SCALE = 3.0
    RESIDUAL_DEVIATION_LIMIT = 6.0

    SLOW_ENTRY_Z = 2.0
    SLOW_TARGET_POSITION = 10
    SLOW_CENTER = {
        "PANEL_1X2": -1385.92726875,
        "PANEL_2X2": 152.46366875,
        "PANEL_1X4": -46.91126875,
        "PANEL_2X4": 1369.03329375,
        "PANEL_4X4": -88.658425,
    }
    SLOW_SCALE = {
        "PANEL_1X2": 790.702853295585,
        "PANEL_2X2": 622.1175694144199,
        "PANEL_1X4": 850.14825557257,
        "PANEL_2X4": 717.7696717133449,
        "PANEL_4X4": 468.53933224442494,
    }

    def __init__(self):
        super().__init__()
        self.slow_targets = {}

    def run(self, state: TradingState):
        self.slow_targets = self._slow_family_targets(state.order_depths)
        return super().run(state)

    def _guard_allows(
        self,
        *,
        product: str,
        delta: int,
        positions: Dict[str, int],
        target_positions: Optional[Dict[str, int]],
    ) -> bool:
        if not super()._guard_allows(
            product=product,
            delta=delta,
            positions=positions,
            target_positions=target_positions,
        ):
            return False

        target = self.slow_targets.get(product)
        if target is None:
            return True

        current_position = int(positions.get(product, 0))
        next_position = current_position + int(delta)
        return abs(next_position - target) <= abs(current_position - target)

    def _slow_family_targets(
        self,
        order_depths: Dict[str, OrderDepth],
    ) -> Dict[str, int]:
        quotes = self._quotes(order_depths)
        if len(quotes) != len(self.PRODUCTS):
            return {}

        mids = {product: float(quote[4]) for product, quote in quotes.items()}
        targets: Dict[str, int] = {}
        for product in self.PRODUCTS:
            other_mids = [
                mid
                for other_product, mid in mids.items()
                if other_product != product
            ]
            if len(other_mids) != len(self.PRODUCTS) - 1:
                continue
            family_mid = sum(other_mids) / len(other_mids)
            premium = mids[product] - family_mid
            z_score = (premium - self.SLOW_CENTER[product]) / self.SLOW_SCALE[product]
            if z_score >= float(self.SLOW_ENTRY_Z):
                targets[product] = -int(self.SLOW_TARGET_POSITION)
            elif z_score <= -float(self.SLOW_ENTRY_Z):
                targets[product] = int(self.SLOW_TARGET_POSITION)
        return targets


# OxygenShakes.py
class _OxygenShakesTrader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "OXYGEN_SHAKE_MORNING_BREATH",
        "OXYGEN_SHAKE_EVENING_BREATH",
        "OXYGEN_SHAKE_MINT",
        "OXYGEN_SHAKE_CHOCOLATE",
        "OXYGEN_SHAKE_GARLIC",
    )

    EWM_SPAN = 300
    TAKER_EDGE = 200.0
    TAKER_SIZE = 5
    RESIDUAL_ENTRY_Z = 1.25
    RESIDUAL_TARGET_SCALE = 2.0
    RESIDUAL_DEVIATION_LIMIT = 8.0


# Snackpacks.py
class _SnackpacksTrader(PortfolioBasketTrader):
    PRODUCTS = (
        "SNACKPACK_CHOCOLATE",
        "SNACKPACK_VANILLA",
        "SNACKPACK_PISTACHIO",
        "SNACKPACK_STRAWBERRY",
        "SNACKPACK_RASPBERRY",
    )

    CALIBRATION_STEPS = 250
    LOOKBACK = 250
    COMPONENT_UNIT_SCALE = 3
    WIDTH_MULT = 1.0
    PASSIVE_LOT_SIZE = 1
    MAX_BASKET_LOTS = 3
    RESIDUAL_HEDGE_THRESHOLD = 4
    EWM_SPAN = 300
    TAKER_EDGE = 60.0
    TAKER_SIZE = 2
    TAKER_REQUIRES_TIGHT_SPREAD = True


class Trader:
    POSITION_LIMITS = POSITION_LIMITS

    def __init__(self):
        self.children = (
            _GalaxyLeadLagTrader(),
            _SleepPodsTrader(),
            _MicrochipPairTrader(),
            _PebblesTrader(),
            _RobotsTrader(),
            _UVFamilyPremiumTrader(),
            _InstantTranslatorsTrader(),
            _ConstructionPanelsTrader(),
            _OxygenShakesTrader(),
            _SnackpacksTrader(),
        )

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}
        conversions = 0

        for child in self.children:
            child_result, child_conversions, _ = child.run(state)
            conversions += int(child_conversions or 0)
            for product, orders in child_result.items():
                if orders:
                    result.setdefault(product, []).extend(orders)

        return result, conversions, ""
