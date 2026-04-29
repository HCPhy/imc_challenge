from __future__ import annotations

from typing import Dict, List, Optional

from datamodel import Order, TradingState
from portfolio_base import PortfolioEwmResidualTrader


class Trader(PortfolioEwmResidualTrader):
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
