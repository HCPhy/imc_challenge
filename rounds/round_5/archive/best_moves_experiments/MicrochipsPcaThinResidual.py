from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from datamodel import Order, TradingState
from portfolio_base import PortfolioEwmResidualTrader


class Trader(PortfolioEwmResidualTrader):
    PRODUCTS: Tuple[str, ...] = (
        "MICROCHIP_CIRCLE",
        "MICROCHIP_OVAL",
        "MICROCHIP_SQUARE",
        "MICROCHIP_RECTANGLE",
        "MICROCHIP_TRIANGLE",
    )

    USE_FACTOR_GUARD = True
    CALIBRATION_STEPS = 400
    LOOKBACK = 800
    REFIT_INTERVAL = 50
    POWER_ITERATIONS = 24

    RESIDUAL_ENTRY_Z = 1.0
    RESIDUAL_EXIT_Z = 0.25
    RESIDUAL_TARGET_SCALE = 3.0
    THIN_SPREAD_MAX = 8
    QUOTE_SIZE = 2
    FLATTEN_ORDER_SIZE = 10
    DAY_END_TIMESTAMP = 999_500

    ALLOW_BUY = True
    ALLOW_SELL = True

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

        residuals = self._residual_z(log_vector)
        targets = self._targets_from_residuals(residuals)
        projected_positions = {
            product: int(state.position.get(product, 0))
            for product in self.PRODUCTS
        }

        for product in self.PRODUCTS:
            order_depth = state.order_depths.get(product)
            quote = quotes.get(product)
            if order_depth is None or quote is None:
                continue

            best_bid, _, best_ask, _, _ = quote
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
                continue

            if residuals is None or targets is None:
                continue
            if int(best_ask) - int(best_bid) > int(self.THIN_SPREAD_MAX):
                continue

            target_position = int(targets.get(product, current_position))
            if target_position == current_position:
                continue

            delta = target_position - current_position
            limit = int(self.POSITION_LIMITS[product])
            if delta > 0 and bool(self.ALLOW_BUY):
                quantity = min(int(self.QUOTE_SIZE), delta, limit - current_position)
                if quantity > 0:
                    result[product].append(Order(product, int(best_bid), int(quantity)))
                    projected_positions[product] = current_position + int(quantity)
            elif delta < 0 and bool(self.ALLOW_SELL):
                quantity = min(int(self.QUOTE_SIZE), -delta, limit + current_position)
                if quantity > 0:
                    result[product].append(Order(product, int(best_ask), -int(quantity)))
                    projected_positions[product] = current_position - int(quantity)

        return result, 0, ""

    def _residual_z(
        self,
        log_vector: Optional[Tuple[float, ...]],
    ) -> Optional[Dict[str, float]]:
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
        residuals = [value - score * load for value, load in zip(z, loading)]
        return {
            product: float(residual)
            for product, residual in zip(self.PRODUCTS, residuals)
        }

    def _targets_from_residuals(
        self,
        residuals: Optional[Dict[str, float]],
    ) -> Optional[Dict[str, int]]:
        if residuals is None:
            return None

        targets: Dict[str, int] = {}
        for product in self.PRODUCTS:
            residual = float(residuals[product])
            limit = int(self.POSITION_LIMITS[product])
            if abs(residual) < float(self.RESIDUAL_ENTRY_Z):
                target = 0
            elif abs(residual) <= float(self.RESIDUAL_EXIT_Z):
                target = 0
            else:
                raw = -float(self.RESIDUAL_TARGET_SCALE) * residual
                target = int(round(raw))
            targets[product] = max(-limit, min(limit, int(target)))
        return targets
