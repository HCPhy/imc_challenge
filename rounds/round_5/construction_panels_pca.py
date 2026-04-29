from __future__ import annotations

from typing import Dict, List

from datamodel import Order, TradingState

from construction_panels import Trader as BaselinePanelTrader


class Trader(BaselinePanelTrader):
    PCA_FILTER_EWM = False
    PCA_FILTER_GAP_TOLERANCE = 0
    PCA_RESIDUAL_ORDERS = False
    PCA_ORDER_SIZE = 2
    PCA_MIN_TARGET_GAP = 2

    RESIDUAL_ENTRY_Z = 1.5
    RESIDUAL_TARGET_SCALE = 3.0
    RESIDUAL_DEVIATION_LIMIT = 6.0

    def _guard_allows(
        self,
        *,
        product: str,
        delta: int,
        positions: Dict[str, int],
        target_positions: Dict[str, int] | None,
    ) -> bool:
        if not super()._guard_allows(
            product=product,
            delta=delta,
            positions=positions,
            target_positions=target_positions,
        ):
            return False
        if not bool(self.PCA_FILTER_EWM) or target_positions is None:
            return True
        if max(abs(int(value)) for value in target_positions.values()) == 0:
            return True

        current_position = int(positions.get(product, 0))
        next_position = current_position + int(delta)
        target_position = int(target_positions.get(product, current_position))
        tolerance = int(self.PCA_FILTER_GAP_TOLERANCE)
        return abs(next_position - target_position) <= abs(current_position - target_position) + tolerance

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

            self._append_pca_residual_order(
                result=result,
                state=state,
                product=product,
                projected_positions=projected_positions,
                target_positions=target_positions,
            )
            self._update_ewm(product, mid)

        return result, 0, ""

    def _append_pca_residual_order(
        self,
        *,
        result: Dict[str, List[Order]],
        state: TradingState,
        product: str,
        projected_positions: Dict[str, int],
        target_positions: Dict[str, int] | None,
    ) -> None:
        if not bool(self.PCA_RESIDUAL_ORDERS) or target_positions is None:
            return

        order_depth = state.order_depths.get(product)
        if order_depth is None:
            return

        current_position = int(projected_positions.get(product, state.position.get(product, 0)))
        target_position = int(target_positions.get(product, current_position))
        if abs(target_position - current_position) < int(self.PCA_MIN_TARGET_GAP):
            return

        orders = self._orders_to_target(
            product=product,
            order_depth=order_depth,
            current_position=current_position,
            target_position=target_position,
            max_order_size=int(self.PCA_ORDER_SIZE),
        )
        if not orders:
            return

        delta = sum(int(order.quantity) for order in orders)
        if delta == 0:
            return
        if not self._guard_allows(
            product=product,
            delta=delta,
            positions=projected_positions,
            target_positions=target_positions,
        ):
            return

        result[product].extend(orders)
        projected_positions[product] = current_position + delta
