from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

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

    # Do not actively trade the PC. Use it only to avoid adding inventory when
    # the current book is already too exposed to the fitted common direction.
    PC_EXPOSURE_LIMIT = 6.0

    THIN_SPREAD_BUY = True
    THIN_SPREAD_MAX = 9
    THIN_CHEAP_ASK_EDGE = 0.0
    THIN_BUY_SIZE = 2

    # Training-day 2/3 fit of log(spread) ~ a + b log(mid), after removing
    # bid/ask rows flagged as spread-model misprices in the research script.
    SPREAD_MODEL: Dict[str, Tuple[float, float, float]] = {
        "UV_VISOR_YELLOW": (-5.192166, 0.842489, 0.068545),
        "UV_VISOR_AMBER": (-5.364299, 0.859123, 0.068068),
        "UV_VISOR_ORANGE": (-4.978368, 0.817905, 0.090939),
        "UV_VISOR_RED": (-5.142633, 0.836361, 0.080995),
        "UV_VISOR_MAGENTA": (-5.196406, 0.842331, 0.083807),
    }
    RESIDUAL_QUOTE_Z = 0.55
    RESIDUAL_QUOTE_SIZE = 1
    RESIDUAL_ALLOW_SELL = False

    REGIME_LOOKBACK = 500
    REGIME_MIN_OBS = 120
    REGIME_EDGE_FRAC = 0.18
    REGIME_CENTER_GAP = 1.0
    EDGE_FLATTEN_SIZE = 2
    FLATTEN_AT_REGIME_EDGE = True
    GATE_THIN_BY_REGIME = True

    ABS_CHANGE_SPAN = 100
    LOW_ADVERSE_ABS_CHANGE = 8.0

    EWM_SPAN = 300
    EWM_WARMUP = 20
    TAKER_EDGE = 999999.0
    FLATTEN_ORDER_SIZE = 10
    DAY_END_TIMESTAMP = 999_900

    def __init__(self):
        super().__init__()
        self.mid_history: Dict[str, List[float]] = {}
        self.last_mid_by_product: Dict[str, float] = {}
        self.abs_change_ewm: Dict[str, float] = {}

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
                self._update_all_refs(product, mid)
                continue

            regime = self._regime_state(product, mid)
            residual_z = self._spread_residual_z(product, mid, int(best_ask) - int(best_bid))
            low_adverse = self._low_adverse_selection(product)

            if bool(self.FLATTEN_AT_REGIME_EDGE) and regime is not None and regime[3]:
                self._append_passive_flatten(
                    result=result,
                    product=product,
                    current_position=current_position,
                    projected_positions=projected_positions,
                    best_bid=best_bid,
                    best_ask=best_ask,
                )
                current_position = int(projected_positions.get(product, current_position))

            if self._thin_spread_allowed(product, best_bid, best_ask, current_position, projected_positions, regime):
                quantity = min(int(self.THIN_BUY_SIZE), int(self.POSITION_LIMITS[product]) - current_position)
                if quantity > 0:
                    result[product].append(Order(product, int(best_bid), int(quantity)))
                    projected_positions[product] = current_position + int(quantity)
                    current_position = int(projected_positions[product])

            if (
                residual_z is not None
                and residual_z >= float(self.RESIDUAL_QUOTE_Z)
                and low_adverse
                and regime is not None
                and not regime[3]
            ):
                self._append_residual_regime_quote(
                    result=result,
                    product=product,
                    current_position=current_position,
                    projected_positions=projected_positions,
                    best_bid=best_bid,
                    best_ask=best_ask,
                    mid=mid,
                    regime=regime,
                )

            self._update_all_refs(product, mid)

        return result, 0, ""

    def _reset(self) -> None:
        super()._reset()
        self.mid_history = {}
        self.last_mid_by_product = {}
        self.abs_change_ewm = {}

    def _update_all_refs(self, product: str, mid: float) -> None:
        self._update_ewm(product, mid)

        previous = self.last_mid_by_product.get(product)
        if previous is not None:
            abs_change = abs(float(mid) - float(previous))
            alpha = 2.0 / (float(self.ABS_CHANGE_SPAN) + 1.0)
            current = self.abs_change_ewm.get(product)
            if current is None:
                self.abs_change_ewm[product] = abs_change
            else:
                self.abs_change_ewm[product] = current + alpha * (abs_change - current)
        self.last_mid_by_product[product] = float(mid)

        history = self.mid_history.setdefault(product, [])
        history.append(float(mid))
        lookback = max(1, int(self.REGIME_LOOKBACK))
        if len(history) > lookback:
            del history[:-lookback]

    def _spread_residual_z(self, product: str, mid: float, spread: int) -> Optional[float]:
        if spread <= 0 or mid <= 0:
            return None
        model = self.SPREAD_MODEL.get(product)
        if model is None:
            return None
        intercept, slope, residual_std = model
        if residual_std <= 1e-12:
            return None
        predicted = float(intercept) + float(slope) * math.log(float(mid))
        return (math.log(float(spread)) - predicted) / float(residual_std)

    def _regime_state(self, product: str, mid: float) -> Optional[Tuple[float, float, float, bool]]:
        history = self.mid_history.get(product, [])
        if len(history) < int(self.REGIME_MIN_OBS):
            return None

        ordered = sorted(history)
        n = len(ordered)
        low = ordered[max(0, int(0.1 * (n - 1)))]
        high = ordered[min(n - 1, int(0.9 * (n - 1)))]
        center = ordered[n // 2]
        width = max(1.0, float(high) - float(low))
        edge_band = float(self.REGIME_EDGE_FRAC) * width
        near_edge = float(mid) <= float(low) + edge_band or float(mid) >= float(high) - edge_band
        return float(low), float(center), float(high), bool(near_edge)

    def _low_adverse_selection(self, product: str) -> bool:
        value = self.abs_change_ewm.get(product)
        if value is None:
            return False
        return float(value) <= float(self.LOW_ADVERSE_ABS_CHANGE)

    def _thin_spread_allowed(
        self,
        product: str,
        best_bid: int,
        best_ask: int,
        current_position: int,
        projected_positions: Dict[str, int],
        regime: Optional[Tuple[float, float, float, bool]],
    ) -> bool:
        if not bool(self.THIN_SPREAD_BUY):
            return False
        if int(best_ask) - int(best_bid) > int(self.THIN_SPREAD_MAX):
            return False
        if bool(self.GATE_THIN_BY_REGIME) and regime is not None and regime[3]:
            return False

        reference = self.ewm_mid.get(product)
        if reference is None or int(self.ewm_count.get(product, 0)) < int(self.EWM_WARMUP):
            return False
        if float(reference) - float(best_ask) < float(self.THIN_CHEAP_ASK_EDGE):
            return False

        limit = int(self.POSITION_LIMITS[product])
        if int(current_position) >= limit:
            return False
        return self._pc_exposure_allows(product, int(self.THIN_BUY_SIZE), projected_positions)

    def _append_residual_regime_quote(
        self,
        *,
        result: Dict[str, List[Order]],
        product: str,
        current_position: int,
        projected_positions: Dict[str, int],
        best_bid: int,
        best_ask: int,
        mid: float,
        regime: Tuple[float, float, float, bool],
    ) -> None:
        _, center, _, _ = regime
        limit = int(self.POSITION_LIMITS[product])
        size = max(1, int(self.RESIDUAL_QUOTE_SIZE))

        if float(mid) < float(center) - float(self.REGIME_CENTER_GAP) and current_position < limit:
            quantity = min(size, limit - int(current_position))
            if quantity > 0 and self._pc_exposure_allows(product, quantity, projected_positions):
                result[product].append(Order(product, int(best_bid), int(quantity)))
                projected_positions[product] = int(current_position) + int(quantity)
        elif (
            bool(self.RESIDUAL_ALLOW_SELL)
            and float(mid) > float(center) + float(self.REGIME_CENTER_GAP)
            and current_position > -limit
        ):
            quantity = min(size, limit + int(current_position))
            if quantity > 0 and self._pc_exposure_allows(product, -quantity, projected_positions):
                result[product].append(Order(product, int(best_ask), -int(quantity)))
                projected_positions[product] = int(current_position) - int(quantity)

    def _append_passive_flatten(
        self,
        *,
        result: Dict[str, List[Order]],
        product: str,
        current_position: int,
        projected_positions: Dict[str, int],
        best_bid: int,
        best_ask: int,
    ) -> None:
        if current_position == 0:
            return
        quantity = min(abs(int(current_position)), int(self.EDGE_FLATTEN_SIZE))
        if quantity <= 0:
            return
        if current_position > 0:
            result[product].append(Order(product, int(best_ask), -int(quantity)))
            projected_positions[product] = int(current_position) - int(quantity)
        else:
            result[product].append(Order(product, int(best_bid), int(quantity)))
            projected_positions[product] = int(current_position) + int(quantity)

    def _pc_exposure_allows(
        self,
        product: str,
        delta: int,
        projected_positions: Dict[str, int],
    ) -> bool:
        if not bool(self.USE_FACTOR_GUARD) or self.factor_loading is None:
            return True
        if product not in self.PRODUCTS:
            return True

        current = self._common_exposure(projected_positions)
        index = self.PRODUCTS.index(product)
        next_exposure = current + float(delta) * float(self.factor_loading[index])
        limit = float(self.PC_EXPOSURE_LIMIT)
        return abs(next_exposure) <= limit or abs(next_exposure) <= abs(current)
