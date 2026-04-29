from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState
from portfolio_base import POSITION_LIMITS


class Trader:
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
