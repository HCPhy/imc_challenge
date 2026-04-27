"""
Round 4 VEV_4000 anomaly-capture bot.

This is the direct online version of the notebook's old-style anomaly scan:

    fair_t = EWM(mid_bbo_t)

Then capture visible book dislocations against that fair:

    buy  ask_1 when fair - ask_1 > threshold
    sell bid_1 when bid_1 - fair > threshold

The bot is intentionally simple and aggressive so we can test whether the
EWM-identified anomaly points are worth trading at all before combining them
with the stronger MM/SVD sleeves.
"""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
    SYMBOL = "VEV_4000"

    FAIR_SPAN: int = 31
    EDGE_THRESHOLD: float = 0.75
    ORDER_SIZE: int = 10
    ACTIVE_LIMIT: int = 50

    POSITION_LIMITS = {
        "HYDROGEL_PACK": 200,
        "VELVETFRUIT_EXTRACT": 200,
        "VEV_4000": 300,
        "VEV_4500": 300,
        "VEV_5000": 300,
        "VEV_5100": 300,
        "VEV_5200": 300,
        "VEV_5300": 300,
        "VEV_5400": 300,
        "VEV_5500": 300,
        "VEV_6000": 300,
        "VEV_6500": 300,
    }

    def __init__(self):
        self._fair_alpha = 2.0 / (float(self.FAIR_SPAN) + 1.0)

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {}

        order_depth = state.order_depths.get(self.SYMBOL)
        if order_depth is None:
            return result, 0, self._write_trader_data(trader_data)

        quote = self._quote(order_depth)
        if quote is None:
            return result, 0, self._write_trader_data(trader_data)

        best_bid, best_ask, mid_bbo = quote
        prev_fair = trader_data.get("ewm_fair")
        fair_price = float(mid_bbo) if prev_fair is None else (
            float(self._fair_alpha) * float(mid_bbo)
            + (1.0 - float(self._fair_alpha)) * float(prev_fair)
        )

        edge_threshold = float(self.EDGE_THRESHOLD)
        buy_edge = fair_price - float(best_ask)
        sell_edge = float(best_bid) - fair_price

        position = int(state.position.get(self.SYMBOL, 0))
        effective_position = position
        working_limit = min(int(self.ACTIVE_LIMIT), int(self.POSITION_LIMITS[self.SYMBOL]))
        orders: List[Order] = []

        if buy_edge > edge_threshold and effective_position < working_limit:
            ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))
            buy_qty = min(int(self.ORDER_SIZE), ask_volume, working_limit - effective_position)
            if buy_qty > 0:
                orders.append(Order(self.SYMBOL, best_ask, buy_qty))
                effective_position += buy_qty

        if sell_edge > edge_threshold and effective_position > -working_limit:
            bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
            sell_qty = min(int(self.ORDER_SIZE), bid_volume, working_limit + effective_position)
            if sell_qty > 0:
                orders.append(Order(self.SYMBOL, best_bid, -sell_qty))
                effective_position -= sell_qty

        trader_data["ewm_fair"] = fair_price
        if orders:
            result[self.SYMBOL] = orders
        return result, 0, self._write_trader_data(trader_data)

    def _quote(self, order_depth: OrderDepth) -> Tuple[int, int, float] | None:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        mid_bbo = 0.5 * (float(best_bid) + float(best_ask))
        return int(best_bid), int(best_ask), float(mid_bbo)

    def _read_trader_data(self, raw: str) -> Dict[str, float]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except Exception:
            return {}
        if not isinstance(parsed, dict):
            return {}
        fair = parsed.get("ewm_fair")
        try:
            fair = float(fair)
        except Exception:
            return {}
        return {"ewm_fair": fair}

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        return json.dumps({"ewm_fair": float(trader_data.get("ewm_fair", 0.0))}, separators=(",", ":"))
