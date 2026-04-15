import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
    POSITION_LIMITS = {
        "ASH_COATED_OSMIUM": 80,
        "INTARIAN_PEPPER_ROOT": 80,
    }

    ASH_PRODUCT = "ASH_COATED_OSMIUM"

    ASH_HARD_LIMIT = 80
    ASH_SOFT_CAP = 70
    ASH_ORDER_SIZE = 10
    ASH_QUOTE_WIDTH = 7.0
    ASH_INVENTORY_SKEW = 0.01
    ASH_FAIR_EWM_SPAN = 10

    def __init__(self):
        self.ash_alpha = 2.0 / (self.ASH_FAIR_EWM_SPAN + 1.0)

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {
            product: [] for product in state.order_depths
        }

        trader_data = self.read_trader_data(state.traderData)
        fair_values = trader_data.get("fair_values", {})

        ash_depth = state.order_depths.get(self.ASH_PRODUCT)
        if ash_depth is not None:
            position = state.position.get(self.ASH_PRODUCT, 0)
            orders, fair = self.trade_ash(ash_depth, position, fair_values.get(self.ASH_PRODUCT))
            result[self.ASH_PRODUCT] = orders
            if fair is not None:
                fair_values[self.ASH_PRODUCT] = fair

        trader_data["fair_values"] = fair_values
        return result, 0, json.dumps(trader_data, separators=(",", ":"))

    def read_trader_data(self, raw: str) -> dict:
        if not raw:
            return {}
        try:
            data = json.loads(raw)
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    def trade_ash(
        self,
        order_depth: OrderDepth,
        position: int,
        previous_fair: Optional[float],
    ) -> Tuple[List[Order], Optional[float]]:
        orders: List[Order] = []

        mid = self.get_two_sided_mid(order_depth)
        if mid is None and previous_fair is None:
            return orders, previous_fair

        fair = self.update_ewm(previous_fair, mid) if mid is not None else float(previous_fair)
        bid_quote, ask_quote = self.quote_prices(order_depth, fair, position)
        buy_qty, sell_qty = self.soft_cap_order_sizes(position)

        if buy_qty > 0:
            orders.append(Order(self.ASH_PRODUCT, bid_quote, buy_qty))
        if sell_qty > 0:
            orders.append(Order(self.ASH_PRODUCT, ask_quote, -sell_qty))

        return orders, fair

    def get_two_sided_mid(self, order_depth: OrderDepth) -> Optional[float]:
        best_bid = max(order_depth.buy_orders) if order_depth.buy_orders else None
        best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None

        if best_bid is not None and best_ask is not None:
            return 0.5 * (best_bid + best_ask)
        return None

    def update_ewm(self, previous_fair: Optional[float], mid: float) -> float:
        if previous_fair is None or not math.isfinite(float(previous_fair)):
            return float(mid)
        return self.ash_alpha * float(mid) + (1.0 - self.ash_alpha) * float(previous_fair)

    def quote_prices(self, order_depth: OrderDepth, fair: float, position: int) -> Tuple[int, int]:
        reservation = fair - self.ASH_INVENTORY_SKEW * position
        bid_quote = math.floor(reservation - self.ASH_QUOTE_WIDTH)
        ask_quote = math.ceil(reservation + self.ASH_QUOTE_WIDTH)

        best_bid = max(order_depth.buy_orders) if order_depth.buy_orders else None
        best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None

        # Keep the strategy passive: do not cross the visible BBO.
        if best_ask is not None:
            bid_quote = min(bid_quote, best_ask - 1)
        if best_bid is not None:
            ask_quote = max(ask_quote, best_bid + 1)

        if bid_quote >= ask_quote:
            midpoint = round(reservation)
            bid_quote = midpoint - 1
            ask_quote = midpoint + 1

        return int(bid_quote), int(ask_quote)

    def soft_cap_order_sizes(self, position: int) -> Tuple[int, int]:
        active_cap = min(self.ASH_HARD_LIMIT, self.ASH_SOFT_CAP)
        buy_capacity = max(0, active_cap - int(position))
        sell_capacity = max(0, active_cap + int(position))
        buy_qty = min(self.ASH_ORDER_SIZE, buy_capacity)
        sell_qty = min(self.ASH_ORDER_SIZE, sell_capacity)
        return int(buy_qty), int(sell_qty)
