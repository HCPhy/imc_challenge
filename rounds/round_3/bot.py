import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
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

    # Keep the active risk smaller than the hard exchange limits.  The backtest
    # precheck rejects an entire product's orders if the submitted buy or sell
    # side could breach the limit, so these caps also leave room for paired
    # passive and aggressive orders on the same tick.
    MARKET_MAKE_PARAMS = {
        "HYDROGEL_PACK": {
            "fair_span": 20,
            "quote_width": 8.0,
            "take_edge": 3.0,
            "order_size": 15,
            "inventory_skew": 0.03,
            "active_limit": 150,
        },
        "VEV_5000": {
            "fair_span": 20,
            "quote_width": 3.0,
            "take_edge": 2.0,
            "order_size": 10,
            "inventory_skew": 0.05,
            "active_limit": 80,
        },
        "VEV_5100": {
            "fair_span": 20,
            "quote_width": 3.0,
            "take_edge": 2.0,
            "order_size": 10,
            "inventory_skew": 0.05,
            "active_limit": 80,
        },
        "VEV_5200": {
            "fair_span": 20,
            "quote_width": 3.0,
            "take_edge": 2.0,
            "order_size": 10,
            "inventory_skew": 0.05,
            "active_limit": 80,
        },
        "VEV_5300": {
            "fair_span": 20,
            "quote_width": 3.0,
            "take_edge": 2.0,
            "order_size": 10,
            "inventory_skew": 0.05,
            "active_limit": 80,
        },
        "VEV_5400": {
            "fair_span": 20,
            "quote_width": 3.0,
            "take_edge": 2.0,
            "order_size": 10,
            "inventory_skew": 0.05,
            "active_limit": 80,
        },
        "VEV_5500": {
            "fair_span": 20,
            "quote_width": 3.0,
            "take_edge": 2.0,
            "order_size": 10,
            "inventory_skew": 0.05,
            "active_limit": 80,
        },
    }

    def __init__(self):
        self._alphas = {
            product: 2.0 / (params["fair_span"] + 1.0)
            for product, params in self.MARKET_MAKE_PARAMS.items()
        }

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}

        for product, params in self.MARKET_MAKE_PARAMS.items():
            order_depth = state.order_depths.get(product)
            if order_depth is None:
                continue

            orders, fair = self._market_make(
                product=product,
                order_depth=order_depth,
                position=state.position.get(product, 0),
                previous_fair=trader_data.get(product),
                params=params,
            )
            result[product] = orders
            if fair is not None:
                trader_data[product] = fair

        return result, 0, self._write_trader_data(trader_data)

    def _market_make(
        self,
        product: str,
        order_depth: OrderDepth,
        position: int,
        previous_fair: Optional[float],
        params: Dict[str, float],
    ) -> Tuple[List[Order], Optional[float]]:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return [], previous_fair

        orders: List[Order] = []
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        mid = 0.5 * (best_bid + best_ask)

        if previous_fair is None:
            fair = mid
        else:
            alpha = self._alphas[product]
            fair = alpha * mid + (1.0 - alpha) * float(previous_fair)

        active_limit = int(params["active_limit"])
        hard_limit = int(self.POSITION_LIMITS[product])
        active_limit = min(active_limit, hard_limit)
        order_size = int(params["order_size"])
        take_edge = float(params["take_edge"])

        effective_position = int(position)

        if best_ask < fair - take_edge and effective_position < active_limit:
            ask_volume = -int(order_depth.sell_orders[best_ask])
            quantity = min(ask_volume, order_size, active_limit - effective_position)
            if quantity > 0:
                orders.append(Order(product, best_ask, quantity))
                effective_position += quantity

        if best_bid > fair + take_edge and effective_position > -active_limit:
            bid_volume = int(order_depth.buy_orders[best_bid])
            quantity = min(bid_volume, order_size, active_limit + effective_position)
            if quantity > 0:
                orders.append(Order(product, best_bid, -quantity))
                effective_position -= quantity

        bid_price, ask_price = self._passive_quotes(
            order_depth=order_depth,
            fair=fair,
            position=effective_position,
            quote_width=float(params["quote_width"]),
            inventory_skew=float(params["inventory_skew"]),
        )

        buy_capacity = min(order_size, active_limit - effective_position)
        sell_capacity = min(order_size, active_limit + effective_position)

        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(product, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(product, ask_price, -sell_capacity))

        return orders, fair

    def _passive_quotes(
        self,
        order_depth: OrderDepth,
        fair: float,
        position: int,
        quote_width: float,
        inventory_skew: float,
    ) -> Tuple[int, int]:
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        reservation_price = fair - inventory_skew * int(position)

        bid_price = int(math.floor(reservation_price - quote_width))
        ask_price = int(math.ceil(reservation_price + quote_width))

        bid_price = min(bid_price, best_ask - 1)
        ask_price = max(ask_price, best_bid + 1)

        if bid_price >= ask_price:
            bid_price = int(math.floor(reservation_price - 1))
            ask_price = int(math.ceil(reservation_price + 1))

        return bid_price, ask_price

    def _read_trader_data(self, raw: str) -> Dict[str, float]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except Exception:
            return {}
        if not isinstance(parsed, dict):
            return {}

        output: Dict[str, float] = {}
        for product in self.MARKET_MAKE_PARAMS:
            value = parsed.get(product)
            if value is None:
                continue
            try:
                numeric_value = float(value)
            except Exception:
                continue
            if math.isfinite(numeric_value):
                output[product] = numeric_value
        return output

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact = {
            product: round(float(value), 6)
            for product, value in trader_data.items()
            if product in self.MARKET_MAKE_PARAMS and math.isfinite(float(value))
        }
        return json.dumps(compact, separators=(",", ":"))
