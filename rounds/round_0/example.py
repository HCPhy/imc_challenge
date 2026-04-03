import json
from typing import Dict, List, Optional

from datamodel import OrderDepth, TradingState, Order
from position_limits import get_round_position_limits


ROUND_POSITION_LIMITS = get_round_position_limits(0)


class Trader:
    POSITION_LIMITS = dict(ROUND_POSITION_LIMITS)

    EMERALDS_BASE_FAIR_VALUE = 10000
    EMERALDS_SIGNAL_COEF = 6.0
    EMERALDS_EDGE = 1

    TOMATOES_WINDOW = 8
    TOMATOES_EDGE = 2

    MAX_PASSIVE_SIZE = 4

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {}

        trader_data = {}
        if getattr(state, "traderData", ""):
            try:
                trader_data = json.loads(state.traderData)
            except Exception:
                trader_data = {}

        price_history = trader_data.get("price_history", {"TOMATOES": []})

        for product, order_depth in state.order_depths.items():
            orders: List[Order] = []
            position = state.position.get(product, 0)
            limit = self.POSITION_LIMITS[product]

            if product == "EMERALDS":
                signal = self.get_emeralds_signal(order_depth)
                fair_value = self.EMERALDS_BASE_FAIR_VALUE + self.EMERALDS_SIGNAL_COEF * signal

                orders += self.trade_mean_reversion(
                    product=product,
                    order_depth=order_depth,
                    position=position,
                    limit=limit,
                    fair_value=fair_value,
                    edge=self.EMERALDS_EDGE,
                )

            elif product == "TOMATOES":
                mid = self.get_mid_price(order_depth)
                if mid is not None:
                    hist = price_history.get("TOMATOES", [])
                    hist.append(mid)
                    hist = hist[-self.TOMATOES_WINDOW:]
                    price_history["TOMATOES"] = hist

                    fair_value = sum(hist) / len(hist)

                    orders += self.trade_mean_reversion(
                        product=product,
                        order_depth=order_depth,
                        position=position,
                        limit=limit,
                        fair_value=fair_value,
                        edge=self.TOMATOES_EDGE,
                    )

            result[product] = orders

        new_trader_data = json.dumps({"price_history": price_history})
        return result, 0, new_trader_data

    def get_mid_price(self, order_depth: OrderDepth) -> Optional[float]:
        best_bid = max(order_depth.buy_orders.keys()) if order_depth.buy_orders else None
        best_ask = min(order_depth.sell_orders.keys()) if order_depth.sell_orders else None

        if best_bid is not None and best_ask is not None:
            return (best_bid + best_ask) / 2
        if best_bid is not None:
            return float(best_bid)
        if best_ask is not None:
            return float(best_ask)
        return None

    def get_book_levels(self, order_depth: OrderDepth):
        bid_levels = sorted(order_depth.buy_orders.items(), reverse=True)
        ask_levels = sorted(order_depth.sell_orders.items())

        def bid_vol(i: int) -> int:
            return bid_levels[i][1] if i < len(bid_levels) else 0

        def ask_vol(i: int) -> int:
            # sell side volumes are negative in IMC order book
            return -ask_levels[i][1] if i < len(ask_levels) else 0

        return {
            "b1": bid_vol(0),
            "b2": bid_vol(1),
            "b3": bid_vol(2),
            "a1": ask_vol(0),
            "a2": ask_vol(1),
            "a3": ask_vol(2),
        }

    def safe_imbalance(self, bid_vol: int, ask_vol: int) -> float:
        denom = bid_vol + ask_vol
        if denom <= 0:
            return 0.0
        return (bid_vol - ask_vol) / denom

    def get_emeralds_signal(self, order_depth: OrderDepth) -> float:
        lv = self.get_book_levels(order_depth)

        imbalance1 = self.safe_imbalance(lv["b1"], lv["a1"])
        imbalance_deep = self.safe_imbalance(lv["b2"] + lv["b3"], lv["a2"] + lv["a3"])

        signal = imbalance1 - imbalance_deep
        return signal

    def trade_mean_reversion(
        self,
        product: str,
        order_depth: OrderDepth,
        position: int,
        limit: int,
        fair_value: float,
        edge: int = 1,
    ) -> List[Order]:
        orders: List[Order] = []

        # Aggressively take clearly favorable asks
        if order_depth.sell_orders:
            for ask_price in sorted(order_depth.sell_orders.keys()):
                ask_volume = -order_depth.sell_orders[ask_price]
                if ask_price < fair_value - edge:
                    buy_capacity = limit - position
                    qty = min(buy_capacity, ask_volume)
                    if qty > 0:
                        orders.append(Order(product, ask_price, qty))
                        position += qty

        # Aggressively take clearly favorable bids
        if order_depth.buy_orders:
            for bid_price in sorted(order_depth.buy_orders.keys(), reverse=True):
                bid_volume = order_depth.buy_orders[bid_price]
                if bid_price > fair_value + edge:
                    sell_capacity = limit + position
                    qty = min(sell_capacity, bid_volume)
                    if qty > 0:
                        orders.append(Order(product, bid_price, -qty))
                        position -= qty

        # Passive quoting around fair value
        best_bid = max(order_depth.buy_orders.keys()) if order_depth.buy_orders else None
        best_ask = min(order_depth.sell_orders.keys()) if order_depth.sell_orders else None

        buy_capacity = limit - position
        sell_capacity = limit + position

        if buy_capacity > 0:
            if best_bid is not None:
                bid_quote = min(best_bid + 1, int(fair_value - edge))
            else:
                bid_quote = int(fair_value - edge)

            orders.append(Order(product, bid_quote, min(self.MAX_PASSIVE_SIZE, buy_capacity)))

        if sell_capacity > 0:
            if best_ask is not None:
                ask_quote = max(best_ask - 1, int(fair_value + edge))
            else:
                ask_quote = int(fair_value + edge)

            orders.append(Order(product, ask_quote, -min(self.MAX_PASSIVE_SIZE, sell_capacity)))

        return orders
