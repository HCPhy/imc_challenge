from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List
import json


class Trader:
    POSITION_LIMITS = {
        "AMETHYSTS": 20,
        "STARFRUIT": 20,
    }

    def run(self, state: TradingState) -> Tuple[Dict[str, List[Order]], int, ]:
        result: Dict[str, List[Order]] = {} # the orders need to grouped by ticker names.

        for product, order_depth in state.order_depths.items():
            orders: List[Order] = []
            position = state.position.get(product, 0)

            acceptable_price = 10

            if order_depth.sell_orders:
                best_ask = min(order_depth.sell_orders)
                best_ask_amount = order_depth.sell_orders[best_ask]   # negative

                if best_ask < acceptable_price:
                    buy_qty = min(-best_ask_amount, self.POSITION_LIMITS.get(product, 20) - position)
                    if buy_qty > 0:
                        print("BUY", f"{buy_qty}x", best_ask)
                        orders.append(Order(product, best_ask, buy_qty))

            if order_depth.buy_orders:
                best_bid = max(order_depth.buy_orders)
                best_bid_amount = order_depth.buy_orders[best_bid]    # positive

                if best_bid > acceptable_price:
                    sell_qty = min(best_bid_amount, self.POSITION_LIMITS.get(product, 20) + position)
                    if sell_qty > 0:
                        print("SELL", f"{sell_qty}x", best_bid)
                        orders.append(Order(product, best_bid, -sell_qty))

            result[product] = orders

        traderData = json.dumps({})
        conversions = 0
        return result, conversions, traderData