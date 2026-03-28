from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List, Optional
from dataclasses import dataclass
import math


@dataclass
class OrderBookFeatures:
    best_bid: int
    best_bid_vol: int
    best_ask: int
    best_ask_vol: int
    mid: float
    spread: int
    imbalance: float

    @classmethod
    def from_order_depth(cls, order_depth: OrderDepth) -> Optional["OrderBookFeatures"]:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return None

        best_bid = max(order_depth.buy_orders.keys())
        best_ask = min(order_depth.sell_orders.keys())

        best_bid_vol = order_depth.buy_orders[best_bid]
        best_ask_vol = abs(order_depth.sell_orders[best_ask])

        mid = 0.5 * (best_bid + best_ask)
        spread = best_ask - best_bid

        denom = best_bid_vol + best_ask_vol
        imbalance = 0.0 if denom == 0 else (best_bid_vol - best_ask_vol) / denom

        return cls(
            best_bid=best_bid,
            best_bid_vol=best_bid_vol,
            best_ask=best_ask,
            best_ask_vol=best_ask_vol,
            mid=mid,
            spread=spread,
            imbalance=imbalance,
        )


PARAMS = {
    "POSITION_LIMITS": {
        "TOMATOES": 20,
    },
    "TOMATOES": {
        "k": 5.0,
        "d": 0.1,
        "r_p": 2.5,
        "r_m": -2.3,
    }
}


class Trader:
    def __init__(self):
        self.params = PARAMS

    def remaining_buy_capacity(self, position: int, limit: int) -> int:
        return max(0, limit - position)

    def remaining_sell_capacity(self, position: int, limit: int) -> int:
        return max(0, position + limit)

    def clip_buy_size(self, desired: int, position: int, limit: int) -> int:
        return max(0, min(desired, self.remaining_buy_capacity(position, limit)))

    def clip_sell_size(self, desired: int, position: int, limit: int) -> int:
        return max(0, min(desired, self.remaining_sell_capacity(position, limit)))

    def predict_return_from_imbalance(self, imbalance: float, k: float, d: float, r_p: float, r_m: float) -> float:
        if not imbalance: return 0
        raw = k * imbalance + d
        return max(min(raw, r_p), r_m)
    

    def trade_tomatoes(
        self,
        order_depth: OrderDepth,
        position: int,
        limit: int
    ) -> List[Order]:
        orders: List[Order] = []
        product = "TOMATOES"

        features = OrderBookFeatures.from_order_depth(order_depth)
        if features is None:
            return orders

        cfg = self.params["TOMATOES"]

        best_bid = features.best_bid
        best_bid_vol = features.best_bid_vol
        best_ask = features.best_ask
        best_ask_vol = features.best_ask_vol
        mid = features.mid
        spread = features.spread
        imbalance = features.imbalance
        
        if abs(imbalance) > 0.01:
            pred_ret = self.predict_return_from_imbalance(
                imbalance=imbalance,
                k=cfg["k"],
                d=cfg["d"],
                r_p=cfg["r_p"],
                r_m=cfg["r_m"],
            )
            
            if pred_ret > 0:
                orders.append()



        return orders

    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        result: Dict[str, List[Order]] = {}

        for product, order_depth in state.order_depths.items():
            if product == "TOMATOES":
                position = state.position.get(product, 0)
                limit = self.params["POSITION_LIMITS"].get(product, 20)
                orders = self.trade_tomatoes(order_depth, position, limit)
                result[product] = orders

        return result