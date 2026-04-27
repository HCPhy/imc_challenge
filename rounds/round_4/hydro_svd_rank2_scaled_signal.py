"""
Round 4 HYDROGEL_PACK trader based on the notebook's rank-2 SVD(A) signal.

The notebook shows Hydro is mostly a driftless trader-vs-trader game with a
very clean low-rank structure. We hard-code the rank-2 reconstruction of

    A[i, buy|b]  = avg future markout / unit when trader i buys in bin b
    A[i, sell|b] = avg future markout / unit when trader i sells in bin b

On each timestamp we score every Hydro print with

    score_k = alpha[buyer_k, buy|bin_k] - alpha[seller_k, sell|bin_k]

and aggregate

    net_signal = sum(quantity_k * score_k)

The execution size is signal-aware: larger |net_signal| gets a larger order,
with a minimum active size so rare strong events are not rounded away.
"""
import math
from bisect import bisect_right
from typing import Dict, List, Tuple

from datamodel import Order, TradingState


class Trader:
    SYMBOL = "HYDROGEL_PACK"

    # Tunable execution knobs. These are intentionally separate:
    # - ENTRY_ABS_SIGNAL filters weak signals
    # - SIGNAL_PER_LOT controls how quickly size grows with score
    # - SIZE_POWER shapes that growth
    # - MIN_ACTIVE_SIZE keeps rare strong prints from being rounded to zero
    ENTRY_ABS_SIGNAL: float = 0.0
    SIGNAL_PER_LOT: float = 13.0
    SIZE_POWER: float = 0.9
    MIN_ACTIVE_SIZE: int = 7
    MAX_ORDER_SIZE: int = 60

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

    BIN_EDGES = [
        9890.0,
        9906.3333,
        9922.6667,
        9939.0,
        9955.3333,
        9971.6667,
        9988.0,
        10004.3333,
        10020.6667,
        10037.0,
        10053.3333,
        10069.6667,
        10086.0,
    ]

    ZERO = [0.0] * 12

    # Rank-2 Hydro SVD(A) reconstruction from the notebook analysis.
    BUY_ALPHA: Dict[str, List[float]] = {
        "Mark 01": [0.0] * 12,
        "Mark 14": [61.3329, 47.6360, 33.8258, 25.8069, 27.9068, 12.1193, 10.5952, -5.6130, -6.4576, -30.1762, -26.8498, 0.0],
        "Mark 22": [0.0] * 12,
        "Mark 38": [0.0, 38.7500, 36.8928, 13.9500, 5.6087, 12.7417, -5.2422, -6.6970, -18.4875, -24.2300, -37.2222, -44.5000],
        "Mark 49": [0.0] * 12,
        "Mark 55": [0.0] * 12,
        "Mark 67": [0.0] * 12,
    }

    SELL_ALPHA: Dict[str, List[float]] = {
        "Mark 01": [0.0] * 12,
        "Mark 14": [0.0, -38.7497, -37.5766, -13.9499, -6.0146, -12.7416, 5.2422, 7.4138, 18.9745, 24.2298, 37.2219, 44.4997],
        "Mark 22": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0940, 0.0, 0.0, 0.0, 0.0],
        "Mark 38": [-61.3333, -47.6363, -33.8261, -25.8071, -28.3556, -10.8478, -10.7430, 5.3201, 6.9098, 30.1764, 27.4091, 0.0],
        "Mark 49": [0.0] * 12,
        "Mark 55": [0.0] * 12,
        "Mark 67": [0.0] * 12,
    }

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {}

        tape = state.market_trades.get(self.SYMBOL, [])
        signal, ref_price = self._signal(tape)
        if ref_price <= 0.0:
            return result, 0, ""

        quantity = self._size_from_signal(signal)
        if quantity == 0:
            return result, 0, ""

        position = int(state.position.get(self.SYMBOL, 0))
        limit = int(self.POSITION_LIMITS[self.SYMBOL])
        price = int(round(ref_price))

        if quantity > 0:
            buy_qty = min(quantity, limit - position)
            if buy_qty > 0:
                result[self.SYMBOL] = [Order(self.SYMBOL, price, buy_qty)]
        else:
            sell_qty = min(-quantity, limit + position)
            if sell_qty > 0:
                result[self.SYMBOL] = [Order(self.SYMBOL, price, -sell_qty)]

        return result, 0, ""

    def _signal(self, tape) -> Tuple[float, float]:
        net = 0.0
        notional = 0.0
        gross = 0.0

        for trade in tape:
            quantity = int(trade.quantity)
            price = float(trade.price)
            bin_index = self._price_bin_index(price)
            if bin_index is None:
                continue

            buyer_alpha = self._alpha(self.BUY_ALPHA, str(trade.buyer), bin_index)
            seller_alpha = self._alpha(self.SELL_ALPHA, str(trade.seller), bin_index)
            score = buyer_alpha - seller_alpha
            contrib = float(quantity) * float(score)
            if contrib == 0.0:
                continue

            net += contrib
            notional += abs(contrib) * price
            gross += abs(contrib)

        ref_price = notional / gross if gross else 0.0
        return net, ref_price

    def _size_from_signal(self, signal: float) -> int:
        abs_signal = abs(float(signal))
        if abs_signal <= float(self.ENTRY_ABS_SIGNAL):
            return 0

        base_units = (abs_signal - float(self.ENTRY_ABS_SIGNAL)) / max(float(self.SIGNAL_PER_LOT), 1e-9)
        raw_size = math.ceil(base_units ** float(self.SIZE_POWER))
        raw_size = max(int(self.MIN_ACTIVE_SIZE), raw_size)
        raw_size = min(int(self.MAX_ORDER_SIZE), raw_size)

        if signal > 0.0:
            return raw_size
        if signal < 0.0:
            return -raw_size
        return 0

    def _price_bin_index(self, price: float):
        if price < self.BIN_EDGES[0] or price > self.BIN_EDGES[-1]:
            return None
        idx = bisect_right(self.BIN_EDGES, float(price)) - 1
        return max(0, min(len(self.BIN_EDGES) - 2, idx))

    def _alpha(self, alpha_map: Dict[str, List[float]], trader: str, bin_index: int) -> float:
        values = alpha_map.get(trader)
        if values is None:
            return 0.0
        return float(values[bin_index])
