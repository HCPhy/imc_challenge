"""
Round 4 VEV_4000 trader based on the notebook's rank-2 SVD(A) signal.

This mirrors the Hydro / VELV signal-only bots:
- fit the trader-by-price-bin signal offline from the section 14 notebook study
- score each VEV_4000 tape print with buyer_alpha - seller_alpha
- aggregate into a per-timestamp net signal
- map larger |signal| into larger size so rare high-confidence states get room
"""
import math
from bisect import bisect_right
from typing import Dict, List, Tuple

from datamodel import Order, TradingState


class Trader:
    SYMBOL = "VEV_4000"

    SIGNAL_SCALE: float = 1.4
    SCORE_THRESHOLD: float = 0.0
    ENTRY_ABS_SIGNAL: float = 10.0
    SIGNAL_PER_LOT: float = 10.0
    SIZE_POWER: float = 1.0
    MIN_ACTIVE_SIZE: int = 1
    MAX_ORDER_SIZE: int = 80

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
        1182.0,
        1192.6667,
        1203.3333,
        1214.0,
        1224.6667,
        1235.3333,
        1246.0,
        1256.6667,
        1267.3333,
        1278.0,
        1288.6667,
        1299.3333,
        1310.0,
    ]

    BUY_ALPHA: Dict[str, List[float]] = {
        "Mark 01": [0.0] * 12,
        "Mark 14": [0.0, 26.2857, 24.5, 15.2917, 15.18, 6.2544, 3.9314, -2.6538, 0.0, 0.0, 0.0, 0.0],
        "Mark 22": [0.0] * 12,
        "Mark 38": [0.0, 0.0, 0.0, 3.4375, 1.5769, -2.6, -5.7727, -12.25, -21.2333, -27.5526, -23.3, 0.0],
        "Mark 49": [0.0] * 12,
        "Mark 55": [0.0] * 12,
        "Mark 67": [0.0] * 12,
    }

    SELL_ALPHA: Dict[str, List[float]] = {
        "Mark 01": [0.0] * 12,
        "Mark 14": [0.0, 0.0, 0.0, -3.4375, -1.0, 2.4138, 5.7727, 12.25, 21.2333, 27.5526, 23.3, 0.0],
        "Mark 22": [0.0] * 12,
        "Mark 38": [0.0, -26.2857, -24.5, -15.2917, -14.6471, -6.2544, -3.9314, 2.6538, 0.0, 0.0, 0.0, 0.0],
        "Mark 49": [0.0] * 12,
        "Mark 55": [0.0] * 12,
        "Mark 67": [0.0] * 12,
    }

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {}

        tape = state.market_trades.get(self.SYMBOL, [])
        signal, ref_price = self._signal(tape)
        signed_size = self._size_from_signal(float(self.SIGNAL_SCALE) * float(signal))

        if signed_size == 0 or ref_price <= 0.0:
            return result, 0, ""

        position = int(state.position.get(self.SYMBOL, 0))
        limit = int(self.POSITION_LIMITS[self.SYMBOL])
        price = int(round(ref_price))

        if signed_size > 0:
            qty = min(signed_size, limit - position)
            if qty > 0:
                result[self.SYMBOL] = [Order(self.SYMBOL, price, qty)]
        else:
            qty = min(-signed_size, limit + position)
            if qty > 0:
                result[self.SYMBOL] = [Order(self.SYMBOL, price, -qty)]

        return result, 0, ""

    def _signal(self, tape) -> Tuple[float, float]:
        net = 0.0
        notional = 0.0
        gross = 0.0

        for trade in tape:
            qty = int(trade.quantity)
            price = float(trade.price)
            bin_index = self._price_bin_index(price)
            if bin_index is None:
                continue

            buyer_alpha = self._alpha(self.BUY_ALPHA, str(trade.buyer), bin_index)
            seller_alpha = self._alpha(self.SELL_ALPHA, str(trade.seller), bin_index)
            score = buyer_alpha - seller_alpha
            if abs(score) < float(self.SCORE_THRESHOLD):
                continue

            contrib = float(qty) * float(score)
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
