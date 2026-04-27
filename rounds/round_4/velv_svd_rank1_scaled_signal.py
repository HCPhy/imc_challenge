"""
Round 4 VELVETFRUIT_EXTRACT trader: rank-1 SVD(A) signal with score-aware sizing.

This is the pure-signal counterpart to the scaled VELV signal+MM experiment.
There is no MM layer here: only the notebook's rank-1 SVD tape signal, mapped
into order size through a tunable score-to-size curve so weak signals do not
crowd inventory ahead of rarer, higher-confidence states.
"""
import math
from bisect import bisect_right
from typing import Dict, List, Tuple

from datamodel import Order, TradingState


class Trader:
    SYMBOL = "VELVETFRUIT_EXTRACT"

    SIGNAL_SCALE: float = 1.0
    SCORE_THRESHOLD: float = 0.0
    ENTRY_ABS_SIGNAL: float = 25.0
    SIGNAL_PER_LOT: float = 0.5
    SIZE_POWER: float = 1.0
    MIN_ACTIVE_SIZE: int = 1
    MAX_ORDER_SIZE: int = 100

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
        5190.0,
        5198.8333,
        5207.6667,
        5216.5,
        5225.3333,
        5234.1667,
        5243.0,
        5251.8333,
        5260.6667,
        5269.5,
        5278.3333,
        5287.1667,
        5296.0,
    ]

    BUY_ALPHA: Dict[str, List[float]] = {
        "Mark 01": [14.7888, 0.0, 13.0032, 11.1912, 9.5921, 5.2584, 0.0930, -3.2926, -9.9300, -18.1913, -22.8291, 0.0],
        "Mark 14": [15.2982, 13.8426, 15.5320, 9.7113, 7.8070, 4.9501, 0.0844, -2.9497, -11.2524, -20.2490, -16.6986, 0.0],
        "Mark 22": [0.0, 0.0, 0.0, 10.6503, 10.6785, 5.4716, 0.0, -3.1744, 0.0, 0.0, 0.0, 0.0],
        "Mark 38": [0.0] * 12,
        "Mark 49": [0.0, 0.0, 0.0, 0.0, 0.0, 4.3097, 0.0662, 0.0, -5.1955, 0.0, 0.0, 0.0],
        "Mark 55": [0.0, 15.3579, 19.1525, 13.5217, 10.2001, 5.5166, 0.0992, -2.9765, -9.5883, -14.6679, -17.3300, -15.1439],
        "Mark 67": [0.0, 0.0, 7.1398, 8.8583, 4.3083, 2.5384, 0.0390, -1.3413, -4.7219, -6.9293, -8.2912, 0.0],
    }

    SELL_ALPHA: Dict[str, List[float]] = {
        "Mark 01": [0.0, -19.0786, -21.2793, -14.7893, -10.4049, -5.7510, -0.2349, 3.0663, 10.1409, 14.5455, 16.7303, 0.0],
        "Mark 14": [0.0, -17.0917, -16.2571, -12.8535, -8.7882, -4.8193, -0.2168, 2.8248, 8.9013, 13.9020, 16.1888, 6.8191],
        "Mark 22": [0.0, 0.0, -7.4500, -11.1853, -5.8655, -3.2334, -0.1314, 1.9661, 6.1494, 9.3938, 8.3694, 0.0],
        "Mark 38": [0.0] * 12,
        "Mark 49": [0.0, 0.0, 0.0, -4.9948, -2.5165, -1.7129, -0.0639, 0.8110, 3.1709, 5.3061, 0.0, 0.0],
        "Mark 55": [-16.7480, -20.4820, -14.9552, -11.1117, -8.4439, -5.0612, -0.2177, 3.2566, 11.1210, 20.1594, 18.6389, 0.0],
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
