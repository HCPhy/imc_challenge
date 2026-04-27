"""
Simple round 4 VEV_4000 mirror bot.

Strategy: long Mark 14's behavior, short Mark 38's behavior.
Each tick we scan state.market_trades["VEV_4000"] and build a signed signal:

    + qty for every unit Mark 14 buys           (mirror long)
    - qty for every unit Mark 14 sells          (mirror long)
    - qty for every unit Mark 38 buys           (mirror short / opposite)
    + qty for every unit Mark 38 sells          (mirror short / opposite)

Net positive signal -> BUY VEV_4000.
Net negative signal -> SELL VEV_4000.

Orders are placed at the size-weighted average price of the reference tape
events that generated the signal, clipped only by the product position limit.
"""
from typing import Dict, List, Tuple

from datamodel import Order, TradingState


class Trader:
    SYMBOL = "VEV_4000"
    LONG_TRADER = "Mark 14"
    SHORT_TRADER = "Mark 38"

    # Keep these as knobs so you can easily damp or amplify either side later.
    LONG_COEF: float = 1.0
    SHORT_COEF: float = 1.0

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

    def _signal(self, tape) -> Tuple[float, float]:
        net = 0.0
        notional = 0.0
        gross = 0.0

        for trade in tape:
            qty = int(trade.quantity)
            price = float(trade.price)
            contrib = 0.0

            if trade.buyer == self.LONG_TRADER:
                contrib += qty * self.LONG_COEF
            if trade.seller == self.LONG_TRADER:
                contrib -= qty * self.LONG_COEF
            if trade.buyer == self.SHORT_TRADER:
                contrib -= qty * self.SHORT_COEF
            if trade.seller == self.SHORT_TRADER:
                contrib += qty * self.SHORT_COEF

            if contrib != 0.0:
                net += contrib
                notional += abs(contrib) * price
                gross += abs(contrib)

        ref_price = notional / gross if gross else 0.0
        return net, ref_price

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {}
        tape = state.market_trades.get(self.SYMBOL, [])
        signal, ref_price = self._signal(tape)
        if signal == 0.0:
            return result, 0, ""

        position = int(state.position.get(self.SYMBOL, 0))
        limit = int(self.POSITION_LIMITS[self.SYMBOL])
        price = int(round(ref_price))
        signal_int = int(round(signal))

        if signal_int > 0:
            qty = min(signal_int, limit - position)
            if qty > 0:
                result[self.SYMBOL] = [Order(self.SYMBOL, price, qty)]
        elif signal_int < 0:
            qty = min(-signal_int, limit + position)
            if qty > 0:
                result[self.SYMBOL] = [Order(self.SYMBOL, price, -qty)]

        return result, 0, ""
