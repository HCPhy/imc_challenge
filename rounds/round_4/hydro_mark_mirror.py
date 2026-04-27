"""
Toy bot for round 4 — HYDROGEL_PACK only.

Strategy: long Mark 14's behavior, short Mark 38's behavior.
Per tick we scan state.market_trades['HYDROGEL_PACK'] and build a signed
signal:

    + qty for every unit Mark 14 buys           (mirror long)
    - qty for every unit Mark 14 sells          (mirror long)
    - qty for every unit Mark 38 buys           (mirror short / opposite)
    + qty for every unit Mark 38 sells          (mirror short / opposite)

Unlike the VEV_6k bot where Mark 01 and Mark 22 were always opposite sides of
the same prints, Mark 14 and Mark 38 trade HYDROGEL independently, so
LONG_COEF and SHORT_COEF are genuinely independent knobs.
"""
from typing import Dict, List, Tuple

from datamodel import Order, TradingState


class Trader:
    SYMBOL = "HYDROGEL_PACK"
    LONG_TRADER = "Mark 14"
    SHORT_TRADER = "Mark 38"

    # Per-side intensity coefficients in [0, 1]. Tuned via 3-day grid sweep:
    # PnL plateaus around (0.3-1.0, 0.7); 0.7/0.7 sits comfortably on the
    # plateau and keeps inventory mid-range. Mark 14 and Mark 38 are usually
    # on opposite sides of the same trade, so either signal alone (1.0/0.0
    # or 0.0/1.0) recovers ~99% of the optimum.
    LONG_COEF: float = 0.7
    SHORT_COEF: float = 0.7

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
        for tr in tape:
            qty = int(tr.quantity)
            price = float(tr.price)
            contrib = 0.0
            if tr.buyer == self.LONG_TRADER:
                contrib += qty * self.LONG_COEF
            if tr.seller == self.LONG_TRADER:
                contrib -= qty * self.LONG_COEF
            if tr.buyer == self.SHORT_TRADER:
                contrib -= qty * self.SHORT_COEF
            if tr.seller == self.SHORT_TRADER:
                contrib += qty * self.SHORT_COEF
            if contrib != 0.0:
                net += contrib
                notional += abs(contrib) * price
                gross += abs(contrib)
        ref = notional / gross if gross else 0.0
        return net, ref

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {}
        sym = self.SYMBOL
        tape = state.market_trades.get(sym, [])
        sig, ref_price = self._signal(tape)
        if sig == 0.0:
            return result, 0, ""

        pos = state.position.get(sym, 0)
        limit = self.POSITION_LIMITS[sym]
        sig_int = int(round(sig))
        price = int(round(ref_price))

        if sig_int > 0:
            qty = min(sig_int, limit - pos)
            if qty > 0:
                result[sym] = [Order(sym, price, qty)]
        elif sig_int < 0:
            qty = min(-sig_int, limit + pos)
            if qty > 0:
                result[sym] = [Order(sym, price, -qty)]

        return result, 0, ""
