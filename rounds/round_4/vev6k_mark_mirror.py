"""
Toy bot for round 4 — VEV_6000 / VEV_6500 only.

Strategy: long Mark 01's behavior, short Mark 22's behavior.
Each tick we look at state.market_trades for the two symbols and build a
signed signal:

    + qty for every unit Mark 01 buys           (mirror long)
    - qty for every unit Mark 01 sells          (mirror long)
    - qty for every unit Mark 22 buys           (mirror short / opposite)
    + qty for every unit Mark 22 sells          (mirror short / opposite)

Net positive signal -> we BUY, negative -> we SELL, sized to min(signal, limit
headroom). Orders are submitted at the size-weighted average price observed
on the triggering tape entries so we match the same prices our reference
traders transacted at.
"""
from typing import Dict, List, Tuple

from datamodel import Order, TradingState


class Trader:
    SYMBOLS: Tuple[str, ...] = ("VEV_6000", "VEV_6500")
    LONG_TRADER = "Mark 01"
    SHORT_TRADER = "Mark 22"

    # Per-side intensity coefficients in [0, 1]. They scale how aggressively we
    # mirror each reference trader. In this dataset Mark 01 and Mark 22 are
    # always on opposite sides of the same VEV_6000/6500 prints, so the two
    # coefs effectively add — only their sum drives behavior. 0.4 + 0.4 keeps
    # the inventory ramping smoothly and only fills near end-of-day; raise
    # toward 1.0 to slam the cap earlier, lower toward 0.3 to never saturate.
    LONG_COEF: float = 0.4
    SHORT_COEF: float = 0.4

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
        """Return (net_signed_qty, size_weighted_ref_price) from the tape.

        Net qty is a float because the per-side coefficients can scale it
        below an integer; the caller rounds before issuing the order.
        """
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
        ref_price = notional / gross if gross else 0.0
        return net, ref_price

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {}

        for sym in self.SYMBOLS:
            tape = state.market_trades.get(sym, [])
            sig, ref_price = self._signal(tape)
            if sig == 0:
                continue

            pos = state.position.get(sym, 0)
            limit = self.POSITION_LIMITS[sym]
            price = int(round(ref_price))
            sig_int = int(round(sig))

            if sig_int > 0:
                qty = min(sig_int, limit - pos)
                if qty > 0:
                    result[sym] = [Order(sym, price, qty)]
            elif sig_int < 0:
                qty = min(-sig_int, limit + pos)
                if qty > 0:
                    result[sym] = [Order(sym, price, -qty)]

        return result, 0, ""
