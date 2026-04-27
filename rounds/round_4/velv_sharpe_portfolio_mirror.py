"""
Round 4 VELVETFRUIT_EXTRACT portfolio mirror bot.

This mirrors a long/short portfolio of named traders, where the weights come
from the notebook's VELVETFRUIT_EXTRACT Sharpe portfolio:

    weight_i ∝ Sharpe_i
    positive Sharpe -> mirror that trader
    negative Sharpe -> oppose that trader

The bot scans state.market_trades["VELVETFRUIT_EXTRACT"] each tick, converts
the reference tape into a signed weighted signal, and sends one capped order at
the size-weighted average reference price.

Because the portfolio weights are fractional, we keep a small carry in
traderData so sub-integer signal accumulates over time instead of being lost.
"""
import json
import math
from typing import Dict, List, Tuple

from datamodel import Order, TradingState


class Trader:
    SYMBOL = "VELVETFRUIT_EXTRACT"

    # Notebook-derived gross-normalized long/short Sharpe portfolio weights.
    TRADER_WEIGHTS: Dict[str, float] = {
        "Mark 01": 0.2356,
        "Mark 14": 0.1876,
        "Mark 49": 0.0456,
        "Mark 22": 0.0372,
        "Mark 67": -0.0406,
        "Mark 55": -0.4534,
    }

    # Single aggressiveness knob for the whole portfolio. Round-4 sweep:
    # 1.9 was the best tested value on the 3 historical datasets.
    SIGNAL_SCALE: float = 1.9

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

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {}

        tape = state.market_trades.get(self.SYMBOL, [])
        signal, ref_price = self._signal(tape)

        carry = float(trader_data.get("signal_carry", 0.0))
        raw_signal = float(self.SIGNAL_SCALE) * float(signal) + carry
        signal_int = self._truncate_toward_zero(raw_signal)
        trader_data["signal_carry"] = raw_signal - float(signal_int)

        if signal_int == 0 or ref_price <= 0.0:
            return result, 0, self._write_trader_data(trader_data)

        position = int(state.position.get(self.SYMBOL, 0))
        limit = int(self.POSITION_LIMITS[self.SYMBOL])
        price = int(round(ref_price))

        if signal_int > 0:
            qty = min(signal_int, limit - position)
            if qty > 0:
                result[self.SYMBOL] = [Order(self.SYMBOL, price, qty)]
        else:
            qty = min(-signal_int, limit + position)
            if qty > 0:
                result[self.SYMBOL] = [Order(self.SYMBOL, price, -qty)]

        return result, 0, self._write_trader_data(trader_data)

    def _signal(self, tape) -> Tuple[float, float]:
        net = 0.0
        notional = 0.0
        gross = 0.0

        for trade in tape:
            qty = int(trade.quantity)
            price = float(trade.price)
            buyer_weight = float(self.TRADER_WEIGHTS.get(str(trade.buyer), 0.0))
            seller_weight = float(self.TRADER_WEIGHTS.get(str(trade.seller), 0.0))

            contrib = qty * (buyer_weight - seller_weight)
            if contrib == 0.0:
                continue

            net += contrib
            notional += abs(contrib) * price
            gross += abs(contrib)

        ref_price = notional / gross if gross else 0.0
        return net, ref_price

    def _truncate_toward_zero(self, value: float) -> int:
        if value > 0.0:
            return int(math.floor(value))
        if value < 0.0:
            return int(math.ceil(value))
        return 0

    def _read_trader_data(self, raw: str) -> Dict[str, float]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except Exception:
            return {}
        if not isinstance(parsed, dict):
            return {}

        out: Dict[str, float] = {}
        carry = self._sanitize_number(parsed.get("signal_carry"), default=None)
        if carry is not None:
            out["signal_carry"] = carry
        return out

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact: Dict[str, float] = {}
        carry = self._sanitize_number(trader_data.get("signal_carry"), default=None)
        if carry is not None:
            compact["signal_carry"] = round(carry, 6)
        return json.dumps(compact, separators=(",", ":"))

    def _sanitize_number(self, value, default):
        try:
            numeric = float(value)
        except Exception:
            return default
        if not math.isfinite(numeric):
            return default
        return numeric
