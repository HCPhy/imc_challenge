"""
bot_v4.py — Round 1 submission
══════════════════════════════════════════════════════════════════════════════
Changes from v3
───────────────
ASH (ASH_COATED_OSMIUM):
  Added an anomaly layer on top of the existing passive MM.

  Each tick, BEFORE placing MM quotes, we check whether the visible book
  offers a fill that is better than the current EWM fair value:

    • cheap ask  (best_ask < fair)  → place an aggressive BUY  at best_ask
    • rich bid   (best_bid > fair)  → place an aggressive SELL at best_bid

  The MM passive quotes are placed afterward with the remaining position
  capacity (so the hard limit is never breached by the two layers combined).

  Backtest result (research/round1_ash.ipynb, ash-combined-backtest cell):
    day −2 : MM 14 502  → combined 16 645  (+2 143)
    day −1 : MM 15 029  → combined 18 344  (+3 315)
    day  0 : MM 14 103  → combined 16 602  (+2 499)
    total  : MM 43 634  → combined 51 591  (+7 957 / +18 %)

PEP (INTARIAN_PEPPER_ROOT):
  Unchanged from v3 — pure buy-and-hold (long 80 from tick 0 → sell at end).

Parameters (tuned by 576-combo sweep on train days −2/−1):
  ASH_HARD_LIMIT = 80, ASH_SOFT_CAP = 80 (= hard limit, no soft cap),
  ASH_ORDER_SIZE = 10, ASH_QUOTE_WIDTH = 7.0,
  ASH_INV_SKEW = 0.01, ASH_FAIR_EWM_SPAN = 10

  Sweep result vs v4 defaults (soft_cap 70→80):
    day −2 : 16 645 → 16 882  (+237)
    day −1 : 18 344 → 18 418  (+74)
    day  0 : 16 602 → 16 791  (+189, holdout)
    total  : 51 591 → 52 091  (+500 / +1 %)
"""

import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
    POSITION_LIMITS = {
        "ASH_COATED_OSMIUM":     80,
        "INTARIAN_PEPPER_ROOT":  80,
    }

    # ── ASH parameters ───────────────────────────────────────────────────────
    ASH_PRODUCT        = "ASH_COATED_OSMIUM"
    ASH_HARD_LIMIT     = 80
    ASH_SOFT_CAP       = 80   # tuned by sweep: equals hard limit → no soft cap needed with anomaly layer
    ASH_ORDER_SIZE     = 10
    ASH_QUOTE_WIDTH    = 7.0
    ASH_INV_SKEW       = 0.01
    ASH_FAIR_EWM_SPAN  = 10

    # ── PEP parameters ───────────────────────────────────────────────────────
    PEP_PRODUCT      = "INTARIAN_PEPPER_ROOT"
    PEP_HARD_LIMIT   = 80
    PEP_UNITS        = 80
    PEP_ORDER_SIZE   = 10
    PEP_T_ENTRY_END  = 99_990   # first 10 % of day
    PEP_T_EXIT_START = 999_000  # final 10 ticks

    def __init__(self):
        self._ash_alpha = 2.0 / (self.ASH_FAIR_EWM_SPAN + 1.0)

    # ── Entry point ──────────────────────────────────────────────────────────

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {p: [] for p in state.order_depths}
        td = self._read(state.traderData)

        ash_depth = state.order_depths.get(self.ASH_PRODUCT)
        if ash_depth is not None:
            pos = state.position.get(self.ASH_PRODUCT, 0)
            orders, ash_fair = self._trade_ash(ash_depth, pos, td.get("ash_fair"))
            result[self.ASH_PRODUCT] = orders
            if ash_fair is not None:
                td["ash_fair"] = ash_fair

        pep_depth = state.order_depths.get(self.PEP_PRODUCT)
        if pep_depth is not None:
            pos = state.position.get(self.PEP_PRODUCT, 0)
            result[self.PEP_PRODUCT] = self._trade_pep(pep_depth, pos, state.timestamp)

        return result, 0, json.dumps(td, separators=(",", ":"))

    # ── ASH: anomaly layer + passive MM ──────────────────────────────────────

    def _trade_ash(
        self,
        order_depth: OrderDepth,
        position: int,
        prev_fair: Optional[float],
    ) -> Tuple[List[Order], Optional[float]]:
        orders: List[Order] = []

        mid = self._two_sided_mid(order_depth)
        if mid is None and prev_fair is None:
            return orders, None
        fair = self._ewm(prev_fair, mid) if mid is not None else float(prev_fair)

        best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None
        best_bid = max(order_depth.buy_orders)  if order_depth.buy_orders  else None

        # ── Layer 1: anomaly fills (aggressive) ──────────────────────────────
        # Buy below fair / sell above fair before placing passive quotes.
        # Track how much capacity each anomaly order consumes so the MM layer
        # uses only the remaining room.
        anomaly_buy  = 0
        anomaly_sell = 0

        if best_ask is not None and best_ask < fair and position < self.ASH_HARD_LIMIT:
            ask_vol = order_depth.sell_orders[best_ask]   # negative in IMC convention
            avail   = min(abs(ask_vol), self.ASH_HARD_LIMIT - position, self.ASH_ORDER_SIZE)
            if avail > 0:
                orders.append(Order(self.ASH_PRODUCT, best_ask, avail))
                anomaly_buy = avail

        if best_bid is not None and best_bid > fair and position > -self.ASH_HARD_LIMIT:
            bid_vol = order_depth.buy_orders[best_bid]    # positive in IMC convention
            avail   = min(bid_vol, self.ASH_HARD_LIMIT + position, self.ASH_ORDER_SIZE)
            if avail > 0:
                orders.append(Order(self.ASH_PRODUCT, best_bid, -avail))
                anomaly_sell = avail

        # ── Layer 2: passive MM quotes ────────────────────────────────────────
        # Adjust the effective position to account for the anomaly orders just
        # placed — they will almost certainly fill this tick.
        effective_pos = position + anomaly_buy - anomaly_sell
        reservation   = fair - self.ASH_INV_SKEW * effective_pos
        bid_q, ask_q  = self._quote_around(order_depth, reservation, self.ASH_QUOTE_WIDTH)
        buy_qty, sell_qty = self._soft_cap(
            effective_pos, self.ASH_SOFT_CAP, self.ASH_HARD_LIMIT, self.ASH_ORDER_SIZE
        )

        if buy_qty > 0:
            orders.append(Order(self.ASH_PRODUCT, bid_q,  buy_qty))
        if sell_qty > 0:
            orders.append(Order(self.ASH_PRODUCT, ask_q, -sell_qty))

        return orders, fair

    # ── PEP: buy-and-hold ────────────────────────────────────────────────────

    def _trade_pep(
        self,
        order_depth: OrderDepth,
        position: int,
        timestamp: int,
    ) -> List[Order]:
        best_bid = max(order_depth.buy_orders)  if order_depth.buy_orders  else None
        best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None

        if timestamp <= self.PEP_T_ENTRY_END and position < self.PEP_UNITS:
            want = min(self.PEP_ORDER_SIZE, self.PEP_UNITS - position)
            if want > 0 and best_ask is not None:
                return [Order(self.PEP_PRODUCT, best_ask, want)]

        elif timestamp >= self.PEP_T_EXIT_START and position > 0:
            want = min(self.PEP_ORDER_SIZE, position)
            if want > 0 and best_bid is not None:
                return [Order(self.PEP_PRODUCT, best_bid, -want)]

        return []

    # ── Shared helpers ───────────────────────────────────────────────────────

    def _two_sided_mid(self, order_depth: OrderDepth) -> Optional[float]:
        best_bid = max(order_depth.buy_orders)  if order_depth.buy_orders  else None
        best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None
        if best_bid is not None and best_ask is not None:
            return 0.5 * (best_bid + best_ask)
        return None

    def _ewm(self, prev: Optional[float], cur: float) -> float:
        if prev is None or not math.isfinite(float(prev)):
            return float(cur)
        return self._ash_alpha * float(cur) + (1.0 - self._ash_alpha) * float(prev)

    def _quote_around(
        self,
        order_depth: OrderDepth,
        reservation: float,
        width: float,
    ) -> Tuple[int, int]:
        bid_q = math.floor(reservation - width)
        ask_q = math.ceil(reservation + width)
        best_bid = max(order_depth.buy_orders)  if order_depth.buy_orders  else None
        best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None
        if best_ask is not None:
            bid_q = min(bid_q, best_ask - 1)
        if best_bid is not None:
            ask_q = max(ask_q, best_bid + 1)
        if bid_q >= ask_q:
            m = round(reservation)
            bid_q, ask_q = m - 1, m + 1
        return int(bid_q), int(ask_q)

    def _soft_cap(
        self,
        position: int,
        soft_cap: int,
        hard_limit: int,
        order_size: int,
    ) -> Tuple[int, int]:
        cap  = min(hard_limit, soft_cap)
        buy  = min(order_size, max(0, cap - int(position)))
        sell = min(order_size, max(0, cap + int(position)))
        return int(buy), int(sell)

    def _read(self, raw: str) -> dict:
        if not raw:
            return {}
        try:
            data = json.loads(raw)
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}
