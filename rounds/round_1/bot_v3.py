import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
    POSITION_LIMITS = {
        "ASH_COATED_OSMIUM": 80,
        "INTARIAN_PEPPER_ROOT": 80,
    }

    # ── ASH: unchanged passive market maker ──────────────────────────────────
    ASH_PRODUCT = "ASH_COATED_OSMIUM"
    ASH_HARD_LIMIT = 80
    ASH_SOFT_CAP = 70
    ASH_ORDER_SIZE = 10
    ASH_QUOTE_WIDTH = 7.0
    ASH_INV_SKEW = 0.01
    ASH_FAIR_EWM_SPAN = 10

    # ── PEP: pure buy-and-hold ────────────────────────────────────────────────
    # PEP drifts up ~1 000 price units every day (k = 0.001 per tick × 999 900
    # ticks).  The right move is simply to be long the full 80-unit limit for as
    # much of the day as possible and sell at the very end.
    #
    # Entry window : first 10 % of day  (ts ≤  99 990) → buy at best_ask
    # Hold window  : rest of day until final 10 ticks   → no orders
    # Exit window  : final 10 ticks     (ts ≥ 999 000) → sell at best_bid
    #
    # Liquidity check (from research/round1/round1_pep.ipynb):
    #   cumulative bid depth hits 80 units within 3–6 ticks of ts=999 000,
    #   so 10 ticks gives ~1.7× safety margin.
    #
    # Expected gross gain per day: 80 × 0.001 × (999 000/999 900) × 999 900 ≈ 79 920
    # Round-trip spread cost:      80 × 13                                    ≈  1 040
    # Net                                                                      ≈ 78 880
    PEP_PRODUCT = "INTARIAN_PEPPER_ROOT"
    PEP_HARD_LIMIT = 80
    PEP_UNITS = 80           # target long position (full budget)
    PEP_ORDER_SIZE = 10      # units to buy / sell per tick
    PEP_T_ENTRY_END  = 99_990   # 10 % × 999 900
    PEP_T_EXIT_START = 999_000  # final 10 ticks (999 000, 999 100, …, 999 900)

    def __init__(self):
        self._ash_alpha = 2.0 / (self.ASH_FAIR_EWM_SPAN + 1.0)

    # ── Entry point ──────────────────────────────────────────────────────────

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {p: [] for p in state.order_depths}
        td = self._read(state.traderData)

        # ── ASH ──────────────────────────────────────────────────────────────
        ash_depth = state.order_depths.get(self.ASH_PRODUCT)
        if ash_depth is not None:
            pos = state.position.get(self.ASH_PRODUCT, 0)
            orders, ash_fair = self._trade_ash(ash_depth, pos, td.get("ash_fair"))
            result[self.ASH_PRODUCT] = orders
            if ash_fair is not None:
                td["ash_fair"] = ash_fair

        # ── PEP ──────────────────────────────────────────────────────────────
        pep_depth = state.order_depths.get(self.PEP_PRODUCT)
        if pep_depth is not None:
            pos = state.position.get(self.PEP_PRODUCT, 0)
            result[self.PEP_PRODUCT] = self._trade_pep(pep_depth, pos, state.timestamp)

        return result, 0, json.dumps(td, separators=(",", ":"))

    # ── ASH ──────────────────────────────────────────────────────────────────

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
        reservation = fair - self.ASH_INV_SKEW * position
        bid_q, ask_q = self._quote_around(order_depth, reservation, self.ASH_QUOTE_WIDTH)
        buy_qty, sell_qty = self._soft_cap(position, self.ASH_SOFT_CAP, self.ASH_HARD_LIMIT, self.ASH_ORDER_SIZE)
        if buy_qty > 0:
            orders.append(Order(self.ASH_PRODUCT, bid_q, buy_qty))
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
        best_bid = max(order_depth.buy_orders) if order_depth.buy_orders else None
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
        best_bid = max(order_depth.buy_orders) if order_depth.buy_orders else None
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
        best_bid = max(order_depth.buy_orders) if order_depth.buy_orders else None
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
        cap = min(hard_limit, soft_cap)
        buy = min(order_size, max(0, cap - int(position)))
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
