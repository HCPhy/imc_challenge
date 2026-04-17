"""
bot_v4.py — Round 1 submission
══════════════════════════════════════════════════════════════════════════════
Changes from v3
───────────────
ASH (ASH_COATED_OSMIUM):
  Two-layer strategy: anomaly fills (aggressive) + passive MM.

  Layer 1 — Anomaly fills:
    Each tick, BEFORE placing MM quotes, check whether the visible book
    offers a fill better than the EWM fair value:
      • cheap ask  (best_ask < fair)  → aggressive BUY  at best_ask
      • rich bid   (best_bid > fair)  → aggressive SELL at best_bid
    Capped at ±ASH_ANOMALY_CAP (50) to stay in the bilateral trading range
    and avoid pinning position at the hard limit.

  Layer 2 — Passive MM:
    Quote around a skewed reservation price using the remaining capacity.
    effective_pos accounts for pending anomaly fills this tick.

PEP (INTARIAN_PEPPER_ROOT):
  Unchanged from v3 — pure buy-and-hold (long 80 from tick 0 → sell at end).

Parameters (8 064-combo sweep on train days −2/−1, held out day 0):
  ASH_HARD_LIMIT       = 80
  ASH_SOFT_CAP         = 80   (= hard limit; MM uses full range)
  ASH_ANOMALY_CAP      = 50   (anomaly cap; keeps position bilateral)
  ASH_MM_ORDER_SIZE    = 13   (tuned; larger than anomaly size)
  ASH_ANOMALY_SIZE     = 10
  ASH_QUOTE_WIDTH      = 7.0
  ASH_INV_SKEW         = 0.01
  ASH_FAIR_EWM_SPAN    = 10

  Train result (days −2/−1):  mean 17 810,  min 17 095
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
    ASH_PRODUCT          = "ASH_COATED_OSMIUM"
    ASH_HARD_LIMIT       = 80
    ASH_SOFT_CAP         = 80    # MM soft cap (= hard limit; no taper)
    ASH_ANOMALY_CAP      = 50    # anomaly layer position cap
    ASH_MM_ORDER_SIZE    = 13    # MM quote size (sweep-tuned)
    ASH_ANOMALY_SIZE     = 10    # anomaly fill size
    ASH_QUOTE_WIDTH      = 7.0
    ASH_INV_SKEW         = 0.01
    ASH_FAIR_EWM_SPAN    = 10

    # ── PEP parameters ───────────────────────────────────────────────────────
    PEP_PRODUCT      = "INTARIAN_PEPPER_ROOT"
    PEP_HARD_LIMIT   = 80
    PEP_UNITS        = 80
    PEP_ORDER_SIZE   = 10
    PEP_K            = 0.001
    PEP_ENTRY_EDGE   = 9.5      # buy early asks only if not too rich vs drift fair
    PEP_ANOMALY_EDGE = 0.0      # after entry, only buy asks strictly below fair
    PEP_T_FORCE_BUY  = 5_000    # fallback so the +80 drift position is not missed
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
            orders, pep_td = self._trade_pep(
                pep_depth,
                pos,
                state.timestamp,
                td.get("pep_mid0"),
                int(td.get("pep_n", 0)),
                int(td.get("pep_prev_ts", -1)),
            )
            result[self.PEP_PRODUCT] = orders
            td.update(pep_td)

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

        # ── Layer 1: anomaly fills (aggressive, capped at ±ASH_ANOMALY_CAP) ──
        anomaly_buy  = 0
        anomaly_sell = 0

        if best_ask is not None and best_ask < fair and position < self.ASH_ANOMALY_CAP:
            ask_vol = order_depth.sell_orders[best_ask]   # negative in IMC convention
            avail   = min(abs(ask_vol), self.ASH_ANOMALY_CAP - position, self.ASH_ANOMALY_SIZE)
            if avail > 0:
                orders.append(Order(self.ASH_PRODUCT, best_ask, avail))
                anomaly_buy = avail

        if best_bid is not None and best_bid > fair and position > -self.ASH_ANOMALY_CAP:
            bid_vol = order_depth.buy_orders[best_bid]    # positive in IMC convention
            avail   = min(bid_vol, self.ASH_ANOMALY_CAP + position, self.ASH_ANOMALY_SIZE)
            if avail > 0:
                orders.append(Order(self.ASH_PRODUCT, best_bid, -avail))
                anomaly_sell = avail

        # ── Layer 2: passive MM quotes ────────────────────────────────────────
        effective_pos = position + anomaly_buy - anomaly_sell
        reservation   = fair - self.ASH_INV_SKEW * effective_pos
        bid_q, ask_q  = self._quote_around(order_depth, reservation, self.ASH_QUOTE_WIDTH)
        buy_qty, sell_qty = self._soft_cap(
            effective_pos, self.ASH_SOFT_CAP, self.ASH_HARD_LIMIT, self.ASH_MM_ORDER_SIZE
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
        mid0_est: Optional[float],
        n_obs: int,
        prev_ts: int,
    ) -> Tuple[List[Order], dict]:
        orders: List[Order] = []

        if timestamp < prev_ts:
            mid0_est = None
            n_obs = 0

        mid = self._two_sided_mid(order_depth)
        if mid is not None:
            de_trended = mid - self.PEP_K * timestamp
            if mid0_est is None:
                mid0_est = de_trended
                n_obs = 1
            else:
                n_obs += 1
                mid0_est += (de_trended - mid0_est) / n_obs

        td_out = {
            "pep_mid0": mid0_est,
            "pep_n": n_obs,
            "pep_prev_ts": timestamp,
        }

        best_bid = max(order_depth.buy_orders)  if order_depth.buy_orders  else None
        best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None
        fair = None if mid0_est is None else mid0_est + self.PEP_K * timestamp

        if timestamp >= self.PEP_T_EXIT_START and position > 0:
            want = min(self.PEP_ORDER_SIZE, position)
            if want > 0 and best_bid is not None:
                orders.append(Order(self.PEP_PRODUCT, best_bid, -want))
            return orders, td_out

        if position >= self.PEP_UNITS or best_ask is None:
            return orders, td_out

        buy_ok = False
        if timestamp <= self.PEP_T_ENTRY_END:
            buy_ok = (
                fair is None
                or best_ask <= fair + self.PEP_ENTRY_EDGE
                or timestamp >= self.PEP_T_FORCE_BUY
            )
        elif fair is not None:
            buy_ok = best_ask < fair - self.PEP_ANOMALY_EDGE

        if buy_ok:
            want = min(self.PEP_ORDER_SIZE, self.PEP_UNITS - position)
            if want > 0:
                orders.append(Order(self.PEP_PRODUCT, best_ask, want))

        return orders, td_out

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
