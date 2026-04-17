import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
    POSITION_LIMITS = {
        "ASH_COATED_OSMIUM": 80,
        "INTARIAN_PEPPER_ROOT": 80,
    }

    # ── ASH parameters (unchanged from ash_bot.py) ───────────────────────────
    ASH_PRODUCT = "ASH_COATED_OSMIUM"
    ASH_HARD_LIMIT = 80
    ASH_SOFT_CAP = 70
    ASH_ORDER_SIZE = 10
    ASH_QUOTE_WIDTH = 7.0
    ASH_INV_SKEW = 0.01
    ASH_FAIR_EWM_SPAN = 10

    # ── PEP parameters (tuned via full 2500-point sweep in research/round1/round1_pep.ipynb) ──
    # Sweep: train days −2/−1, score = min_equity + 0.25·mean − 0.5·std − 8·max_pos
    # Best: quote_width=5.0, inv_skew=0.05, resid_skew=0.3, soft_cap=40, order_size=10
    #   train_score=6754  train_mean=12458  train_min=6793  max_pos=40
    # Note: soft_cap=40 wins by 1 position unit in the penalty term; equity is
    #   equivalent up to ~80 units vs soft_cap=70/80 — conservative choice kept.
    PEP_PRODUCT = "INTARIAN_PEPPER_ROOT"
    PEP_HARD_LIMIT = 80
    PEP_SOFT_CAP = 40
    PEP_ORDER_SIZE = 10
    PEP_QUOTE_WIDTH = 5.0
    PEP_INV_SKEW = 0.05
    PEP_RESID_SKEW = 0.3
    PEP_K = 0.001  # universal drift slope (timestamp units)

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

    # ── ASH: EWM fair value, no directional signal ───────────────────────────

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

    # ── PEP: collapse-line fair value + residual skew ────────────────────────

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

        # Detect day restart: timestamp resets to 0 while traderData persists.
        if timestamp < prev_ts:
            mid0_est = None
            n_obs = 0

        mid = self._two_sided_mid(order_depth)

        # Online running-mean estimate of mid0_day.
        # mid0_day = E[mid − k*t], which converges in ~3 ticks.
        if mid is not None:
            de_trended = mid - self.PEP_K * timestamp
            if mid0_est is None:
                mid0_est = de_trended
                n_obs = 1
            else:
                n_obs += 1
                mid0_est += (de_trended - mid0_est) / n_obs

        td_out = {"pep_mid0": mid0_est, "pep_n": n_obs, "pep_prev_ts": timestamp}

        if mid0_est is None:
            return orders, td_out

        # Fair value: the universal collapse line
        fair = mid0_est + self.PEP_K * timestamp

        # Residual: signed distance of current mid from the collapse line.
        # φ ≈ 0.085, so this mean-reverts in < 1 tick — keeps the skew honest.
        r = (mid - fair) if mid is not None else 0.0

        reservation = fair - self.PEP_INV_SKEW * position - self.PEP_RESID_SKEW * r
        bid_q, ask_q = self._quote_around(order_depth, reservation, self.PEP_QUOTE_WIDTH)
        buy_qty, sell_qty = self._soft_cap(position, self.PEP_SOFT_CAP, self.PEP_HARD_LIMIT, self.PEP_ORDER_SIZE)
        if buy_qty > 0:
            orders.append(Order(self.PEP_PRODUCT, bid_q, buy_qty))
        if sell_qty > 0:
            orders.append(Order(self.PEP_PRODUCT, ask_q, -sell_qty))

        return orders, td_out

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
        # Stay passive: never cross the visible BBO.
        if best_ask is not None:
            bid_q = min(bid_q, best_ask - 1)
        if best_bid is not None:
            ask_q = max(ask_q, best_bid + 1)
        # Guarantee a valid spread.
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
