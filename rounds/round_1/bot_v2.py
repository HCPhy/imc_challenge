import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, Trade, TradingState


class Trader:
    POSITION_LIMITS = {
        "ASH_COATED_OSMIUM": 80,
        "INTARIAN_PEPPER_ROOT": 80,
    }

    # ── ASH parameters (unchanged from round1_bot.py) ────────────────────────
    ASH_PRODUCT = "ASH_COATED_OSMIUM"
    ASH_HARD_LIMIT = 80
    ASH_SOFT_CAP = 70
    ASH_ORDER_SIZE = 10
    ASH_QUOTE_WIDTH = 7.0
    ASH_INV_SKEW = 0.01
    ASH_FAIR_EWM_SPAN = 10

    # ── PEP market-making layer (hard-capped at ±PEP_MM_CAP) ────────────────
    # Same collapse-line strategy as round1_bot.py, but the position budget
    # is now strictly split: MM owns ±40, trend owns 0 → +40.
    PEP_PRODUCT = "INTARIAN_PEPPER_ROOT"
    PEP_HARD_LIMIT = 80       # total position limit (MM + trend combined)
    PEP_MM_CAP = 40           # MM layer hard cap (was soft_cap=40 in v1)
    PEP_ORDER_SIZE = 10
    PEP_QUOTE_WIDTH = 5.0
    PEP_INV_SKEW = 0.05
    PEP_RESID_SKEW = 0.3
    PEP_K = 0.001             # universal daily drift slope (price/tick)

    # ── PEP trend layer ──────────────────────────────────────────────────────
    # PEP mid price rises ~1 000 units per day (k × 999 900 ≈ 1 000).
    # Strategy: buy PEP_TREND_UNITS aggressively in the first 10 % of the day,
    # hold through the middle, then sell aggressively in the last 10 %.
    # Expected gross gain: 40 × 0.001 × 0.8 × 999 900 ≈ 32 000 per day.
    # Round-trip spread cost: 40 × 13 ≈ 520.  Net ≈ 31 480 per day.
    PEP_TREND_UNITS = 40
    PEP_TREND_ORDER_SIZE = 10
    PEP_T_ENTRY_END  = 99_990   # = 10 % × 999 900
    PEP_T_EXIT_START = 899_910  # = 90 % × 999 900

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
            pos_total = state.position.get(self.PEP_PRODUCT, 0)
            own_trades = state.own_trades.get(self.PEP_PRODUCT, [])
            orders, pep_td = self._trade_pep(
                order_depth=pep_depth,
                pos_total=pos_total,
                timestamp=state.timestamp,
                own_trades=own_trades,
                mid0_est=td.get("pep_mid0"),
                n_obs=int(td.get("pep_n", 0)),
                prev_ts=int(td.get("pep_prev_ts", -1)),
                trend_pos=int(td.get("pep_trend_pos", 0)),
                prev_bid_q=td.get("pep_prev_bid_q"),
                prev_ask_q=td.get("pep_prev_ask_q"),
            )
            result[self.PEP_PRODUCT] = orders
            td.update(pep_td)

        return result, 0, json.dumps(td, separators=(",", ":"))

    # ── ASH: EWM fair value, inventory-skewed passive market making ──────────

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

    # ── PEP: two-layer strategy ───────────────────────────────────────────────
    #
    # Layer 1 — MM (passive, hard-capped ±PEP_MM_CAP):
    #   Quotes around the collapse-line fair value with inventory + residual skew.
    #
    # Layer 2 — Trend (aggressive, 0 → +PEP_TREND_UNITS):
    #   Entry window (ts ≤ PEP_T_ENTRY_END):  buy at best_ask each tick.
    #   Hold window:                           no trend orders.
    #   Exit window (ts ≥ PEP_T_EXIT_START):  sell at best_bid each tick.
    #
    # Trend position is tracked via own_trades from the previous tick.
    # Aggressive fills (trend) appear at prices strictly above the passive MM
    # bid_q (buys) or strictly below the passive MM ask_q (sells), so the two
    # layers can be cleanly distinguished in own_trades.

    def _trade_pep(
        self,
        order_depth: OrderDepth,
        pos_total: int,
        timestamp: int,
        own_trades: List[Trade],
        mid0_est: Optional[float],
        n_obs: int,
        prev_ts: int,
        trend_pos: int,
        prev_bid_q: Optional[int],
        prev_ask_q: Optional[int],
    ) -> Tuple[List[Order], dict]:
        orders: List[Order] = []

        # Detect day restart (timestamp resets to 0; traderData persists).
        if timestamp < prev_ts:
            mid0_est = None
            n_obs = 0
            # trend_pos is NOT reset: any residual trend position carries over
            # and will be re-accumulated / unwound at the correct phase of the
            # new day by the normal entry/exit logic.

        # ── Attribute last tick's fills to the correct layer ─────────────────
        # Passive MM fills are always at exactly bid_q (tape buys) or ask_q
        # (tape sells).  Aggressive trend fills come in at prices strictly
        # above bid_q (buys) or strictly below ask_q (sells).
        if prev_bid_q is not None and prev_ask_q is not None:
            for tr in own_trades:
                qty = int(tr.quantity)
                price = int(tr.price)
                if tr.buyer == "SUBMISSION" and price > int(prev_bid_q):
                    trend_pos = min(trend_pos + qty, self.PEP_TREND_UNITS)
                elif tr.seller == "SUBMISSION" and price < int(prev_ask_q):
                    trend_pos = max(trend_pos - qty, 0)

        mm_pos = int(pos_total) - trend_pos

        # ── Fair value via online running mean of de-trended mid ─────────────
        mid = self._two_sided_mid(order_depth)
        if mid is not None:
            de_trended = mid - self.PEP_K * timestamp
            if mid0_est is None:
                mid0_est = de_trended
                n_obs = 1
            else:
                n_obs += 1
                mid0_est += (de_trended - mid0_est) / n_obs

        td_out: dict = {
            "pep_mid0":       mid0_est,
            "pep_n":          n_obs,
            "pep_prev_ts":    timestamp,
            "pep_trend_pos":  trend_pos,
            "pep_prev_bid_q": None,
            "pep_prev_ask_q": None,
        }

        if mid0_est is None:
            return orders, td_out

        fair = mid0_est + self.PEP_K * timestamp
        r = (mid - fair) if mid is not None else 0.0

        best_bid = max(order_depth.buy_orders) if order_depth.buy_orders else None
        best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None

        # ── Layer 2: trend (aggressive) ───────────────────────────────────────
        trend_buy_qty = trend_sell_qty = 0

        if timestamp <= self.PEP_T_ENTRY_END and trend_pos < self.PEP_TREND_UNITS:
            want = min(
                self.PEP_TREND_ORDER_SIZE,
                self.PEP_TREND_UNITS - trend_pos,
                max(0, self.PEP_HARD_LIMIT - int(pos_total)),
            )
            if want > 0 and best_ask is not None:
                orders.append(Order(self.PEP_PRODUCT, best_ask, want))
                trend_buy_qty = want

        elif timestamp >= self.PEP_T_EXIT_START and trend_pos > 0:
            want = min(
                self.PEP_TREND_ORDER_SIZE,
                trend_pos,
                max(0, int(pos_total) + self.PEP_HARD_LIMIT),
            )
            if want > 0 and best_bid is not None:
                orders.append(Order(self.PEP_PRODUCT, best_bid, -want))
                trend_sell_qty = want

        # ── Layer 1: MM (passive) ─────────────────────────────────────────────
        reservation = fair - self.PEP_INV_SKEW * mm_pos - self.PEP_RESID_SKEW * r
        bid_q, ask_q = self._quote_around(order_depth, reservation, self.PEP_QUOTE_WIDTH)

        # Capacity available to the MM layer after reserving space for trend.
        mm_buy_cap = max(0, min(
            self.PEP_MM_CAP - mm_pos,
            self.PEP_HARD_LIMIT - int(pos_total) - trend_buy_qty,
        ))
        mm_sell_cap = max(0, min(
            self.PEP_MM_CAP + mm_pos,
            int(pos_total) + self.PEP_HARD_LIMIT - trend_sell_qty,
        ))

        buy_qty  = min(self.PEP_ORDER_SIZE, mm_buy_cap)
        sell_qty = min(self.PEP_ORDER_SIZE, mm_sell_cap)

        if buy_qty > 0:
            orders.append(Order(self.PEP_PRODUCT, bid_q, buy_qty))
        if sell_qty > 0:
            orders.append(Order(self.PEP_PRODUCT, ask_q, -sell_qty))

        td_out["pep_prev_bid_q"] = bid_q
        td_out["pep_prev_ask_q"] = ask_q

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
