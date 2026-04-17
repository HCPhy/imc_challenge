"""
bot_v5.py - Round 1 submission candidate

Changes from v4
---------------
ASH (ASH_COATED_OSMIUM):
  Same anomaly + passive MM logic as v4.

PEP (INTARIAN_PEPPER_ROOT):
  Buy-and-hold with small execution filters from research/round1/round1_pep.ipynb:
    - Entry: anomaly-first buy, then buy asks within fair + 8.0.
    - Exit: from timestamp 998_000, anomaly-first sell, then sell bids within
      fair - 8.0.

The directional thesis remains unchanged: PEP drifts upward by k ~= 0.001 per
timestamp, so the bot targets +80 early and exits near the close.
"""

import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
    POSITION_LIMITS = {
        "ASH_COATED_OSMIUM": 80,
        "INTARIAN_PEPPER_ROOT": 80,
    }

    # ASH parameters
    ASH_PRODUCT = "ASH_COATED_OSMIUM"
    ASH_HARD_LIMIT = 80
    ASH_SOFT_CAP = 80
    ASH_ANOMALY_CAP = 50
    ASH_MM_ORDER_SIZE = 13
    ASH_ANOMALY_SIZE = 10
    ASH_QUOTE_WIDTH = 7.0
    ASH_INV_SKEW = 0.01
    ASH_FAIR_EWM_SPAN = 10

    # PEP parameters
    PEP_PRODUCT = "INTARIAN_PEPPER_ROOT"
    PEP_HARD_LIMIT = 80
    PEP_UNITS = 80
    PEP_ORDER_SIZE = 10
    PEP_K = 0.001
    PEP_BUY_WIDTH = 8.0
    PEP_SELL_WIDTH = 8.0
    PEP_SELL_START = 998_000

    def __init__(self):
        self._ash_alpha = 2.0 / (self.ASH_FAIR_EWM_SPAN + 1.0)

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

    # ASH: anomaly layer + passive MM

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
        best_bid = max(order_depth.buy_orders) if order_depth.buy_orders else None

        anomaly_buy = 0
        anomaly_sell = 0

        if best_ask is not None and best_ask < fair and position < self.ASH_ANOMALY_CAP:
            ask_vol = order_depth.sell_orders[best_ask]
            avail = min(abs(ask_vol), self.ASH_ANOMALY_CAP - position, self.ASH_ANOMALY_SIZE)
            if avail > 0:
                orders.append(Order(self.ASH_PRODUCT, best_ask, avail))
                anomaly_buy = avail

        if best_bid is not None and best_bid > fair and position > -self.ASH_ANOMALY_CAP:
            bid_vol = order_depth.buy_orders[best_bid]
            avail = min(bid_vol, self.ASH_ANOMALY_CAP + position, self.ASH_ANOMALY_SIZE)
            if avail > 0:
                orders.append(Order(self.ASH_PRODUCT, best_bid, -avail))
                anomaly_sell = avail

        effective_pos = position + anomaly_buy - anomaly_sell
        reservation = fair - self.ASH_INV_SKEW * effective_pos
        bid_q, ask_q = self._quote_around(order_depth, reservation, self.ASH_QUOTE_WIDTH)
        buy_qty, sell_qty = self._soft_cap(
            effective_pos,
            self.ASH_SOFT_CAP,
            self.ASH_HARD_LIMIT,
            self.ASH_MM_ORDER_SIZE,
        )

        if buy_qty > 0:
            orders.append(Order(self.ASH_PRODUCT, bid_q, buy_qty))
        if sell_qty > 0:
            orders.append(Order(self.ASH_PRODUCT, ask_q, -sell_qty))

        return orders, fair

    # PEP: drift capture with filtered entry and exit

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

        if mid0_est is None:
            return orders, td_out

        fair = mid0_est + self.PEP_K * timestamp

        if timestamp >= self.PEP_SELL_START:
            self._append_pep_sell_orders(order_depth, orders, position, fair)
        else:
            self._append_pep_buy_orders(order_depth, orders, position, fair)

        return orders, td_out

    def _append_pep_buy_orders(
        self,
        order_depth: OrderDepth,
        orders: List[Order],
        position: int,
        fair: float,
    ) -> None:
        if position >= self.PEP_UNITS or not order_depth.sell_orders:
            return

        capacity = self.PEP_UNITS - int(position)

        # First sweep true cheap-ask anomalies: ask < fair.
        anomaly_limit = int(math.ceil(fair) - 1)
        anomaly_qty = 0
        if anomaly_limit >= 0:
            anomaly_qty = min(capacity, self._ask_volume_at_or_below(order_depth, anomaly_limit))
            if anomaly_qty > 0:
                orders.append(Order(self.PEP_PRODUCT, anomaly_limit, anomaly_qty))
                capacity -= anomaly_qty

        if capacity <= 0:
            return

        # Then use the normal entry width, capped at 10 units per tick.
        width_limit = int(math.floor(fair + self.PEP_BUY_WIDTH))
        width_qty = min(self.PEP_ORDER_SIZE, capacity)
        if width_qty > 0 and self._ask_volume_at_or_below(order_depth, width_limit) > anomaly_qty:
            orders.append(Order(self.PEP_PRODUCT, width_limit, width_qty))

    def _append_pep_sell_orders(
        self,
        order_depth: OrderDepth,
        orders: List[Order],
        position: int,
        fair: float,
    ) -> None:
        if position <= 0 or not order_depth.buy_orders:
            return

        remaining = int(position)

        # First sweep true rich-bid anomalies: bid > fair.
        anomaly_limit = int(math.floor(fair) + 1)
        anomaly_qty = min(remaining, self._bid_volume_at_or_above(order_depth, anomaly_limit))
        if anomaly_qty > 0:
            orders.append(Order(self.PEP_PRODUCT, anomaly_limit, -anomaly_qty))
            remaining -= anomaly_qty

        if remaining <= 0:
            return

        # Then use the normal exit width, capped at 10 units per tick.
        width_limit = int(math.ceil(fair - self.PEP_SELL_WIDTH))
        width_qty = min(self.PEP_ORDER_SIZE, remaining)
        if width_qty > 0 and self._bid_volume_at_or_above(order_depth, width_limit) > anomaly_qty:
            orders.append(Order(self.PEP_PRODUCT, width_limit, -width_qty))

    # Shared helpers

    def _ask_volume_at_or_below(self, order_depth: OrderDepth, limit_price: int) -> int:
        return sum(-int(qty) for price, qty in order_depth.sell_orders.items() if int(price) <= limit_price)

    def _bid_volume_at_or_above(self, order_depth: OrderDepth, limit_price: int) -> int:
        return sum(int(qty) for price, qty in order_depth.buy_orders.items() if int(price) >= limit_price)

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
