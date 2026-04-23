"""
bot_v6.py - Round 1 submission candidate

Changes from v4
---------------
ASH (ASH_COATED_OSMIUM):
  Same anomaly + passive MM logic as v4.

PEP (INTARIAN_PEPPER_ROOT):
  Full-long anomaly recycling from research/round1/round1_pep.ipynb:
    - Build the +80 drift position with anomaly-first, width-backed buying.
    - While holding full long, sell up to 10 units into rich bids at fair + 6.0
      while preserving a +70 core.
    - Buy recycled inventory back on cheap asks, or use fair + 8.0 after a
      50_000 timestamp timeout.
    - Use the capped exit from timestamp 998_000.

The directional thesis remains unchanged: PEP drifts upward by k ~= 0.001 per
timestamp.  The recycling layer only temporarily frees a small slice of the
long inventory when rich-bid anomalies are large enough.
"""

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
    PEP_ENTRY_ORDER_SIZE = 10
    PEP_K = 0.001
    PEP_BUYBACK_WIDTH = 8.0
    PEP_FINAL_SELL_WIDTH = 7.5
    PEP_FINAL_SELL_START = 998_000
    PEP_FINAL_SELL_CAP = 6
    PEP_LAST_TS = 999_900
    PEP_TICK_SIZE = 100
    PEP_FINAL_FORCE_TICKS = 2
    PEP_MIN_CORE = 50
    PEP_RECYCLE_CAP = 30
    PEP_RECYCLE_SELL_EDGE = 6.0
    PEP_BUYBACK_TIMEOUT = 50_000
    TD_SEPARATOR = "|"
    TD_FIELD_COUNT = 6

    def __init__(self):
        self._ash_alpha = 2.0 / (self.ASH_FAIR_EWM_SPAN + 1.0)

    def bid(self):
        return 2_000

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
                bool(td.get("pep_full_seen", False)),
                td.get("pep_under_since"),
            )
            result[self.PEP_PRODUCT] = orders
            td.update(pep_td)

        return result, 0, self._write(td)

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
        full_seen: bool,
        under_since_raw,
    ) -> Tuple[List[Order], dict]:
        orders: List[Order] = []

        if timestamp < prev_ts:
            mid0_est = None
            n_obs = 0
            full_seen = False
            under_since_raw = None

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
            "pep_full_seen": full_seen,
            "pep_under_since": under_since_raw,
        }

        if mid0_est is None:
            return orders, td_out

        fair = mid0_est + self.PEP_K * timestamp

        if position >= self.PEP_UNITS:
            full_seen = True
            under_since_raw = None
        elif full_seen and timestamp < self.PEP_FINAL_SELL_START:
            if under_since_raw is None:
                under_since_raw = timestamp

        if timestamp >= self.PEP_FINAL_SELL_START:
            self._append_pep_final_exit_orders(order_depth, orders, position, fair, timestamp)
        else:
            self._append_pep_buyback_orders(
                order_depth,
                orders,
                position,
                fair,
                timestamp,
                full_seen,
                under_since_raw,
            )
            # Only recycle actual inventory.  A submitted buyback order might not
            # fill, so do not spend that inventory until it appears in state.
            self._append_pep_recycle_sell_orders(order_depth, orders, position, fair)

        td_out["pep_full_seen"] = full_seen
        td_out["pep_under_since"] = under_since_raw

        return orders, td_out

    def _append_pep_buyback_orders(
        self,
        order_depth: OrderDepth,
        orders: List[Order],
        position: int,
        fair: float,
        timestamp: int,
        full_seen: bool,
        under_since_raw,
    ) -> int:
        if position >= self.PEP_UNITS or not order_depth.sell_orders:
            return int(position)

        effective_pos = int(position)
        capacity = self.PEP_UNITS - effective_pos

        # First sweep true cheap-ask anomalies: ask < fair.
        anomaly_limit = int(math.ceil(fair) - 1)
        anomaly_qty = 0
        if anomaly_limit >= 0:
            anomaly_cap = self.PEP_RECYCLE_CAP if full_seen else self.PEP_ENTRY_ORDER_SIZE
            anomaly_qty = min(capacity, anomaly_cap)
            if anomaly_qty > 0:
                orders.append(Order(self.PEP_PRODUCT, anomaly_limit, anomaly_qty))
                capacity -= anomaly_qty
                effective_pos += anomaly_qty

        if capacity <= 0:
            return effective_pos

        timed_out = False
        if full_seen and under_since_raw is not None:
            try:
                timed_out = timestamp - int(under_since_raw) >= self.PEP_BUYBACK_TIMEOUT
            except Exception:
                timed_out = False

        # Initial entry should not wait for anomaly-only fills; recycled inventory
        # waits for anomaly buybacks until the timeout.
        if (not full_seen) or timed_out:
            width_limit = int(math.floor(fair + self.PEP_BUYBACK_WIDTH))
            width_cap = self.PEP_ENTRY_ORDER_SIZE if not full_seen else self.PEP_RECYCLE_CAP
            width_qty = min(width_cap, capacity)
            orders.append(Order(self.PEP_PRODUCT, width_limit, width_qty))
            effective_pos += width_qty

        return effective_pos

    def _append_pep_recycle_sell_orders(
        self,
        order_depth: OrderDepth,
        orders: List[Order],
        position: int,
        fair: float,
    ) -> None:
        qty = min(self.PEP_RECYCLE_CAP, int(position) - self.PEP_MIN_CORE)
        if qty <= 0:
            return

        limit_price = int(math.floor(fair + self.PEP_RECYCLE_SELL_EDGE) + 1)
        orders.append(Order(self.PEP_PRODUCT, limit_price, -qty))

    def _append_pep_final_exit_orders(
        self,
        order_depth: OrderDepth,
        orders: List[Order],
        position: int,
        fair: float,
        timestamp: int,
    ) -> None:
        if position <= 0 or not order_depth.buy_orders:
            return

        remaining_ticks = max(1, int((self.PEP_LAST_TS - timestamp) // self.PEP_TICK_SIZE) + 1)
        deadline_cap = int(math.ceil(int(position) / remaining_ticks))
        remaining_cap = min(int(position), max(self.PEP_FINAL_SELL_CAP, deadline_cap))
        effective_pos = int(position)

        # First sweep true rich-bid anomalies: bid > fair.
        anomaly_limit = int(math.floor(fair) + 1)
        anomaly_qty = min(remaining_cap, self._bid_volume_at_or_above(order_depth, anomaly_limit))
        if anomaly_qty > 0:
            orders.append(Order(self.PEP_PRODUCT, anomaly_limit, -anomaly_qty))
            remaining_cap -= anomaly_qty
            effective_pos -= anomaly_qty

        if remaining_cap <= 0 or effective_pos <= 0:
            return

        # Then use the normal exit width with the remaining per-tick cap.
        width_limit = int(math.ceil(fair - self.PEP_FINAL_SELL_WIDTH))
        if remaining_ticks <= self.PEP_FINAL_FORCE_TICKS:
            width_limit = min(width_limit, min(order_depth.buy_orders))

        width_qty = min(remaining_cap, effective_pos)
        if width_qty > 0:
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
        if not raw.lstrip().startswith("{"):
            parts = raw.split(self.TD_SEPARATOR)
            if len(parts) == self.TD_FIELD_COUNT:
                data = {}
                ash_fair = self._decode_float(parts[0])
                pep_mid0 = self._decode_float(parts[1])
                pep_n = self._decode_int(parts[2])
                pep_prev_ts = self._decode_int(parts[3])
                pep_under_since = self._decode_int(parts[5])

                if ash_fair is not None:
                    data["ash_fair"] = ash_fair
                if pep_mid0 is not None:
                    data["pep_mid0"] = pep_mid0
                if pep_n is not None:
                    data["pep_n"] = pep_n
                if pep_prev_ts is not None:
                    data["pep_prev_ts"] = pep_prev_ts
                data["pep_full_seen"] = parts[4] == "1"
                if pep_under_since is not None:
                    data["pep_under_since"] = pep_under_since
                return data
        try:
            import json

            data = json.loads(raw)
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    def _write(self, td: dict) -> str:
        return self.TD_SEPARATOR.join(
            (
                self._encode_float(td.get("ash_fair")),
                self._encode_float(td.get("pep_mid0")),
                self._encode_int(td.get("pep_n")),
                self._encode_int(td.get("pep_prev_ts")),
                "1" if td.get("pep_full_seen") else "0",
                self._encode_int(td.get("pep_under_since")),
            )
        )

    @staticmethod
    def _encode_float(value) -> str:
        if value is None:
            return ""
        return format(float(value), ".17g")

    @staticmethod
    def _encode_int(value) -> str:
        if value is None:
            return ""
        return str(int(value))

    @staticmethod
    def _decode_float(text: str) -> Optional[float]:
        if not text:
            return None
        return float(text)

    @staticmethod
    def _decode_int(text: str) -> Optional[int]:
        if not text:
            return None
        return int(text)
