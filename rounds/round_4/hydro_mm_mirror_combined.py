"""
Combined HYDROGEL_PACK bot — ERF inventory MM + Mark 14/38 mirror.

Splits the 200-cap position budget:

    mirror_limit = round(p * 200)
    mm_limit     = 200 - mirror_limit

The mirror sub-strategy follows Mark 14 (long) and opposes Mark 38 (short),
sized with LONG_COEF / SHORT_COEF; the ERF MM operates on the residual
position with the smaller cap. Together their total position never exceeds
the 200 limit. Idea: MM provides baseline liquidity income on flat days,
mirror catches the days where Mark 14 / Mark 38 flow is directionally
exploitable.
"""
import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
    SYMBOL = "HYDROGEL_PACK"
    LONG_TRADER = "Mark 14"
    SHORT_TRADER = "Mark 38"

    # ---- knobs ----
    # Fraction of the 200-cap position budget reserved for the mirror.
    # 0.0 = pure ERF MM; 1.0 = pure mirror. From the 3-day grid sweep:
    # the static optimum is tiny (p ~ 0.05) — mirror ADDS ~$4k on tilted
    # days (e.g. day 1) but SUBTRACTS ~$3.7k across flat days (2/3), so
    # net is roughly +$300 vs pure MM. To actually capture the day-1
    # alpha you'd want to detect tilt and bump p up dynamically.
    MIRROR_BUDGET_FRACTION: float = 0.05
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

    # ---- ERF MM params (copied from hydro_erf_inventory_mm.py) ----
    HYDR_FAIR_SPAN = 15
    HYDR_QUOTE_WIDTH = 7.0
    HYDR_ORDER_SIZE = 10
    HYDR_TARGET_SKEW = 0.03
    HYDR_MAX_TARGET_SHIFT = 12.0
    HYDR_ERF_CENTER = 9997.0
    HYDR_ERF_WIDTH = 32.0
    HYDR_ERF_TARGET_SCALE = 400
    HYDR_ERF_TAIL_ABS = 0.95
    HYDR_TAKE_LOW_PRICE = 9948.0
    HYDR_TAKE_HIGH_PRICE = 10018.0
    HYDR_TAKE_EDGE = 0.0
    HYDR_TAKE_SIZE = 10
    HYDR_TAKE_TARGET_GAP = 20
    HYDR_NORMAL_MAX_STEP = 40
    HYDR_TAIL_MAX_STEP = 80
    HYDR_OVER_LIMIT_UNWIND_STEP = 40
    HYDR_TAIL_TAKE_SIZE = 30

    def __init__(self):
        self._hydr_alpha = 2.0 / (float(self.HYDR_FAIR_SPAN) + 1.0)

    def run(self, state: TradingState):
        td = self._read_trader_data(state.traderData)
        mirror_pos = int(td.get("mirror_pos", 0))

        full_limit = int(self.POSITION_LIMITS[self.SYMBOL])
        p = max(0.0, min(1.0, float(self.MIRROR_BUDGET_FRACTION)))
        mirror_limit = int(round(p * full_limit))
        mm_limit = full_limit - mirror_limit

        # 1. Mirror orders (uses its own sub-budget)
        tape = state.market_trades.get(self.SYMBOL, [])
        mirror_orders, mirror_pos = self._mirror(tape, mirror_pos, mirror_limit)

        # 2. ERF MM orders on the residual position with the residual cap
        order_depth = state.order_depths.get(self.SYMBOL)
        mm_orders: List[Order] = []
        if order_depth is not None and mm_limit > 0:
            full_pos = int(state.position.get(self.SYMBOL, 0))
            mm_pos = full_pos - mirror_pos
            mm_orders, fair = self._trade_hydr(
                order_depth=order_depth,
                position=mm_pos,
                previous_fair=td.get("hydr_fair"),
                limit=mm_limit,
            )
            if fair is not None:
                td["hydr_fair"] = fair

        td["mirror_pos"] = mirror_pos
        result: Dict[str, List[Order]] = {self.SYMBOL: mirror_orders + mm_orders}
        return result, 0, self._write_trader_data(td)

    # ----- Mirror -----
    def _mirror(self, tape, mirror_pos: int, mirror_limit: int) -> Tuple[List[Order], int]:
        if mirror_limit <= 0:
            return [], mirror_pos
        sig, ref = self._signal(tape)
        sig_int = int(round(sig))
        if sig_int == 0:
            return [], mirror_pos
        price = int(round(ref))
        if sig_int > 0:
            qty = min(sig_int, mirror_limit - mirror_pos)
            if qty > 0:
                return [Order(self.SYMBOL, price, qty)], mirror_pos + qty
        else:
            qty = min(-sig_int, mirror_limit + mirror_pos)
            if qty > 0:
                return [Order(self.SYMBOL, price, -qty)], mirror_pos - qty
        return [], mirror_pos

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

    # ----- ERF inventory MM (parameterized limit) -----
    def _trade_hydr(
        self,
        order_depth: OrderDepth,
        position: int,
        previous_fair: Optional[float],
        limit: int,
    ) -> Tuple[List[Order], Optional[float]]:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return [], previous_fair

        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        bid_volume = max(0, int(order_depth.buy_orders[best_bid]))
        ask_volume = max(0, -int(order_depth.sell_orders[best_ask]))
        mid = 0.5 * (best_bid + best_ask)

        if previous_fair is None:
            fair = mid
        else:
            fair = self._hydr_alpha * mid + (1.0 - self._hydr_alpha) * float(previous_fair)

        is_tail = self._is_hydr_tail(mid)

        # Scale the ERF target by the available sub-limit so the MM does not
        # try to load up to the full original 200 when only part is allotted.
        full_limit = int(self.POSITION_LIMITS[self.SYMBOL])
        scale = float(limit) / float(full_limit) if full_limit > 0 else 0.0
        raw_target = int(round(self._erf_target_inventory(mid) * scale))
        raw_target = max(-limit, min(limit, raw_target))

        effective_position = int(position)
        execution_target = self._smooth_hydr_target(
            position=effective_position,
            raw_target=raw_target,
            limit=limit,
            is_tail=is_tail,
        )
        orders: List[Order] = []

        visible_ask_left = ask_volume
        visible_bid_left = bid_volume
        take_size = int(self.HYDR_TAIL_TAKE_SIZE if is_tail else self.HYDR_TAKE_SIZE)
        take_edge = float(self.HYDR_TAKE_EDGE)
        take_gap = max(0, int(self.HYDR_TAKE_TARGET_GAP))

        buy_gap = execution_target - effective_position
        if (
            take_size > 0
            and buy_gap >= take_gap
            and best_ask <= float(self.HYDR_TAKE_LOW_PRICE) - take_edge
            and effective_position < limit
        ):
            quantity = min(visible_ask_left, take_size, buy_gap, limit - effective_position)
            if quantity > 0:
                orders.append(Order(self.SYMBOL, best_ask, quantity))
                effective_position += quantity
                visible_ask_left -= quantity

        sell_gap = effective_position - execution_target
        if (
            take_size > 0
            and sell_gap >= take_gap
            and best_bid >= float(self.HYDR_TAKE_HIGH_PRICE) + take_edge
            and effective_position > -limit
        ):
            quantity = min(visible_bid_left, take_size, sell_gap, limit + effective_position)
            if quantity > 0:
                orders.append(Order(self.SYMBOL, best_bid, -quantity))
                effective_position -= quantity
                visible_bid_left -= quantity

        target_gap = effective_position - execution_target
        target_shift = self._clip(
            -float(self.HYDR_TARGET_SKEW) * target_gap,
            -float(self.HYDR_MAX_TARGET_SHIFT),
            float(self.HYDR_MAX_TARGET_SHIFT),
        )
        reservation_price = fair + target_shift

        bid_price, ask_price = self._passive_quotes(
            order_depth=order_depth,
            reservation_price=reservation_price,
            quote_width=float(self.HYDR_QUOTE_WIDTH),
        )

        buy_capacity = 0
        if execution_target >= effective_position:
            buy_capacity = min(int(self.HYDR_ORDER_SIZE), max(0, limit - effective_position))

        sell_capacity = 0
        if execution_target <= effective_position:
            sell_capacity = min(int(self.HYDR_ORDER_SIZE), max(0, limit + effective_position))

        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(self.SYMBOL, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(self.SYMBOL, ask_price, -sell_capacity))

        return orders, fair

    def _erf_target_inventory(self, mid: float) -> int:
        return int(round(-float(self.HYDR_ERF_TARGET_SCALE) * self._hydr_erf_value(mid)))

    def _is_hydr_tail(self, mid: float) -> bool:
        return abs(self._hydr_erf_value(mid)) >= float(self.HYDR_ERF_TAIL_ABS)

    def _hydr_erf_value(self, mid: float) -> float:
        width = max(1e-9, float(self.HYDR_ERF_WIDTH))
        z = (mid - float(self.HYDR_ERF_CENTER)) / width
        return math.erf(z)

    def _smooth_hydr_target(self, position: int, raw_target: int, limit: int, is_tail: bool) -> int:
        step = int(self.HYDR_TAIL_MAX_STEP if is_tail else self.HYDR_NORMAL_MAX_STEP)
        if abs(position) > limit:
            step = max(step, int(self.HYDR_OVER_LIMIT_UNWIND_STEP))
        target = position + int(self._clip(raw_target - position, -step, step))
        return max(-limit, min(limit, target))

    def _passive_quotes(
        self,
        order_depth: OrderDepth,
        reservation_price: float,
        quote_width: float,
    ) -> Tuple[int, int]:
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)

        bid_price = int(math.floor(reservation_price - quote_width))
        ask_price = int(math.ceil(reservation_price + quote_width))

        bid_price = min(bid_price, best_ask - 1)
        ask_price = max(ask_price, best_bid + 1)

        if bid_price >= ask_price:
            mid = 0.5 * (best_bid + best_ask)
            bid_price = int(math.floor(mid - 1.0))
            ask_price = int(math.ceil(mid + 1.0))

        return bid_price, ask_price

    # ----- traderData (json) -----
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
        for key in ("hydr_fair", "mirror_pos"):
            v = parsed.get(key)
            if v is None:
                continue
            n = self._sanitize_number(v, default=None)
            if n is not None:
                out[key] = n
        return out

    def _write_trader_data(self, td: Dict[str, float]) -> str:
        compact = {}
        fair = self._sanitize_number(td.get("hydr_fair"), default=None)
        if fair is not None:
            compact["hydr_fair"] = round(fair, 6)
        mp = self._sanitize_number(td.get("mirror_pos"), default=None)
        if mp is not None:
            compact["mirror_pos"] = int(round(mp))
        return json.dumps(compact, separators=(",", ":"))

    def _sanitize_number(self, value, default):
        try:
            n = float(value)
        except Exception:
            return default
        if not math.isfinite(n):
            return default
        return n

    def _clip(self, value: float, low: float, high: float) -> float:
        return max(low, min(high, float(value)))
