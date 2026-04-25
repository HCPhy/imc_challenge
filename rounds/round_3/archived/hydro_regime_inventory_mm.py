import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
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

    HYDR_PRODUCT = "HYDROGEL_PACK"

    HYDR_FAIR_SPAN = 40
    HYDR_QUOTE_WIDTH = 9.0
    HYDR_ORDER_SIZE = 15
    HYDR_ACTIVE_LIMIT = 120

    # First-two-day regime map from research/round3/round3_hydro.ipynb.
    HYDR_REGIME_SPLIT = 9994.0
    HYDR_REGIME_BUFFER = 5.0
    HYDR_LOW_TARGET = 40
    HYDR_HIGH_TARGET = -40

    # Reservation price = fair - target_skew * (position - target_inventory).
    # If position is below target, quotes move up to attract buys; if above,
    # quotes move down to attract sells.
    HYDR_TARGET_SKEW = 0.08
    HYDR_MAX_TARGET_SHIFT = 12.0

    # Keep crossing disabled by default. This version is meant to test whether
    # branch-driven inventory bias improves passive HYDR market making.
    HYDR_TAKE_EDGE = 999.0
    HYDR_TAKE_SIZE = 0

    def __init__(self):
        self._hydr_alpha = 2.0 / (float(self.HYDR_FAIR_SPAN) + 1.0)

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}

        order_depth = state.order_depths.get(self.HYDR_PRODUCT)
        if order_depth is None:
            return result, 0, self._write_trader_data(trader_data)

        orders, fair, branch = self._trade_hydr(
            order_depth=order_depth,
            position=state.position.get(self.HYDR_PRODUCT, 0),
            previous_fair=trader_data.get("hydr_fair"),
            previous_branch=trader_data.get("hydr_branch"),
        )
        result[self.HYDR_PRODUCT] = orders

        if fair is not None:
            trader_data["hydr_fair"] = fair
        trader_data["hydr_branch"] = 1.0 if branch == "high" else -1.0

        return result, 0, self._write_trader_data(trader_data)

    def _trade_hydr(
        self,
        order_depth: OrderDepth,
        position: int,
        previous_fair: Optional[float],
        previous_branch: Optional[float],
    ) -> Tuple[List[Order], Optional[float], str]:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            branch = "high" if self._sanitize_number(previous_branch, default=-1.0) > 0 else "low"
            return [], previous_fair, branch

        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        bid_volume = max(0, int(order_depth.buy_orders[best_bid]))
        ask_volume = max(0, -int(order_depth.sell_orders[best_ask]))
        mid = 0.5 * (best_bid + best_ask)

        if previous_fair is None:
            fair = mid
        else:
            fair = self._hydr_alpha * mid + (1.0 - self._hydr_alpha) * float(previous_fair)

        previous = "high" if self._sanitize_number(previous_branch, default=-1.0) > 0 else "low"
        branch = self._update_branch(mid=mid, previous_branch=previous)
        target_inventory = int(self.HYDR_LOW_TARGET if branch == "low" else self.HYDR_HIGH_TARGET)

        active_limit = min(int(self.HYDR_ACTIVE_LIMIT), int(self.POSITION_LIMITS[self.HYDR_PRODUCT]))
        target_inventory = max(-active_limit, min(active_limit, target_inventory))
        effective_position = int(position)
        orders: List[Order] = []

        take_size = int(self.HYDR_TAKE_SIZE)
        take_edge = float(self.HYDR_TAKE_EDGE)
        if take_size > 0 and best_ask < fair - take_edge and effective_position < active_limit:
            quantity = min(ask_volume, take_size, active_limit - effective_position)
            if quantity > 0:
                orders.append(Order(self.HYDR_PRODUCT, best_ask, quantity))
                effective_position += quantity

        if take_size > 0 and best_bid > fair + take_edge and effective_position > -active_limit:
            quantity = min(bid_volume, take_size, active_limit + effective_position)
            if quantity > 0:
                orders.append(Order(self.HYDR_PRODUCT, best_bid, -quantity))
                effective_position -= quantity

        target_gap = effective_position - target_inventory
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

        buy_capacity = min(int(self.HYDR_ORDER_SIZE), max(0, active_limit - effective_position))
        sell_capacity = min(int(self.HYDR_ORDER_SIZE), max(0, active_limit + effective_position))

        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(self.HYDR_PRODUCT, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(self.HYDR_PRODUCT, ask_price, -sell_capacity))

        return orders, fair, branch

    def _update_branch(self, mid: float, previous_branch: str) -> str:
        split = float(self.HYDR_REGIME_SPLIT)
        buffer = max(0.0, float(self.HYDR_REGIME_BUFFER))

        if mid <= split - buffer:
            return "low"
        if mid > split + buffer:
            return "high"

        if previous_branch in {"low", "high"}:
            return previous_branch
        return "low" if mid <= split else "high"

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

    def _read_trader_data(self, raw: str) -> Dict[str, float]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except Exception:
            return {}
        if not isinstance(parsed, dict):
            return {}

        output: Dict[str, float] = {}
        for key in ("hydr_fair", "hydr_branch"):
            value = parsed.get(key)
            if value is None:
                continue
            numeric_value = self._sanitize_number(value, default=None)
            if numeric_value is not None:
                output[key] = numeric_value
        return output

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact = {}
        for key in ("hydr_fair", "hydr_branch"):
            value = trader_data.get(key)
            numeric_value = self._sanitize_number(value, default=None)
            if numeric_value is not None:
                compact[key] = round(numeric_value, 6)
        return json.dumps(compact, separators=(",", ":"))

    def _sanitize_number(self, value, default):
        try:
            numeric_value = float(value)
        except Exception:
            return default
        if not math.isfinite(numeric_value):
            return default
        return numeric_value

    def _clip(self, value: float, low: float, high: float) -> float:
        return max(low, min(high, float(value)))
