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
    HYDR_INVENTORY_SKEW = 0.03
    HYDR_ACTIVE_LIMIT = 150

    HYDR_SMALL_VOL_THRESHOLD = 9
    HYDR_HUGE_VOL_THRESHOLD = 15
    HYDR_SMALL_SIGNAL_SHIFT = 1.5
    HYDR_COMBO_BONUS = 0.0
    HYDR_NON_SMALL_IMB_MULT = 0.0
    HYDR_SIGNAL_DECAY = 0.8
    HYDR_MAX_SIGNAL_SHIFT = 8.0

    HYDR_TAKE_EDGE = 12.0
    HYDR_TAKE_SIZE = 15

    # Keep the active risk smaller than the hard exchange limits. The backtest
    # precheck rejects an entire product's orders if the submitted buy or sell
    # side could breach the limit, so these caps also leave room for paired
    # passive and aggressive orders on the same tick.
    MARKET_MAKE_PARAMS = {
        "VEV_5000": {
            "fair_span": 20,
            "quote_width": 3.0,
            "take_edge": 2.0,
            "order_size": 10,
            "inventory_skew": 0.05,
            "active_limit": 80,
        },
        "VEV_5100": {
            "fair_span": 20,
            "quote_width": 3.0,
            "take_edge": 2.0,
            "order_size": 10,
            "inventory_skew": 0.05,
            "active_limit": 80,
        },
        "VEV_5200": {
            "fair_span": 20,
            "quote_width": 3.0,
            "take_edge": 2.0,
            "order_size": 10,
            "inventory_skew": 0.05,
            "active_limit": 80,
        },
        "VEV_5300": {
            "fair_span": 20,
            "quote_width": 3.0,
            "take_edge": 2.0,
            "order_size": 10,
            "inventory_skew": 0.05,
            "active_limit": 80,
        },
        "VEV_5400": {
            "fair_span": 20,
            "quote_width": 3.0,
            "take_edge": 2.0,
            "order_size": 10,
            "inventory_skew": 0.05,
            "active_limit": 80,
        },
        "VEV_5500": {
            "fair_span": 20,
            "quote_width": 3.0,
            "take_edge": 2.0,
            "order_size": 10,
            "inventory_skew": 0.05,
            "active_limit": 80,
        },
    }

    def __init__(self):
        self._hydr_alpha = 2.0 / (float(self.HYDR_FAIR_SPAN) + 1.0)
        self._alphas = {
            product: 2.0 / (params["fair_span"] + 1.0)
            for product, params in self.MARKET_MAKE_PARAMS.items()
        }

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}

        hydr_depth = state.order_depths.get(self.HYDR_PRODUCT)
        if hydr_depth is not None:
            orders, fair, signal_state = self._trade_hydr(
                order_depth=hydr_depth,
                position=state.position.get(self.HYDR_PRODUCT, 0),
                previous_fair=trader_data.get(self.HYDR_PRODUCT),
                previous_signal=trader_data.get("hydr_signal"),
            )
            result[self.HYDR_PRODUCT] = orders
            if fair is not None:
                trader_data[self.HYDR_PRODUCT] = fair
            trader_data["hydr_signal"] = signal_state

        for product, params in self.MARKET_MAKE_PARAMS.items():
            order_depth = state.order_depths.get(product)
            if order_depth is None:
                continue

            orders, fair = self._market_make(
                product=product,
                order_depth=order_depth,
                position=state.position.get(product, 0),
                previous_fair=trader_data.get(product),
                params=params,
            )
            result[product] = orders
            if fair is not None:
                trader_data[product] = fair

        return result, 0, self._write_trader_data(trader_data)

    def _trade_hydr(
        self,
        order_depth: OrderDepth,
        position: int,
        previous_fair: Optional[float],
        previous_signal: Optional[float],
    ) -> Tuple[List[Order], Optional[float], float]:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return [], previous_fair, self._sanitize_number(previous_signal, default=0.0)

        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        bid_volume = max(0, int(order_depth.buy_orders[best_bid]))
        ask_volume = max(0, -int(order_depth.sell_orders[best_ask]))
        mid = 0.5 * (best_bid + best_ask)

        if previous_fair is None:
            fair = mid
        else:
            fair = self._hydr_alpha * mid + (1.0 - self._hydr_alpha) * float(previous_fair)

        instantaneous_signal = self._hydr_instantaneous_signal(bid_volume, ask_volume)
        decayed_signal = self.HYDR_SIGNAL_DECAY * self._sanitize_number(previous_signal, default=0.0)
        signal_state = self._clip(
            decayed_signal + instantaneous_signal,
            -float(self.HYDR_MAX_SIGNAL_SHIFT),
            float(self.HYDR_MAX_SIGNAL_SHIFT),
        )

        active_limit = min(int(self.HYDR_ACTIVE_LIMIT), int(self.POSITION_LIMITS[self.HYDR_PRODUCT]))
        effective_position = int(position)
        orders: List[Order] = []

        if best_ask < fair - float(self.HYDR_TAKE_EDGE) and effective_position < active_limit:
            quantity = min(ask_volume, int(self.HYDR_TAKE_SIZE), active_limit - effective_position)
            if quantity > 0:
                orders.append(Order(self.HYDR_PRODUCT, best_ask, quantity))
                effective_position += quantity

        if best_bid > fair + float(self.HYDR_TAKE_EDGE) and effective_position > -active_limit:
            quantity = min(bid_volume, int(self.HYDR_TAKE_SIZE), active_limit + effective_position)
            if quantity > 0:
                orders.append(Order(self.HYDR_PRODUCT, best_bid, -quantity))
                effective_position -= quantity

        reservation_price = fair + signal_state - float(self.HYDR_INVENTORY_SKEW) * effective_position
        bid_price, ask_price = self._passive_hydr_quotes(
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

        return orders, fair, signal_state

    def _hydr_instantaneous_signal(self, bid_volume: int, ask_volume: int) -> float:
        small_bid = bid_volume <= int(self.HYDR_SMALL_VOL_THRESHOLD)
        small_ask = ask_volume <= int(self.HYDR_SMALL_VOL_THRESHOLD)
        huge_bid = bid_volume >= int(self.HYDR_HUGE_VOL_THRESHOLD)
        huge_ask = ask_volume >= int(self.HYDR_HUGE_VOL_THRESHOLD)

        if small_ask and not small_bid:
            signal = float(self.HYDR_SMALL_SIGNAL_SHIFT)
            if huge_bid:
                signal += float(self.HYDR_COMBO_BONUS)
            return signal

        if small_bid and not small_ask:
            signal = -float(self.HYDR_SMALL_SIGNAL_SHIFT)
            if huge_ask:
                signal -= float(self.HYDR_COMBO_BONUS)
            return signal

        depth = bid_volume + ask_volume
        if depth <= 0 or bid_volume == ask_volume:
            return 0.0

        top_imbalance = (bid_volume - ask_volume) / float(depth)
        return float(self.HYDR_NON_SMALL_IMB_MULT) * top_imbalance

    def _passive_hydr_quotes(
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

    def _market_make(
        self,
        product: str,
        order_depth: OrderDepth,
        position: int,
        previous_fair: Optional[float],
        params: Dict[str, float],
    ) -> Tuple[List[Order], Optional[float]]:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return [], previous_fair

        orders: List[Order] = []
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        mid = 0.5 * (best_bid + best_ask)

        if previous_fair is None:
            fair = mid
        else:
            alpha = self._alphas[product]
            fair = alpha * mid + (1.0 - alpha) * float(previous_fair)

        active_limit = int(params["active_limit"])
        hard_limit = int(self.POSITION_LIMITS[product])
        active_limit = min(active_limit, hard_limit)
        order_size = int(params["order_size"])
        take_edge = float(params["take_edge"])

        effective_position = int(position)

        if best_ask < fair - take_edge and effective_position < active_limit:
            ask_volume = -int(order_depth.sell_orders[best_ask])
            quantity = min(ask_volume, order_size, active_limit - effective_position)
            if quantity > 0:
                orders.append(Order(product, best_ask, quantity))
                effective_position += quantity

        if best_bid > fair + take_edge and effective_position > -active_limit:
            bid_volume = int(order_depth.buy_orders[best_bid])
            quantity = min(bid_volume, order_size, active_limit + effective_position)
            if quantity > 0:
                orders.append(Order(product, best_bid, -quantity))
                effective_position -= quantity

        bid_price, ask_price = self._passive_quotes(
            order_depth=order_depth,
            fair=fair,
            position=effective_position,
            quote_width=float(params["quote_width"]),
            inventory_skew=float(params["inventory_skew"]),
        )

        buy_capacity = min(order_size, active_limit - effective_position)
        sell_capacity = min(order_size, active_limit + effective_position)

        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(product, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(product, ask_price, -sell_capacity))

        return orders, fair

    def _passive_quotes(
        self,
        order_depth: OrderDepth,
        fair: float,
        position: int,
        quote_width: float,
        inventory_skew: float,
    ) -> Tuple[int, int]:
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        reservation_price = fair - inventory_skew * int(position)

        bid_price = int(math.floor(reservation_price - quote_width))
        ask_price = int(math.ceil(reservation_price + quote_width))

        bid_price = min(bid_price, best_ask - 1)
        ask_price = max(ask_price, best_bid + 1)

        if bid_price >= ask_price:
            bid_price = int(math.floor(reservation_price - 1))
            ask_price = int(math.ceil(reservation_price + 1))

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
        for product in (self.HYDR_PRODUCT, *self.MARKET_MAKE_PARAMS):
            value = parsed.get(product)
            if value is None:
                continue
            try:
                numeric_value = float(value)
            except Exception:
                continue
            if math.isfinite(numeric_value):
                output[product] = numeric_value
        signal_value = self._sanitize_number(parsed.get("hydr_signal"), default=None)
        if signal_value is not None:
            output["hydr_signal"] = signal_value
        return output

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        allowed_keys = {self.HYDR_PRODUCT, "hydr_signal", *self.MARKET_MAKE_PARAMS}
        compact = {
            key: round(float(value), 6)
            for key, value in trader_data.items()
            if key in allowed_keys and math.isfinite(float(value))
        }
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
