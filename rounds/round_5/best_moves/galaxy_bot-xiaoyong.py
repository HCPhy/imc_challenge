import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, Symbol, TradingState


class Trader:
    POSITION_LIMITS = {
        "GALAXY_SOUNDS_DARK_MATTER": 10,
        "GALAXY_SOUNDS_BLACK_HOLES": 10,
        "GALAXY_SOUNDS_PLANETARY_RINGS": 10,
        "GALAXY_SOUNDS_SOLAR_WINDS": 10,
        "GALAXY_SOUNDS_SOLAR_FLAMES": 10,
        "SLEEP_POD_SUEDE": 10,
        "SLEEP_POD_LAMB_WOOL": 10,
        "SLEEP_POD_POLYESTER": 10,
        "SLEEP_POD_NYLON": 10,
        "SLEEP_POD_COTTON": 10,
        "MICROCHIP_CIRCLE": 10,
        "MICROCHIP_OVAL": 10,
        "MICROCHIP_SQUARE": 10,
        "MICROCHIP_RECTANGLE": 10,
        "MICROCHIP_TRIANGLE": 10,
        "PEBBLES_XS": 10,
        "PEBBLES_S": 10,
        "PEBBLES_M": 10,
        "PEBBLES_L": 10,
        "PEBBLES_XL": 10,
        "ROBOT_VACUUMING": 10,
        "ROBOT_MOPPING": 10,
        "ROBOT_DISHES": 10,
        "ROBOT_LAUNDRY": 10,
        "ROBOT_IRONING": 10,
        "UV_VISOR_YELLOW": 10,
        "UV_VISOR_AMBER": 10,
        "UV_VISOR_ORANGE": 10,
        "UV_VISOR_RED": 10,
        "UV_VISOR_MAGENTA": 10,
        "TRANSLATOR_SPACE_GRAY": 10,
        "TRANSLATOR_ASTRO_BLACK": 10,
        "TRANSLATOR_ECLIPSE_CHARCOAL": 10,
        "TRANSLATOR_GRAPHITE_MIST": 10,
        "TRANSLATOR_VOID_BLUE": 10,
        "PANEL_1X2": 10,
        "PANEL_2X2": 10,
        "PANEL_1X4": 10,
        "PANEL_2X4": 10,
        "PANEL_4X4": 10,
        "OXYGEN_SHAKE_MORNING_BREATH": 10,
        "OXYGEN_SHAKE_EVENING_BREATH": 10,
        "OXYGEN_SHAKE_MINT": 10,
        "OXYGEN_SHAKE_CHOCOLATE": 10,
        "OXYGEN_SHAKE_GARLIC": 10,
        "SNACKPACK_CHOCOLATE": 10,
        "SNACKPACK_VANILLA": 10,
        "SNACKPACK_PISTACHIO": 10,
        "SNACKPACK_STRAWBERRY": 10,
        "SNACKPACK_RASPBERRY": 10,
    }

    GALAXY_PRODUCTS = (
        "GALAXY_SOUNDS_DARK_MATTER",
        "GALAXY_SOUNDS_BLACK_HOLES",
        "GALAXY_SOUNDS_PLANETARY_RINGS",
        "GALAXY_SOUNDS_SOLAR_WINDS",
        "GALAXY_SOUNDS_SOLAR_FLAMES",
    )

    # Trained in research/round5/initial_analysis.ipynb using days 2 and 3 only.
    # (leader, target, lookback_ticks, direction, weight)
    # direction=-1 means a positive leader move predicts a negative target move.
    LEAD_LAG_SIGNALS = (
        ("GALAXY_SOUNDS_SOLAR_WINDS", "GALAXY_SOUNDS_DARK_MATTER", 1, -1.0, 1.0),
        ("GALAXY_SOUNDS_SOLAR_FLAMES", "GALAXY_SOUNDS_PLANETARY_RINGS", 3, -1.0, 1.0),
        ("GALAXY_SOUNDS_BLACK_HOLES", "GALAXY_SOUNDS_SOLAR_FLAMES", 4, 1.0, 1.0),
        ("GALAXY_SOUNDS_SOLAR_FLAMES", "GALAXY_SOUNDS_SOLAR_WINDS", 10, -1.0, 1.0),
        ("GALAXY_SOUNDS_BLACK_HOLES", "GALAXY_SOUNDS_SOLAR_WINDS", 2, -1.0, 1.0),
    )

    ACTIVE_LIMIT = 10
    MIN_EDGE_TO_TRADE = 9.0
    SPREAD_EDGE_FRACTION = 0.75
    EDGE_BUFFER = 0.0
    AGGRESSIVE_EDGE_FRACTION = 1.0
    USE_AGGRESSIVE_EXECUTION = False
    MM_SIZE = 3
    MM_ALPHA_THRESHOLD_FRACTION = 0.5

    params = {
        "POSITION_LIMITS": POSITION_LIMITS,
        "LEAD_LAG_SIGNALS": LEAD_LAG_SIGNALS,
        "ACTIVE_LIMIT": ACTIVE_LIMIT,
        "MIN_EDGE_TO_TRADE": MIN_EDGE_TO_TRADE,
        "SPREAD_EDGE_FRACTION": SPREAD_EDGE_FRACTION,
        "EDGE_BUFFER": EDGE_BUFFER,
        "USE_AGGRESSIVE_EXECUTION": USE_AGGRESSIVE_EXECUTION,
        "MM_SIZE": MM_SIZE,
        "MM_ALPHA_THRESHOLD_FRACTION": MM_ALPHA_THRESHOLD_FRACTION,
    }

    def __init__(self) -> None:
        self.max_lookback = max(signal[2] for signal in self.LEAD_LAG_SIGNALS)
        self.history_length = self.max_lookback + 2

    def run(self, state: TradingState) -> Tuple[Dict[Symbol, List[Order]], int, str]:
        data = self._decode_trader_data(state.traderData)
        mids: Dict[str, List[float]] = data["mid"]

        for product in self.GALAXY_PRODUCTS:
            quote = self._quote(state.order_depths.get(product))
            if quote is None:
                continue
            best_bid, best_ask, mid = quote
            _ = best_bid, best_ask
            product_history = mids.setdefault(product, [])
            product_history.append(mid)
            if len(product_history) > self.history_length:
                del product_history[: len(product_history) - self.history_length]

        alphas = self._lead_lag_alphas(mids)
        result: Dict[Symbol, List[Order]] = {}

        for product, alpha in alphas.items():
            order_depth = state.order_depths.get(product)
            quote = self._quote(order_depth)
            if quote is None:
                continue

            best_bid, best_ask, _ = quote
            spread = max(0.0, float(best_ask - best_bid))
            threshold = max(
                float(self.MIN_EDGE_TO_TRADE),
                self.SPREAD_EDGE_FRACTION * spread + float(self.EDGE_BUFFER),
            )
            desired = self._desired_position(product, alpha, threshold)
            position = int(state.position.get(product, 0))
            quantity = desired - position
            if quantity != 0:
                price = self._execution_price(
                    best_bid=best_bid,
                    best_ask=best_ask,
                    quantity=quantity,
                    alpha=alpha,
                    spread=spread,
                    threshold=threshold,
                )
                result[product] = [Order(product, price, quantity)]
                continue

            mm_orders = self._market_making_orders(
                product=product,
                best_bid=best_bid,
                best_ask=best_ask,
                position=position,
                alpha=alpha,
                threshold=threshold,
            )
            if mm_orders:
                result[product] = mm_orders

        trader_data = json.dumps(data, separators=(",", ":"))
        return result, 0, trader_data

    def _decode_trader_data(self, trader_data: str) -> Dict[str, Dict[str, List[float]]]:
        empty = {"mid": {product: [] for product in self.GALAXY_PRODUCTS}}
        if not trader_data:
            return empty

        try:
            decoded = json.loads(trader_data)
        except (TypeError, ValueError):
            return empty

        raw_mid = decoded.get("mid", {})
        if not isinstance(raw_mid, dict):
            return empty

        mids: Dict[str, List[float]] = {}
        for product in self.GALAXY_PRODUCTS:
            values = raw_mid.get(product, [])
            if not isinstance(values, list):
                values = []
            mids[product] = [float(value) for value in values[-self.history_length :]]
        return {"mid": mids}

    def _lead_lag_alphas(self, mids: Dict[str, List[float]]) -> Dict[str, float]:
        alphas = {product: 0.0 for product in self.GALAXY_PRODUCTS}
        for leader, target, lookback, direction, weight in self.LEAD_LAG_SIGNALS:
            leader_history = mids.get(leader, [])
            if len(leader_history) <= lookback:
                continue

            leader_change = leader_history[-1] - leader_history[-lookback - 1]
            normalized_change = leader_change / math.sqrt(max(1, int(lookback)))
            alphas[target] += float(weight) * float(direction) * normalized_change
        return alphas

    def _desired_position(self, product: str, alpha: float, threshold: float) -> int:
        hard_limit = int(self.POSITION_LIMITS[product])
        active_limit = min(int(self.ACTIVE_LIMIT), hard_limit)

        if alpha > threshold:
            return active_limit
        if alpha < -threshold:
            return -active_limit
        return 0

    def _execution_price(
        self,
        *,
        best_bid: int,
        best_ask: int,
        quantity: int,
        alpha: float,
        spread: float,
        threshold: float,
    ) -> int:
        crosses_edge = abs(alpha) >= max(
            threshold,
            self.AGGRESSIVE_EDGE_FRACTION * spread + float(self.EDGE_BUFFER),
        )
        if self.USE_AGGRESSIVE_EXECUTION and crosses_edge:
            return int(best_ask if quantity > 0 else best_bid)

        return int(best_bid if quantity > 0 else best_ask)

    def _market_making_orders(
        self,
        *,
        product: str,
        best_bid: int,
        best_ask: int,
        position: int,
        alpha: float,
        threshold: float,
    ) -> List[Order]:
        if abs(float(alpha)) > float(self.MM_ALPHA_THRESHOLD_FRACTION) * float(threshold):
            return []

        limit = int(self.POSITION_LIMITS[product])
        size = max(1, int(self.MM_SIZE))
        buy_quantity = min(size, limit - int(position))
        sell_quantity = min(size, limit + int(position))

        orders: List[Order] = []
        if buy_quantity > 0:
            orders.append(Order(product, int(best_bid), int(buy_quantity)))
        if sell_quantity > 0:
            orders.append(Order(product, int(best_ask), -int(sell_quantity)))
        return orders

    def _quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int, float]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None

        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        return best_bid, best_ask, (best_bid + best_ask) / 2.0
