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

    MICROCHIP_PRODUCTS = (
        "MICROCHIP_CIRCLE",
        "MICROCHIP_OVAL",
        "MICROCHIP_RECTANGLE",
        "MICROCHIP_SQUARE",
        "MICROCHIP_TRIANGLE",
    )

    # CIRCLE is intentionally excluded from pair spreads. PCA/levels make it
    # look like its own component, while these four names form the tradable basket.
    PAIR_SPREADS = (
        ("OVAL_RECTANGLE", (("MICROCHIP_OVAL", 1.0), ("MICROCHIP_RECTANGLE", -1.0))),
        ("RECTANGLE_SQUARE_INV", (("MICROCHIP_RECTANGLE", 1.0), ("MICROCHIP_SQUARE", 1.0))),
        ("OVAL_SQUARE_INV", (("MICROCHIP_OVAL", 1.0), ("MICROCHIP_SQUARE", 1.0))),
        ("RECTANGLE_TRIANGLE", (("MICROCHIP_RECTANGLE", 1.0), ("MICROCHIP_TRIANGLE", -1.0))),
        ("SQUARE_TRIANGLE_INV", (("MICROCHIP_SQUARE", 1.0), ("MICROCHIP_TRIANGLE", 1.0))),
    )

    WINDOW = 1200
    MIN_OBSERVATIONS = 40
    ENTRY_Z = 2.6
    EXIT_Z = 0.6
    PAIR_UNIT = 10
    MIN_SPREAD_STD = 6.0

    params = {
        "POSITION_LIMITS": POSITION_LIMITS,
        "PAIR_SPREADS": PAIR_SPREADS,
        "WINDOW": WINDOW,
        "ENTRY_Z": ENTRY_Z,
        "EXIT_Z": EXIT_Z,
        "PAIR_UNIT": PAIR_UNIT,
        "MIN_SPREAD_STD": MIN_SPREAD_STD,
    }

    def run(self, state: TradingState) -> Tuple[Dict[Symbol, List[Order]], int, str]:
        data = self._decode_trader_data(state.traderData)
        mids: Dict[str, List[float]] = data["mid"]
        previous_target: Dict[str, int] = data["target"]

        quotes: Dict[str, Tuple[int, int, float]] = {}
        for product in self.MICROCHIP_PRODUCTS:
            quote = self._quote(state.order_depths.get(product))
            if quote is None:
                continue

            quotes[product] = quote
            history = mids.setdefault(product, [])
            history.append(quote[2])
            if len(history) > self.WINDOW + 1:
                del history[: len(history) - self.WINDOW - 1]

        target = self._target_from_spreads(mids, previous_target)
        result: Dict[Symbol, List[Order]] = {}

        for product in self.MICROCHIP_PRODUCTS:
            quote = quotes.get(product)
            if quote is None:
                continue

            position = int(state.position.get(product, 0))
            quantity = int(target.get(product, 0)) - position
            if quantity == 0:
                continue

            best_bid, best_ask, _ = quote
            price = best_bid if quantity > 0 else best_ask
            result[product] = [Order(product, int(price), int(quantity))]

        data["target"] = target
        trader_data = json.dumps(data, separators=(",", ":"))
        return result, 0, trader_data

    def _target_from_spreads(
        self,
        mids: Dict[str, List[float]],
        previous_target: Dict[str, int],
    ) -> Dict[str, int]:
        best_signal: Optional[Tuple[float, Tuple[Tuple[str, float], ...], str]] = None

        for name, legs in self.PAIR_SPREADS:
            spread_history = self._spread_history(mids, legs)
            if len(spread_history) < self.MIN_OBSERVATIONS:
                continue

            current = spread_history[-1]
            sample = spread_history[:-1]
            if len(sample) < self.MIN_OBSERVATIONS - 1:
                sample = spread_history

            mean = sum(sample) / len(sample)
            variance = sum((value - mean) * (value - mean) for value in sample) / max(1, len(sample) - 1)
            std = math.sqrt(variance)
            if std < self.MIN_SPREAD_STD:
                continue

            z_score = (current - mean) / std
            if best_signal is None or abs(z_score) > abs(best_signal[0]):
                best_signal = (z_score, legs, name)

        flat_target = {product: 0 for product in self.MICROCHIP_PRODUCTS}
        if best_signal is None:
            return flat_target

        z_score, legs, _ = best_signal
        if abs(z_score) >= self.ENTRY_Z:
            side = -1 if z_score > 0 else 1
            target = dict(flat_target)
            for product, weight in legs:
                raw_target = int(round(side * weight * self.PAIR_UNIT))
                limit = int(self.POSITION_LIMITS[product])
                target[product] = max(-limit, min(limit, raw_target))
            return target

        if abs(z_score) > self.EXIT_Z:
            return {
                product: max(
                    -int(self.POSITION_LIMITS[product]),
                    min(int(self.POSITION_LIMITS[product]), int(previous_target.get(product, 0))),
                )
                for product in self.MICROCHIP_PRODUCTS
            }

        return flat_target

    def _spread_history(
        self,
        mids: Dict[str, List[float]],
        legs: Tuple[Tuple[str, float], ...],
    ) -> List[float]:
        length = min((len(mids.get(product, [])) for product, _ in legs), default=0)
        length = min(length, self.WINDOW)
        values: List[float] = []

        for offset in range(length, 0, -1):
            spread = 0.0
            for product, weight in legs:
                spread += float(weight) * mids[product][-offset]
            values.append(spread)

        return values

    def _decode_trader_data(self, trader_data: str) -> Dict[str, Dict[str, List[float]]]:
        empty = {
            "mid": {product: [] for product in self.MICROCHIP_PRODUCTS},
            "target": {product: 0 for product in self.MICROCHIP_PRODUCTS},
        }
        if not trader_data:
            return empty

        try:
            decoded = json.loads(trader_data)
        except (TypeError, ValueError):
            return empty

        raw_mid = decoded.get("mid", {})
        raw_target = decoded.get("target", {})
        if not isinstance(raw_mid, dict):
            raw_mid = {}
        if not isinstance(raw_target, dict):
            raw_target = {}

        mids = {}
        for product in self.MICROCHIP_PRODUCTS:
            values = raw_mid.get(product, [])
            if not isinstance(values, list):
                values = []
            mids[product] = [float(value) for value in values[-self.WINDOW - 1 :]]

        target = {product: int(raw_target.get(product, 0)) for product in self.MICROCHIP_PRODUCTS}
        return {"mid": mids, "target": target}

    def _quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int, float]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None

        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        return best_bid, best_ask, (best_bid + best_ask) / 2.0
