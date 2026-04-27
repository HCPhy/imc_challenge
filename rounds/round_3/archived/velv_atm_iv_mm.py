from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from datamodel import Order, OrderDepth, TradingState


# Round 3 voucher time-to-expiry is not available in TradingState.
# Change this manually before each run:
#   0 -> historical day 0 (8d TTE)
#   1 -> historical day 1 (7d TTE)
#   2 -> historical day 2 (6d TTE)
#   3 -> live round 3 submission day (5d TTE)
ROUND3_TRADING_DAY = 2
ROUND3_TTE_BY_DAY = {
    0: 8.0,
    1: 7.0,
    2: 6.0,
    3: 5.0,
}


class Trader:
    UNDERLYING = "VELVETFRUIT_EXTRACT"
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
    STRIKES = {
        "VEV_4000": 4000,
        "VEV_4500": 4500,
        "VEV_5000": 5000,
        "VEV_5100": 5100,
        "VEV_5200": 5200,
        "VEV_5300": 5300,
        "VEV_5400": 5400,
        "VEV_5500": 5500,
        "VEV_6000": 6000,
        "VEV_6500": 6500,
    }

    # Best expanded near-ATM strip from the product-set sweep.
    # VEV_5000 behaves like shallow ITM, while VEV_5400 added too much churn.
    ATM_PRODUCTS = ("VEV_5100", "VEV_5200", "VEV_5300")
    ATM_IV_PRODUCTS = ("VEV_5100", "VEV_5200", "VEV_5300")

    TTE_DAYS = ROUND3_TTE_BY_DAY[ROUND3_TRADING_DAY]
    BASE_IV = 0.235
    MIN_IV = 0.12
    MAX_IV = 1.00
    FAIR_IV_ALPHA = 0.02
    IV_MODE = "flat_median"  # flat_median or surface_quad
    SURFACE_MIN_POINTS = 3

    ATM_QUOTE_WIDTH = 1.0
    ATM_TAKE_EDGE = 3.0
    ATM_ORDER_SIZE = 3
    ATM_TAKE_SIZE = 3
    ATM_ACTIVE_LIMIT = 60
    ATM_INVENTORY_SKEW = 0.02
    ATM_MAX_SKEW = 8.0

    ENABLE_DELTA_HEDGE = True
    HEDGE_RATIO = 1.0
    HEDGE_DEADBAND = 8.0
    HEDGE_ORDER_SIZE = 30
    HEDGE_ACTIVE_LIMIT = 180

    def __init__(self):
        self._tte_years = max(float(self.TTE_DAYS) / 365.0, 1e-9)
        self._sqrt_tte = math.sqrt(self._tte_years)
        self._inv_sqrt_two = 1.0 / math.sqrt(2.0)
        self._inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}
        planned_positions = {product: int(state.position.get(product, 0)) for product in self.POSITION_LIMITS}

        spot_quote = self._quote(state.order_depths.get(self.UNDERLYING))
        if spot_quote is None:
            return result, 0, self._write_trader_data(trader_data)
        _, _, spot_mid = spot_quote

        fair_iv_by_product = self._update_fair_iv_by_product(
            order_depths=state.order_depths,
            spot_mid=float(spot_mid),
            trader_data=trader_data,
        )
        if fair_iv_by_product is None:
            return result, 0, self._write_trader_data(trader_data)

        fair_by_product: Dict[str, float] = {}
        delta_by_product: Dict[str, float] = {}
        for product in self.ATM_PRODUCTS:
            strike = float(self.STRIKES[product])
            fair_iv = float(fair_iv_by_product[product])
            fair_by_product[product] = self._bs_call_price(float(spot_mid), strike, self._tte_years, fair_iv)
            delta_by_product[product] = self._bs_call_delta(float(spot_mid), strike, self._tte_years, fair_iv)
            orders = self._trade_atm_option(
                product=product,
                order_depth=state.order_depths.get(product),
                fair_price=fair_by_product[product],
                position=planned_positions.get(product, 0),
            )
            for order in orders:
                result[product].append(order)
                planned_positions[product] = planned_positions.get(product, 0) + int(order.quantity)

        if bool(self.ENABLE_DELTA_HEDGE):
            hedge_order = self._build_delta_hedge_order(
                order_depth=state.order_depths.get(self.UNDERLYING),
                planned_positions=planned_positions,
                delta_by_product=delta_by_product,
            )
            if hedge_order is not None:
                result[self.UNDERLYING].append(hedge_order)

        if fair_iv_by_product:
            trader_data["atm_fair_iv"] = self._median(list(fair_iv_by_product.values()))
        for product, fair_iv in fair_iv_by_product.items():
            trader_data[f"iv_{product}"] = fair_iv
        for product, fair in fair_by_product.items():
            trader_data[f"fair_{product}"] = fair
        return result, 0, self._write_trader_data(trader_data)

    def _update_fair_iv_by_product(
        self,
        order_depths: Dict[str, OrderDepth],
        spot_mid: float,
        trader_data: Dict[str, float],
    ) -> Optional[Dict[str, float]]:
        market_ivs: Dict[str, float] = {}
        for product in self.ATM_IV_PRODUCTS:
            quote = self._quote(order_depths.get(product))
            if quote is None:
                continue
            _, _, option_mid = quote
            strike = float(self.STRIKES[product])
            sigma = self._implied_vol_call(float(spot_mid), strike, float(option_mid))
            if sigma is None or not math.isfinite(float(sigma)):
                continue
            market_ivs[product] = self._clip(float(sigma), float(self.MIN_IV), float(self.MAX_IV))

        if str(self.IV_MODE) == "surface_quad":
            raw_iv_by_product = self._surface_quad_fair_iv_by_product(
                spot_mid=float(spot_mid),
                market_ivs=market_ivs,
                trader_data=trader_data,
            )
        else:
            raw_iv_by_product = self._flat_median_fair_iv_by_product(
                market_ivs=market_ivs,
                trader_data=trader_data,
            )

        if raw_iv_by_product is None:
            return None

        fair_iv_by_product: Dict[str, float] = {}
        alpha = float(self.FAIR_IV_ALPHA)
        for product in self.ATM_PRODUCTS:
            raw_iv = float(raw_iv_by_product.get(product, self.BASE_IV))
            previous = trader_data.get(f"iv_{product}")
            if previous is None:
                fair_iv = raw_iv
            else:
                fair_iv = alpha * raw_iv + (1.0 - alpha) * float(previous)
            fair_iv_by_product[product] = self._clip(float(fair_iv), float(self.MIN_IV), float(self.MAX_IV))

        return fair_iv_by_product

    def _flat_median_fair_iv_by_product(
        self,
        market_ivs: Dict[str, float],
        trader_data: Dict[str, float],
    ) -> Optional[Dict[str, float]]:
        previous = trader_data.get("atm_fair_iv")
        if market_ivs:
            raw_fair_iv = self._median(list(market_ivs.values()))
        elif previous is not None:
            raw_fair_iv = float(previous)
        else:
            raw_fair_iv = float(self.BASE_IV)

        return {product: raw_fair_iv for product in self.ATM_PRODUCTS}

    def _surface_quad_fair_iv_by_product(
        self,
        spot_mid: float,
        market_ivs: Dict[str, float],
        trader_data: Dict[str, float],
    ) -> Optional[Dict[str, float]]:
        points: List[Tuple[float, float]] = []
        for product, sigma in market_ivs.items():
            strike = float(self.STRIKES[product])
            if spot_mid <= 0.0 or strike <= 0.0:
                continue
            points.append((self._effective_moneyness(spot_mid, strike), float(sigma)))

        min_points = max(3, int(self.SURFACE_MIN_POINTS))
        if len(points) < min_points:
            fallback = self._flat_median_fair_iv_by_product(market_ivs, trader_data)
            return fallback

        coefficients = self._fit_quadratic(points)
        if coefficients is None:
            fallback = self._flat_median_fair_iv_by_product(market_ivs, trader_data)
            return fallback

        a, b, c = coefficients
        raw_iv_by_product: Dict[str, float] = {}
        for product in self.ATM_PRODUCTS:
            strike = float(self.STRIKES[product])
            x = self._effective_moneyness(spot_mid, strike)
            sigma = a + b * x + c * x * x
            raw_iv_by_product[product] = self._clip(float(sigma), float(self.MIN_IV), float(self.MAX_IV))
        return raw_iv_by_product

    def _trade_atm_option(
        self,
        product: str,
        order_depth: Optional[OrderDepth],
        fair_price: float,
        position: int,
    ) -> List[Order]:
        quote = self._quote(order_depth)
        if quote is None or order_depth is None:
            return []
        best_bid, best_ask, _ = quote
        bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
        ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))

        working_limit = min(int(self.ATM_ACTIVE_LIMIT), int(self.POSITION_LIMITS[product]))
        effective_position = int(position)
        orders: List[Order] = []

        reservation_price = self._reservation_price(fair_price, effective_position)
        if best_ask <= reservation_price - float(self.ATM_TAKE_EDGE) and effective_position < working_limit:
            buy_qty = min(
                ask_volume,
                int(self.ATM_TAKE_SIZE),
                working_limit - effective_position,
            )
            if buy_qty > 0:
                orders.append(Order(product, best_ask, buy_qty))
                effective_position += buy_qty

        reservation_price = self._reservation_price(fair_price, effective_position)
        if best_bid >= reservation_price + float(self.ATM_TAKE_EDGE) and effective_position > -working_limit:
            sell_qty = min(
                bid_volume,
                int(self.ATM_TAKE_SIZE),
                working_limit + effective_position,
            )
            if sell_qty > 0:
                orders.append(Order(product, best_bid, -sell_qty))
                effective_position -= sell_qty

        reservation_price = self._reservation_price(fair_price, effective_position)
        bid_price, ask_price = self._option_quotes(order_depth, reservation_price)
        buy_capacity = min(int(self.ATM_ORDER_SIZE), max(0, working_limit - effective_position))
        sell_capacity = min(int(self.ATM_ORDER_SIZE), max(0, working_limit + effective_position))
        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(product, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(product, ask_price, -sell_capacity))
        return orders

    def _reservation_price(self, fair_price: float, position: int) -> float:
        inventory_shift = self._clip(
            float(self.ATM_INVENTORY_SKEW) * float(position),
            -float(self.ATM_MAX_SKEW),
            float(self.ATM_MAX_SKEW),
        )
        return float(fair_price) - inventory_shift

    def _option_quotes(
        self,
        order_depth: OrderDepth,
        reservation_price: float,
    ) -> Tuple[int, int]:
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        bid_price = int(math.floor(float(reservation_price) - float(self.ATM_QUOTE_WIDTH)))
        ask_price = int(math.ceil(float(reservation_price) + float(self.ATM_QUOTE_WIDTH)))
        bid_price = min(bid_price, best_ask - 1)
        ask_price = max(ask_price, best_bid + 1)
        if bid_price >= ask_price:
            bid_price = int(math.floor(float(reservation_price) - 1.0))
            ask_price = int(math.ceil(float(reservation_price) + 1.0))
            bid_price = min(bid_price, best_ask - 1)
            ask_price = max(ask_price, best_bid + 1)
        return bid_price, ask_price

    def _build_delta_hedge_order(
        self,
        order_depth: Optional[OrderDepth],
        planned_positions: Dict[str, int],
        delta_by_product: Dict[str, float],
    ) -> Optional[Order]:
        quote = self._quote(order_depth)
        if quote is None or order_depth is None:
            return None
        best_bid, best_ask, _ = quote

        option_delta = 0.0
        for product in self.ATM_PRODUCTS:
            option_delta += int(planned_positions.get(product, 0)) * float(delta_by_product.get(product, 0.0))

        current_underlying = int(planned_positions.get(self.UNDERLYING, 0))
        active_limit = min(int(self.HEDGE_ACTIVE_LIMIT), int(self.POSITION_LIMITS[self.UNDERLYING]))
        target_underlying = int(round(-float(self.HEDGE_RATIO) * option_delta))
        target_underlying = int(self._clip(target_underlying, -active_limit, active_limit))
        hedge_gap = target_underlying - current_underlying
        if abs(float(hedge_gap)) < float(self.HEDGE_DEADBAND):
            return None

        if hedge_gap > 0:
            quantity = min(
                int(self.HEDGE_ORDER_SIZE),
                int(hedge_gap),
                max(0, -int(order_depth.sell_orders.get(best_ask, 0))),
                int(self.POSITION_LIMITS[self.UNDERLYING]) - current_underlying,
            )
            if quantity > 0:
                planned_positions[self.UNDERLYING] = current_underlying + quantity
                return Order(self.UNDERLYING, best_ask, quantity)
        else:
            quantity = min(
                int(self.HEDGE_ORDER_SIZE),
                int(-hedge_gap),
                max(0, int(order_depth.buy_orders.get(best_bid, 0))),
                int(self.POSITION_LIMITS[self.UNDERLYING]) + current_underlying,
            )
            if quantity > 0:
                planned_positions[self.UNDERLYING] = current_underlying - quantity
                return Order(self.UNDERLYING, best_bid, -quantity)
        return None

    def _implied_vol_call(
        self,
        spot: float,
        strike: float,
        option_price: float,
    ) -> Optional[float]:
        intrinsic = max(float(spot) - float(strike), 0.0)
        if option_price < intrinsic - 1e-9:
            return None
        if option_price <= intrinsic + 1e-9:
            return float(self.MIN_IV)

        low = 1e-6
        high = max(float(self.MAX_IV), float(self.MIN_IV))
        high_price = self._bs_call_price(spot, strike, self._tte_years, high)
        while high_price < option_price and high < 10.0:
            high *= 2.0
            high_price = self._bs_call_price(spot, strike, self._tte_years, high)
        if high_price < option_price:
            return None

        for _ in range(40):
            mid = 0.5 * (low + high)
            mid_price = self._bs_call_price(spot, strike, self._tte_years, mid)
            if mid_price < option_price:
                low = mid
            else:
                high = mid
        return max(0.5 * (low + high), float(self.MIN_IV))

    def _bs_call_price(self, spot: float, strike: float, tte: float, sigma: float) -> float:
        spot = float(spot)
        strike = float(strike)
        tte = float(tte)
        sigma = float(sigma)
        intrinsic = max(spot - strike, 0.0)
        if spot <= 0.0 or strike <= 0.0 or tte <= 0.0 or sigma <= 0.0:
            return intrinsic
        vol_time = sigma * math.sqrt(tte)
        if vol_time <= 0.0:
            return intrinsic
        d1 = (math.log(spot / strike) + 0.5 * sigma * sigma * tte) / vol_time
        d2 = d1 - vol_time
        cdf_d1 = 0.5 * (1.0 + math.erf(d1 * self._inv_sqrt_two))
        cdf_d2 = 0.5 * (1.0 + math.erf(d2 * self._inv_sqrt_two))
        return spot * cdf_d1 - strike * cdf_d2

    def _bs_call_delta(self, spot: float, strike: float, tte: float, sigma: float) -> float:
        spot = float(spot)
        strike = float(strike)
        tte = float(tte)
        sigma = float(sigma)
        if spot <= 0.0 or strike <= 0.0 or tte <= 0.0 or sigma <= 0.0:
            return 1.0 if spot > strike else 0.0
        vol_time = sigma * math.sqrt(tte)
        if vol_time <= 0.0:
            return 1.0 if spot > strike else 0.0
        d1 = (math.log(spot / strike) + 0.5 * sigma * sigma * tte) / vol_time
        return 0.5 * (1.0 + math.erf(d1 * self._inv_sqrt_two))

    def _effective_moneyness(self, spot: float, strike: float) -> float:
        return math.log(float(strike) / float(spot)) / self._sqrt_tte

    def _fit_quadratic(self, points: List[Tuple[float, float]]) -> Optional[Tuple[float, float, float]]:
        if len(points) < 3:
            return None

        s0 = float(len(points))
        s1 = s2 = s3 = s4 = 0.0
        t0 = t1 = t2 = 0.0
        for x_raw, y_raw in points:
            x = float(x_raw)
            y = float(y_raw)
            x2 = x * x
            s1 += x
            s2 += x2
            s3 += x2 * x
            s4 += x2 * x2
            t0 += y
            t1 += x * y
            t2 += x2 * y

        matrix = [
            [s0, s1, s2, t0],
            [s1, s2, s3, t1],
            [s2, s3, s4, t2],
        ]

        for pivot in range(3):
            best_row = pivot
            best_abs = abs(matrix[pivot][pivot])
            for row in range(pivot + 1, 3):
                candidate = abs(matrix[row][pivot])
                if candidate > best_abs:
                    best_abs = candidate
                    best_row = row
            if best_abs <= 1e-12:
                return None
            if best_row != pivot:
                matrix[pivot], matrix[best_row] = matrix[best_row], matrix[pivot]

            pivot_value = matrix[pivot][pivot]
            for col in range(pivot, 4):
                matrix[pivot][col] /= pivot_value

            for row in range(3):
                if row == pivot:
                    continue
                scale = matrix[row][pivot]
                if scale == 0.0:
                    continue
                for col in range(pivot, 4):
                    matrix[row][col] -= scale * matrix[pivot][col]

        return matrix[0][3], matrix[1][3], matrix[2][3]

    def _quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int, float]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        return best_bid, best_ask, 0.5 * (best_bid + best_ask)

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
        for key, value in parsed.items():
            numeric = self._sanitize_number(value, default=None)
            if numeric is not None:
                output[str(key)] = numeric
        return output

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact = {}
        keys = ["atm_fair_iv"]
        keys.extend(f"iv_{product}" for product in self.ATM_PRODUCTS)
        keys.extend(f"fair_{product}" for product in self.ATM_PRODUCTS)
        for key in keys:
            numeric = self._sanitize_number(trader_data.get(key), default=None)
            if numeric is not None:
                compact[key] = round(float(numeric), 6)
        return json.dumps(compact, separators=(",", ":"))

    def _median(self, values: List[float]) -> float:
        sorted_values = sorted(float(value) for value in values)
        n = len(sorted_values)
        if n == 0:
            return float(self.BASE_IV)
        mid = n // 2
        if n % 2:
            return sorted_values[mid]
        return 0.5 * (sorted_values[mid - 1] + sorted_values[mid])

    def _sanitize_number(self, value, default):
        try:
            numeric = float(value)
        except Exception:
            return default
        if not math.isfinite(numeric):
            return default
        return numeric

    def _clip(self, value: float, low: float, high: float) -> float:
        return max(float(low), min(float(high), float(value)))
