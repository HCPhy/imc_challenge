import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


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

    # Final Round 3 starts at TTE=5d.  Historical days have different TTEs,
    # but fitting IV from the live chain absorbs most of that level mismatch.
    TTE_DAYS = 5.0
    BASE_SIGMA = 0.235
    MIN_SIGMA = 0.12
    MAX_SIGMA = 0.60
    VOL_ALPHA = 0.35
    FIT_PRODUCTS = ("VEV_5000", "VEV_5100", "VEV_5200", "VEV_5300", "VEV_5500")

    ACTIVE_VOUCHER_LIMIT = 80
    ACTIVE_UNDERLYING_LIMIT = 185
    SPREAD_ORDER_SIZE = 5
    SINGLE_ORDER_SIZE = 5
    HEDGE_ORDER_SIZE = 30
    HEDGE_DEADBAND = 6.0

    LONG_5400_5500_EDGE = 3.4
    SHORT_5300_5400_EDGE = 999.0
    LONG_5400_SINGLE_EDGE = 999.0

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}

        spot_quote = self._quote(state.order_depths.get(self.UNDERLYING))
        if spot_quote is None:
            return result, 0, self._write_trader_data(trader_data)

        spot = spot_quote[2]
        sigma_est = self._estimate_sigma(state.order_depths, spot)
        previous_sigma = trader_data.get("velv_sigma")
        if sigma_est is None:
            sigma = previous_sigma if previous_sigma is not None else self.BASE_SIGMA
        elif previous_sigma is None:
            sigma = sigma_est
        else:
            sigma = self.VOL_ALPHA * sigma_est + (1.0 - self.VOL_ALPHA) * previous_sigma
        sigma = self._clip(sigma, self.MIN_SIGMA, self.MAX_SIGMA)
        trader_data["velv_sigma"] = sigma

        fair: Dict[str, float] = {}
        delta: Dict[str, float] = {}
        for product, strike in self.STRIKES.items():
            fair[product] = self._bs_call_price(spot, strike, self._tte_years(), sigma)
            delta[product] = self._bs_delta(spot, strike, self._tte_years(), sigma)

        planned_positions = {product: int(state.position.get(product, 0)) for product in self.POSITION_LIMITS}
        order_accumulator: Dict[str, int] = {}

        self._trade_long_spread(
            low_product="VEV_5400",
            high_product="VEV_5500",
            edge_threshold=float(self.LONG_5400_5500_EDGE),
            order_depths=state.order_depths,
            fair=fair,
            planned_positions=planned_positions,
            order_accumulator=order_accumulator,
        )
        self._trade_short_spread(
            low_product="VEV_5300",
            high_product="VEV_5400",
            edge_threshold=float(self.SHORT_5300_5400_EDGE),
            order_depths=state.order_depths,
            fair=fair,
            planned_positions=planned_positions,
            order_accumulator=order_accumulator,
        )
        self._trade_single_cheap_call(
            product="VEV_5400",
            edge_threshold=float(self.LONG_5400_SINGLE_EDGE),
            order_depths=state.order_depths,
            fair=fair,
            planned_positions=planned_positions,
            order_accumulator=order_accumulator,
        )

        for product, quantity in order_accumulator.items():
            if quantity == 0:
                continue
            quote = self._quote(state.order_depths.get(product))
            if quote is None:
                continue
            best_bid, best_ask, _ = quote
            price = best_ask if quantity > 0 else best_bid
            result[product].append(Order(product, price, quantity))

        hedge_order = self._build_delta_hedge_order(
            order_depth=state.order_depths.get(self.UNDERLYING),
            planned_positions=planned_positions,
            delta=delta,
        )
        if hedge_order is not None:
            result[self.UNDERLYING].append(hedge_order)

        return result, 0, self._write_trader_data(trader_data)

    def _trade_long_spread(
        self,
        low_product: str,
        high_product: str,
        edge_threshold: float,
        order_depths: Dict[str, OrderDepth],
        fair: Dict[str, float],
        planned_positions: Dict[str, int],
        order_accumulator: Dict[str, int],
    ) -> None:
        low_quote = self._quote(order_depths.get(low_product))
        high_quote = self._quote(order_depths.get(high_product))
        if low_quote is None or high_quote is None:
            return

        _, low_ask, _ = low_quote
        high_bid, _, _ = high_quote
        fair_spread = fair[low_product] - fair[high_product]
        market_cost = low_ask - high_bid
        edge = fair_spread - market_cost
        if edge < edge_threshold:
            return

        quantity = min(
            int(self.SPREAD_ORDER_SIZE),
            self._visible_ask_size(order_depths[low_product], low_ask),
            self._visible_bid_size(order_depths[high_product], high_bid),
            self._buy_capacity(low_product, planned_positions[low_product]),
            self._sell_capacity(high_product, planned_positions[high_product]),
        )
        if quantity <= 0:
            return

        self._add_planned_order(low_product, quantity, planned_positions, order_accumulator)
        self._add_planned_order(high_product, -quantity, planned_positions, order_accumulator)

    def _trade_short_spread(
        self,
        low_product: str,
        high_product: str,
        edge_threshold: float,
        order_depths: Dict[str, OrderDepth],
        fair: Dict[str, float],
        planned_positions: Dict[str, int],
        order_accumulator: Dict[str, int],
    ) -> None:
        low_quote = self._quote(order_depths.get(low_product))
        high_quote = self._quote(order_depths.get(high_product))
        if low_quote is None or high_quote is None:
            return

        low_bid, _, _ = low_quote
        _, high_ask, _ = high_quote
        fair_spread = fair[low_product] - fair[high_product]
        market_value = low_bid - high_ask
        edge = market_value - fair_spread
        if edge < edge_threshold:
            return

        quantity = min(
            int(self.SPREAD_ORDER_SIZE),
            self._visible_bid_size(order_depths[low_product], low_bid),
            self._visible_ask_size(order_depths[high_product], high_ask),
            self._sell_capacity(low_product, planned_positions[low_product]),
            self._buy_capacity(high_product, planned_positions[high_product]),
        )
        if quantity <= 0:
            return

        self._add_planned_order(low_product, -quantity, planned_positions, order_accumulator)
        self._add_planned_order(high_product, quantity, planned_positions, order_accumulator)

    def _trade_single_cheap_call(
        self,
        product: str,
        edge_threshold: float,
        order_depths: Dict[str, OrderDepth],
        fair: Dict[str, float],
        planned_positions: Dict[str, int],
        order_accumulator: Dict[str, int],
    ) -> None:
        quote = self._quote(order_depths.get(product))
        if quote is None:
            return

        _, best_ask, _ = quote
        edge = fair[product] - best_ask
        if edge < edge_threshold:
            return

        quantity = min(
            int(self.SINGLE_ORDER_SIZE),
            self._visible_ask_size(order_depths[product], best_ask),
            self._buy_capacity(product, planned_positions[product]),
        )
        if quantity <= 0:
            return

        self._add_planned_order(product, quantity, planned_positions, order_accumulator)

    def _build_delta_hedge_order(
        self,
        order_depth: Optional[OrderDepth],
        planned_positions: Dict[str, int],
        delta: Dict[str, float],
    ) -> Optional[Order]:
        quote = self._quote(order_depth)
        if quote is None:
            return None
        best_bid, best_ask, _ = quote

        option_delta = 0.0
        for product in self.STRIKES:
            option_delta += planned_positions.get(product, 0) * delta.get(product, 0.0)

        current_vel = planned_positions.get(self.UNDERLYING, 0)
        target_vel = int(round(-option_delta))
        target_vel = int(self._clip(target_vel, -self.ACTIVE_UNDERLYING_LIMIT, self.ACTIVE_UNDERLYING_LIMIT))
        hedge_gap = target_vel - current_vel
        if abs(hedge_gap) < float(self.HEDGE_DEADBAND):
            return None

        if hedge_gap > 0:
            quantity = min(
                int(self.HEDGE_ORDER_SIZE),
                int(round(hedge_gap)),
                self._visible_ask_size(order_depth, best_ask),
                int(self.POSITION_LIMITS[self.UNDERLYING]) - current_vel,
            )
            if quantity > 0:
                planned_positions[self.UNDERLYING] = current_vel + quantity
                return Order(self.UNDERLYING, best_ask, quantity)
        else:
            quantity = min(
                int(self.HEDGE_ORDER_SIZE),
                int(round(-hedge_gap)),
                self._visible_bid_size(order_depth, best_bid),
                int(self.POSITION_LIMITS[self.UNDERLYING]) + current_vel,
            )
            if quantity > 0:
                planned_positions[self.UNDERLYING] = current_vel - quantity
                return Order(self.UNDERLYING, best_bid, -quantity)

        return None

    def _add_planned_order(
        self,
        product: str,
        quantity: int,
        planned_positions: Dict[str, int],
        order_accumulator: Dict[str, int],
    ) -> None:
        planned_positions[product] = int(planned_positions.get(product, 0)) + int(quantity)
        order_accumulator[product] = int(order_accumulator.get(product, 0)) + int(quantity)

    def _buy_capacity(self, product: str, position: int) -> int:
        active_limit = min(int(self.ACTIVE_VOUCHER_LIMIT), int(self.POSITION_LIMITS[product]))
        return max(0, active_limit - int(position))

    def _sell_capacity(self, product: str, position: int) -> int:
        active_limit = min(int(self.ACTIVE_VOUCHER_LIMIT), int(self.POSITION_LIMITS[product]))
        return max(0, active_limit + int(position))

    def _estimate_sigma(self, order_depths: Dict[str, OrderDepth], spot: float) -> Optional[float]:
        estimates: List[float] = []
        tte = self._tte_years()
        for product in self.FIT_PRODUCTS:
            quote = self._quote(order_depths.get(product))
            if quote is None:
                continue
            _, _, option_mid = quote
            strike = self.STRIKES[product]
            sigma = self._implied_vol_call(spot, strike, tte, option_mid)
            if sigma is None:
                continue
            if math.isfinite(sigma):
                estimates.append(float(self._clip(sigma, self.MIN_SIGMA, self.MAX_SIGMA)))

        if len(estimates) < 3:
            return None
        estimates.sort()
        return estimates[len(estimates) // 2]

    def _quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int, float]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        if best_bid <= 0 or best_ask <= 0:
            return None
        return best_bid, best_ask, 0.5 * (best_bid + best_ask)

    def _visible_bid_size(self, order_depth: Optional[OrderDepth], price: int) -> int:
        if order_depth is None:
            return 0
        return max(0, int(order_depth.buy_orders.get(price, 0)))

    def _visible_ask_size(self, order_depth: Optional[OrderDepth], price: int) -> int:
        if order_depth is None:
            return 0
        return max(0, -int(order_depth.sell_orders.get(price, 0)))

    def _tte_years(self) -> float:
        return float(self.TTE_DAYS) / 365.0

    def _bs_call_price(self, spot: float, strike: float, tte: float, sigma: float) -> float:
        if tte <= 0.0 or sigma <= 0.0:
            return max(float(spot) - float(strike), 0.0)
        vol_time = float(sigma) * math.sqrt(float(tte))
        if vol_time <= 0.0:
            return max(float(spot) - float(strike), 0.0)
        d1 = (math.log(float(spot) / float(strike)) + 0.5 * sigma * sigma * tte) / vol_time
        d2 = d1 - vol_time
        return float(spot) * self._norm_cdf(d1) - float(strike) * self._norm_cdf(d2)

    def _bs_delta(self, spot: float, strike: float, tte: float, sigma: float) -> float:
        if tte <= 0.0 or sigma <= 0.0:
            return 1.0 if spot > strike else 0.0
        vol_time = float(sigma) * math.sqrt(float(tte))
        if vol_time <= 0.0:
            return 1.0 if spot > strike else 0.0
        d1 = (math.log(float(spot) / float(strike)) + 0.5 * sigma * sigma * tte) / vol_time
        return self._norm_cdf(d1)

    def _implied_vol_call(
        self,
        spot: float,
        strike: float,
        tte: float,
        option_price: float,
    ) -> Optional[float]:
        lower_bound = max(float(spot) - float(strike), 0.0)
        if option_price < lower_bound - 1e-9:
            return None
        if option_price <= lower_bound + 1e-9:
            return self.MIN_SIGMA

        low = 1e-6
        high = float(self.MAX_SIGMA)
        high_price = self._bs_call_price(spot, strike, tte, high)
        while high_price < option_price and high < 5.0:
            high *= 2.0
            high_price = self._bs_call_price(spot, strike, tte, high)

        for _ in range(60):
            mid = 0.5 * (low + high)
            mid_price = self._bs_call_price(spot, strike, tte, mid)
            if mid_price < option_price:
                low = mid
            else:
                high = mid
        return 0.5 * (low + high)

    def _norm_cdf(self, value: float) -> float:
        return 0.5 * (1.0 + math.erf(float(value) / math.sqrt(2.0)))

    def _read_trader_data(self, raw: str) -> Dict[str, float]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except Exception:
            return {}
        if not isinstance(parsed, dict):
            return {}

        sigma = self._sanitize_number(parsed.get("velv_sigma"), default=None)
        if sigma is None:
            return {}
        return {"velv_sigma": sigma}

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        sigma = self._sanitize_number(trader_data.get("velv_sigma"), default=None)
        if sigma is None:
            return "{}"
        return json.dumps({"velv_sigma": round(float(sigma), 6)}, separators=(",", ":"))

    def _sanitize_number(self, value, default):
        try:
            numeric_value = float(value)
        except Exception:
            return default
        if not math.isfinite(numeric_value):
            return default
        return numeric_value

    def _clip(self, value: float, low: float, high: float) -> float:
        return max(float(low), min(float(high), float(value)))
