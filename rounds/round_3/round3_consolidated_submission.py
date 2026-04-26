from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


# Manual live-day knob for round-3 voucher TTE.
#   0 -> historical day 0 (8d TTE)
#   1 -> historical day 1 (7d TTE)
#   2 -> historical day 2 (6d TTE)
#   3 -> live round 3 submission day (5d TTE)
ROUND3_TRADING_DAY = 3
ROUND3_TTE_BY_DAY = {
    0: 8.0,
    1: 7.0,
    2: 6.0,
    3: 5.0,
}
ROUND3_TTE_DAYS = ROUND3_TTE_BY_DAY[ROUND3_TRADING_DAY]


class QuoteUtils:
    def _clip(self, value: float, low: float, high: float) -> float:
        return max(float(low), min(float(high), float(value)))

    def _sanitize_number(self, value, default):
        try:
            numeric = float(value)
        except Exception:
            return default
        if not math.isfinite(numeric):
            return default
        return numeric

    def _quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int, float]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        return best_bid, best_ask, 0.5 * (best_bid + best_ask)

    def _visible_bid_size(self, order_depth: Optional[OrderDepth], price: int) -> int:
        if order_depth is None:
            return 0
        return max(0, int(order_depth.buy_orders.get(price, 0)))

    def _visible_ask_size(self, order_depth: Optional[OrderDepth], price: int) -> int:
        if order_depth is None:
            return 0
        return max(0, -int(order_depth.sell_orders.get(price, 0)))

    def _norm_cdf(self, value: float) -> float:
        return 0.5 * (1.0 + math.erf(float(value) / math.sqrt(2.0)))


class HydroLayer(QuoteUtils):
    HYDR_PRODUCT = "HYDROGEL_PACK"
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
    HYDR_POSITION_LIMIT = POSITION_LIMITS[HYDR_PRODUCT]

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

    def _trade_hydr(
        self,
        order_depth: OrderDepth,
        position: int,
        previous_fair: Optional[float],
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

        limit = int(self.HYDR_POSITION_LIMIT)
        is_tail = self._is_hydr_tail(mid)

        raw_target = self._target_inventory(mid)
        raw_target = max(-limit, min(limit, int(raw_target)))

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
                orders.append(Order(self.HYDR_PRODUCT, best_ask, quantity))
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
                orders.append(Order(self.HYDR_PRODUCT, best_bid, -quantity))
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
            orders.append(Order(self.HYDR_PRODUCT, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(self.HYDR_PRODUCT, ask_price, -sell_capacity))

        return orders, fair

    def _target_inventory(self, mid: float) -> int:
        return self._erf_target_inventory(mid)

    def _erf_target_inventory(self, mid: float) -> int:
        erf_value = self._hydr_erf_value(mid)
        target = -float(self.HYDR_ERF_TARGET_SCALE) * erf_value
        return int(round(target))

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
        value = self._sanitize_number(parsed.get("hydr_fair"), default=None)
        if value is not None:
            output["hydr_fair"] = value
        return output

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact = {}
        value = self._sanitize_number(trader_data.get("hydr_fair"), default=None)
        if value is not None:
            compact["hydr_fair"] = round(value, 6)
        return json.dumps(compact, separators=(",", ":"))


class InventoryErfBase(QuoteUtils):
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
    ITM_PRODUCTS: Tuple[str, ...] = ()
    STRIKES: Dict[str, int] = {
        "VEV_4000": 4000,
    }

    ENABLE_VELV_LAYER = False
    ENABLE_ITM_LAYER = False

    VELV_FAIR_SPAN = 12
    VELV_QUOTE_WIDTH = 2.5
    VELV_ORDER_SIZE = 10
    VELV_ACTIVE_LIMIT = 160
    VELV_TARGET_SKEW = 0.03
    VELV_MAX_TARGET_SHIFT = 10.0
    VELV_TAKE_EDGE = 0.5
    VELV_TAKE_SIZE = 10
    VELV_TAKE_TARGET_GAP = 20
    VELV_ERF_CENTER = 5256.0
    VELV_ERF_WIDTH = 36.0
    VELV_ERF_TARGET_SCALE = 140
    VELV_ERF_TAIL_ABS = 0.95
    VELV_NORMAL_MAX_STEP = 20
    VELV_TAIL_MAX_STEP = 40
    VELV_OVER_LIMIT_UNWIND_STEP = 30

    ITM_ENABLE_BS_DRIFT = False
    ITM_BS_TTE_DAYS = ROUND3_TTE_DAYS
    ITM_BS_TICKS_PER_DAY = 10000.0
    ITM_BS_DRIFT_ALPHA = 0.35
    ITM_BS_DRIFT_SCALE = 0.35
    ITM_BS_SPOT_MOVE_CLIP = 12.0
    ITM_BS_FAIR_DRIFT_CLIP = 8.0
    ITM_BS_MIN_SIGMA = 0.12
    ITM_BS_MAX_SIGMA = 5.0
    ITM_BS_SIGMA_SOURCE = "raw"
    ITM_BS_SURFACE_FIT_PRODUCTS = ("VEV_5000", "VEV_5100", "VEV_5200", "VEV_5300", "VEV_5500")
    ITM_BS_SURFACE_IV_MIN = 0.15
    ITM_BS_SURFACE_MIN_POINTS = 3

    def __init__(self):
        self._velv_alpha = 2.0 / (float(self.VELV_FAIR_SPAN) + 1.0)
        self._itm_bs_tte_years = max(float(self.ITM_BS_TTE_DAYS) / 365.0, 1e-9)
        self._itm_bs_sqrt_tte = math.sqrt(self._itm_bs_tte_years)
        ticks_per_day = max(1.0, float(self.ITM_BS_TICKS_PER_DAY))
        self._itm_bs_dt_years = 1.0 / (365.0 * ticks_per_day)
        self._itm_bs_iv_iterations = 28
        self._itm_bs_iv_high_cap = 10.0
        self._inv_sqrt_two = 1.0 / math.sqrt(2.0)
        self._inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)

    def _update_spot_state(
        self,
        order_depth: Optional[OrderDepth],
        trader_data: Dict[str, float],
    ) -> Tuple[Optional[float], float]:
        quote = self._quote(order_depth)
        if quote is None:
            return None, 0.0

        spot_mid = float(quote[2])
        previous_spot_mid = trader_data.get("prev_spot_mid")
        previous_spot_drift = trader_data.get("spot_drift_ema")

        raw_spot_move = 0.0 if previous_spot_mid is None else spot_mid - float(previous_spot_mid)
        raw_spot_move = self._clip(
            raw_spot_move,
            -float(self.ITM_BS_SPOT_MOVE_CLIP),
            float(self.ITM_BS_SPOT_MOVE_CLIP),
        )
        if previous_spot_drift is None:
            spot_drift_estimate = raw_spot_move
        else:
            alpha = float(self.ITM_BS_DRIFT_ALPHA)
            spot_drift_estimate = alpha * raw_spot_move + (1.0 - alpha) * float(previous_spot_drift)

        trader_data["prev_spot_mid"] = spot_mid
        trader_data["spot_drift_ema"] = float(spot_drift_estimate)
        return spot_mid, float(spot_drift_estimate)

    def _trade_underlying(
        self,
        order_depth: OrderDepth,
        position: int,
        previous_signal_fair: Optional[float],
    ) -> Tuple[List[Order], Optional[float], Optional[float]]:
        quote = self._quote(order_depth)
        if quote is None:
            return [], previous_signal_fair, None

        _, _, spot_mid = quote
        orders, signal_fair = self._trade_erf_mm(
            product=self.UNDERLYING,
            order_depth=order_depth,
            position=position,
            previous_signal_fair=previous_signal_fair,
            signal_value=spot_mid,
            quote_offset=0.0,
            fair_adjustment=0.0,
            alpha=self._velv_alpha,
            active_limit=int(self.VELV_ACTIVE_LIMIT),
            quote_width=float(self.VELV_QUOTE_WIDTH),
            order_size=int(self.VELV_ORDER_SIZE),
            target_skew=float(self.VELV_TARGET_SKEW),
            max_target_shift=float(self.VELV_MAX_TARGET_SHIFT),
            take_edge=float(self.VELV_TAKE_EDGE),
            take_size=int(self.VELV_TAKE_SIZE),
            take_gap=int(self.VELV_TAKE_TARGET_GAP),
            erf_center=float(self.VELV_ERF_CENTER),
            erf_width=float(self.VELV_ERF_WIDTH),
            erf_target_scale=int(self.VELV_ERF_TARGET_SCALE),
            erf_tail_abs=float(self.VELV_ERF_TAIL_ABS),
            normal_max_step=int(self.VELV_NORMAL_MAX_STEP),
            tail_max_step=int(self.VELV_TAIL_MAX_STEP),
            over_limit_unwind_step=int(self.VELV_OVER_LIMIT_UNWIND_STEP),
        )
        return orders, signal_fair, spot_mid

    def _build_itm_sigma_context(
        self,
        order_depths: Dict[str, OrderDepth],
        spot_mid: float,
    ) -> Optional[Tuple[float, float, float]]:
        if str(self.ITM_BS_SIGMA_SOURCE) != "core_surface_quad":
            return None
        if spot_mid <= 0.0 or self._itm_bs_sqrt_tte <= 0.0:
            return None

        xs: List[float] = []
        ys: List[float] = []
        for product in self.ITM_BS_SURFACE_FIT_PRODUCTS:
            strike_text = str(product).split("_")[-1]
            try:
                strike = float(strike_text)
            except Exception:
                continue
            quote = self._quote(order_depths.get(str(product)))
            if quote is None:
                continue
            option_mid = float(quote[2])
            sigma = self._itm_bs_implied_vol(spot_mid, strike, option_mid)
            if sigma is None or not math.isfinite(sigma):
                continue
            if sigma <= float(self.ITM_BS_SURFACE_IV_MIN):
                continue
            xs.append(self._itm_effective_moneyness(spot_mid, strike))
            ys.append(self._clip(sigma, float(self.ITM_BS_MIN_SIGMA), float(self.ITM_BS_MAX_SIGMA)))

        min_points = max(3, int(self.ITM_BS_SURFACE_MIN_POINTS))
        if len(xs) < min_points:
            return None
        return self._solve_quadratic_fit(xs, ys)

    def _trade_erf_mm(
        self,
        product: str,
        order_depth: OrderDepth,
        position: int,
        previous_signal_fair: Optional[float],
        signal_value: float,
        quote_offset: float,
        fair_adjustment: float,
        alpha: float,
        active_limit: int,
        quote_width: float,
        order_size: int,
        target_skew: float,
        max_target_shift: float,
        take_edge: float,
        take_size: int,
        take_gap: int,
        erf_center: float,
        erf_width: float,
        erf_target_scale: int,
        erf_tail_abs: float,
        normal_max_step: int,
        tail_max_step: int,
        over_limit_unwind_step: int,
    ) -> Tuple[List[Order], Optional[float]]:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return [], previous_signal_fair

        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        bid_volume = max(0, int(order_depth.buy_orders[best_bid]))
        ask_volume = max(0, -int(order_depth.sell_orders[best_ask]))

        if previous_signal_fair is None:
            signal_fair = float(signal_value)
        else:
            signal_fair = alpha * float(signal_value) + (1.0 - alpha) * float(previous_signal_fair)

        fair_price = float(quote_offset) + signal_fair + float(fair_adjustment)
        hard_limit = int(self.POSITION_LIMITS[product])
        working_limit = min(int(active_limit), hard_limit)

        erf_value = self._erf_value(signal_value, erf_center, erf_width)
        raw_target = int(round(-float(erf_target_scale) * erf_value))
        raw_target = max(-working_limit, min(working_limit, raw_target))

        is_tail = abs(erf_value) >= float(erf_tail_abs)
        effective_position = int(position)
        execution_target = self._smooth_target(
            position=effective_position,
            raw_target=raw_target,
            limit=working_limit,
            is_tail=is_tail,
            normal_max_step=normal_max_step,
            tail_max_step=tail_max_step,
            over_limit_unwind_step=over_limit_unwind_step,
        )

        orders: List[Order] = []
        visible_ask_left = ask_volume
        visible_bid_left = bid_volume

        buy_gap = execution_target - effective_position
        if (
            take_size > 0
            and buy_gap >= take_gap
            and best_ask <= fair_price - take_edge
            and effective_position < working_limit
        ):
            quantity = min(visible_ask_left, take_size, buy_gap, working_limit - effective_position)
            if quantity > 0:
                orders.append(Order(product, best_ask, quantity))
                effective_position += quantity
                visible_ask_left -= quantity

        sell_gap = effective_position - execution_target
        if (
            take_size > 0
            and sell_gap >= take_gap
            and best_bid >= fair_price + take_edge
            and effective_position > -working_limit
        ):
            quantity = min(visible_bid_left, take_size, sell_gap, working_limit + effective_position)
            if quantity > 0:
                orders.append(Order(product, best_bid, -quantity))
                effective_position -= quantity
                visible_bid_left -= quantity

        target_gap = effective_position - execution_target
        target_shift = self._clip(-target_skew * target_gap, -max_target_shift, max_target_shift)
        reservation_price = fair_price + target_shift
        bid_price, ask_price = self._passive_quotes(order_depth, reservation_price, quote_width)

        buy_capacity = 0
        if execution_target >= effective_position:
            buy_capacity = min(order_size, max(0, working_limit - effective_position))
        sell_capacity = 0
        if execution_target <= effective_position:
            sell_capacity = min(order_size, max(0, working_limit + effective_position))

        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(product, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(product, ask_price, -sell_capacity))

        return orders, signal_fair

    def _itm_bs_drift_adjustment(
        self,
        spot_mid: float,
        strike: float,
        option_mid: float,
        expected_dS: float,
        sigma_context: Optional[Tuple[float, float, float]] = None,
    ) -> float:
        spot = float(spot_mid)
        strike = float(strike)
        option_price = float(option_mid)
        tte_years = self._itm_bs_tte_years
        sqrt_tte = self._itm_bs_sqrt_tte

        if spot <= 0.0 or strike <= 0.0:
            return 0.0

        intrinsic = max(spot - strike, 0.0)
        if option_price < intrinsic - 1e-9:
            return 0.0

        sigma = self._itm_bs_sigma_for_option(
            spot=spot,
            strike=strike,
            option_price=option_price,
            sigma_context=sigma_context,
        )
        if sigma is None or not math.isfinite(sigma):
            return 0.0

        expected_dS = self._clip(
            float(expected_dS),
            -float(self.ITM_BS_SPOT_MOVE_CLIP),
            float(self.ITM_BS_SPOT_MOVE_CLIP),
        )
        vol_time = sigma * sqrt_tte
        if vol_time <= 0.0:
            delta = 1.0 if spot > strike else 0.0
            gamma = 0.0
            theta = 0.0
        else:
            log_moneyness = math.log(spot / strike)
            half_tte = 0.5 * tte_years
            d1 = (log_moneyness + sigma * sigma * half_tte) / vol_time
            cdf_d1 = 0.5 * (1.0 + math.erf(d1 * self._inv_sqrt_two))
            pdf_d1 = math.exp(-0.5 * d1 * d1) * self._inv_sqrt_2pi
            delta = cdf_d1
            gamma = pdf_d1 / (spot * sigma * sqrt_tte)
            theta = -spot * pdf_d1 * sigma / (2.0 * sqrt_tte)

        drift = (
            delta * expected_dS
            + 0.5 * gamma * expected_dS * expected_dS
            + theta * self._itm_bs_dt_years
        )
        drift *= float(self.ITM_BS_DRIFT_SCALE)
        return self._clip(
            drift,
            -float(self.ITM_BS_FAIR_DRIFT_CLIP),
            float(self.ITM_BS_FAIR_DRIFT_CLIP),
        )

    def _itm_bs_sigma_for_option(
        self,
        spot: float,
        strike: float,
        option_price: float,
        sigma_context: Optional[Tuple[float, float, float]],
    ) -> Optional[float]:
        if str(self.ITM_BS_SIGMA_SOURCE) == "core_surface_quad" and sigma_context is not None:
            a, b, c = sigma_context
            x = self._itm_effective_moneyness(spot, strike)
            sigma = a + b * x + c * x * x
            return self._clip(
                sigma,
                float(self.ITM_BS_MIN_SIGMA),
                float(self.ITM_BS_MAX_SIGMA),
            )
        return self._itm_bs_implied_vol(spot, strike, option_price)

    def _itm_bs_implied_vol(
        self,
        spot: float,
        strike: float,
        option_price: float,
    ) -> Optional[float]:
        intrinsic = max(float(spot) - float(strike), 0.0)
        if option_price < intrinsic - 1e-9:
            return None

        min_sigma = float(self.ITM_BS_MIN_SIGMA)
        max_sigma = float(self.ITM_BS_MAX_SIGMA)
        if option_price <= intrinsic + 1e-9:
            return min_sigma

        tte_years = self._itm_bs_tte_years
        sqrt_tte = self._itm_bs_sqrt_tte
        low = 1e-6
        high = max(max_sigma, min_sigma)
        log_moneyness = math.log(float(spot) / float(strike))
        half_tte = 0.5 * tte_years

        def price_from_sigma(sigma: float) -> float:
            vol_time = sigma * sqrt_tte
            if vol_time <= 0.0:
                return intrinsic
            d1 = (log_moneyness + sigma * sigma * half_tte) / vol_time
            d2 = d1 - vol_time
            cdf_d1 = 0.5 * (1.0 + math.erf(d1 * self._inv_sqrt_two))
            cdf_d2 = 0.5 * (1.0 + math.erf(d2 * self._inv_sqrt_two))
            return float(spot) * cdf_d1 - float(strike) * cdf_d2

        high_price = price_from_sigma(high)
        while high_price < option_price and high < self._itm_bs_iv_high_cap:
            high *= 2.0
            high_price = price_from_sigma(high)
        if high_price < option_price:
            return None

        for _ in range(self._itm_bs_iv_iterations):
            mid = 0.5 * (low + high)
            mid_price = price_from_sigma(mid)
            if mid_price < option_price:
                low = mid
            else:
                high = mid
        return max(0.5 * (low + high), min_sigma)

    def _itm_effective_moneyness(self, spot: float, strike: float) -> float:
        return math.log(float(strike) / float(spot)) / self._itm_bs_sqrt_tte

    def _solve_quadratic_fit(
        self,
        xs: List[float],
        ys: List[float],
    ) -> Optional[Tuple[float, float, float]]:
        count = len(xs)
        if count < 3:
            return None

        s0 = float(count)
        s1 = s2 = s3 = s4 = 0.0
        t0 = t1 = t2 = 0.0
        for x, y in zip(xs, ys):
            x1 = float(x)
            y1 = float(y)
            x2 = x1 * x1
            s1 += x1
            s2 += x2
            s3 += x2 * x1
            s4 += x2 * x2
            t0 += y1
            t1 += x1 * y1
            t2 += x2 * y1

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

    def _smooth_target(
        self,
        position: int,
        raw_target: int,
        limit: int,
        is_tail: bool,
        normal_max_step: int,
        tail_max_step: int,
        over_limit_unwind_step: int,
    ) -> int:
        step = int(tail_max_step if is_tail else normal_max_step)
        if abs(position) > limit:
            step = max(step, int(over_limit_unwind_step))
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

    def _erf_value(self, value: float, center: float, width: float) -> float:
        width = max(1e-9, float(width))
        z = (float(value) - float(center)) / width
        return math.erf(z)

    def _read_trader_data(self, raw: str) -> Dict[str, float]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except Exception:
            return {}
        if not isinstance(parsed, dict):
            return {}

        compact: Dict[str, float] = {}
        for key, value in parsed.items():
            key_str = str(key)
            if key_str not in {"velv_fair", "prev_spot_mid", "spot_drift_ema"} and not key_str.startswith("tv_fair_"):
                continue
            numeric = self._sanitize_number(value, default=None)
            if numeric is not None:
                compact[key_str] = numeric
        return compact

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact: Dict[str, float] = {}
        for key in ("velv_fair", "prev_spot_mid", "spot_drift_ema"):
            numeric = self._sanitize_number(trader_data.get(key), default=None)
            if numeric is not None:
                compact[key] = round(numeric, 6)

        for key in sorted(key for key in trader_data if str(key).startswith("tv_fair_")):
            numeric = self._sanitize_number(trader_data.get(key), default=None)
            if numeric is not None:
                compact[str(key)] = round(numeric, 6)

        return json.dumps(compact, separators=(",", ":"))


class VelvBaseLayer(InventoryErfBase):
    ENABLE_VELV_LAYER = True

    VELV_FAIR_SPAN = 12
    VELV_QUOTE_WIDTH = 2.5
    VELV_ORDER_SIZE = 10
    VELV_ACTIVE_LIMIT = 160
    VELV_TARGET_SKEW = 0.03
    VELV_MAX_TARGET_SHIFT = 10.0
    VELV_TAKE_EDGE = 0.5
    VELV_TAKE_SIZE = 10
    VELV_TAKE_TARGET_GAP = 20
    VELV_ERF_CENTER = 5256.0
    VELV_ERF_WIDTH = 36.0
    VELV_ERF_TARGET_SCALE = 140
    VELV_ERF_TAIL_ABS = 0.95
    VELV_NORMAL_MAX_STEP = 20
    VELV_TAIL_MAX_STEP = 40
    VELV_OVER_LIMIT_UNWIND_STEP = 30


class Velv4000Layer(InventoryErfBase):
    ENABLE_ITM_LAYER = True
    ITM_PRODUCTS = ("VEV_4000",)

    TICK_MM_TV_FAIR_SPAN = 30
    TICK_MM_TV_UPDATE_MIN = -1.0
    TICK_MM_TV_UPDATE_MAX = 3.0
    TICK_MM_BID_TICKS = 7.0
    TICK_MM_ASK_TICKS = 7.0
    TICK_MM_ORDER_SIZE = 5
    TICK_MM_TAKE_SIZE = 5
    TICK_MM_ACTIVE_LIMIT = 60
    TICK_MM_INVENTORY_SKEW = 0.02
    TICK_MM_MAX_SKEW = 8.0
    TICK_MM_TAKE_EDGE = 0.5

    ITM_ENABLE_BS_DRIFT = True
    ITM_BS_TTE_DAYS = ROUND3_TTE_DAYS
    ITM_BS_DRIFT_ALPHA = 0.35
    ITM_BS_DRIFT_SCALE = 0.10
    ITM_BS_SPOT_MOVE_CLIP = 12.0
    ITM_BS_FAIR_DRIFT_CLIP = 0.25

    def __init__(self):
        super().__init__()
        self._tick_tv_alpha = 2.0 / (float(self.TICK_MM_TV_FAIR_SPAN) + 1.0)

    def _trade_itm(
        self,
        product: str,
        order_depth: OrderDepth,
        spot_mid: float,
        spot_drift_estimate: float,
        position: int,
        previous_signal_fair: Optional[float],
        sigma_context: Optional[Tuple[float, float, float]],
    ) -> Tuple[List[Order], Optional[float]]:
        quote = self._quote(order_depth)
        if quote is None:
            return [], previous_signal_fair

        best_bid, best_ask, option_mid = quote
        bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
        ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))

        strike = int(self.STRIKES[product])
        intrinsic = max(0.0, float(spot_mid) - float(strike))
        raw_time_value = float(option_mid) - intrinsic
        clipped_update = self._clip(
            raw_time_value,
            float(self.TICK_MM_TV_UPDATE_MIN),
            float(self.TICK_MM_TV_UPDATE_MAX),
        )
        if previous_signal_fair is None:
            signal_fair = clipped_update
        else:
            signal_fair = (
                float(self._tick_tv_alpha) * clipped_update
                + (1.0 - float(self._tick_tv_alpha)) * float(previous_signal_fair)
            )

        fair_adjustment = 0.0
        if bool(self.ITM_ENABLE_BS_DRIFT):
            fair_adjustment = self._itm_bs_drift_adjustment(
                spot_mid=float(spot_mid),
                strike=float(strike),
                option_mid=float(option_mid),
                expected_dS=float(spot_drift_estimate),
                sigma_context=sigma_context,
            )

        fair_price = intrinsic + signal_fair + fair_adjustment
        working_limit = min(int(self.TICK_MM_ACTIVE_LIMIT), int(self.POSITION_LIMITS[product]))
        effective_position = int(position)
        orders: List[Order] = []

        reservation_price = self._reservation_price(fair_price, effective_position)
        if best_ask <= reservation_price - float(self.TICK_MM_TAKE_EDGE) and effective_position < working_limit:
            buy_qty = min(
                ask_volume,
                int(self.TICK_MM_TAKE_SIZE),
                working_limit - effective_position,
            )
            if buy_qty > 0:
                orders.append(Order(product, best_ask, buy_qty))
                effective_position += buy_qty

        reservation_price = self._reservation_price(fair_price, effective_position)
        if best_bid >= reservation_price + float(self.TICK_MM_TAKE_EDGE) and effective_position > -working_limit:
            sell_qty = min(
                bid_volume,
                int(self.TICK_MM_TAKE_SIZE),
                working_limit + effective_position,
            )
            if sell_qty > 0:
                orders.append(Order(product, best_bid, -sell_qty))
                effective_position -= sell_qty

        reservation_price = self._reservation_price(fair_price, effective_position)
        bid_price, ask_price = self._tick_quotes(
            order_depth=order_depth,
            reservation_price=reservation_price,
        )

        buy_capacity = min(int(self.TICK_MM_ORDER_SIZE), max(0, working_limit - effective_position))
        sell_capacity = min(int(self.TICK_MM_ORDER_SIZE), max(0, working_limit + effective_position))
        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(product, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(product, ask_price, -sell_capacity))

        return orders, signal_fair

    def _reservation_price(self, fair_price: float, position: int) -> float:
        inventory_shift = self._clip(
            float(self.TICK_MM_INVENTORY_SKEW) * float(position),
            -float(self.TICK_MM_MAX_SKEW),
            float(self.TICK_MM_MAX_SKEW),
        )
        return float(fair_price) - inventory_shift

    def _tick_quotes(
        self,
        order_depth: OrderDepth,
        reservation_price: float,
    ) -> Tuple[int, int]:
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)

        bid_price = int(math.floor(float(reservation_price) - float(self.TICK_MM_BID_TICKS)))
        ask_price = int(math.ceil(float(reservation_price) + float(self.TICK_MM_ASK_TICKS)))

        bid_price = min(bid_price, best_ask - 1)
        ask_price = max(ask_price, best_bid + 1)

        if bid_price >= ask_price:
            bid_price = int(math.floor(float(reservation_price) - 1.0))
            ask_price = int(math.ceil(float(reservation_price) + 1.0))
            bid_price = min(bid_price, best_ask - 1)
            ask_price = max(ask_price, best_bid + 1)

        return bid_price, ask_price


class Velv4500AccumulationLayer(InventoryErfBase):
    ENABLE_ITM_LAYER = True
    ITM_PRODUCTS = ("VEV_4500",)
    STRIKES = {
        "VEV_4500": 4500,
    }

    ACCUM_TV_FAIR_SPAN = 4
    ACCUM_TV_UPDATE_MIN = 0.0
    ACCUM_TV_UPDATE_MAX = 0.5
    ACCUM_ACTIVE_LIMIT = 300
    ACCUM_PASSIVE_BUY_TICKS = 5.0
    ACCUM_BUY_EDGE = 0.0
    ACCUM_RICH_SELL_EDGE = 1.0
    ACCUM_TARGET_BIAS_PER_UNIT = 0.02
    ACCUM_MAX_BIAS_SHIFT = 4.0
    ACCUM_PASSIVE_BUY_SIZE = 3
    ACCUM_TAKE_SIZE = 3
    ACCUM_RICH_SELL_SIZE = 3

    ITM_ENABLE_BS_DRIFT = True
    ITM_BS_TTE_DAYS = ROUND3_TTE_DAYS
    ITM_BS_DRIFT_ALPHA = 0.35
    ITM_BS_DRIFT_SCALE = 0.0
    ITM_BS_SPOT_MOVE_CLIP = 12.0
    ITM_BS_FAIR_DRIFT_CLIP = 0.25

    def __init__(self):
        super().__init__()
        self._accum_tv_alpha = 2.0 / (float(self.ACCUM_TV_FAIR_SPAN) + 1.0)

    def _trade_itm(
        self,
        product: str,
        order_depth: OrderDepth,
        spot_mid: float,
        spot_drift_estimate: float,
        position: int,
        previous_signal_fair: Optional[float],
        sigma_context: Optional[Tuple[float, float, float]],
    ) -> Tuple[List[Order], Optional[float]]:
        quote = self._quote(order_depth)
        if quote is None:
            return [], previous_signal_fair

        best_bid, best_ask, option_mid = quote
        bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
        ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))

        strike = int(self.STRIKES[product])
        intrinsic = max(0.0, float(spot_mid) - float(strike))
        raw_time_value = float(option_mid) - intrinsic
        clipped_update = self._clip(
            raw_time_value,
            float(self.ACCUM_TV_UPDATE_MIN),
            float(self.ACCUM_TV_UPDATE_MAX),
        )
        if previous_signal_fair is None:
            signal_fair = clipped_update
        else:
            signal_fair = (
                float(self._accum_tv_alpha) * clipped_update
                + (1.0 - float(self._accum_tv_alpha)) * float(previous_signal_fair)
            )

        fair_adjustment = 0.0
        if bool(self.ITM_ENABLE_BS_DRIFT):
            fair_adjustment = self._itm_bs_drift_adjustment(
                spot_mid=float(spot_mid),
                strike=float(strike),
                option_mid=float(option_mid),
                expected_dS=float(spot_drift_estimate),
                sigma_context=sigma_context,
            )

        fair_price = intrinsic + signal_fair + fair_adjustment
        working_limit = min(int(self.ACCUM_ACTIVE_LIMIT), int(self.POSITION_LIMITS[product]))
        effective_position = int(position)
        orders: List[Order] = []

        target_gap = max(0, working_limit - effective_position)
        accumulation_bias = self._clip(
            float(self.ACCUM_TARGET_BIAS_PER_UNIT) * float(target_gap),
            0.0,
            float(self.ACCUM_MAX_BIAS_SHIFT),
        )
        accumulation_fair = fair_price + accumulation_bias

        if best_bid >= fair_price + float(self.ACCUM_RICH_SELL_EDGE) and effective_position > 0:
            sell_qty = min(
                bid_volume,
                int(self.ACCUM_RICH_SELL_SIZE),
                effective_position,
            )
            if sell_qty > 0:
                orders.append(Order(product, best_bid, -sell_qty))
                effective_position -= sell_qty
                target_gap = max(0, working_limit - effective_position)
                accumulation_bias = self._clip(
                    float(self.ACCUM_TARGET_BIAS_PER_UNIT) * float(target_gap),
                    0.0,
                    float(self.ACCUM_MAX_BIAS_SHIFT),
                )
                accumulation_fair = fair_price + accumulation_bias

        if best_ask <= accumulation_fair - float(self.ACCUM_BUY_EDGE) and effective_position < working_limit:
            buy_qty = min(
                ask_volume,
                int(self.ACCUM_TAKE_SIZE),
                working_limit - effective_position,
            )
            if buy_qty > 0:
                orders.append(Order(product, best_ask, buy_qty))
                effective_position += buy_qty
                target_gap = max(0, working_limit - effective_position)
                accumulation_bias = self._clip(
                    float(self.ACCUM_TARGET_BIAS_PER_UNIT) * float(target_gap),
                    0.0,
                    float(self.ACCUM_MAX_BIAS_SHIFT),
                )
                accumulation_fair = fair_price + accumulation_bias

        if effective_position < working_limit:
            bid_price = int(math.floor(float(accumulation_fair) - float(self.ACCUM_PASSIVE_BUY_TICKS)))
            bid_price = min(bid_price, best_ask - 1)
            buy_qty = min(
                int(self.ACCUM_PASSIVE_BUY_SIZE),
                working_limit - effective_position,
            )
            if buy_qty > 0 and bid_price > 0:
                orders.append(Order(product, bid_price, buy_qty))

        return orders, signal_fair


class VelvAtmIvLayer(QuoteUtils):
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

    ATM_PRODUCTS = ("VEV_5100", "VEV_5200", "VEV_5300")
    ATM_IV_PRODUCTS = ("VEV_5100", "VEV_5200", "VEV_5300")

    TTE_DAYS = ROUND3_TTE_DAYS
    BASE_IV = 0.235
    MIN_IV = 0.12
    MAX_IV = 1.00
    FAIR_IV_ALPHA = 0.08
    IV_MODE = "flat_median"
    SURFACE_MIN_POINTS = 3

    ATM_QUOTE_WIDTH = 1.5
    ATM_TAKE_EDGE = 2.0
    ATM_ORDER_SIZE = 5
    ATM_TAKE_SIZE = 5
    ATM_ACTIVE_LIMIT = 80
    ATM_INVENTORY_SKEW = 0.02
    ATM_MAX_SKEW = 8.0

    def __init__(self):
        self._tte_years = max(float(self.TTE_DAYS) / 365.0, 1e-9)
        self._sqrt_tte = math.sqrt(self._tte_years)
        self._inv_sqrt_two = 1.0 / math.sqrt(2.0)
        self._inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)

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
            return self._flat_median_fair_iv_by_product(market_ivs, trader_data)

        coefficients = self._fit_quadratic(points)
        if coefficients is None:
            return self._flat_median_fair_iv_by_product(market_ivs, trader_data)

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

    def _median(self, values: List[float]) -> float:
        sorted_values = sorted(float(value) for value in values)
        n = len(sorted_values)
        if n == 0:
            return float(self.BASE_IV)
        mid = n // 2
        if n % 2:
            return sorted_values[mid]
        return 0.5 * (sorted_values[mid - 1] + sorted_values[mid])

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


class Velv6000WingLayer(QuoteUtils):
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

    TTE_DAYS = ROUND3_TTE_DAYS
    BASE_SIGMA = 0.235
    MIN_SIGMA = 0.12
    MAX_SIGMA = 0.60
    VOL_ALPHA = 0.35
    PAST_BIN_COUNT = 18
    PAST_BIN_MIN_M = -2.40
    PAST_BIN_MAX_M = 2.00
    ITM_MAX_STRIKE = 4500
    CORE_MIN_STRIKE = 5000
    CORE_MAX_STRIKE = 5500
    TIME_VALUE_ALPHA = 0.08
    IV_FIT_MIN = 0.15

    BS_VOL_MODEL = "seg_core_pchip"
    LONG_SPREAD_LOW_PRODUCT = "VEV_5100"
    LONG_SPREAD_HIGH_PRODUCT = "VEV_6000"
    LONG_CALL_SPREAD_EDGE = 1.0
    ACTIVE_VOUCHER_LIMIT = 300
    SPREAD_ORDER_SIZE = 3
    DELTA_HEDGE_PRODUCTS = ("VEV_5100", "VEV_6000")

    RV_WINDOW_STEPS = 500.0
    RV_EMA_ALPHA = 2.0 / (RV_WINDOW_STEPS + 1.0)
    RV_STEPS_PER_DAY = 10000.0
    RV_ANNUAL_STEPS = 365.0 * RV_STEPS_PER_DAY
    WING_IV_GAP_MIN = 0.20
    WING_RV_GAP_MIN = 0.05
    WING_SIGNAL_PRICE_MODE = "bid"
    WING_REQUIRE_POSITIVE_BID = True

    def _build_bs_valuation(
        self,
        order_depths: Dict[str, OrderDepth],
        trader_data: Dict[str, float],
    ) -> Optional[Tuple[Dict[str, float], Dict[str, float]]]:
        spot_quote = self._quote(order_depths.get(self.UNDERLYING))
        if spot_quote is None:
            return None
        spot = spot_quote[2]
        return self._build_segmented_pchip_valuation(order_depths, trader_data, spot, self._tte_years(), core_only=True)

    def _build_segmented_pchip_valuation(
        self,
        order_depths: Dict[str, OrderDepth],
        trader_data: Dict[str, float],
        spot: float,
        tte: float,
        core_only: bool,
    ) -> Optional[Tuple[Dict[str, float], Dict[str, float]]]:
        if tte <= 0.0:
            return None

        prefix = "segcore" if core_only else "segall"
        xs, ys = self._segmented_bin_fit_points(trader_data, prefix)
        fair: Dict[str, float] = {}
        delta: Dict[str, float] = {}

        for product, strike in self.STRIKES.items():
            strike_value = float(strike)
            sigma_key = f"{prefix}_sigma_{product}"
            previous_sigma = trader_data.get(sigma_key, self.BASE_SIGMA)

            if strike <= int(self.ITM_MAX_STRIKE):
                intrinsic = max(0.0, float(spot) - strike_value)
                tv_key = f"{prefix}_tv_{product}"
                previous_time_value = trader_data.get(tv_key)
                if previous_time_value is None:
                    previous_time_value = max(
                        0.0,
                        self._bs_call_price(spot, strike_value, tte, self.BASE_SIGMA) - intrinsic,
                    )
                fair[product] = intrinsic + float(previous_time_value)
                delta[product] = 1.0 if float(spot) > strike_value else 0.0
                trader_data[tv_key] = float(previous_time_value)
                trader_data[sigma_key] = float(previous_sigma)
                continue

            if strike < int(self.CORE_MIN_STRIKE):
                continue

            if len(xs) >= 3:
                effective_m = self._effective_moneyness(spot, strike_value, tte)
                raw_sigma = self._pchip_predict(xs, ys, effective_m)
            else:
                raw_sigma = previous_sigma
            raw_sigma = self._clip(raw_sigma, self.MIN_SIGMA, self.MAX_SIGMA)
            sigma = (
                float(self.VOL_ALPHA) * raw_sigma
                + (1.0 - float(self.VOL_ALPHA)) * float(previous_sigma)
            )
            sigma = self._clip(sigma, self.MIN_SIGMA, self.MAX_SIGMA)
            trader_data[sigma_key] = sigma
            fair[product] = self._bs_call_price(spot, strike_value, tte, sigma)
            delta[product] = self._bs_delta(spot, strike_value, tte, sigma)

        self._update_segmented_bins(order_depths, trader_data, spot, tte, prefix, core_only)
        return fair, delta

    def _segmented_bin_fit_points(self, trader_data: Dict[str, float], prefix: str) -> Tuple[List[float], List[float]]:
        xs: List[float] = []
        ys: List[float] = []
        for idx in range(int(self.PAST_BIN_COUNT)):
            count = int(trader_data.get(f"{prefix}_count_{idx}", 0.0))
            if count <= 0:
                continue
            x_value = trader_data.get(f"{prefix}_x_{idx}")
            y_value = trader_data.get(f"{prefix}_y_{idx}")
            if x_value is None or y_value is None:
                continue
            if math.isfinite(float(x_value)) and math.isfinite(float(y_value)):
                xs.append(float(x_value))
                ys.append(float(y_value))
        paired = sorted(zip(xs, ys), key=lambda item: item[0])
        if not paired:
            return [], []
        return [item[0] for item in paired], [item[1] for item in paired]

    def _update_segmented_bins(
        self,
        order_depths: Dict[str, OrderDepth],
        trader_data: Dict[str, float],
        spot: float,
        tte: float,
        prefix: str,
        core_only: bool,
    ) -> None:
        bin_count = int(self.PAST_BIN_COUNT)
        if bin_count <= 0:
            return
        width = (float(self.PAST_BIN_MAX_M) - float(self.PAST_BIN_MIN_M)) / float(bin_count)
        if width <= 0.0:
            return

        for product, strike in self.STRIKES.items():
            quote = self._quote(order_depths.get(product))
            if quote is None:
                continue
            _, _, option_mid = quote

            if strike <= int(self.ITM_MAX_STRIKE):
                intrinsic = max(0.0, float(spot) - float(strike))
                time_value = float(option_mid) - intrinsic
                if math.isfinite(time_value):
                    if time_value < 0.0:
                        time_value = 0.0
                    tv_key = f"{prefix}_tv_{product}"
                    previous_time_value = trader_data.get(tv_key, time_value)
                    trader_data[tv_key] = (
                        float(self.TIME_VALUE_ALPHA) * time_value
                        + (1.0 - float(self.TIME_VALUE_ALPHA)) * float(previous_time_value)
                    )
                continue

            if strike < int(self.CORE_MIN_STRIKE):
                continue
            if core_only and strike > int(self.CORE_MAX_STRIKE):
                continue

            sigma = self._implied_vol_call(spot, strike, tte, option_mid)
            if sigma is None or not math.isfinite(sigma) or sigma <= float(self.IV_FIT_MIN):
                continue
            sigma = self._clip(sigma, self.MIN_SIGMA, self.MAX_SIGMA)
            effective_m = self._effective_moneyness(spot, strike, tte)
            raw_idx = int(math.floor((effective_m - float(self.PAST_BIN_MIN_M)) / width))
            idx = max(0, min(bin_count - 1, raw_idx))

            count_key = f"{prefix}_count_{idx}"
            x_key = f"{prefix}_x_{idx}"
            y_key = f"{prefix}_y_{idx}"
            old_count = int(trader_data.get(count_key, 0.0))
            new_count = old_count + 1
            old_x = float(trader_data.get(x_key, 0.0))
            old_y = float(trader_data.get(y_key, 0.0))
            trader_data[count_key] = float(new_count)
            trader_data[x_key] = old_x + (effective_m - old_x) / float(new_count)
            trader_data[y_key] = old_y + (sigma - old_y) / float(new_count)

    def _effective_moneyness(self, spot: float, strike: float, tte: float) -> float:
        return math.log(float(strike) / float(spot)) / math.sqrt(max(float(tte), 1e-12))

    def _pchip_predict(self, xs: List[float], ys: List[float], x_value: float) -> float:
        paired = sorted(zip(xs, ys), key=lambda item: item[0])
        grouped_x: List[float] = []
        grouped_y: List[float] = []
        for x, y in paired:
            if grouped_x and abs(float(x) - grouped_x[-1]) < 1e-12:
                grouped_y[-1] = 0.5 * (grouped_y[-1] + float(y))
            else:
                grouped_x.append(float(x))
                grouped_y.append(float(y))

        count = len(grouped_x)
        if count == 0:
            return self.BASE_SIGMA
        if count == 1:
            return grouped_y[0]
        if count == 2:
            x0, x1 = grouped_x
            y0, y1 = grouped_y
            if abs(x1 - x0) < 1e-12:
                return 0.5 * (y0 + y1)
            slope = (y1 - y0) / (x1 - x0)
            return y0 + slope * (float(x_value) - x0)

        h = [grouped_x[i + 1] - grouped_x[i] for i in range(count - 1)]
        slopes = [
            0.0 if abs(h[i]) < 1e-12 else (grouped_y[i + 1] - grouped_y[i]) / h[i]
            for i in range(count - 1)
        ]

        derivatives = [0.0] * count
        derivatives[0] = self._pchip_edge_derivative(h[0], h[1], slopes[0], slopes[1])
        derivatives[-1] = self._pchip_edge_derivative(h[-1], h[-2], slopes[-1], slopes[-2])
        for i in range(1, count - 1):
            left = slopes[i - 1]
            right = slopes[i]
            if left == 0.0 or right == 0.0 or left * right < 0.0:
                derivatives[i] = 0.0
            else:
                w1 = 2.0 * h[i] + h[i - 1]
                w2 = h[i] + 2.0 * h[i - 1]
                derivatives[i] = (w1 + w2) / (w1 / left + w2 / right)

        if x_value <= grouped_x[0]:
            interval = 0
        elif x_value >= grouped_x[-1]:
            interval = count - 2
        else:
            interval = 0
            for i in range(count - 1):
                if x_value <= grouped_x[i + 1]:
                    interval = i
                    break

        interval_width = grouped_x[interval + 1] - grouped_x[interval]
        if abs(interval_width) < 1e-12:
            return grouped_y[interval]
        s = (float(x_value) - grouped_x[interval]) / interval_width
        s2 = s * s
        s3 = s2 * s
        return (
            (2.0 * s3 - 3.0 * s2 + 1.0) * grouped_y[interval]
            + (s3 - 2.0 * s2 + s) * interval_width * derivatives[interval]
            + (-2.0 * s3 + 3.0 * s2) * grouped_y[interval + 1]
            + (s3 - s2) * interval_width * derivatives[interval + 1]
        )

    def _pchip_edge_derivative(self, h0: float, h1: float, delta0: float, delta1: float) -> float:
        derivative = ((2.0 * h0 + h1) * delta0 - h0 * delta1) / (h0 + h1)
        if derivative * delta0 <= 0.0:
            return 0.0
        if delta0 * delta1 < 0.0 and abs(derivative) > abs(3.0 * delta0):
            return 3.0 * delta0
        return derivative

    def _flush_accumulated_orders(
        self,
        order_depths: Dict[str, OrderDepth],
        result: Dict[str, List[Order]],
        order_accumulator: Dict[str, int],
    ) -> None:
        for product, quantity in order_accumulator.items():
            if quantity == 0:
                continue
            quote = self._quote(order_depths.get(product))
            if quote is None:
                continue
            best_bid, best_ask, _ = quote
            price = best_ask if quantity > 0 else best_bid
            result[product].append(Order(product, price, quantity))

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
            self._buy_capacity(low_product, planned_positions.get(low_product, 0)),
            self._sell_capacity(high_product, planned_positions.get(high_product, 0)),
        )
        if quantity <= 0:
            return

        self._add_planned_order(low_product, quantity, planned_positions, order_accumulator)
        self._add_planned_order(high_product, -quantity, planned_positions, order_accumulator)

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

    def _update_realized_vol_ema(self, trader_data: Dict[str, float], spot_mid: float) -> float:
        prev_spot = trader_data.get("wing_prev_spot")
        prev_var = trader_data.get("wing_var_ema")
        if prev_var is None:
            prev_var = self.BASE_SIGMA * self.BASE_SIGMA / float(self.RV_ANNUAL_STEPS)

        if prev_spot is not None and prev_spot > 0.0 and spot_mid > 0.0:
            log_ret = math.log(float(spot_mid) / float(prev_spot))
            step_var = log_ret * log_ret
            var_ema = float(self.RV_EMA_ALPHA) * step_var + (1.0 - float(self.RV_EMA_ALPHA)) * float(prev_var)
        else:
            var_ema = float(prev_var)

        trader_data["wing_prev_spot"] = float(spot_mid)
        trader_data["wing_var_ema"] = float(var_ema)

        sigma = math.sqrt(max(var_ema, 0.0) * float(self.RV_ANNUAL_STEPS))
        return self._clip(sigma, self.MIN_SIGMA, self.MAX_SIGMA)

    def _wing_signal_price(self, high_bid: int, high_ask: int, high_mid: float) -> float:
        mode = str(self.WING_SIGNAL_PRICE_MODE)
        if mode == "bid":
            if bool(self.WING_REQUIRE_POSITIVE_BID) and int(high_bid) <= 0:
                return 0.0
            return float(high_bid)
        if mode == "ask":
            return float(high_ask)
        return float(high_mid)

    def _update_wing_diagnostics(
        self,
        trader_data: Dict[str, float],
        timestamp: int,
        high_bid: float,
        high_ask: float,
        signal_price: float,
        raw_iv_signal: float,
        raw_iv_mid: float,
        model_sigma: float,
        rv_sigma: float,
        wing_gap: float,
        rv_gap: float,
        spread_market: float,
        spread_fair: float,
        spread_edge: float,
        signal_pass: bool,
    ) -> None:
        trader_data["wing_diag_timestamp"] = float(timestamp)
        trader_data["wing_diag_high_bid"] = float(high_bid)
        trader_data["wing_diag_high_ask"] = float(high_ask)
        trader_data["wing_diag_signal_price"] = float(signal_price)
        trader_data["wing_diag_raw_iv_signal"] = float(raw_iv_signal)
        trader_data["wing_diag_raw_iv_mid"] = float(raw_iv_mid)
        trader_data["wing_diag_model_sigma"] = float(model_sigma)
        trader_data["wing_diag_rv_sigma"] = float(rv_sigma)
        trader_data["wing_diag_wing_gap"] = float(wing_gap)
        trader_data["wing_diag_rv_gap"] = float(rv_gap)
        trader_data["wing_diag_spread_market"] = float(spread_market)
        trader_data["wing_diag_spread_fair"] = float(spread_fair)
        trader_data["wing_diag_spread_edge"] = float(spread_edge)
        trader_data["wing_diag_signal_pass"] = 1.0 if signal_pass else 0.0

    def _sigma_state_key_for_model(self, product: str) -> str:
        return f"segcore_sigma_{product}"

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
            key_str = str(key)
            if key_str.startswith("segcore_") or key_str.startswith("wing_"):
                numeric = self._sanitize_number(value, default=None)
                if numeric is not None:
                    output[key_str] = numeric
        return output

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact = {}
        for key in sorted(trader_data):
            if not (str(key).startswith("segcore_") or str(key).startswith("wing_")):
                continue
            value = self._sanitize_number(trader_data.get(key), default=None)
            if value is None:
                continue
            if "_count_" in str(key):
                compact[str(key)] = int(round(float(value)))
            else:
                compact[str(key)] = round(float(value), 8)
        return json.dumps(compact, separators=(",", ":"))


class Trader:
    POSITION_LIMITS = dict(HydroLayer.POSITION_LIMITS)
    UNDERLYING = "VELVETFRUIT_EXTRACT"
    HYDRO_PRODUCT = "HYDROGEL_PACK"
    ENABLE_SHARED_DELTA_HEDGE = True
    SHARED_HEDGE_ORDER_SIZE = 30
    SHARED_HEDGE_DEADBAND = 12.0
    SHARED_HEDGE_ACTIVE_LIMIT = 185

    def __init__(self):
        self._hydro = HydroLayer()
        self._velv_base = VelvBaseLayer()
        self._vev4000 = Velv4000Layer()
        self._vev4500 = Velv4500AccumulationLayer()
        self._atm = VelvAtmIvLayer()
        self._wing = Velv6000WingLayer()

    def run(self, state: TradingState):
        namespaces = self._read_outer_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}
        planned_positions = {
            product: int(state.position.get(product, 0))
            for product in self.POSITION_LIMITS
        }

        self._run_hydro_layer(state, result, planned_positions, namespaces)
        combined_delta = self._run_velv_layers(state, result, planned_positions, namespaces)

        if bool(self.ENABLE_SHARED_DELTA_HEDGE) and combined_delta:
            hedge_order = self._build_shared_delta_hedge_order(
                order_depth=state.order_depths.get(self.UNDERLYING),
                planned_positions=planned_positions,
                delta_by_product=combined_delta,
            )
            if hedge_order is not None:
                result[self.UNDERLYING].append(hedge_order)
                planned_positions[self.UNDERLYING] = planned_positions.get(self.UNDERLYING, 0) + int(hedge_order.quantity)

        return result, 0, self._write_outer_trader_data(namespaces)

    def _run_hydro_layer(
        self,
        state: TradingState,
        result: Dict[str, List[Order]],
        planned_positions: Dict[str, int],
        namespaces: Dict[str, str],
    ) -> None:
        hydro_data = self._hydro._read_trader_data(namespaces.get("hydro", ""))
        order_depth = state.order_depths.get(self.HYDRO_PRODUCT)
        if order_depth is not None:
            orders, fair = self._hydro._trade_hydr(
                order_depth=order_depth,
                position=planned_positions.get(self.HYDRO_PRODUCT, 0),
                previous_fair=hydro_data.get("hydr_fair"),
            )
            self._append_orders(result, planned_positions, orders)
            if fair is not None:
                hydro_data["hydr_fair"] = fair
        namespaces["hydro"] = self._hydro._write_trader_data(hydro_data)

    def _run_velv_layers(
        self,
        state: TradingState,
        result: Dict[str, List[Order]],
        planned_positions: Dict[str, int],
        namespaces: Dict[str, str],
    ) -> Dict[str, float]:
        combined_delta: Dict[str, float] = {}
        shared_data = self._velv_base._read_trader_data(namespaces.get("velv_shared", ""))
        spot_mid, spot_drift_estimate = self._velv_base._update_spot_state(
            order_depth=state.order_depths.get(self.UNDERLYING),
            trader_data=shared_data,
        )

        spot_depth = state.order_depths.get(self.UNDERLYING)
        if spot_depth is not None:
            orders, signal_fair, _ = self._velv_base._trade_underlying(
                order_depth=spot_depth,
                position=planned_positions.get(self.UNDERLYING, 0),
                previous_signal_fair=shared_data.get("velv_fair"),
            )
            self._append_orders(result, planned_positions, orders)
            if signal_fair is not None:
                shared_data["velv_fair"] = signal_fair

        sigma_context = None
        if spot_mid is not None and bool(self._vev4000.ITM_ENABLE_BS_DRIFT):
            sigma_context = self._vev4000._build_itm_sigma_context(
                order_depths=state.order_depths,
                spot_mid=float(spot_mid),
            )

        if spot_mid is not None:
            for product, layer in (
                ("VEV_4000", self._vev4000),
                ("VEV_4500", self._vev4500),
            ):
                order_depth = state.order_depths.get(product)
                if order_depth is None:
                    continue
                signal_key = f"tv_fair_{product}"
                orders, signal_fair = layer._trade_itm(
                    product=product,
                    order_depth=order_depth,
                    spot_mid=float(spot_mid),
                    spot_drift_estimate=float(spot_drift_estimate),
                    position=planned_positions.get(product, 0),
                    previous_signal_fair=shared_data.get(signal_key),
                    sigma_context=sigma_context,
                )
                self._append_orders(result, planned_positions, orders)
                if signal_fair is not None:
                    shared_data[signal_key] = signal_fair

        namespaces["velv_shared"] = self._velv_base._write_trader_data(shared_data)

        atm_data = self._atm._read_trader_data(namespaces.get("atm_iv_mm", ""))
        atm_delta = self._run_atm_iv_layer(state, result, planned_positions, atm_data)
        namespaces["atm_iv_mm"] = self._atm._write_trader_data(atm_data)
        self._accumulate_delta_map(combined_delta, atm_delta)

        wing_data = self._wing._read_trader_data(namespaces.get("wing_spread", ""))
        wing_delta = self._run_wing_spread_layer(state, result, planned_positions, wing_data)
        namespaces["wing_spread"] = self._wing._write_trader_data(wing_data)
        self._accumulate_delta_map(combined_delta, wing_delta)

        return combined_delta

    def _run_atm_iv_layer(
        self,
        state: TradingState,
        result: Dict[str, List[Order]],
        planned_positions: Dict[str, int],
        trader_data: Dict[str, float],
    ) -> Dict[str, float]:
        spot_quote = self._atm._quote(state.order_depths.get(self._atm.UNDERLYING))
        if spot_quote is None:
            return {}
        _, _, spot_mid = spot_quote

        fair_iv_by_product = self._atm._update_fair_iv_by_product(
            order_depths=state.order_depths,
            spot_mid=float(spot_mid),
            trader_data=trader_data,
        )
        if fair_iv_by_product is None:
            return {}

        delta_by_product: Dict[str, float] = {}
        for product in self._atm.ATM_PRODUCTS:
            strike = float(self._atm.STRIKES[product])
            fair_iv = float(fair_iv_by_product[product])
            fair_price = self._atm._bs_call_price(float(spot_mid), strike, self._atm._tte_years, fair_iv)
            delta = self._atm._bs_call_delta(float(spot_mid), strike, self._atm._tte_years, fair_iv)
            orders = self._atm._trade_atm_option(
                product=product,
                order_depth=state.order_depths.get(product),
                fair_price=float(fair_price),
                position=planned_positions.get(product, 0),
            )
            self._append_orders(result, planned_positions, orders)
            trader_data[f"iv_{product}"] = fair_iv
            trader_data[f"fair_{product}"] = float(fair_price)
            delta_by_product[product] = float(delta)

        trader_data["atm_fair_iv"] = self._atm._median(list(fair_iv_by_product.values()))
        return delta_by_product

    def _run_wing_spread_layer(
        self,
        state: TradingState,
        result: Dict[str, List[Order]],
        planned_positions: Dict[str, int],
        trader_data: Dict[str, float],
    ) -> Dict[str, float]:
        valuation = self._wing._build_bs_valuation(state.order_depths, trader_data)
        if valuation is None:
            return {}
        fair, delta = valuation

        spot_quote = self._wing._quote(state.order_depths.get(self._wing.UNDERLYING))
        high_quote = self._wing._quote(state.order_depths.get(self._wing.LONG_SPREAD_HIGH_PRODUCT))
        if spot_quote is None or high_quote is None:
            return {}

        _, _, spot_mid = spot_quote
        high_bid, high_ask, high_mid = high_quote
        high_strike = self._wing.STRIKES[self._wing.LONG_SPREAD_HIGH_PRODUCT]
        signal_price = self._wing._wing_signal_price(high_bid, high_ask, high_mid)
        raw_iv_high = self._wing._implied_vol_call(spot_mid, high_strike, self._wing._tte_years(), signal_price)
        if raw_iv_high is None or not math.isfinite(raw_iv_high):
            return {}
        raw_iv_high = self._wing._clip(raw_iv_high, self._wing.MIN_SIGMA, self._wing.MAX_SIGMA)

        raw_iv_mid = self._wing._implied_vol_call(spot_mid, high_strike, self._wing._tte_years(), high_mid)
        if raw_iv_mid is None or not math.isfinite(raw_iv_mid):
            raw_iv_mid = raw_iv_high
        else:
            raw_iv_mid = self._wing._clip(raw_iv_mid, self._wing.MIN_SIGMA, self._wing.MAX_SIGMA)

        model_sigma_high = trader_data.get(
            self._wing._sigma_state_key_for_model(self._wing.LONG_SPREAD_HIGH_PRODUCT),
            self._wing.BASE_SIGMA,
        )
        wing_gap = float(raw_iv_high) - float(model_sigma_high)
        rv_sigma = self._wing._update_realized_vol_ema(trader_data, float(spot_mid))
        rv_gap = float(raw_iv_high) - float(rv_sigma)

        low_quote = self._wing._quote(state.order_depths.get(self._wing.LONG_SPREAD_LOW_PRODUCT))
        if low_quote is None:
            return {}
        _, low_ask, _ = low_quote
        spread_fair = float(fair[self._wing.LONG_SPREAD_LOW_PRODUCT]) - float(fair[self._wing.LONG_SPREAD_HIGH_PRODUCT])
        spread_market = float(low_ask) - float(high_bid)
        spread_edge = spread_fair - spread_market
        signal_pass = wing_gap >= float(self._wing.WING_IV_GAP_MIN) and rv_gap >= float(self._wing.WING_RV_GAP_MIN)

        self._wing._update_wing_diagnostics(
            trader_data=trader_data,
            timestamp=int(state.timestamp),
            high_bid=float(high_bid),
            high_ask=float(high_ask),
            signal_price=float(signal_price),
            raw_iv_signal=float(raw_iv_high),
            raw_iv_mid=float(raw_iv_mid),
            model_sigma=float(model_sigma_high),
            rv_sigma=float(rv_sigma),
            wing_gap=float(wing_gap),
            rv_gap=float(rv_gap),
            spread_market=float(spread_market),
            spread_fair=float(spread_fair),
            spread_edge=float(spread_edge),
            signal_pass=bool(signal_pass),
        )

        order_accumulator: Dict[str, int] = {}
        if signal_pass:
            self._wing._trade_long_spread(
                low_product=str(self._wing.LONG_SPREAD_LOW_PRODUCT),
                high_product=str(self._wing.LONG_SPREAD_HIGH_PRODUCT),
                edge_threshold=float(self._wing.LONG_CALL_SPREAD_EDGE),
                order_depths=state.order_depths,
                fair=fair,
                planned_positions=planned_positions,
                order_accumulator=order_accumulator,
            )
        self._wing._flush_accumulated_orders(state.order_depths, result, order_accumulator)

        delta_by_product: Dict[str, float] = {}
        for product in self._wing.DELTA_HEDGE_PRODUCTS:
            if product in delta:
                delta_by_product[product] = float(delta[product])
        return delta_by_product

    def _append_orders(
        self,
        result: Dict[str, List[Order]],
        planned_positions: Dict[str, int],
        orders: List[Order],
    ) -> None:
        for order in orders:
            result.setdefault(order.symbol, []).append(order)
            planned_positions[order.symbol] = planned_positions.get(order.symbol, 0) + int(order.quantity)

    def _accumulate_delta_map(self, target: Dict[str, float], updates: Dict[str, float]) -> None:
        for product, delta in updates.items():
            target[product] = float(target.get(product, 0.0)) + float(delta)

    def _build_shared_delta_hedge_order(
        self,
        order_depth: Optional[OrderDepth],
        planned_positions: Dict[str, int],
        delta_by_product: Dict[str, float],
    ) -> Optional[Order]:
        quote = self._wing._quote(order_depth)
        if quote is None or order_depth is None:
            return None
        best_bid, best_ask, _ = quote

        option_delta = 0.0
        for product, delta in delta_by_product.items():
            option_delta += int(planned_positions.get(product, 0)) * float(delta)

        current_underlying = int(planned_positions.get(self.UNDERLYING, 0))
        target_underlying = int(round(-option_delta))
        target_underlying = int(
            self._wing._clip(
                target_underlying,
                -int(self.SHARED_HEDGE_ACTIVE_LIMIT),
                int(self.SHARED_HEDGE_ACTIVE_LIMIT),
            )
        )
        hedge_gap = target_underlying - current_underlying
        if abs(float(hedge_gap)) < float(self.SHARED_HEDGE_DEADBAND):
            return None

        if hedge_gap > 0:
            quantity = min(
                int(self.SHARED_HEDGE_ORDER_SIZE),
                int(hedge_gap),
                self._wing._visible_ask_size(order_depth, best_ask),
                int(self.POSITION_LIMITS[self.UNDERLYING]) - current_underlying,
            )
            if quantity > 0:
                planned_positions[self.UNDERLYING] = current_underlying + quantity
                return Order(self.UNDERLYING, best_ask, quantity)
        else:
            quantity = min(
                int(self.SHARED_HEDGE_ORDER_SIZE),
                int(-hedge_gap),
                self._wing._visible_bid_size(order_depth, best_bid),
                int(self.POSITION_LIMITS[self.UNDERLYING]) + current_underlying,
            )
            if quantity > 0:
                planned_positions[self.UNDERLYING] = current_underlying - quantity
                return Order(self.UNDERLYING, best_bid, -quantity)
        return None

    def _read_outer_trader_data(self, raw: str) -> Dict[str, str]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except Exception:
            return {}
        if not isinstance(parsed, dict):
            return {}
        output: Dict[str, str] = {}
        for key in ("hydro", "velv_shared", "atm_iv_mm", "wing_spread"):
            value = parsed.get(key)
            if isinstance(value, str):
                output[key] = value
        return output

    def _write_outer_trader_data(self, namespaces: Dict[str, str]) -> str:
        compact = {}
        for key in ("hydro", "velv_shared", "atm_iv_mm", "wing_spread"):
            value = namespaces.get(key)
            if isinstance(value, str) and value:
                compact[key] = value
        return json.dumps(compact, separators=(",", ":"))
