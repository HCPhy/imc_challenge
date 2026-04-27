import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class BaseTrader:
    UNDERLYING = "VELVETFRUIT_EXTRACT"

    # Subclasses opt into the layers they need.
    ENABLE_VELV_LAYER = False
    ENABLE_ITM_LAYER = False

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

    # Underlying inventory-aware ERF MM.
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

    # Shared ITM BS drift helper for tick-based option books.
    ITM_ENABLE_BS_DRIFT = False
    ITM_BS_TTE_DAYS = 5.0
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

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}

        spot_mid, spot_drift_estimate = self._update_spot_state(
            order_depth=state.order_depths.get(self.UNDERLYING),
            trader_data=trader_data,
        )
        sigma_context = None
        if bool(self.ENABLE_ITM_LAYER) and spot_mid is not None and bool(self.ITM_ENABLE_BS_DRIFT):
            sigma_context = self._build_itm_sigma_context(
                order_depths=state.order_depths,
                spot_mid=float(spot_mid),
            )

        if bool(self.ENABLE_VELV_LAYER):
            spot_depth = state.order_depths.get(self.UNDERLYING)
            if spot_depth is not None:
                orders, signal_fair, _ = self._trade_underlying(
                    order_depth=spot_depth,
                    position=int(state.position.get(self.UNDERLYING, 0)),
                    previous_signal_fair=trader_data.get("velv_fair"),
                )
                result[self.UNDERLYING] = orders
                if signal_fair is not None:
                    trader_data["velv_fair"] = signal_fair

        if bool(self.ENABLE_ITM_LAYER) and spot_mid is not None:
            for product in self.ITM_PRODUCTS:
                order_depth = state.order_depths.get(product)
                if order_depth is None:
                    continue
                signal_key = f"tv_fair_{product}"
                orders, signal_fair = self._trade_itm(
                    product=product,
                    order_depth=order_depth,
                    spot_mid=spot_mid,
                    spot_drift_estimate=spot_drift_estimate,
                    position=int(state.position.get(product, 0)),
                    previous_signal_fair=trader_data.get(signal_key),
                    sigma_context=sigma_context,
                )
                result[product] = orders
                if signal_fair is not None:
                    trader_data[signal_key] = signal_fair

        return result, 0, self._write_trader_data(trader_data)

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
        raise NotImplementedError("ITM-enabled subclasses should override _trade_itm().")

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

    def _quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int, float]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        return best_bid, best_ask, 0.5 * (best_bid + best_ask)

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
        base_keys = ("velv_fair", "prev_spot_mid", "spot_drift_ema")
        for key in base_keys:
            numeric = self._sanitize_number(trader_data.get(key), default=None)
            if numeric is not None:
                compact[key] = round(numeric, 6)

        tv_keys = sorted(key for key in trader_data if str(key).startswith("tv_fair_"))
        for key in tv_keys:
            numeric = self._sanitize_number(trader_data.get(key), default=None)
            if numeric is not None:
                compact[str(key)] = round(numeric, 6)

        return json.dumps(compact, separators=(",", ":"))

    def _sanitize_number(self, value, default):
        try:
            numeric = float(value)
        except Exception:
            return default
        if not math.isfinite(numeric):
            return default
        return numeric

    def _clip(self, value: float, low: float, high: float) -> float:
        return max(low, min(high, float(value)))
