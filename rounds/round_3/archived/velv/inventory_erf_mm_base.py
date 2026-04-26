import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class BaseTrader:
    UNDERLYING = "VELVETFRUIT_EXTRACT"
    # Subclasses turn on the specific leg they want to trade.
    ENABLE_VELV_LAYER = False
    ENABLE_ITM_LAYER = False
    ENABLE_4500_TV_LAYER = False
    ITM_PRODUCTS = ("VEV_4000",)
    MARGINAL_ATM_PRODUCT = "VEV_4500"
    MARGINAL_ATM_STRIKE = 4500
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
    }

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

    ITM_FAIR_SPAN = 20
    ITM_QUOTE_WIDTH = 9.0
    ITM_ORDER_SIZE = 5
    ITM_ACTIVE_LIMIT = 100
    ITM_TARGET_SKEW = 0.06
    ITM_MAX_TARGET_SHIFT = 12.0
    ITM_TAKE_EDGE = 0.5
    ITM_TAKE_SIZE = 5
    ITM_TAKE_TARGET_GAP = 10
    ITM_TV_CENTER = 0.25
    ITM_TV_WIDTH = 0.40
    ITM_TV_TARGET_SCALE = 120
    ITM_TV_TAIL_ABS = 0.85
    ITM_NORMAL_MAX_STEP = 10
    ITM_TAIL_MAX_STEP = 20
    ITM_OVER_LIMIT_UNWIND_STEP = 15
    ITM_ENABLE_BS_DRIFT = False
    ITM_BS_TTE_DAYS = 5.0
    ITM_BS_TICKS_PER_DAY = 10000.0
    ITM_BS_DRIFT_ALPHA = 0.35
    ITM_BS_DRIFT_SCALE = 0.35
    ITM_BS_SPOT_MOVE_CLIP = 12.0
    ITM_BS_FAIR_DRIFT_CLIP = 8.0
    ITM_BS_MIN_SIGMA = 0.12
    ITM_BS_MAX_SIGMA = 5.0

    # VEV_4500 is better handled as a discrete time-value packet than as a smooth
    # vol instrument. Keep the fair anchored near small nonnegative time value
    # and harvest rich/cheap states with modest inventory.
    TV4500_ALPHA = 0.12
    TV4500_UPDATE_MIN = 0.0
    TV4500_UPDATE_MAX = 0.5
    TV4500_ACTIVE_LIMIT = 100
    TV4500_ORDER_SIZE = 3
    TV4500_BUY_EDGE = 0.5
    TV4500_SELL_EDGE = 0.5
    TV4500_POSITION_SKEW = 0.0
    TV4500_UNWIND_SIZE = 0
    TV4500_UNWIND_EDGE = 0.0

    def __init__(self):
        self._velv_alpha = 2.0 / (float(self.VELV_FAIR_SPAN) + 1.0)
        self._itm_alpha = 2.0 / (float(self.ITM_FAIR_SPAN) + 1.0)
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

        spot_depth = state.order_depths.get(self.UNDERLYING)
        spot_position = int(state.position.get(self.UNDERLYING, 0))
        spot_quote = self._quote(spot_depth)
        spot_mid = None if spot_quote is None else float(spot_quote[2])
        spot_drift_estimate = 0.0

        previous_spot_mid = trader_data.get("prev_spot_mid")
        previous_spot_drift = trader_data.get("spot_drift_ema")
        if spot_mid is not None:
            raw_spot_move = 0.0 if previous_spot_mid is None else float(spot_mid) - float(previous_spot_mid)
            raw_spot_move = self._clip(
                raw_spot_move,
                -float(self.ITM_BS_SPOT_MOVE_CLIP),
                float(self.ITM_BS_SPOT_MOVE_CLIP),
            )
            if previous_spot_drift is None:
                spot_drift_estimate = raw_spot_move
            else:
                spot_drift_estimate = (
                    float(self.ITM_BS_DRIFT_ALPHA) * raw_spot_move
                    + (1.0 - float(self.ITM_BS_DRIFT_ALPHA)) * float(previous_spot_drift)
                )
            trader_data["prev_spot_mid"] = float(spot_mid)
            trader_data["spot_drift_ema"] = float(spot_drift_estimate)

        if bool(self.ENABLE_VELV_LAYER) and spot_depth is not None:
            orders, signal_fair, spot_mid = self._trade_underlying(
                order_depth=spot_depth,
                position=spot_position,
                previous_signal_fair=trader_data.get("velv_fair"),
            )
            result[self.UNDERLYING] = orders
            if signal_fair is not None:
                trader_data["velv_fair"] = signal_fair

        if spot_mid is not None:
            if bool(self.ENABLE_ITM_LAYER):
                for product in self.ITM_PRODUCTS:
                    order_depth = state.order_depths.get(product)
                    if order_depth is None:
                        continue
                    orders, signal_fair = self._trade_itm(
                        product=product,
                        order_depth=order_depth,
                        spot_mid=spot_mid,
                        spot_drift_estimate=spot_drift_estimate,
                        position=int(state.position.get(product, 0)),
                        previous_signal_fair=trader_data.get(f"tv_fair_{product}"),
                    )
                    result[product] = orders
                    if signal_fair is not None:
                        trader_data[f"tv_fair_{product}"] = signal_fair

            if bool(self.ENABLE_4500_TV_LAYER):
                marginal_depth = state.order_depths.get(self.MARGINAL_ATM_PRODUCT)
                if marginal_depth is not None:
                    marginal_orders, marginal_fair = self._trade_marginal_atm_packet(
                        product=str(self.MARGINAL_ATM_PRODUCT),
                        strike=int(self.MARGINAL_ATM_STRIKE),
                        order_depth=marginal_depth,
                        spot_mid=float(spot_mid),
                        position=int(state.position.get(self.MARGINAL_ATM_PRODUCT, 0)),
                        previous_signal_fair=trader_data.get(f"tv_fair_{self.MARGINAL_ATM_PRODUCT}"),
                    )
                    result[self.MARGINAL_ATM_PRODUCT] = marginal_orders
                    if marginal_fair is not None:
                        trader_data[f"tv_fair_{self.MARGINAL_ATM_PRODUCT}"] = marginal_fair

        return result, 0, self._write_trader_data(trader_data)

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
    ) -> Tuple[List[Order], Optional[float]]:
        quote = self._quote(order_depth)
        if quote is None:
            return [], previous_signal_fair

        strike = int(self.STRIKES[product])
        intrinsic = max(0.0, float(spot_mid) - float(strike))
        option_mid = quote[2]
        time_value = option_mid - intrinsic
        fair_adjustment = 0.0
        if bool(self.ITM_ENABLE_BS_DRIFT):
            fair_adjustment = self._itm_bs_drift_adjustment(
                spot_mid=float(spot_mid),
                strike=float(strike),
                option_mid=float(option_mid),
                expected_dS=float(spot_drift_estimate),
            )
        orders, signal_fair = self._trade_erf_mm(
            product=product,
            order_depth=order_depth,
            position=position,
            previous_signal_fair=previous_signal_fair,
            signal_value=time_value,
            quote_offset=intrinsic,
            fair_adjustment=fair_adjustment,
            alpha=self._itm_alpha,
            active_limit=int(self.ITM_ACTIVE_LIMIT),
            quote_width=float(self.ITM_QUOTE_WIDTH),
            order_size=int(self.ITM_ORDER_SIZE),
            target_skew=float(self.ITM_TARGET_SKEW),
            max_target_shift=float(self.ITM_MAX_TARGET_SHIFT),
            take_edge=float(self.ITM_TAKE_EDGE),
            take_size=int(self.ITM_TAKE_SIZE),
            take_gap=int(self.ITM_TAKE_TARGET_GAP),
            erf_center=float(self.ITM_TV_CENTER),
            erf_width=float(self.ITM_TV_WIDTH),
            erf_target_scale=int(self.ITM_TV_TARGET_SCALE),
            erf_tail_abs=float(self.ITM_TV_TAIL_ABS),
            normal_max_step=int(self.ITM_NORMAL_MAX_STEP),
            tail_max_step=int(self.ITM_TAIL_MAX_STEP),
            over_limit_unwind_step=int(self.ITM_OVER_LIMIT_UNWIND_STEP),
        )
        return orders, signal_fair

    def _trade_marginal_atm_packet(
        self,
        product: str,
        strike: int,
        order_depth: OrderDepth,
        spot_mid: float,
        position: int,
        previous_signal_fair: Optional[float],
    ) -> Tuple[List[Order], Optional[float]]:
        quote = self._quote(order_depth)
        if quote is None:
            return [], previous_signal_fair

        best_bid, best_ask, option_mid = quote
        bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
        ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))

        intrinsic = max(0.0, float(spot_mid) - float(strike))
        raw_time_value = float(option_mid) - intrinsic
        clipped_update = self._clip(raw_time_value, self.TV4500_UPDATE_MIN, self.TV4500_UPDATE_MAX)

        if previous_signal_fair is None:
            signal_fair = clipped_update
        else:
            signal_fair = (
                float(self.TV4500_ALPHA) * clipped_update
                + (1.0 - float(self.TV4500_ALPHA)) * float(previous_signal_fair)
            )

        fair_price = intrinsic + signal_fair
        working_limit = min(int(self.TV4500_ACTIVE_LIMIT), int(self.POSITION_LIMITS[product]))
        effective_position = int(position)
        adjusted_fair = fair_price - float(self.TV4500_POSITION_SKEW) * float(effective_position)

        orders: List[Order] = []

        if best_ask <= adjusted_fair - float(self.TV4500_BUY_EDGE) and effective_position < working_limit:
            buy_qty = min(ask_volume, int(self.TV4500_ORDER_SIZE), working_limit - effective_position)
            if buy_qty > 0:
                orders.append(Order(product, best_ask, buy_qty))
                effective_position += buy_qty

        adjusted_fair = fair_price - float(self.TV4500_POSITION_SKEW) * float(effective_position)
        if best_bid >= adjusted_fair + float(self.TV4500_SELL_EDGE) and effective_position > -working_limit:
            sell_qty = min(bid_volume, int(self.TV4500_ORDER_SIZE), working_limit + effective_position)
            if sell_qty > 0:
                orders.append(Order(product, best_bid, -sell_qty))
                effective_position -= sell_qty

        # Keep a small resting order in the unwind direction so inventory can
        # mean-revert without waiting for the full mispricing trigger again.
        if effective_position > 0:
            unwind_ask = max(best_bid + 1, int(math.ceil(fair_price + float(self.TV4500_UNWIND_EDGE))))
            unwind_ask = min(unwind_ask, best_ask)
            unwind_qty = min(int(self.TV4500_UNWIND_SIZE), effective_position)
            if unwind_qty > 0 and unwind_ask > 0:
                orders.append(Order(product, unwind_ask, -unwind_qty))
        elif effective_position < 0:
            unwind_bid = min(best_ask - 1, int(math.floor(fair_price - float(self.TV4500_UNWIND_EDGE))))
            unwind_qty = min(int(self.TV4500_UNWIND_SIZE), -effective_position)
            if unwind_qty > 0 and unwind_bid > 0:
                orders.append(Order(product, unwind_bid, unwind_qty))

        return orders, signal_fair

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

        min_sigma = float(self.ITM_BS_MIN_SIGMA)
        max_sigma = float(self.ITM_BS_MAX_SIGMA)
        low = 1e-6
        high = max(max_sigma, min_sigma)

        log_moneyness = math.log(spot / strike)
        half_tte = 0.5 * tte_years

        def price_from_sigma(sigma: float) -> float:
            vol_time = sigma * sqrt_tte
            if vol_time <= 0.0:
                return intrinsic
            d1 = (log_moneyness + sigma * sigma * half_tte) / vol_time
            d2 = d1 - vol_time
            cdf_d1 = 0.5 * (1.0 + math.erf(d1 * self._inv_sqrt_two))
            cdf_d2 = 0.5 * (1.0 + math.erf(d2 * self._inv_sqrt_two))
            return spot * cdf_d1 - strike * cdf_d2

        sigma = min_sigma
        if option_price > intrinsic + 1e-9:
            high_price = price_from_sigma(high)
            while high_price < option_price and high < self._itm_bs_iv_high_cap:
                high *= 2.0
                high_price = price_from_sigma(high)
            if high_price < option_price:
                return 0.0

            for _ in range(self._itm_bs_iv_iterations):
                mid = 0.5 * (low + high)
                mid_price = price_from_sigma(mid)
                if mid_price < option_price:
                    low = mid
                else:
                    high = mid
            sigma = max(0.5 * (low + high), min_sigma)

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
        for key in ("velv_fair", "tv_fair_VEV_4000", "tv_fair_VEV_4500", "prev_spot_mid", "spot_drift_ema"):
            value = parsed.get(key)
            numeric = self._sanitize_number(value, default=None)
            if numeric is not None:
                compact[key] = numeric
        return compact

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact = {}
        for key in ("velv_fair", "tv_fair_VEV_4000", "tv_fair_VEV_4500", "prev_spot_mid", "spot_drift_ema"):
            value = trader_data.get(key)
            numeric = self._sanitize_number(value, default=None)
            if numeric is not None:
                compact[key] = round(numeric, 6)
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
