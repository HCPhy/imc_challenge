import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
    ENABLE_MM_LAYER = True
    ENABLE_BS_LAYER = True
    ENABLE_DELTA_HEDGE = True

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
    ROLLING_IV_ALPHA = 0.08
    BLEND_SMILE_WEIGHT = 0.65
    BS_VOL_MODEL = "blend_eff_roll"
    FIT_PRODUCTS = ("VEV_5000", "VEV_5100", "VEV_5200", "VEV_5300", "VEV_5500")
    IV_FIT_MIN = 0.15
    PAST_BIN_COUNT = 18
    PAST_BIN_MIN_M = -2.40
    PAST_BIN_MAX_M = 2.00
    ITM_MAX_STRIKE = 4500
    CORE_MIN_STRIKE = 5000
    CORE_MAX_STRIKE = 5500
    TIME_VALUE_ALPHA = 0.08

    ACTIVE_VOUCHER_LIMIT = 80
    ACTIVE_UNDERLYING_LIMIT = 185
    SPREAD_ORDER_SIZE = 5
    SINGLE_ORDER_SIZE = 8
    SINGLE_ACTIVE_LIMIT = 300
    HEDGE_ORDER_SIZE = 30
    HEDGE_DEADBAND = 12.0

    LONG_SPREAD_LOW_PRODUCT = "VEV_5400"
    LONG_SPREAD_HIGH_PRODUCT = "VEV_5500"
    LONG_5400_5500_EDGE = 3.4
    SHORT_5300_5400_EDGE = 999.0
    THEORY_SINGLE_PRODUCT = "VEV_5400"
    THEORY_SINGLE_EDGE = 2.0
    THEORY_BFLY_LOW_PRODUCT = "VEV_4500"
    THEORY_BFLY_MID_PRODUCT = "VEV_5400"
    THEORY_BFLY_HIGH_PRODUCT = "VEV_5500"
    THEORY_BFLY_EDGE = 999.0
    THEORY_BFLY_ORDER_SIZE = 5
    THEORY_BFLY_ACTIVE_LIMIT = 160
    DELTA_HEDGE_PRODUCTS = ("VEV_4500", "VEV_5400", "VEV_5500")

    VOUCHER_MM_PRODUCTS = ("VEV_5000", "VEV_5100", "VEV_5200", "VEV_5300")
    VOUCHER_MM_FAIR_SPAN = 50
    VOUCHER_MM_QUOTE_WIDTH = 1.5
    VOUCHER_MM_TAKE_EDGE = 3.0
    VOUCHER_MM_ORDER_SIZE = 15
    VOUCHER_MM_INVENTORY_SKEW = 0.12
    VOUCHER_MM_ACTIVE_LIMIT = 160

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}
        planned_positions = {product: int(state.position.get(product, 0)) for product in self.POSITION_LIMITS}

        if bool(self.ENABLE_MM_LAYER):
            self._run_mm_layer(
                state=state,
                result=result,
                trader_data=trader_data,
                planned_positions=planned_positions,
            )

        if bool(self.ENABLE_BS_LAYER):
            self._run_bs_layer(
                state=state,
                result=result,
                trader_data=trader_data,
                planned_positions=planned_positions,
            )

        return result, 0, self._write_trader_data(trader_data)

    def _run_mm_layer(
        self,
        state: TradingState,
        result: Dict[str, List[Order]],
        trader_data: Dict[str, float],
        planned_positions: Dict[str, int],
    ) -> None:
        for product in self.VOUCHER_MM_PRODUCTS:
            orders, mm_fair = self._market_make_voucher(
                product=product,
                order_depth=state.order_depths.get(product),
                position=planned_positions.get(product, 0),
                previous_fair=trader_data.get(product),
            )
            if mm_fair is not None:
                trader_data[product] = mm_fair
            for order in orders:
                result[product].append(order)
                planned_positions[product] = planned_positions.get(product, 0) + int(order.quantity)

    def _run_bs_layer(
        self,
        state: TradingState,
        result: Dict[str, List[Order]],
        trader_data: Dict[str, float],
        planned_positions: Dict[str, int],
    ) -> None:
        valuation = self._build_bs_valuation(state.order_depths, trader_data)
        if valuation is None:
            return
        fair, delta = valuation

        order_accumulator: Dict[str, int] = {}
        self._trade_long_spread(
            low_product=str(self.LONG_SPREAD_LOW_PRODUCT),
            high_product=str(self.LONG_SPREAD_HIGH_PRODUCT),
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
            product=str(self.THEORY_SINGLE_PRODUCT),
            edge_threshold=float(self.THEORY_SINGLE_EDGE),
            order_depths=state.order_depths,
            fair=fair,
            planned_positions=planned_positions,
            order_accumulator=order_accumulator,
        )
        self._trade_short_butterfly(
            low_product=str(self.THEORY_BFLY_LOW_PRODUCT),
            mid_product=str(self.THEORY_BFLY_MID_PRODUCT),
            high_product=str(self.THEORY_BFLY_HIGH_PRODUCT),
            edge_threshold=float(self.THEORY_BFLY_EDGE),
            order_depths=state.order_depths,
            fair=fair,
            planned_positions=planned_positions,
            order_accumulator=order_accumulator,
        )

        self._flush_accumulated_orders(state.order_depths, result, order_accumulator)

        if bool(self.ENABLE_DELTA_HEDGE):
            hedge_order = self._build_delta_hedge_order(
                order_depth=state.order_depths.get(self.UNDERLYING),
                planned_positions=planned_positions,
                delta=delta,
            )
            if hedge_order is not None:
                result[self.UNDERLYING].append(hedge_order)

    def _build_bs_valuation(
        self,
        order_depths: Dict[str, OrderDepth],
        trader_data: Dict[str, float],
    ) -> Optional[Tuple[Dict[str, float], Dict[str, float]]]:
        spot_quote = self._quote(order_depths.get(self.UNDERLYING))
        if spot_quote is None:
            return None

        spot = spot_quote[2]
        model = str(self.BS_VOL_MODEL)
        if model in ("smile_eff", "blend_eff_roll"):
            return self._build_smile_valuation(order_depths, trader_data, spot, self._tte_years(), model)
        if model == "past_pchip_bins":
            return self._build_past_pchip_bins_valuation(order_depths, trader_data, spot, self._tte_years())
        if model == "seg_no_itm_pchip":
            return self._build_segmented_pchip_valuation(
                order_depths, trader_data, spot, self._tte_years(), core_only=False
            )
        if model == "seg_core_pchip":
            return self._build_segmented_pchip_valuation(
                order_depths, trader_data, spot, self._tte_years(), core_only=True
            )

        sigma_est = self._estimate_sigma(order_depths, spot)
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
        return fair, delta

    def _build_smile_valuation(
        self,
        order_depths: Dict[str, OrderDepth],
        trader_data: Dict[str, float],
        spot: float,
        tte: float,
        model: str,
    ) -> Optional[Tuple[Dict[str, float], Dict[str, float]]]:
        coefficients = self._fit_effective_moneyness_smile(order_depths, spot, tte)
        if coefficients is None:
            return None

        fair: Dict[str, float] = {}
        delta: Dict[str, float] = {}
        for product, strike in self.STRIKES.items():
            raw_smile_sigma = self._smile_sigma(spot, strike, tte, coefficients)
            smile_key = f"smile_{product}"
            previous_smile = trader_data.get(smile_key, self.BASE_SIGMA)
            smile_sigma = self.VOL_ALPHA * raw_smile_sigma + (1.0 - self.VOL_ALPHA) * previous_smile
            smile_sigma = self._clip(smile_sigma, self.MIN_SIGMA, self.MAX_SIGMA)
            trader_data[smile_key] = smile_sigma

            sigma = smile_sigma
            if model == "blend_eff_roll":
                roll_key = f"roll_{product}"
                previous_roll = trader_data.get(roll_key, self.BASE_SIGMA)
                sigma = (
                    float(self.BLEND_SMILE_WEIGHT) * smile_sigma
                    + (1.0 - float(self.BLEND_SMILE_WEIGHT)) * previous_roll
                )
                sigma = self._clip(sigma, self.MIN_SIGMA, self.MAX_SIGMA)

                quote = self._quote(order_depths.get(product))
                if quote is not None:
                    _, _, option_mid = quote
                    raw_iv = self._implied_vol_call(spot, strike, tte, option_mid)
                    if raw_iv is not None and math.isfinite(raw_iv):
                        raw_iv = self._clip(raw_iv, self.MIN_SIGMA, self.MAX_SIGMA)
                        trader_data[roll_key] = (
                            float(self.ROLLING_IV_ALPHA) * raw_iv
                            + (1.0 - float(self.ROLLING_IV_ALPHA)) * previous_roll
                        )
                    else:
                        trader_data[roll_key] = previous_roll

            fair[product] = self._bs_call_price(spot, strike, tte, sigma)
            delta[product] = self._bs_delta(spot, strike, tte, sigma)

        return fair, delta

    def _build_past_pchip_bins_valuation(
        self,
        order_depths: Dict[str, OrderDepth],
        trader_data: Dict[str, float],
        spot: float,
        tte: float,
    ) -> Optional[Tuple[Dict[str, float], Dict[str, float]]]:
        if tte <= 0.0:
            return None

        xs, ys = self._past_bin_fit_points(trader_data)
        fair: Dict[str, float] = {}
        delta: Dict[str, float] = {}

        for product, strike in self.STRIKES.items():
            previous_sigma = trader_data.get(f"past_pchip_{product}", self.BASE_SIGMA)
            if len(xs) >= 3:
                effective_m = self._effective_moneyness(spot, strike, tte)
                raw_sigma = self._pchip_predict(xs, ys, effective_m)
            else:
                raw_sigma = previous_sigma
            raw_sigma = self._clip(raw_sigma, self.MIN_SIGMA, self.MAX_SIGMA)
            sigma = (
                float(self.VOL_ALPHA) * raw_sigma
                + (1.0 - float(self.VOL_ALPHA)) * float(previous_sigma)
            )
            sigma = self._clip(sigma, self.MIN_SIGMA, self.MAX_SIGMA)
            trader_data[f"past_pchip_{product}"] = sigma
            fair[product] = self._bs_call_price(spot, strike, tte, sigma)
            delta[product] = self._bs_delta(spot, strike, tte, sigma)

        # Update after pricing this tick, so the fitted curve is past-only.
        self._update_past_iv_bins(order_depths, trader_data, spot, tte)
        return fair, delta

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

    def _past_bin_fit_points(self, trader_data: Dict[str, float]) -> Tuple[List[float], List[float]]:
        xs: List[float] = []
        ys: List[float] = []
        for idx in range(int(self.PAST_BIN_COUNT)):
            count = int(trader_data.get(f"pbin_count_{idx}", 0.0))
            if count <= 0:
                continue
            x_value = trader_data.get(f"pbin_x_{idx}")
            y_value = trader_data.get(f"pbin_y_{idx}")
            if x_value is None or y_value is None:
                continue
            if math.isfinite(float(x_value)) and math.isfinite(float(y_value)):
                xs.append(float(x_value))
                ys.append(float(y_value))
        paired = sorted(zip(xs, ys), key=lambda item: item[0])
        if not paired:
            return [], []
        return [item[0] for item in paired], [item[1] for item in paired]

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

    def _update_past_iv_bins(
        self,
        order_depths: Dict[str, OrderDepth],
        trader_data: Dict[str, float],
        spot: float,
        tte: float,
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
            sigma = self._implied_vol_call(spot, strike, tte, option_mid)
            if sigma is None or not math.isfinite(sigma) or sigma <= float(self.IV_FIT_MIN):
                continue
            sigma = self._clip(sigma, self.MIN_SIGMA, self.MAX_SIGMA)
            effective_m = self._effective_moneyness(spot, strike, tte)
            raw_idx = int(math.floor((effective_m - float(self.PAST_BIN_MIN_M)) / width))
            idx = max(0, min(bin_count - 1, raw_idx))

            count_key = f"pbin_count_{idx}"
            x_key = f"pbin_x_{idx}"
            y_key = f"pbin_y_{idx}"
            old_count = int(trader_data.get(count_key, 0.0))
            new_count = old_count + 1
            old_x = float(trader_data.get(x_key, 0.0))
            old_y = float(trader_data.get(y_key, 0.0))
            trader_data[count_key] = float(new_count)
            trader_data[x_key] = old_x + (effective_m - old_x) / float(new_count)
            trader_data[y_key] = old_y + (sigma - old_y) / float(new_count)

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

    def _fit_effective_moneyness_smile(
        self,
        order_depths: Dict[str, OrderDepth],
        spot: float,
        tte: float,
    ) -> Optional[Tuple[float, float, float]]:
        if tte <= 0.0:
            return None
        sqrt_tte = math.sqrt(tte)
        xs: List[float] = []
        ys: List[float] = []
        for product in self.FIT_PRODUCTS:
            quote = self._quote(order_depths.get(product))
            if quote is None:
                continue
            _, _, option_mid = quote
            strike = self.STRIKES[product]
            sigma = self._implied_vol_call(spot, strike, tte, option_mid)
            if sigma is None or not math.isfinite(sigma):
                continue
            xs.append(math.log(float(strike) / float(spot)) / sqrt_tte)
            ys.append(float(self._clip(sigma, self.MIN_SIGMA, self.MAX_SIGMA)))
        if len(xs) < 3:
            return None
        return self._quadratic_coefficients(xs, ys)

    def _smile_sigma(
        self,
        spot: float,
        strike: float,
        tte: float,
        coefficients: Tuple[float, float, float],
    ) -> float:
        sqrt_tte = math.sqrt(max(float(tte), 1e-12))
        x = math.log(float(strike) / float(spot)) / sqrt_tte
        a, b, c = coefficients
        return self._clip(a + b * x + c * x * x, self.MIN_SIGMA, self.MAX_SIGMA)

    def _quadratic_coefficients(self, xs: List[float], ys: List[float]) -> Tuple[float, float, float]:
        count = len(xs)
        s0 = float(count)
        s1 = s2 = s3 = s4 = 0.0
        t0 = t1 = t2 = 0.0
        for x, y in zip(xs, ys):
            x2 = x * x
            s1 += x
            s2 += x2
            s3 += x2 * x
            s4 += x2 * x2
            t0 += y
            t1 += y * x
            t2 += y * x2

        det = s0 * (s2 * s4 - s3 * s3) - s1 * (s1 * s4 - s3 * s2) + s2 * (s1 * s3 - s2 * s2)
        if abs(det) < 1e-14:
            ys_sorted = sorted(ys)
            median = ys_sorted[count // 2]
            return median, 0.0, 0.0

        det_a = t0 * (s2 * s4 - s3 * s3) - s1 * (t1 * s4 - s3 * t2) + s2 * (t1 * s3 - s2 * t2)
        det_b = s0 * (t1 * s4 - s3 * t2) - t0 * (s1 * s4 - s3 * s2) + s2 * (s1 * t2 - t1 * s2)
        det_c = s0 * (s2 * t2 - t1 * s3) - s1 * (s1 * t2 - t1 * s2) + t0 * (s1 * s3 - s2 * s2)
        return det_a / det, det_b / det, det_c / det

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

    def _market_make_voucher(
        self,
        product: str,
        order_depth: Optional[OrderDepth],
        position: int,
        previous_fair: Optional[float],
    ) -> Tuple[List[Order], Optional[float]]:
        quote = self._quote(order_depth)
        if order_depth is None or quote is None:
            return [], previous_fair

        best_bid, best_ask, mid = quote
        alpha = 2.0 / (float(self.VOUCHER_MM_FAIR_SPAN) + 1.0)
        if previous_fair is None:
            fair = mid
        else:
            fair = alpha * mid + (1.0 - alpha) * float(previous_fair)

        active_limit = min(int(self.VOUCHER_MM_ACTIVE_LIMIT), int(self.POSITION_LIMITS[product]))
        order_size = int(self.VOUCHER_MM_ORDER_SIZE)
        effective_position = int(position)
        orders: List[Order] = []

        if best_ask < fair - float(self.VOUCHER_MM_TAKE_EDGE) and effective_position < active_limit:
            quantity = min(
                self._visible_ask_size(order_depth, best_ask),
                order_size,
                active_limit - effective_position,
            )
            if quantity > 0:
                orders.append(Order(product, best_ask, quantity))
                effective_position += quantity

        if best_bid > fair + float(self.VOUCHER_MM_TAKE_EDGE) and effective_position > -active_limit:
            quantity = min(
                self._visible_bid_size(order_depth, best_bid),
                order_size,
                active_limit + effective_position,
            )
            if quantity > 0:
                orders.append(Order(product, best_bid, -quantity))
                effective_position -= quantity

        bid_price, ask_price = self._passive_voucher_quotes(
            order_depth=order_depth,
            fair=fair,
            position=effective_position,
        )

        buy_capacity = min(order_size, max(0, active_limit - effective_position))
        sell_capacity = min(order_size, max(0, active_limit + effective_position))
        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(product, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(product, ask_price, -sell_capacity))

        return orders, fair

    def _passive_voucher_quotes(
        self,
        order_depth: OrderDepth,
        fair: float,
        position: int,
    ) -> Tuple[int, int]:
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        reservation_price = fair - float(self.VOUCHER_MM_INVENTORY_SKEW) * int(position)

        bid_price = int(math.floor(reservation_price - float(self.VOUCHER_MM_QUOTE_WIDTH)))
        ask_price = int(math.ceil(reservation_price + float(self.VOUCHER_MM_QUOTE_WIDTH)))

        bid_price = min(bid_price, best_ask - 1)
        ask_price = max(ask_price, best_bid + 1)

        if bid_price >= ask_price:
            bid_price = int(math.floor(reservation_price - 1.0))
            ask_price = int(math.ceil(reservation_price + 1.0))

        return bid_price, ask_price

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
            max(
                0,
                min(int(self.SINGLE_ACTIVE_LIMIT), int(self.POSITION_LIMITS[product]))
                - int(planned_positions[product]),
            ),
        )
        if quantity <= 0:
            return

        self._add_planned_order(product, quantity, planned_positions, order_accumulator)

    def _trade_short_butterfly(
        self,
        low_product: str,
        mid_product: str,
        high_product: str,
        edge_threshold: float,
        order_depths: Dict[str, OrderDepth],
        fair: Dict[str, float],
        planned_positions: Dict[str, int],
        order_accumulator: Dict[str, int],
    ) -> None:
        low_quote = self._quote(order_depths.get(low_product))
        mid_quote = self._quote(order_depths.get(mid_product))
        high_quote = self._quote(order_depths.get(high_product))
        if low_quote is None or mid_quote is None or high_quote is None:
            return

        low_bid, _, _ = low_quote
        _, mid_ask, _ = mid_quote
        high_bid, _, _ = high_quote
        fair_fly = fair[low_product] - 2.0 * fair[mid_product] + fair[high_product]
        market_value = low_bid - 2.0 * mid_ask + high_bid
        edge = market_value - fair_fly
        if edge < edge_threshold:
            return

        active_limit = min(int(self.THEORY_BFLY_ACTIVE_LIMIT), int(self.POSITION_LIMITS[low_product]))
        quantity = min(
            int(self.THEORY_BFLY_ORDER_SIZE),
            self._visible_bid_size(order_depths[low_product], low_bid),
            self._visible_ask_size(order_depths[mid_product], mid_ask) // 2,
            self._visible_bid_size(order_depths[high_product], high_bid),
            max(0, active_limit + int(planned_positions[low_product])),
            max(0, (active_limit - int(planned_positions[mid_product])) // 2),
            max(0, active_limit + int(planned_positions[high_product])),
        )
        if quantity <= 0:
            return

        self._add_planned_order(low_product, -quantity, planned_positions, order_accumulator)
        self._add_planned_order(mid_product, 2 * quantity, planned_positions, order_accumulator)
        self._add_planned_order(high_product, -quantity, planned_positions, order_accumulator)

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
        for product in self.DELTA_HEDGE_PRODUCTS:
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
        if best_bid < 0 or best_ask <= 0:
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

        output: Dict[str, float] = {}
        sigma = self._sanitize_number(parsed.get("velv_sigma"), default=None)
        if sigma is not None:
            output["velv_sigma"] = sigma
        for product in self.VOUCHER_MM_PRODUCTS:
            fair = self._sanitize_number(parsed.get(product), default=None)
            if fair is not None:
                output[product] = fair
        for key, value in parsed.items():
            if isinstance(key, str) and (
                key.startswith("smile_")
                or key.startswith("roll_")
                or key.startswith("past_pchip_")
                or key.startswith("pbin_")
                or key.startswith("segcore_")
                or key.startswith("segall_")
            ):
                numeric_value = self._sanitize_number(value, default=None)
                if numeric_value is not None:
                    output[key] = numeric_value
        return output

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact = {}
        sigma = self._sanitize_number(trader_data.get("velv_sigma"), default=None)
        if sigma is not None:
            compact["velv_sigma"] = round(float(sigma), 6)
        for product in self.VOUCHER_MM_PRODUCTS:
            fair = self._sanitize_number(trader_data.get(product), default=None)
            if fair is not None:
                compact[product] = round(float(fair), 6)
        for key in sorted(trader_data):
            if (
                key.startswith("smile_")
                or key.startswith("roll_")
                or key.startswith("past_pchip_")
                or key.startswith("pbin_")
                or key.startswith("segcore_")
                or key.startswith("segall_")
            ):
                value = self._sanitize_number(trader_data.get(key), default=None)
                if value is not None:
                    if key.startswith("pbin_count_") or "_count_" in key:
                        compact[key] = int(round(float(value)))
                    else:
                        compact[key] = round(float(value), 6)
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
        return max(float(low), min(float(high), float(value)))
