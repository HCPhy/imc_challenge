from pathlib import Path
import math
import sys
from typing import List, Optional, Tuple


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from datamodel import Order, OrderDepth, TradingState
from rounds.round_3.archived.inventory_erf_mm_base import BaseTrader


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


class Trader(BaseTrader):
    ENABLE_ITM_LAYER = True
    ITM_PRODUCTS = ("VEV_5000",)
    STRIKES = {
        "VEV_5000": 5000,
    }

    # Fit current chain IV from nearby core strikes, deliberately excluding
    # VEV_5000 so the product does not define its own fair.
    ITM_BS_SIGMA_SOURCE = "core_surface_quad"
    ITM_BS_SURFACE_FIT_PRODUCTS = ("VEV_5100", "VEV_5200", "VEV_5300", "VEV_5400", "VEV_5500")
    ITM_BS_SURFACE_MIN_POINTS = 3
    ITM_BS_SURFACE_IV_MIN = 0.15
    ITM_BS_TTE_DAYS = ROUND3_TTE_BY_DAY[ROUND3_TRADING_DAY]

    SHALLOW_FAIR_SPAN = 1
    SHALLOW_BID_TICKS = 4.0
    SHALLOW_ASK_TICKS = 4.0
    SHALLOW_TAKE_EDGE = 4.0
    SHALLOW_ORDER_SIZE = 4
    SHALLOW_TAKE_SIZE = 4
    SHALLOW_ACTIVE_LIMIT = 80
    SHALLOW_INVENTORY_SKEW = 0.04
    SHALLOW_MAX_SKEW = 8.0
    ENABLE_SHALLOW_DELTA_HEDGE = False
    SHALLOW_HEDGE_RATIO = 1.0
    SHALLOW_HEDGE_DEADBAND = 10.0
    SHALLOW_HEDGE_ORDER_SIZE = 30
    SHALLOW_HEDGE_ACTIVE_LIMIT = 180

    ITM_ENABLE_BS_DRIFT = True
    ITM_BS_DRIFT_ALPHA = 0.35
    ITM_BS_DRIFT_SCALE = 0.0
    ITM_BS_SPOT_MOVE_CLIP = 12.0
    ITM_BS_FAIR_DRIFT_CLIP = 3.0

    def __init__(self):
        super().__init__()
        self._shallow_fair_alpha = 2.0 / (float(self.SHALLOW_FAIR_SPAN) + 1.0)

    def run(self, state: TradingState):
        result, conversions, trader_data = super().run(state)

        if bool(self.ENABLE_SHALLOW_DELTA_HEDGE):
            hedge_order = self._build_shallow_delta_hedge_order(state, result)
            if hedge_order is not None:
                if self.UNDERLYING not in result:
                    result[self.UNDERLYING] = []
                result[self.UNDERLYING].append(hedge_order)

        return result, conversions, trader_data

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
        if quote is None or sigma_context is None:
            return [], previous_signal_fair

        best_bid, best_ask, option_mid = quote
        bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
        ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))

        strike = float(self.STRIKES[product])
        sigma = self._itm_bs_sigma_for_option(
            spot=float(spot_mid),
            strike=strike,
            option_price=float(option_mid),
            sigma_context=sigma_context,
        )
        if sigma is None or not math.isfinite(float(sigma)):
            return [], previous_signal_fair

        raw_fair = self._bs_call_price(
            spot=float(spot_mid),
            strike=strike,
            tte=float(self._itm_bs_tte_years),
            sigma=float(sigma),
        )
        if previous_signal_fair is None:
            signal_fair = raw_fair
        else:
            signal_fair = (
                float(self._shallow_fair_alpha) * raw_fair
                + (1.0 - float(self._shallow_fair_alpha)) * float(previous_signal_fair)
            )

        fair_adjustment = 0.0
        if bool(self.ITM_ENABLE_BS_DRIFT):
            fair_adjustment = self._itm_bs_drift_adjustment(
                spot_mid=float(spot_mid),
                strike=strike,
                option_mid=float(option_mid),
                expected_dS=float(spot_drift_estimate),
                sigma_context=sigma_context,
            )

        fair_price = float(signal_fair) + float(fair_adjustment)
        working_limit = min(int(self.SHALLOW_ACTIVE_LIMIT), int(self.POSITION_LIMITS[product]))
        effective_position = int(position)
        orders: List[Order] = []

        reservation_price = self._reservation_price(fair_price, effective_position)
        if best_ask <= reservation_price - float(self.SHALLOW_TAKE_EDGE) and effective_position < working_limit:
            buy_qty = min(
                ask_volume,
                int(self.SHALLOW_TAKE_SIZE),
                working_limit - effective_position,
            )
            if buy_qty > 0:
                orders.append(Order(product, best_ask, buy_qty))
                effective_position += buy_qty

        reservation_price = self._reservation_price(fair_price, effective_position)
        if best_bid >= reservation_price + float(self.SHALLOW_TAKE_EDGE) and effective_position > -working_limit:
            sell_qty = min(
                bid_volume,
                int(self.SHALLOW_TAKE_SIZE),
                working_limit + effective_position,
            )
            if sell_qty > 0:
                orders.append(Order(product, best_bid, -sell_qty))
                effective_position -= sell_qty

        reservation_price = self._reservation_price(fair_price, effective_position)
        bid_price, ask_price = self._shallow_quotes(order_depth, reservation_price)

        buy_capacity = min(int(self.SHALLOW_ORDER_SIZE), max(0, working_limit - effective_position))
        sell_capacity = min(int(self.SHALLOW_ORDER_SIZE), max(0, working_limit + effective_position))
        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(product, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(product, ask_price, -sell_capacity))

        return orders, signal_fair

    def _reservation_price(self, fair_price: float, position: int) -> float:
        inventory_shift = self._clip(
            float(self.SHALLOW_INVENTORY_SKEW) * float(position),
            -float(self.SHALLOW_MAX_SKEW),
            float(self.SHALLOW_MAX_SKEW),
        )
        return float(fair_price) - inventory_shift

    def _shallow_quotes(
        self,
        order_depth: OrderDepth,
        reservation_price: float,
    ) -> Tuple[int, int]:
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)

        bid_price = int(math.floor(float(reservation_price) - float(self.SHALLOW_BID_TICKS)))
        ask_price = int(math.ceil(float(reservation_price) + float(self.SHALLOW_ASK_TICKS)))

        bid_price = min(bid_price, best_ask - 1)
        ask_price = max(ask_price, best_bid + 1)

        if bid_price >= ask_price:
            bid_price = int(math.floor(float(reservation_price) - 1.0))
            ask_price = int(math.ceil(float(reservation_price) + 1.0))
            bid_price = min(bid_price, best_ask - 1)
            ask_price = max(ask_price, best_bid + 1)

        return bid_price, ask_price

    def _bs_call_price(self, spot: float, strike: float, tte: float, sigma: float) -> float:
        spot = float(spot)
        strike = float(strike)
        tte = float(tte)
        sigma = float(sigma)
        intrinsic = max(spot - strike, 0.0)
        if spot <= 0.0 or strike <= 0.0 or tte <= 0.0 or sigma <= 0.0:
            return intrinsic
        sqrt_tte = math.sqrt(tte)
        vol_time = sigma * sqrt_tte
        if vol_time <= 0.0:
            return intrinsic
        d1 = (math.log(spot / strike) + 0.5 * sigma * sigma * tte) / vol_time
        d2 = d1 - vol_time
        cdf_d1 = 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))
        cdf_d2 = 0.5 * (1.0 + math.erf(d2 / math.sqrt(2.0)))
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
        return 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))

    def _build_shallow_delta_hedge_order(
        self,
        state: TradingState,
        result: dict,
    ) -> Optional[Order]:
        spot_quote = self._quote(state.order_depths.get(self.UNDERLYING))
        option_quote = self._quote(state.order_depths.get("VEV_5000"))
        if spot_quote is None or option_quote is None:
            return None

        _, _, spot_mid = spot_quote
        _, _, option_mid = option_quote
        sigma_context = self._build_itm_sigma_context(
            order_depths=state.order_depths,
            spot_mid=float(spot_mid),
        )
        if sigma_context is None:
            return None

        strike = 5000.0
        sigma = self._itm_bs_sigma_for_option(
            spot=float(spot_mid),
            strike=strike,
            option_price=float(option_mid),
            sigma_context=sigma_context,
        )
        if sigma is None or not math.isfinite(float(sigma)):
            return None
        delta = self._bs_call_delta(
            spot=float(spot_mid),
            strike=strike,
            tte=float(self._itm_bs_tte_years),
            sigma=float(sigma),
        )

        planned_option_position = int(state.position.get("VEV_5000", 0))
        for order in result.get("VEV_5000", []):
            planned_option_position += int(order.quantity)

        current_velv = int(state.position.get(self.UNDERLYING, 0))
        for order in result.get(self.UNDERLYING, []):
            current_velv += int(order.quantity)

        active_limit = min(int(self.SHALLOW_HEDGE_ACTIVE_LIMIT), int(self.POSITION_LIMITS[self.UNDERLYING]))
        target_velv = int(round(-float(self.SHALLOW_HEDGE_RATIO) * float(planned_option_position) * float(delta)))
        target_velv = int(self._clip(target_velv, -active_limit, active_limit))
        hedge_gap = target_velv - current_velv
        if abs(float(hedge_gap)) < float(self.SHALLOW_HEDGE_DEADBAND):
            return None

        hedge_depth = state.order_depths.get(self.UNDERLYING)
        if hedge_depth is None or not hedge_depth.buy_orders or not hedge_depth.sell_orders:
            return None

        best_bid = max(hedge_depth.buy_orders)
        best_ask = min(hedge_depth.sell_orders)
        if hedge_gap > 0:
            quantity = min(
                int(self.SHALLOW_HEDGE_ORDER_SIZE),
                int(hedge_gap),
                max(0, -int(hedge_depth.sell_orders.get(best_ask, 0))),
                int(self.POSITION_LIMITS[self.UNDERLYING]) - current_velv,
            )
            if quantity > 0:
                return Order(self.UNDERLYING, best_ask, quantity)
        else:
            quantity = min(
                int(self.SHALLOW_HEDGE_ORDER_SIZE),
                int(-hedge_gap),
                max(0, int(hedge_depth.buy_orders.get(best_bid, 0))),
                int(self.POSITION_LIMITS[self.UNDERLYING]) + current_velv,
            )
            if quantity > 0:
                return Order(self.UNDERLYING, best_bid, -quantity)

        return None
