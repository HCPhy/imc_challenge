from pathlib import Path
import math
import sys
from typing import List, Optional, Tuple


CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parents[1]
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datamodel import Order, OrderDepth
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
    ITM_BS_TTE_DAYS = ROUND3_TTE_BY_DAY[ROUND3_TRADING_DAY]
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
