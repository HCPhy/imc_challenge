from pathlib import Path
import math
import sys
from typing import List, Optional, Tuple


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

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
    ITM_BS_TTE_DAYS = ROUND3_TTE_BY_DAY[ROUND3_TRADING_DAY]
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

        # This book wants to carry a positive packet. When we're underweight,
        # nudge the fair upward so bids keep leaning into accumulation.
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
