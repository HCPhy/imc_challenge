from pathlib import Path
import sys


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from inventory_erf_mm_base import BaseTrader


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
    ENABLE_VELV_LAYER = False
    ENABLE_ITM_LAYER = True
    ENABLE_4500_TV_LAYER = False
    ITM_PRODUCTS = ("VEV_4000",)

    ITM_FAIR_SPAN = 20
    ITM_QUOTE_WIDTH = 9.0
    ITM_ORDER_SIZE = 5
    ITM_ACTIVE_LIMIT = 60
    ITM_TARGET_SKEW = 0.04
    ITM_MAX_TARGET_SHIFT = 12.0
    ITM_TAKE_EDGE = 0.5
    ITM_TAKE_SIZE = 5
    ITM_TAKE_TARGET_GAP = 15
    ITM_TV_CENTER = 0.25
    ITM_TV_WIDTH = 0.80
    ITM_TV_TARGET_SCALE = 120
    ITM_TV_TAIL_ABS = 0.85
    ITM_NORMAL_MAX_STEP = 10
    ITM_TAIL_MAX_STEP = 20
    ITM_OVER_LIMIT_UNWIND_STEP = 15
    ITM_ENABLE_BS_DRIFT = False
    ITM_BS_TTE_DAYS = ROUND3_TTE_BY_DAY[ROUND3_TRADING_DAY]
    ITM_BS_DRIFT_ALPHA = 0.35
    ITM_BS_DRIFT_SCALE = 0.15
    ITM_BS_SPOT_MOVE_CLIP = 12.0
    ITM_BS_FAIR_DRIFT_CLIP = 8.0
