from pathlib import Path
import sys


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from velv_4000_mm import Trader as BaseTrader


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
    ITM_ENABLE_BS_DRIFT = True
    ITM_BS_TTE_DAYS = ROUND3_TTE_BY_DAY[ROUND3_TRADING_DAY]
    ITM_BS_DRIFT_ALPHA = 0.35
    ITM_BS_DRIFT_SCALE = 0.03
    ITM_BS_FAIR_DRIFT_CLIP = 0.25
    ITM_BS_SPOT_MOVE_CLIP = 12.0
