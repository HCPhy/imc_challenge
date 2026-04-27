from pathlib import Path
import sys


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from rounds.round_3.archived.velv_6000_wing_spread import Trader as Wing6000Trader


class Trader(Wing6000Trader):
    LONG_SPREAD_LOW_PRODUCT = "VEV_5100"
    LONG_SPREAD_HIGH_PRODUCT = "VEV_6500"
    LONG_CALL_SPREAD_EDGE = 0.5
    ACTIVE_VOUCHER_LIMIT = 100
    SPREAD_ORDER_SIZE = 3
    RV_WINDOW_STEPS = 100.0
    RV_EMA_ALPHA = 2.0 / (RV_WINDOW_STEPS + 1.0)
    WING_IV_GAP_MIN = 0.05
    WING_RV_GAP_MIN = 0.05
    WING_SIGNAL_PRICE_MODE = "mid"
    WING_REQUIRE_POSITIVE_BID = False
    DELTA_HEDGE_PRODUCTS = ("VEV_5100", "VEV_6500")
