from pathlib import Path
import sys


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from velv_inventory_erf_mm import Trader as BaseTrader


class Trader(BaseTrader):
    ENABLE_VELV_LAYER = False
    ENABLE_ITM_LAYER = False
    ENABLE_4500_TV_LAYER = True

    TV4500_ACTIVE_LIMIT = 100
    TV4500_ORDER_SIZE = 3
    TV4500_BUY_EDGE = 0.5
    TV4500_SELL_EDGE = 0.5
    TV4500_POSITION_SKEW = 0.0
    TV4500_UNWIND_SIZE = 0
    TV4500_UNWIND_EDGE = 0.0
