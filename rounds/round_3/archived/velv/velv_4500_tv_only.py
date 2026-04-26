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
