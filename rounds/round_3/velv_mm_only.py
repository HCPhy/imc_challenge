from pathlib import Path
import sys


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from velv_black_scholes_mm import Trader as BaseTrader


class Trader(BaseTrader):
    ENABLE_MM_LAYER = True
    ENABLE_BS_LAYER = False
    ENABLE_DELTA_HEDGE = False
