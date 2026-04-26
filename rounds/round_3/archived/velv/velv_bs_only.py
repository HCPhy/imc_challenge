from pathlib import Path
import sys


CURRENT_DIR = Path(__file__).resolve().parent
ROOT = CURRENT_DIR.parents[1]
for path in (CURRENT_DIR, ROOT, ROOT / "schemas"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from velv_black_scholes_mm import Trader as BaseTrader


class Trader(BaseTrader):
    ENABLE_MM_LAYER = False
    ENABLE_BS_LAYER = True
    ENABLE_DELTA_HEDGE = True

    BS_VOL_MODEL = "past_pchip_bins"

    LONG_SPREAD_LOW_PRODUCT = "VEV_5100"
    LONG_SPREAD_HIGH_PRODUCT = "VEV_6000"
    LONG_5400_5500_EDGE = 1.0
    ACTIVE_VOUCHER_LIMIT = 300
    SPREAD_ORDER_SIZE = 5
    HEDGE_DEADBAND = 12.0
    DELTA_HEDGE_PRODUCTS = ("VEV_5100", "VEV_6000")

    SHORT_5300_5400_EDGE = 999.0
    THEORY_SINGLE_EDGE = 999.0
    THEORY_BFLY_EDGE = 999.0
