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

    # Extract IV from the core / ATM chain only (5000-5500), fit a PCHIP smile
    # in effective moneyness, and price the rest of the chain off that surface.
    BS_VOL_MODEL = "seg_core_pchip"

    # Focused overlay tuned from the segmented theory sweep:
    # long the 5100 call when the core smile says it is cheap.
    THEORY_SINGLE_PRODUCT = "VEV_5100"
    THEORY_SINGLE_EDGE = 1.0
    SINGLE_ORDER_SIZE = 13
    SINGLE_ACTIVE_LIMIT = 300
    HEDGE_DEADBAND = 12.0
    DELTA_HEDGE_PRODUCTS = ("VEV_5100",)

    LONG_5400_5500_EDGE = 999.0
    SHORT_5300_5400_EDGE = 999.0
    THEORY_BFLY_EDGE = 999.0
