from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from translator_tight_ewm import Trader as TranslatorTightEwmTrader


class Trader(TranslatorTightEwmTrader):
    TIGHT_SPREAD = 5
    MICRO_SPREAD = 4
    MICRO_EDGE = 25.0
    MICRO_SIZE = 1
    MICRO_SIDE = "sell"
