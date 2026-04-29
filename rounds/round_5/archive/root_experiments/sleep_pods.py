from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from oxygen_shakes import Trader as SimpleEwmTrader


class Trader(SimpleEwmTrader):
    PRODUCTS = (
        "SLEEP_POD_SUEDE",
        "SLEEP_POD_LAMB_WOOL",
        "SLEEP_POD_POLYESTER",
        "SLEEP_POD_NYLON",
        "SLEEP_POD_COTTON",
    )

    EWM_SPAN = 150
    EWM_WARMUP = 20
    TAKER_EDGE = 220.0
    TAKER_SIZE = 5
