from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from oxygen_shakes import Trader as SimpleEwmTrader


class Trader(SimpleEwmTrader):
    PRODUCTS = (
        "PEBBLES_XS",
        "PEBBLES_S",
        "PEBBLES_M",
        "PEBBLES_L",
        "PEBBLES_XL",
    )

    EWM_SPAN = 600
    EWM_WARMUP = 20
    TAKER_EDGE = 200.0
    TAKER_SIZE = 2
