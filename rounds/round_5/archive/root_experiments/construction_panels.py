from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from oxygen_shakes import Trader as SimpleEwmTrader


class Trader(SimpleEwmTrader):
    PRODUCTS = (
        "PANEL_1X2",
        "PANEL_2X2",
        "PANEL_1X4",
        "PANEL_2X4",
        "PANEL_4X4",
    )

    EWM_SPAN = 50
    EWM_WARMUP = 20
    TAKER_EDGE = 80.0
    TAKER_SIZE = 5

    RESIDUAL_ENTRY_Z = 1.5
    RESIDUAL_TARGET_SCALE = 3.0
    RESIDUAL_DEVIATION_LIMIT = 6.0
