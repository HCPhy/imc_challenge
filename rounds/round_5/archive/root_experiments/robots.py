from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from oxygen_shakes import Trader as SimpleEwmTrader


class Trader(SimpleEwmTrader):
    PRODUCTS = (
        "ROBOT_VACUUMING",
        "ROBOT_MOPPING",
        "ROBOT_DISHES",
        "ROBOT_LAUNDRY",
        "ROBOT_IRONING",
    )

    EWM_SPAN = 200
    EWM_WARMUP = 20
    TAKER_EDGE = 200.0
    TAKER_SIZE = 5
