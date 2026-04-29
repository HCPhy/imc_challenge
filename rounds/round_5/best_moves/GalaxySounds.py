from __future__ import annotations

from typing import Tuple

from UVVisors import Trader as UvStyleTrader


class Trader(UvStyleTrader):
    PRODUCTS: Tuple[str, ...] = (
        "GALAXY_SOUNDS_DARK_MATTER",
        "GALAXY_SOUNDS_BLACK_HOLES",
        "GALAXY_SOUNDS_PLANETARY_RINGS",
        "GALAXY_SOUNDS_SOLAR_WINDS",
        "GALAXY_SOUNDS_SOLAR_FLAMES",
    )

    PC_ENTRY_Z = 0.5
    PC_TARGET_SCALE = 2.0
    PC_ORDER_SIZE = 2
    PC_MAX_SPREAD = 12

    THIN_SPREAD_BUY = False
