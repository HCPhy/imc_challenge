from __future__ import annotations

from portfolio_base import PortfolioBasketTrader


class Trader(PortfolioBasketTrader):
    PRODUCTS = (
        "SNACKPACK_CHOCOLATE",
        "SNACKPACK_VANILLA",
        "SNACKPACK_PISTACHIO",
        "SNACKPACK_STRAWBERRY",
        "SNACKPACK_RASPBERRY",
    )

    CALIBRATION_STEPS = 250
    LOOKBACK = 250
    COMPONENT_UNIT_SCALE = 3
    WIDTH_MULT = 1.0
    PASSIVE_LOT_SIZE = 1
    MAX_BASKET_LOTS = 3
    RESIDUAL_HEDGE_THRESHOLD = 4
    EWM_SPAN = 300
    TAKER_EDGE = 60.0
    TAKER_SIZE = 2
    TAKER_REQUIRES_TIGHT_SPREAD = True
