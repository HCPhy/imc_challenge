from __future__ import annotations

from portfolio_base import PortfolioEwmResidualTrader


class Trader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "OXYGEN_SHAKE_MORNING_BREATH",
        "OXYGEN_SHAKE_EVENING_BREATH",
        "OXYGEN_SHAKE_MINT",
        "OXYGEN_SHAKE_CHOCOLATE",
        "OXYGEN_SHAKE_GARLIC",
    )

    EWM_SPAN = 300
    TAKER_EDGE = 200.0
    TAKER_SIZE = 5
    RESIDUAL_ENTRY_Z = 1.25
    RESIDUAL_TARGET_SCALE = 2.0
    RESIDUAL_DEVIATION_LIMIT = 8.0
