from __future__ import annotations

from portfolio_base import PortfolioEwmResidualTrader


class Trader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "PANEL_1X2",
        "PANEL_2X2",
        "PANEL_1X4",
        "PANEL_2X4",
        "PANEL_4X4",
    )

    EWM_SPAN = 50
    TAKER_EDGE = 80.0
    TAKER_SIZE = 2
    RESIDUAL_ENTRY_Z = 1.5
    RESIDUAL_TARGET_SCALE = 3.0
    RESIDUAL_DEVIATION_LIMIT = 6.0
