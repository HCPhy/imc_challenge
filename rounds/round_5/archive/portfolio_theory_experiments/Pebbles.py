from __future__ import annotations

from portfolio_base import PortfolioEwmResidualTrader


class Trader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "PEBBLES_XS",
        "PEBBLES_S",
        "PEBBLES_M",
        "PEBBLES_L",
        "PEBBLES_XL",
    )

    EWM_SPAN = 600
    TAKER_EDGE = 200.0
    TAKER_SIZE = 2
    RESIDUAL_ENTRY_Z = 1.25
    RESIDUAL_TARGET_SCALE = 2.0
    RESIDUAL_DEVIATION_LIMIT = 8.0
