from __future__ import annotations

from portfolio_base import PortfolioEwmResidualTrader


class Trader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "SLEEP_POD_SUEDE",
        "SLEEP_POD_LAMB_WOOL",
        "SLEEP_POD_POLYESTER",
        "SLEEP_POD_NYLON",
        "SLEEP_POD_COTTON",
    )

    EWM_SPAN = 300
    TAKER_EDGE = 200.0
    TAKER_SIZE = 5
    RESIDUAL_ENTRY_Z = 1.25
    RESIDUAL_TARGET_SCALE = 2.0
    RESIDUAL_DEVIATION_LIMIT = 8.0
