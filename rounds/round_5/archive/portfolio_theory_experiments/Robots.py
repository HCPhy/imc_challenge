from __future__ import annotations

from portfolio_base import PortfolioEwmResidualTrader


class Trader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "ROBOT_VACUUMING",
        "ROBOT_MOPPING",
        "ROBOT_DISHES",
        "ROBOT_LAUNDRY",
        "ROBOT_IRONING",
    )

    EWM_SPAN = 600
    TAKER_EDGE = 300.0
    TAKER_SIZE = 5
    RESIDUAL_ENTRY_Z = 1.25
    RESIDUAL_TARGET_SCALE = 2.0
    RESIDUAL_DEVIATION_LIMIT = 8.0
