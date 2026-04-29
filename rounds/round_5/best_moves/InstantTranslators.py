from __future__ import annotations

from portfolio_base import PortfolioEwmResidualTrader


class Trader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "TRANSLATOR_SPACE_GRAY",
        "TRANSLATOR_ASTRO_BLACK",
        "TRANSLATOR_ECLIPSE_CHARCOAL",
        "TRANSLATOR_GRAPHITE_MIST",
        "TRANSLATOR_VOID_BLUE",
    )

    EWM_SPAN = 100
    TAKER_EDGE = 40.0
    TAKER_SIZE = 2
    MAX_SPREAD = 5
    MICRO_SPREAD = 4
    MICRO_EDGE = 25.0
    MICRO_SIZE = 1
    MICRO_SIDE = "sell"
    HOLD_TICKS = 1000
    DAY_END_TIMESTAMP = 999_000
    RESIDUAL_ENTRY_Z = 1.25
    RESIDUAL_TARGET_SCALE = 2.0
    RESIDUAL_DEVIATION_LIMIT = 8.0
