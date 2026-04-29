from __future__ import annotations

from MicrochipsPcaThinResidual import Trader as BaseTrader


class Trader(BaseTrader):
    ALLOW_SELL = False
