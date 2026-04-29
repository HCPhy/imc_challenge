from __future__ import annotations

from MicrochipsPcaEwmThinBoth import Trader as BaseTrader


class Trader(BaseTrader):
    THIN_ALLOW_BUY = False
