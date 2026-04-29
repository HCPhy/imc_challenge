from __future__ import annotations

from UVVisorsProtocol import Trader as ProtocolTrader


class Trader(ProtocolTrader):
    RESIDUAL_ALLOW_SELL = True
