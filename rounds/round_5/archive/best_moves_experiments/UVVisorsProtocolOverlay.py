from __future__ import annotations

from UVVisorsProtocol import Trader as ProtocolTrader


class Trader(ProtocolTrader):
    FLATTEN_AT_REGIME_EDGE = False
    GATE_THIN_BY_REGIME = False
    LOW_ADVERSE_ABS_CHANGE = 999.0
    RESIDUAL_QUOTE_Z = 0.55
    RESIDUAL_ALLOW_SELL = False
