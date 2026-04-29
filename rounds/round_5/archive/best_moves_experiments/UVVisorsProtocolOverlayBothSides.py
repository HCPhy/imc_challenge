from __future__ import annotations

from UVVisorsProtocolOverlay import Trader as OverlayTrader


class Trader(OverlayTrader):
    RESIDUAL_ALLOW_SELL = True
