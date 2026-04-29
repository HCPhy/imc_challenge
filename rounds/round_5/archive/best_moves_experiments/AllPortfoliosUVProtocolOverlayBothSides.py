from __future__ import annotations

from typing import Dict, List

from datamodel import Order, TradingState
from portfolio_base import POSITION_LIMITS

from ConstructionPanels import Trader as ConstructionPanelsTrader
from GalaxySounds import Trader as GalaxySoundsTrader
from InstantTranslators import Trader as InstantTranslatorsTrader
from Microchips import Trader as MicrochipsTrader
from OxygenShakes import Trader as OxygenShakesTrader
from Pebbles import Trader as PebblesTrader
from Robots import Trader as RobotsTrader
from SleepPods import Trader as SleepPodsTrader
from Snackpacks import Trader as SnackpacksTrader
from UVVisorsProtocolOverlayBothSides import Trader as UVVisorsTrader


class Trader:
    POSITION_LIMITS = POSITION_LIMITS

    def __init__(self):
        self.children = (
            GalaxySoundsTrader(),
            SleepPodsTrader(),
            MicrochipsTrader(),
            PebblesTrader(),
            RobotsTrader(),
            UVVisorsTrader(),
            InstantTranslatorsTrader(),
            ConstructionPanelsTrader(),
            OxygenShakesTrader(),
            SnackpacksTrader(),
        )

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}
        conversions = 0

        for child in self.children:
            child_result, child_conversions, _ = child.run(state)
            conversions += int(child_conversions or 0)
            for product, orders in child_result.items():
                if orders:
                    result.setdefault(product, []).extend(orders)

        return result, conversions, ""
