from bot_hydro_erf_inventory import Trader as ErfTrader
from hydro_erf_smooth_mid_inventory_mm import SmoothMidTargetMixin


class Trader(SmoothMidTargetMixin, ErfTrader):
    pass
