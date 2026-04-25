from bot_hydro_erf_inventory import Trader as ErfTrader
from hydro_erf_z_inventory_mm import RollingZOverlayMixin


class Trader(RollingZOverlayMixin, ErfTrader):
    pass
