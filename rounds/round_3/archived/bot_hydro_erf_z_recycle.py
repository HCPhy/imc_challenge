from bot_hydro_erf_z_inventory import Trader as ErfZTrader
from hydro_erf_z_recycle_mm import RecycleBandMixin


class Trader(RecycleBandMixin, ErfZTrader):
    pass
