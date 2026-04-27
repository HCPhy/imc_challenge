from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from rounds.round_4.vev_5200_5500_et_rv import Trader as BaseTrader
class Trader(BaseTrader):
    pass
Trader.BUY_ENTRY_Z_BY_SYMBOL = {"VEV_5200": 3.0, "VEV_5300": float("inf"), "VEV_5400": float("inf"), "VEV_5500": float("inf")}
Trader.SELL_ENTRY_Z_BY_SYMBOL = {"VEV_5200": 1.0, "VEV_5300": 1.0, "VEV_5400": 1.5, "VEV_5500": 1.0}
Trader.ENTRY_COOLDOWN_BY_SYMBOL = {'VEV_5200': 10000, 'VEV_5300': 10000, 'VEV_5400': 10000, 'VEV_5500': 10000}
Trader.MAX_NET_TARGET_BY_SYMBOL = {"VEV_5200": int(120*2.0), "VEV_5300": int(80*2.0), "VEV_5400": int(120*2.0), "VEV_5500": int(100*2.0)}
Trader.BASE_PARCEL_SIZE_BY_SYMBOL = {"VEV_5200": max(1,int(round(10*2.0))), "VEV_5300": max(1,int(round(8*2.0))), "VEV_5400": max(1,int(round(10*2.0))), "VEV_5500": max(1,int(round(8*2.0)))}
Trader.MAX_PARCEL_SIZE_BY_SYMBOL = {"VEV_5200": max(1,int(round(40*2.0))), "VEV_5300": max(1,int(round(28*2.0))), "VEV_5400": max(1,int(round(36*2.0))), "VEV_5500": max(1,int(round(24*2.0)))}
Trader.SIZE_PER_Z_BY_SYMBOL = {"VEV_5200": 5.0*2.0, "VEV_5300": 4.0*2.0, "VEV_5400": 5.0*2.0, "VEV_5500": 4.0*2.0}
