"""
Round 4 submission bot combining:

1. HYDROGEL_PACK rank-2 SVD(A) signal + ERF MM
2. VELVETFRUIT_EXTRACT rank-1 SVD(A) signal + tail-only ERF MM
3. VEV_4000 final rank-2 SVD(A) signal + tick MM
4. VEV_5200 / VEV_5300 / VEV_5400 / VEV_5500 e_t options RV sleeve

This file is self-contained for submission use.
"""
from bisect import bisect_right
import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
    ROUND4_SUBMISSION_TTE_DAYS = 1.0

    POSITION_LIMITS = {
        "HYDROGEL_PACK": 200,
        "VELVETFRUIT_EXTRACT": 200,
        "VEV_4000": 300,
        "VEV_4500": 300,
        "VEV_5000": 300,
        "VEV_5100": 300,
        "VEV_5200": 300,
        "VEV_5300": 300,
        "VEV_5400": 300,
        "VEV_5500": 300,
        "VEV_6000": 300,
        "VEV_6500": 300,
    }

    # ---- HYDRO combined bot ----
    HYDRO_SYMBOL = "HYDROGEL_PACK"
    HYDRO_SIGNAL_BUDGET_FRACTION: float = 0.05
    HYDRO_SIGNAL_SCALE: float = 0.75
    HYDRO_SCORE_THRESHOLD: float = 0.0
    HYDRO_ENTRY_ABS_SIGNAL: float = 0.0
    HYDRO_SIGNAL_PER_LOT: float = 13.0
    HYDRO_SIZE_POWER: float = 0.9
    HYDRO_MIN_ACTIVE_SIZE: int = 7
    HYDRO_SIGNAL_MAX_ORDER_SIZE: int = 60

    HYDRO_BIN_EDGES: Tuple[float, ...] = (
        9890.0,
        9906.3333,
        9922.6667,
        9939.0,
        9955.3333,
        9971.6667,
        9988.0,
        10004.3333,
        10020.6667,
        10037.0,
        10053.3333,
        10069.6667,
        10086.0,
    )
    HYDRO_BUY_ALPHA: Dict[str, Tuple[float, ...]] = {
        "Mark 01": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "Mark 14": (61.3329, 47.6360, 33.8258, 25.8069, 27.9068, 12.1193, 10.5952, -5.6130, -6.4576, -30.1762, -26.8498, 0.0),
        "Mark 22": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "Mark 38": (0.0, 38.7500, 36.8928, 13.9500, 5.6087, 12.7417, -5.2422, -6.6970, -18.4875, -24.2300, -37.2222, -44.5000),
        "Mark 49": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "Mark 55": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "Mark 67": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    }
    HYDRO_SELL_ALPHA: Dict[str, Tuple[float, ...]] = {
        "Mark 01": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "Mark 14": (0.0, -38.7497, -37.5766, -13.9499, -6.0146, -12.7416, 5.2422, 7.4138, 18.9745, 24.2298, 37.2219, 44.4997),
        "Mark 22": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0940, 0.0, 0.0, 0.0, 0.0),
        "Mark 38": (-61.3333, -47.6363, -33.8261, -25.8071, -28.3556, -10.8478, -10.7430, 5.3201, 6.9098, 30.1764, 27.4091, 0.0),
        "Mark 49": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "Mark 55": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "Mark 67": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    }

    HYDR_FAIR_SPAN = 15
    HYDR_QUOTE_WIDTH = 7.0
    HYDR_ORDER_SIZE = 10
    HYDR_TARGET_SKEW = 0.03
    HYDR_MAX_TARGET_SHIFT = 12.0
    HYDR_ERF_CENTER = 9997.0
    HYDR_ERF_WIDTH = 32.0
    HYDR_ERF_TARGET_SCALE = 400
    HYDR_ERF_TAIL_ABS = 0.95
    HYDR_TAKE_LOW_PRICE = 9948.0
    HYDR_TAKE_HIGH_PRICE = 10018.0
    HYDR_TAKE_EDGE = 0.0
    HYDR_TAKE_SIZE = 10
    HYDR_TAKE_TARGET_GAP = 20
    HYDR_NORMAL_MAX_STEP = 40
    HYDR_TAIL_MAX_STEP = 80
    HYDR_OVER_LIMIT_UNWIND_STEP = 40
    HYDR_TAIL_TAKE_SIZE = 30

    # ---- VELV rank-1 SVD(A) signal + tail-MM bot ----
    VELV_SYMBOL = "VELVETFRUIT_EXTRACT"
    VELV_SIGNAL_SCALE: float = 0.8
    VELV_SCORE_THRESHOLD: float = 0.0
    VELV_ENTRY_ABS_SIGNAL: float = 20.0
    VELV_SIGNAL_PER_LOT: float = 0.5
    VELV_SIZE_POWER: float = 1.0
    VELV_MIN_ACTIVE_SIZE: int = 2
    VELV_MAX_ORDER_SIZE: int = 100
    VELV_TAIL_MM_PRICE_TRIGGER: float = 25.0
    VELV_TAIL_MM_POSITION_TRIGGER: int = 0
    VELV_TAIL_MM_REQUIRE_BOTH: bool = True
    VELV_TAIL_MM_ACTIVE_LIMIT: int = 180

    VELV_FAIR_SPAN = 12
    VELV_QUOTE_WIDTH = 2.5
    VELV_ORDER_SIZE = 10
    VELV_TARGET_SKEW = 0.03
    VELV_MAX_TARGET_SHIFT = 10.0
    VELV_TAKE_EDGE = 0.5
    VELV_TAKE_SIZE = 10
    VELV_TAKE_TARGET_GAP = 20
    VELV_ERF_CENTER = 5256.0
    VELV_ERF_WIDTH = 36.0
    VELV_ERF_TARGET_SCALE = 140
    VELV_ERF_TAIL_ABS = 0.95
    VELV_NORMAL_MAX_STEP = 20
    VELV_TAIL_MAX_STEP = 40
    VELV_OVER_LIMIT_UNWIND_STEP = 30

    VELV_BIN_EDGES: Tuple[float, ...] = (
        5190.0,
        5198.8333,
        5207.6667,
        5216.5,
        5225.3333,
        5234.1667,
        5243.0,
        5251.8333,
        5260.6667,
        5269.5,
        5278.3333,
        5287.1667,
        5296.0,
    )
    VELV_BUY_ALPHA: Dict[str, Tuple[float, ...]] = {
        "Mark 01": (14.7888, 0.0, 13.0032, 11.1912, 9.5921, 5.2584, 0.0930, -3.2926, -9.9300, -18.1913, -22.8291, 0.0),
        "Mark 14": (15.2982, 13.8426, 15.5320, 9.7113, 7.8070, 4.9501, 0.0844, -2.9497, -11.2524, -20.2490, -16.6986, 0.0),
        "Mark 22": (0.0, 0.0, 0.0, 10.6503, 10.6785, 5.4716, 0.0, -3.1744, 0.0, 0.0, 0.0, 0.0),
        "Mark 38": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "Mark 49": (0.0, 0.0, 0.0, 0.0, 0.0, 4.3097, 0.0662, 0.0, -5.1955, 0.0, 0.0, 0.0),
        "Mark 55": (0.0, 15.3579, 19.1525, 13.5217, 10.2001, 5.5166, 0.0992, -2.9765, -9.5883, -14.6679, -17.3300, -15.1439),
        "Mark 67": (0.0, 0.0, 7.1398, 8.8583, 4.3083, 2.5384, 0.0390, -1.3413, -4.7219, -6.9293, -8.2912, 0.0),
    }
    VELV_SELL_ALPHA: Dict[str, Tuple[float, ...]] = {
        "Mark 01": (0.0, -19.0786, -21.2793, -14.7893, -10.4049, -5.7510, -0.2349, 3.0663, 10.1409, 14.5455, 16.7303, 0.0),
        "Mark 14": (0.0, -17.0917, -16.2571, -12.8535, -8.7882, -4.8193, -0.2168, 2.8248, 8.9013, 13.9020, 16.1888, 6.8191),
        "Mark 22": (0.0, 0.0, -7.4500, -11.1853, -5.8655, -3.2334, -0.1314, 1.9661, 6.1494, 9.3938, 8.3694, 0.0),
        "Mark 38": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "Mark 49": (0.0, 0.0, 0.0, -4.9948, -2.5165, -1.7129, -0.0639, 0.8110, 3.1709, 5.3061, 0.0, 0.0),
        "Mark 55": (-16.7480, -20.4820, -14.9552, -11.1117, -8.4439, -5.0612, -0.2177, 3.2566, 11.1210, 20.1594, 18.6389, 0.0),
        "Mark 67": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    }

    # ---- VEV options e_t RV sleeve ----
    VEV_OPTION_UNDERLYING = "VELVETFRUIT_EXTRACT"
    VEV_OPTION_CORE_PRODUCTS: Tuple[str, ...] = (
        "VEV_5000",
        "VEV_5100",
        "VEV_5200",
        "VEV_5300",
        "VEV_5400",
        "VEV_5500",
    )
    VEV_OPTION_TRADE_PRODUCTS: Tuple[str, ...] = (
        "VEV_5200",
        "VEV_5300",
        "VEV_5400",
        "VEV_5500",
    )
    VEV_OPTION_STRIKES = {
        "VEV_5000": 5000.0,
        "VEV_5100": 5100.0,
        "VEV_5200": 5200.0,
        "VEV_5300": 5300.0,
        "VEV_5400": 5400.0,
        "VEV_5500": 5500.0,
    }
    VEV_OPTION_TTE_DAYS = ROUND4_SUBMISSION_TTE_DAYS
    VEV_OPTION_IV_MIN_SIGMA = 0.12
    VEV_OPTION_IV_MAX_SIGMA = 5.0
    VEV_OPTION_MIN_TIME_VALUE = 2.0
    VEV_OPTION_MAX_CORE_SPREAD = 6.0
    VEV_OPTION_MAX_TRADE_SPREAD = 4.0
    VEV_OPTION_MIN_OTHER_POINTS = 4
    VEV_OPTION_PRICE_TOL = 1e-6
    VEV_OPTION_DAY_END_TS = 999_900

    VEV_OPTION_ET_CENTER_BY_SYMBOL = {
        "VEV_5200": 0.009995667040138448,
        "VEV_5300": 0.018535719692580287,
        "VEV_5400": -0.019180030850545753,
        "VEV_5500": 0.03227018521663869,
    }
    VEV_OPTION_ET_SCALE_BY_SYMBOL = {
        "VEV_5200": 0.004752949487405063,
        "VEV_5300": 0.005997074336446769,
        "VEV_5400": 0.0035335206587371027,
        "VEV_5500": 0.004229270074765705,
    }
    VEV_OPTION_BUY_ENTRY_Z_BY_SYMBOL = {
        "VEV_5200": 3.0,
        "VEV_5300": math.inf,
        "VEV_5400": math.inf,
        "VEV_5500": math.inf,
    }
    VEV_OPTION_SELL_ENTRY_Z_BY_SYMBOL = {
        "VEV_5200": 1.0,
        "VEV_5300": 1.0,
        "VEV_5400": 1.5,
        "VEV_5500": 1.0,
    }
    VEV_OPTION_HOLD_TICKS_BY_SYMBOL = {
        "VEV_5200": 300_000,
        "VEV_5300": 600_000,
        "VEV_5400": 300_000,
        "VEV_5500": 600_000,
    }
    VEV_OPTION_ENTRY_COOLDOWN_BY_SYMBOL = {
        "VEV_5200": 0,
        "VEV_5300": 0,
        "VEV_5400": 0,
        "VEV_5500": 0,
    }
    VEV_OPTION_MAX_NET_TARGET_BY_SYMBOL = {
        "VEV_5200": 480,
        "VEV_5300": 320,
        "VEV_5400": 480,
        "VEV_5500": 400,
    }
    VEV_OPTION_BASE_PARCEL_SIZE_BY_SYMBOL = {
        "VEV_5200": 40,
        "VEV_5300": 32,
        "VEV_5400": 40,
        "VEV_5500": 32,
    }
    VEV_OPTION_SIZE_PER_Z_BY_SYMBOL = {
        "VEV_5200": 20.0,
        "VEV_5300": 16.0,
        "VEV_5400": 20.0,
        "VEV_5500": 16.0,
    }
    VEV_OPTION_MAX_PARCEL_SIZE_BY_SYMBOL = {
        "VEV_5200": 160,
        "VEV_5300": 112,
        "VEV_5400": 144,
        "VEV_5500": 96,
    }

    # ---- VEV_4000 rank-2 SVD(A) signal + tick MM ----
    UNDERLYING = "VELVETFRUIT_EXTRACT"
    VEV4000_SYMBOL = "VEV_4000"
    VEV4000_STRIKE = 4000
    VEV4000_SIGNAL_BUDGET_FRACTION: float = 0.45
    VEV4000_SIGNAL_SCALE: float = 2.2
    VEV4000_SCORE_THRESHOLD: float = 0.0
    VEV4000_ENTRY_ABS_SIGNAL: float = 10.0
    VEV4000_SIGNAL_PER_LOT: float = 8.0
    VEV4000_SIZE_POWER: float = 1.2
    VEV4000_MIN_ACTIVE_SIZE: int = 1
    VEV4000_SIGNAL_MAX_ORDER_SIZE: int = 40
    VEV4000_FAIR_SPAN: int = 41
    VEV4000_EDGE_THRESHOLD: float = 0.5
    VEV4000_ANOMALY_ORDER_SIZE: int = 10
    VEV4000_ANOMALY_CAP: int = 0

    VEV4000_BIN_EDGES: Tuple[float, ...] = (
        1182.0,
        1192.6667,
        1203.3333,
        1214.0,
        1224.6667,
        1235.3333,
        1246.0,
        1256.6667,
        1267.3333,
        1278.0,
        1288.6667,
        1299.3333,
        1310.0,
    )
    VEV4000_BUY_ALPHA: Dict[str, Tuple[float, ...]] = {
        "Mark 01": (0.0,) * 12,
        "Mark 14": (0.0, 26.2857, 24.5, 15.2917, 15.18, 6.2544, 3.9314, -2.6538, 0.0, 0.0, 0.0, 0.0),
        "Mark 22": (0.0,) * 12,
        "Mark 38": (0.0, 0.0, 0.0, 3.4375, 1.5769, -2.6, -5.7727, -12.25, -21.2333, -27.5526, -23.3, 0.0),
        "Mark 49": (0.0,) * 12,
        "Mark 55": (0.0,) * 12,
        "Mark 67": (0.0,) * 12,
    }
    VEV4000_SELL_ALPHA: Dict[str, Tuple[float, ...]] = {
        "Mark 01": (0.0,) * 12,
        "Mark 14": (0.0, 0.0, 0.0, -3.4375, -1.0, 2.4138, 5.7727, 12.25, 21.2333, 27.5526, 23.3, 0.0),
        "Mark 22": (0.0,) * 12,
        "Mark 38": (0.0, -26.2857, -24.5, -15.2917, -14.6471, -6.2544, -3.9314, 2.6538, 0.0, 0.0, 0.0, 0.0),
        "Mark 49": (0.0,) * 12,
        "Mark 55": (0.0,) * 12,
        "Mark 67": (0.0,) * 12,
    }

    TICK_MM_TV_FAIR_SPAN = 30
    TICK_MM_TV_UPDATE_MIN = -1.0
    TICK_MM_TV_UPDATE_MAX = 3.0
    TICK_MM_BID_TICKS = 7.0
    TICK_MM_ASK_TICKS = 7.0
    TICK_MM_ORDER_SIZE = 5
    TICK_MM_TAKE_SIZE = 5
    TICK_MM_ACTIVE_LIMIT = 60
    TICK_MM_INVENTORY_SKEW = 0.02
    TICK_MM_MAX_SKEW = 8.0
    TICK_MM_TAKE_EDGE = 0.5

    # Preserve the current VEV_4000 bot's BS drift settings.
    ITM_BS_TTE_DAYS = ROUND4_SUBMISSION_TTE_DAYS
    ITM_BS_TICKS_PER_DAY = 10000.0
    ITM_BS_DRIFT_ALPHA = 0.35
    ITM_BS_DRIFT_SCALE = 0.10
    ITM_BS_SPOT_MOVE_CLIP = 12.0
    ITM_BS_FAIR_DRIFT_CLIP = 0.25
    ITM_BS_MIN_SIGMA = 0.12
    ITM_BS_MAX_SIGMA = 5.0

    # ---- VEV_6000 / VEV_6500 mirror bot ----
    VEV6K_SYMBOLS: Tuple[str, ...] = ("VEV_6000", "VEV_6500")
    VEV6K_LONG_TRADER = "Mark 01"
    VEV6K_SHORT_TRADER = "Mark 22"
    VEV6K_LONG_COEF: float = 0.4
    VEV6K_SHORT_COEF: float = 0.4

    def __init__(self):
        self._hydr_alpha = 2.0 / (float(self.HYDR_FAIR_SPAN) + 1.0)
        self._velv_alpha = 2.0 / (float(self.VELV_FAIR_SPAN) + 1.0)
        self._tick_tv_alpha = 2.0 / (float(self.TICK_MM_TV_FAIR_SPAN) + 1.0)
        self._vev4000_anomaly_alpha = 2.0 / (float(self.VEV4000_FAIR_SPAN) + 1.0)

        self._vev_option_tte_years = max(float(self.VEV_OPTION_TTE_DAYS) / 365.0, 1e-9)
        self._vev_option_sqrt_tte = math.sqrt(self._vev_option_tte_years)
        self._itm_bs_tte_years = max(float(self.ITM_BS_TTE_DAYS) / 365.0, 1e-9)
        self._itm_bs_sqrt_tte = math.sqrt(self._itm_bs_tte_years)
        ticks_per_day = max(1.0, float(self.ITM_BS_TICKS_PER_DAY))
        self._itm_bs_dt_years = 1.0 / (365.0 * ticks_per_day)
        self._itm_bs_iv_iterations = 28
        self._itm_bs_iv_high_cap = 10.0
        self._inv_sqrt_two = 1.0 / math.sqrt(2.0)
        self._inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {}

        hydro_orders = self._run_hydro(state, trader_data)
        if hydro_orders:
            result[self.HYDRO_SYMBOL] = hydro_orders

        velv_orders = self._run_velv(state, trader_data)
        if velv_orders:
            result[self.VELV_SYMBOL] = velv_orders

        vev4000_orders = self._run_vev4000(state, trader_data)
        if vev4000_orders:
            result[self.VEV4000_SYMBOL] = vev4000_orders

        vev_option_orders = self._run_vev_options(state, trader_data)
        for symbol, orders in vev_option_orders.items():
            if orders:
                result[symbol] = orders

        return result, 0, self._write_trader_data(trader_data)

    # ---- HYDRO ----
    def _run_hydro(self, state: TradingState, trader_data: Dict[str, float]) -> List[Order]:
        signal_pos = int(round(trader_data.get("hydr_signal_pos", 0.0)))
        full_limit = int(self.POSITION_LIMITS[self.HYDRO_SYMBOL])
        signal_share = self._clip(float(self.HYDRO_SIGNAL_BUDGET_FRACTION), 0.0, 1.0)
        signal_limit = int(round(signal_share * full_limit))
        mm_limit = full_limit - signal_limit

        tape = state.market_trades.get(self.HYDRO_SYMBOL, [])
        signal_orders, signal_pos = self._hydro_signal_orders(
            tape=tape,
            signal_pos=signal_pos,
            signal_limit=signal_limit,
        )

        mm_orders: List[Order] = []
        order_depth = state.order_depths.get(self.HYDRO_SYMBOL)
        if order_depth is not None and mm_limit > 0:
            full_pos = int(state.position.get(self.HYDRO_SYMBOL, 0))
            mm_pos = full_pos - signal_pos
            mm_orders, fair = self._trade_hydro_mm(
                order_depth=order_depth,
                position=mm_pos,
                previous_fair=trader_data.get("hydr_fair"),
                limit=mm_limit,
            )
            if fair is not None:
                trader_data["hydr_fair"] = fair

        trader_data["hydr_signal_pos"] = float(signal_pos)
        return signal_orders + mm_orders

    # ---- VELV ----
    def _run_velv(self, state: TradingState, trader_data: Dict[str, float]) -> List[Order]:
        position = int(state.position.get(self.VELV_SYMBOL, 0))
        limit = int(self.POSITION_LIMITS[self.VELV_SYMBOL])
        tape = state.market_trades.get(self.VELV_SYMBOL, [])
        signal_orders, signal_delta = self._velv_signal_orders(
            tape=tape,
            position=position,
            limit=limit,
        )

        mm_orders: List[Order] = []
        quote = self._quote(state.order_depths.get(self.VELV_SYMBOL))
        if quote is not None:
            _, _, mid = quote
            activation_position = position + signal_delta
            if self._velv_tail_mm_should_activate(mid=float(mid), position=activation_position):
                mm_orders, signal_fair = self._trade_velv_mm(
                    order_depth=state.order_depths[self.VELV_SYMBOL],
                    position=activation_position,
                    previous_signal_fair=trader_data.get("velv_fair"),
                    signal_value=float(mid),
                    limit=int(self.VELV_TAIL_MM_ACTIVE_LIMIT),
                )
                if signal_fair is not None:
                    trader_data["velv_fair"] = float(signal_fair)

        return self._clip_orders_to_limit(
            symbol=self.VELV_SYMBOL,
            position=position,
            limit=limit,
            orders=signal_orders + mm_orders,
        )

    def _velv_signal_orders(
        self,
        tape,
        position: int,
        limit: int,
    ) -> Tuple[List[Order], int]:
        signal, ref_price = self._velv_svd_signal(tape)
        signed_size = self._velv_size_from_signal(float(self.VELV_SIGNAL_SCALE) * float(signal))

        if signed_size == 0 or ref_price <= 0.0:
            return [], 0

        price = int(round(ref_price))
        if signed_size > 0:
            quantity = min(signed_size, limit - position)
            if quantity > 0:
                return [Order(self.VELV_SYMBOL, price, quantity)], quantity
        else:
            quantity = min(-signed_size, limit + position)
            if quantity > 0:
                return [Order(self.VELV_SYMBOL, price, -quantity)], -quantity
        return [], 0

    def _velv_svd_signal(self, tape) -> Tuple[float, float]:
        net = 0.0
        notional = 0.0
        gross = 0.0

        for trade in tape:
            quantity = int(trade.quantity)
            price = float(trade.price)
            bin_index = self._velv_price_bin_index(price)
            if bin_index is None:
                continue

            buyer_alpha = self._velv_alpha_value(self.VELV_BUY_ALPHA, str(trade.buyer), bin_index)
            seller_alpha = self._velv_alpha_value(self.VELV_SELL_ALPHA, str(trade.seller), bin_index)
            score = buyer_alpha - seller_alpha
            if abs(score) < float(self.VELV_SCORE_THRESHOLD):
                continue

            contrib = float(quantity) * float(score)
            net += contrib
            notional += abs(contrib) * price
            gross += abs(contrib)

        ref_price = notional / gross if gross else 0.0
        return net, ref_price

    def _velv_price_bin_index(self, price: float):
        if price < float(self.VELV_BIN_EDGES[0]) or price > float(self.VELV_BIN_EDGES[-1]):
            return None
        idx = bisect_right(self.VELV_BIN_EDGES, float(price)) - 1
        return max(0, min(len(self.VELV_BIN_EDGES) - 2, idx))

    def _velv_alpha_value(self, alpha_map: Dict[str, Tuple[float, ...]], trader: str, bin_index: int) -> float:
        values = alpha_map.get(trader)
        if values is None:
            return 0.0
        return float(values[bin_index])

    def _velv_size_from_signal(self, signal: float) -> int:
        abs_signal = abs(float(signal))
        if abs_signal <= float(self.VELV_ENTRY_ABS_SIGNAL):
            return 0

        base_units = (abs_signal - float(self.VELV_ENTRY_ABS_SIGNAL)) / max(float(self.VELV_SIGNAL_PER_LOT), 1e-9)
        raw_size = math.ceil(base_units ** float(self.VELV_SIZE_POWER))
        raw_size = max(int(self.VELV_MIN_ACTIVE_SIZE), raw_size)
        raw_size = min(int(self.VELV_MAX_ORDER_SIZE), raw_size)

        if signal > 0.0:
            return raw_size
        if signal < 0.0:
            return -raw_size
        return 0

    def _velv_tail_mm_should_activate(self, mid: float, position: int) -> bool:
        price_tail = abs(float(mid) - float(self.VELV_ERF_CENTER)) >= float(self.VELV_TAIL_MM_PRICE_TRIGGER)
        position_tail = abs(int(position)) >= int(self.VELV_TAIL_MM_POSITION_TRIGGER)
        if bool(self.VELV_TAIL_MM_REQUIRE_BOTH):
            return price_tail and position_tail
        return price_tail or position_tail

    def _trade_velv_mm(
        self,
        order_depth: OrderDepth,
        position: int,
        previous_signal_fair: Optional[float],
        signal_value: float,
        limit: int,
    ) -> Tuple[List[Order], Optional[float]]:
        if limit <= 0:
            return [], previous_signal_fair

        return self._trade_erf_mm(
            product=self.VELV_SYMBOL,
            order_depth=order_depth,
            position=position,
            previous_signal_fair=previous_signal_fair,
            signal_value=signal_value,
            quote_offset=0.0,
            fair_adjustment=0.0,
            alpha=self._velv_alpha,
            active_limit=int(limit),
            quote_width=float(self.VELV_QUOTE_WIDTH),
            order_size=int(self.VELV_ORDER_SIZE),
            target_skew=float(self.VELV_TARGET_SKEW),
            max_target_shift=float(self.VELV_MAX_TARGET_SHIFT),
            take_edge=float(self.VELV_TAKE_EDGE),
            take_size=int(self.VELV_TAKE_SIZE),
            take_gap=int(self.VELV_TAKE_TARGET_GAP),
            erf_center=float(self.VELV_ERF_CENTER),
            erf_width=float(self.VELV_ERF_WIDTH),
            erf_target_scale=int(self.VELV_ERF_TARGET_SCALE),
            erf_tail_abs=float(self.VELV_ERF_TAIL_ABS),
            normal_max_step=int(self.VELV_NORMAL_MAX_STEP),
            tail_max_step=int(self.VELV_TAIL_MAX_STEP),
            over_limit_unwind_step=int(self.VELV_OVER_LIMIT_UNWIND_STEP),
        )

    def _hydro_signal_orders(
        self,
        tape,
        signal_pos: int,
        signal_limit: int,
    ) -> Tuple[List[Order], int]:
        if signal_limit <= 0:
            return [], signal_pos

        signal, ref_price = self._hydro_svd_signal(tape)
        signed_size = self._hydro_size_from_signal(float(self.HYDRO_SIGNAL_SCALE) * float(signal))
        if signed_size == 0 or ref_price <= 0.0:
            return [], signal_pos

        price = int(round(ref_price))
        if signed_size > 0:
            quantity = min(signed_size, signal_limit - signal_pos)
            if quantity > 0:
                return [Order(self.HYDRO_SYMBOL, price, quantity)], signal_pos + quantity
        else:
            quantity = min(-signed_size, signal_limit + signal_pos)
            if quantity > 0:
                return [Order(self.HYDRO_SYMBOL, price, -quantity)], signal_pos - quantity
        return [], signal_pos

    def _hydro_svd_signal(self, tape) -> Tuple[float, float]:
        net = 0.0
        notional = 0.0
        gross = 0.0

        for trade in tape:
            quantity = int(trade.quantity)
            price = float(trade.price)
            bin_index = self._hydro_price_bin_index(price)
            if bin_index is None:
                continue

            buyer_alpha = self._hydro_alpha_value(self.HYDRO_BUY_ALPHA, str(trade.buyer), bin_index)
            seller_alpha = self._hydro_alpha_value(self.HYDRO_SELL_ALPHA, str(trade.seller), bin_index)
            score = buyer_alpha - seller_alpha
            if abs(score) < float(self.HYDRO_SCORE_THRESHOLD):
                continue

            contrib = float(quantity) * float(score)
            if contrib == 0.0:
                continue

            net += contrib
            notional += abs(contrib) * price
            gross += abs(contrib)

        ref_price = notional / gross if gross else 0.0
        return net, ref_price

    def _hydro_price_bin_index(self, price: float):
        if price < float(self.HYDRO_BIN_EDGES[0]) or price > float(self.HYDRO_BIN_EDGES[-1]):
            return None
        idx = bisect_right(self.HYDRO_BIN_EDGES, float(price)) - 1
        return max(0, min(len(self.HYDRO_BIN_EDGES) - 2, idx))

    def _hydro_alpha_value(self, alpha_map: Dict[str, Tuple[float, ...]], trader: str, bin_index: int) -> float:
        values = alpha_map.get(trader)
        if values is None:
            return 0.0
        return float(values[bin_index])

    def _hydro_size_from_signal(self, signal: float) -> int:
        abs_signal = abs(float(signal))
        if abs_signal <= float(self.HYDRO_ENTRY_ABS_SIGNAL):
            return 0

        base_units = (abs_signal - float(self.HYDRO_ENTRY_ABS_SIGNAL)) / max(float(self.HYDRO_SIGNAL_PER_LOT), 1e-9)
        raw_size = math.ceil(base_units ** float(self.HYDRO_SIZE_POWER))
        raw_size = max(int(self.HYDRO_MIN_ACTIVE_SIZE), raw_size)
        raw_size = min(int(self.HYDRO_SIGNAL_MAX_ORDER_SIZE), raw_size)

        if signal > 0.0:
            return raw_size
        if signal < 0.0:
            return -raw_size
        return 0

    def _trade_hydro_mm(
        self,
        order_depth: OrderDepth,
        position: int,
        previous_fair: Optional[float],
        limit: int,
    ) -> Tuple[List[Order], Optional[float]]:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return [], previous_fair

        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        bid_volume = max(0, int(order_depth.buy_orders[best_bid]))
        ask_volume = max(0, -int(order_depth.sell_orders[best_ask]))
        mid = 0.5 * (best_bid + best_ask)

        if previous_fair is None:
            fair = mid
        else:
            fair = self._hydr_alpha * mid + (1.0 - self._hydr_alpha) * float(previous_fair)

        is_tail = self._is_hydr_tail(mid)
        full_limit = int(self.POSITION_LIMITS[self.HYDRO_SYMBOL])
        scale = float(limit) / float(full_limit) if full_limit > 0 else 0.0
        raw_target = int(round(self._erf_target_inventory(mid) * scale))
        raw_target = max(-limit, min(limit, raw_target))

        effective_position = int(position)
        execution_target = self._smooth_hydr_target(
            position=effective_position,
            raw_target=raw_target,
            limit=limit,
            is_tail=is_tail,
        )
        orders: List[Order] = []

        visible_ask_left = ask_volume
        visible_bid_left = bid_volume
        take_size = int(self.HYDR_TAIL_TAKE_SIZE if is_tail else self.HYDR_TAKE_SIZE)
        take_edge = float(self.HYDR_TAKE_EDGE)
        take_gap = max(0, int(self.HYDR_TAKE_TARGET_GAP))

        buy_gap = execution_target - effective_position
        if (
            take_size > 0
            and buy_gap >= take_gap
            and best_ask <= float(self.HYDR_TAKE_LOW_PRICE) - take_edge
            and effective_position < limit
        ):
            quantity = min(visible_ask_left, take_size, buy_gap, limit - effective_position)
            if quantity > 0:
                orders.append(Order(self.HYDRO_SYMBOL, best_ask, quantity))
                effective_position += quantity
                visible_ask_left -= quantity

        sell_gap = effective_position - execution_target
        if (
            take_size > 0
            and sell_gap >= take_gap
            and best_bid >= float(self.HYDR_TAKE_HIGH_PRICE) + take_edge
            and effective_position > -limit
        ):
            quantity = min(visible_bid_left, take_size, sell_gap, limit + effective_position)
            if quantity > 0:
                orders.append(Order(self.HYDRO_SYMBOL, best_bid, -quantity))
                effective_position -= quantity
                visible_bid_left -= quantity

        target_gap = effective_position - execution_target
        target_shift = self._clip(
            -float(self.HYDR_TARGET_SKEW) * target_gap,
            -float(self.HYDR_MAX_TARGET_SHIFT),
            float(self.HYDR_MAX_TARGET_SHIFT),
        )
        reservation_price = fair + target_shift
        bid_price, ask_price = self._passive_quotes(
            order_depth=order_depth,
            reservation_price=reservation_price,
            quote_width=float(self.HYDR_QUOTE_WIDTH),
        )

        buy_capacity = 0
        if execution_target >= effective_position:
            buy_capacity = min(int(self.HYDR_ORDER_SIZE), max(0, limit - effective_position))

        sell_capacity = 0
        if execution_target <= effective_position:
            sell_capacity = min(int(self.HYDR_ORDER_SIZE), max(0, limit + effective_position))

        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(self.HYDRO_SYMBOL, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(self.HYDRO_SYMBOL, ask_price, -sell_capacity))

        return orders, fair

    def _trade_erf_mm(
        self,
        product: str,
        order_depth: OrderDepth,
        position: int,
        previous_signal_fair: Optional[float],
        signal_value: float,
        quote_offset: float,
        fair_adjustment: float,
        alpha: float,
        active_limit: int,
        quote_width: float,
        order_size: int,
        target_skew: float,
        max_target_shift: float,
        take_edge: float,
        take_size: int,
        take_gap: int,
        erf_center: float,
        erf_width: float,
        erf_target_scale: int,
        erf_tail_abs: float,
        normal_max_step: int,
        tail_max_step: int,
        over_limit_unwind_step: int,
    ) -> Tuple[List[Order], Optional[float]]:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return [], previous_signal_fair

        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        bid_volume = max(0, int(order_depth.buy_orders[best_bid]))
        ask_volume = max(0, -int(order_depth.sell_orders[best_ask]))

        if previous_signal_fair is None:
            signal_fair = float(signal_value)
        else:
            signal_fair = alpha * float(signal_value) + (1.0 - alpha) * float(previous_signal_fair)

        fair_price = float(quote_offset) + signal_fair + float(fair_adjustment)
        hard_limit = int(self.POSITION_LIMITS[product])
        working_limit = min(int(active_limit), hard_limit)

        erf_value = self._erf_value(signal_value, erf_center, erf_width)
        raw_target = int(round(-float(erf_target_scale) * erf_value))
        raw_target = max(-working_limit, min(working_limit, raw_target))

        is_tail = abs(erf_value) >= float(erf_tail_abs)
        effective_position = int(position)
        execution_target = self._smooth_target(
            position=effective_position,
            raw_target=raw_target,
            limit=working_limit,
            is_tail=is_tail,
            normal_max_step=normal_max_step,
            tail_max_step=tail_max_step,
            over_limit_unwind_step=over_limit_unwind_step,
        )

        orders: List[Order] = []
        visible_ask_left = ask_volume
        visible_bid_left = bid_volume

        buy_gap = execution_target - effective_position
        if (
            take_size > 0
            and buy_gap >= take_gap
            and best_ask <= fair_price - take_edge
            and effective_position < working_limit
        ):
            quantity = min(visible_ask_left, take_size, buy_gap, working_limit - effective_position)
            if quantity > 0:
                orders.append(Order(product, best_ask, quantity))
                effective_position += quantity
                visible_ask_left -= quantity

        sell_gap = effective_position - execution_target
        if (
            take_size > 0
            and sell_gap >= take_gap
            and best_bid >= fair_price + take_edge
            and effective_position > -working_limit
        ):
            quantity = min(visible_bid_left, take_size, sell_gap, working_limit + effective_position)
            if quantity > 0:
                orders.append(Order(product, best_bid, -quantity))
                effective_position -= quantity
                visible_bid_left -= quantity

        target_gap = effective_position - execution_target
        target_shift = self._clip(-target_skew * target_gap, -max_target_shift, max_target_shift)
        reservation_price = fair_price + target_shift
        bid_price, ask_price = self._passive_quotes(order_depth, reservation_price, quote_width)

        buy_capacity = 0
        if execution_target >= effective_position:
            buy_capacity = min(order_size, max(0, working_limit - effective_position))
        sell_capacity = 0
        if execution_target <= effective_position:
            sell_capacity = min(order_size, max(0, working_limit + effective_position))

        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(product, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(product, ask_price, -sell_capacity))

        return orders, signal_fair

    # ---- VEV options e_t RV ----
    def _run_vev_options(
        self,
        state: TradingState,
        trader_data: Dict[str, object],
    ) -> Dict[str, List[Order]]:
        result: Dict[str, List[Order]] = {}
        spot_quote = self._quote(state.order_depths.get(self.VEV_OPTION_UNDERLYING))
        if spot_quote is None:
            return result

        _, _, spot_mid = spot_quote
        core_snapshot = self._vev_option_build_core_snapshot(state.order_depths, float(spot_mid))
        timestamp = int(state.timestamp)

        for symbol in self.VEV_OPTION_TRADE_PRODUCTS:
            order_depth = state.order_depths.get(symbol)
            if order_depth is None:
                continue

            signal = self._vev_option_signal_for_symbol(symbol, core_snapshot)
            orders = self._vev_option_trade_symbol(
                symbol=symbol,
                order_depth=order_depth,
                position=int(state.position.get(symbol, 0)),
                signal=signal,
                trader_data=trader_data,
                timestamp=timestamp,
            )
            if orders:
                result[symbol] = orders

        return result

    def _vev_option_trade_symbol(
        self,
        symbol: str,
        order_depth: OrderDepth,
        position: int,
        signal: Optional[Dict[str, float]],
        trader_data: Dict[str, object],
        timestamp: int,
    ) -> List[Order]:
        quote = self._quote(order_depth)
        if quote is None:
            return []
        best_bid, best_ask, _ = quote

        pos = int(position)
        limit = int(self.POSITION_LIMITS[symbol])
        parcel_key = self._vev_option_parcel_key(symbol)
        last_entry_key = self._vev_option_last_entry_key(symbol)

        active_parcels = self._vev_option_active_parcels(trader_data.get(parcel_key), timestamp)
        if signal is not None and self._vev_option_can_open_new_parcel(symbol, trader_data, timestamp):
            signed_qty = self._vev_option_signed_parcel_from_signal(symbol, signal)
            if signed_qty != 0:
                current_target = sum(quantity for _, quantity in active_parcels)
                capped_target = self._vev_option_clip_target_after_entry(symbol, current_target, signed_qty)
                add_qty = int(capped_target - current_target)
                if add_qty != 0:
                    expiry_ts = int(timestamp) + int(self.VEV_OPTION_HOLD_TICKS_BY_SYMBOL[symbol])
                    active_parcels.append((int(expiry_ts), int(add_qty)))
                    trader_data[last_entry_key] = float(timestamp)

        trader_data[parcel_key] = [
            [int(expiry), int(quantity)]
            for expiry, quantity in active_parcels
        ]
        target = sum(quantity for _, quantity in active_parcels)
        target = max(-limit, min(limit, int(target)))
        delta = target - pos
        if delta == 0:
            return []

        if delta > 0:
            buy_qty = min(int(delta), limit - pos)
            if buy_qty > 0:
                return [Order(symbol, int(best_ask), int(buy_qty))]
            return []

        sell_qty = min(int(-delta), limit + pos)
        if sell_qty > 0:
            return [Order(symbol, int(best_bid), -int(sell_qty))]
        return []

    def _vev_option_signed_parcel_from_signal(
        self,
        symbol: str,
        signal: Dict[str, float],
    ) -> int:
        z = float(signal["z"])
        buy_thr = float(self.VEV_OPTION_BUY_ENTRY_Z_BY_SYMBOL[symbol])
        sell_thr = float(self.VEV_OPTION_SELL_ENTRY_Z_BY_SYMBOL[symbol])

        if z <= -buy_thr:
            size = self._vev_option_size_from_excess(abs(z) - buy_thr, symbol)
            return int(size)
        if z >= sell_thr:
            size = self._vev_option_size_from_excess(abs(z) - sell_thr, symbol)
            return -int(size)
        return 0

    def _vev_option_size_from_excess(self, excess_z: float, symbol: str) -> int:
        base_size = float(self.VEV_OPTION_BASE_PARCEL_SIZE_BY_SYMBOL[symbol])
        size_per_z = float(self.VEV_OPTION_SIZE_PER_Z_BY_SYMBOL[symbol])
        max_size = int(self.VEV_OPTION_MAX_PARCEL_SIZE_BY_SYMBOL[symbol])
        size = int(math.ceil(base_size + max(0.0, float(excess_z)) * size_per_z))
        return max(int(base_size), min(max_size, size))

    def _vev_option_build_core_snapshot(
        self,
        order_depths: Dict[str, OrderDepth],
        spot_mid: float,
    ) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        if spot_mid <= 0.0:
            return out

        for symbol in self.VEV_OPTION_CORE_PRODUCTS:
            quote = self._quote(order_depths.get(symbol))
            if quote is None:
                continue

            best_bid, best_ask, mid = quote
            strike = float(self.VEV_OPTION_STRIKES[symbol])
            spread = float(best_ask - best_bid)
            intrinsic = max(float(spot_mid) - strike, 0.0)
            time_value = float(mid) - intrinsic
            sigma_vega = self._vev_option_iv_and_vega(
                spot=float(spot_mid),
                strike=strike,
                option_price=float(mid),
            )
            iv = math.nan
            vega = math.nan
            if sigma_vega is not None:
                iv, vega = sigma_vega

            lower_bound_violation = float(mid) < intrinsic - float(self.VEV_OPTION_PRICE_TOL)
            upper_bound_violation = float(mid) > float(spot_mid) + float(self.VEV_OPTION_PRICE_TOL)
            quality_gate = (
                sigma_vega is not None
                and spread > 0.0
                and time_value >= float(self.VEV_OPTION_MIN_TIME_VALUE)
                and not lower_bound_violation
                and not upper_bound_violation
                and math.isfinite(vega)
                and abs(vega) > 1e-12
            )
            x_mny = math.log(strike / float(spot_mid)) / self._vev_option_sqrt_tte

            out[symbol] = {
                "bid": float(best_bid),
                "ask": float(best_ask),
                "mid": float(mid),
                "spot_mid": float(spot_mid),
                "strike": strike,
                "spread": spread,
                "intrinsic": intrinsic,
                "time_value": time_value,
                "iv": iv,
                "vega": vega,
                "x_mny": x_mny,
                "surface_eligible": bool(quality_gate and spread <= float(self.VEV_OPTION_MAX_CORE_SPREAD)),
                "trade_eligible": bool(quality_gate and spread <= float(self.VEV_OPTION_MAX_TRADE_SPREAD)),
            }
        return out

    def _vev_option_signal_for_symbol(
        self,
        symbol: str,
        core_snapshot: Dict[str, Dict[str, float]],
    ) -> Optional[Dict[str, float]]:
        target = core_snapshot.get(symbol)
        if target is None or not bool(target["trade_eligible"]):
            return None

        other_rows = [
            row
            for other_symbol, row in core_snapshot.items()
            if other_symbol != symbol and bool(row["surface_eligible"])
        ]
        if len(other_rows) < int(self.VEV_OPTION_MIN_OTHER_POINTS):
            return None

        unique_strikes = {float(row["strike"]) for row in other_rows}
        if len(unique_strikes) < int(self.VEV_OPTION_MIN_OTHER_POINTS):
            return None

        coeffs = self._vev_option_solve_weighted_quadratic_fit(
            xs=[float(row["x_mny"]) for row in other_rows],
            ys=[float(row["iv"]) for row in other_rows],
            ws=[1.0 / max(float(row["spread"]), 1.0) for row in other_rows],
        )
        if coeffs is None:
            return None

        intercept, linear, quadratic = coeffs
        x = float(target["x_mny"])
        fair_sigma = self._clip(
            intercept + linear * x + quadratic * x * x,
            float(self.VEV_OPTION_IV_MIN_SIGMA),
            float(self.VEV_OPTION_IV_MAX_SIGMA),
        )
        fair_price = self._vev_option_call_price(
            spot=float(target["spot_mid"]),
            strike=float(target["strike"]),
            sigma=float(fair_sigma),
        )
        residual = float(target["mid"]) - float(fair_price)
        vega = float(target["vega"])
        e_t = residual / vega

        center = self._sanitize_number(self.VEV_OPTION_ET_CENTER_BY_SYMBOL.get(symbol), default=None)
        scale = self._sanitize_number(self.VEV_OPTION_ET_SCALE_BY_SYMBOL.get(symbol), default=None)
        if center is None or scale is None or scale <= 0.0:
            return None

        z = (e_t - center) / scale
        return {
            "fair_sigma": float(fair_sigma),
            "fair_price": float(fair_price),
            "residual": float(residual),
            "e_t": float(e_t),
            "z": float(z),
        }

    def _vev_option_call_price(self, spot: float, strike: float, sigma: float) -> float:
        intrinsic = max(float(spot) - float(strike), 0.0)
        sigma = max(float(sigma), 1e-9)
        vol_time = sigma * self._vev_option_sqrt_tte
        if vol_time <= 0.0 or spot <= 0.0 or strike <= 0.0:
            return intrinsic

        log_moneyness = math.log(float(spot) / float(strike))
        half_tte = 0.5 * self._vev_option_tte_years
        d1 = (log_moneyness + sigma * sigma * half_tte) / vol_time
        d2 = d1 - vol_time
        cdf_d1 = 0.5 * (1.0 + math.erf(d1 * self._inv_sqrt_two))
        cdf_d2 = 0.5 * (1.0 + math.erf(d2 * self._inv_sqrt_two))
        return float(spot) * cdf_d1 - float(strike) * cdf_d2

    def _vev_option_iv_and_vega(
        self,
        spot: float,
        strike: float,
        option_price: float,
    ) -> Optional[Tuple[float, float]]:
        sigma = self._itm_bs_implied_vol(float(spot), float(strike), float(option_price))
        if sigma is None or not math.isfinite(sigma):
            return None

        sigma = self._clip(
            sigma,
            float(self.VEV_OPTION_IV_MIN_SIGMA),
            float(self.VEV_OPTION_IV_MAX_SIGMA),
        )
        vol_time = sigma * self._vev_option_sqrt_tte
        if vol_time <= 0.0 or spot <= 0.0 or strike <= 0.0:
            return None

        log_moneyness = math.log(float(spot) / float(strike))
        half_tte = 0.5 * self._vev_option_tte_years
        d1 = (log_moneyness + sigma * sigma * half_tte) / vol_time
        pdf_d1 = math.exp(-0.5 * d1 * d1) * self._inv_sqrt_2pi
        vega = float(spot) * pdf_d1 * self._vev_option_sqrt_tte
        if not math.isfinite(vega) or vega <= 1e-12:
            return None
        return float(sigma), float(vega)

    def _vev_option_solve_weighted_quadratic_fit(
        self,
        xs: List[float],
        ys: List[float],
        ws: List[float],
    ) -> Optional[Tuple[float, float, float]]:
        if len(xs) != len(ys) or len(xs) != len(ws) or len(xs) < 3:
            return None

        s0 = s1 = s2 = s3 = s4 = 0.0
        t0 = t1 = t2 = 0.0
        for x, y, w in zip(xs, ys, ws):
            weight = max(0.0, float(w))
            x1 = float(x)
            y1 = float(y)
            x2 = x1 * x1
            s0 += weight
            s1 += weight * x1
            s2 += weight * x2
            s3 += weight * x2 * x1
            s4 += weight * x2 * x2
            t0 += weight * y1
            t1 += weight * x1 * y1
            t2 += weight * x2 * y1

        matrix = [
            [s0, s1, s2, t0],
            [s1, s2, s3, t1],
            [s2, s3, s4, t2],
        ]

        for pivot in range(3):
            best_row = pivot
            best_abs = abs(matrix[pivot][pivot])
            for row in range(pivot + 1, 3):
                candidate = abs(matrix[row][pivot])
                if candidate > best_abs:
                    best_abs = candidate
                    best_row = row
            if best_abs <= 1e-12:
                return None
            if best_row != pivot:
                matrix[pivot], matrix[best_row] = matrix[best_row], matrix[pivot]

            pivot_value = matrix[pivot][pivot]
            for col in range(pivot, 4):
                matrix[pivot][col] /= pivot_value

            for row in range(3):
                if row == pivot:
                    continue
                scale = matrix[row][pivot]
                if scale == 0.0:
                    continue
                for col in range(pivot, 4):
                    matrix[row][col] -= scale * matrix[pivot][col]

        return matrix[0][3], matrix[1][3], matrix[2][3]

    def _vev_option_parcel_key(self, symbol: str) -> str:
        return f"parcels_{symbol}"

    def _vev_option_last_entry_key(self, symbol: str) -> str:
        return f"last_entry_ts_{symbol}"

    def _vev_option_active_parcels(
        self,
        raw_value,
        timestamp: int,
    ) -> List[Tuple[int, int]]:
        active: List[Tuple[int, int]] = []
        if not isinstance(raw_value, list):
            return active
        for item in raw_value:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue
            expiry = self._sanitize_number(item[0], default=None)
            quantity = self._sanitize_number(item[1], default=None)
            if expiry is None or quantity is None:
                continue
            expiry_int = int(round(expiry))
            qty_int = int(round(quantity))
            if qty_int == 0:
                continue
            if expiry_int > int(timestamp):
                active.append((expiry_int, qty_int))
        return active

    def _vev_option_can_open_new_parcel(
        self,
        symbol: str,
        trader_data: Dict[str, object],
        timestamp: int,
    ) -> bool:
        hold_ticks = int(self.VEV_OPTION_HOLD_TICKS_BY_SYMBOL[symbol])
        if int(timestamp) + hold_ticks > int(self.VEV_OPTION_DAY_END_TS):
            return False

        last_entry = self._sanitize_number(
            trader_data.get(self._vev_option_last_entry_key(symbol)),
            default=None,
        )
        if last_entry is None:
            return True
        cooldown = int(self.VEV_OPTION_ENTRY_COOLDOWN_BY_SYMBOL[symbol])
        return int(timestamp) - int(round(last_entry)) >= cooldown

    def _vev_option_clip_target_after_entry(
        self,
        symbol: str,
        current_target: int,
        add_qty: int,
    ) -> int:
        limit = int(self.VEV_OPTION_MAX_NET_TARGET_BY_SYMBOL[symbol])
        proposed = int(current_target) + int(add_qty)
        return max(-limit, min(limit, proposed))

    # ---- VEV_4000 ----
    def _run_vev4000(self, state: TradingState, trader_data: Dict[str, object]) -> List[Order]:
        order_depth = state.order_depths.get(self.VEV4000_SYMBOL)
        if order_depth is None:
            return []

        quote = self._quote(order_depth)
        if quote is None:
            return []

        signal_pos = int(round(trader_data.get("vev4000_signal_pos", 0.0)))
        full_limit = int(self.POSITION_LIMITS[self.VEV4000_SYMBOL])
        signal_share = self._clip(float(self.VEV4000_SIGNAL_BUDGET_FRACTION), 0.0, 1.0)
        signal_limit = int(round(signal_share * full_limit))
        residual_limit = max(0, full_limit - signal_limit)

        tape = state.market_trades.get(self.VEV4000_SYMBOL, [])
        signal_orders, signal_pos = self._vev4000_signal_orders(
            tape=tape,
            signal_pos=signal_pos,
            signal_limit=signal_limit,
        )

        best_bid, best_ask, mid_bbo = quote
        prev_fair = trader_data.get("vev4000_ewm_fair")
        fair_price = float(mid_bbo) if prev_fair is None else (
            float(self._vev4000_anomaly_alpha) * float(mid_bbo)
            + (1.0 - float(self._vev4000_anomaly_alpha)) * float(prev_fair)
        )

        full_pos = int(state.position.get(self.VEV4000_SYMBOL, 0))
        residual_pos = full_pos - signal_pos
        anomaly_orders, residual_pos = self._vev4000_anomaly_orders(
            order_depth=order_depth,
            position=residual_pos,
            fair_price=float(fair_price),
            best_bid=int(best_bid),
            best_ask=int(best_ask),
            residual_limit=int(residual_limit),
        )

        spot_mid, spot_drift_estimate = self._update_spot_state(
            order_depth=state.order_depths.get(self.UNDERLYING),
            trader_data=trader_data,
        )

        mm_orders: List[Order] = []
        if spot_mid is not None and residual_limit > 0:
            mm_orders, signal_fair = self._trade_vev4000_mm(
                order_depth=order_depth,
                spot_mid=float(spot_mid),
                spot_drift_estimate=float(spot_drift_estimate),
                position=int(residual_pos),
                previous_signal_fair=trader_data.get("tv_fair_VEV_4000"),
                limit=int(residual_limit),
            )
            if signal_fair is not None:
                trader_data["tv_fair_VEV_4000"] = signal_fair

        trader_data["vev4000_signal_pos"] = float(signal_pos)
        trader_data["vev4000_ewm_fair"] = float(fair_price)
        return signal_orders + anomaly_orders + mm_orders

    def _vev4000_anomaly_orders(
        self,
        order_depth: OrderDepth,
        position: int,
        fair_price: float,
        best_bid: int,
        best_ask: int,
        residual_limit: int,
    ) -> Tuple[List[Order], int]:
        if residual_limit <= 0:
            return [], int(position)

        anomaly_cap = min(int(self.VEV4000_ANOMALY_CAP), int(residual_limit))
        orders: List[Order] = []
        effective_position = int(position)

        buy_edge = float(fair_price) - float(best_ask)
        sell_edge = float(best_bid) - float(fair_price)

        if buy_edge > float(self.VEV4000_EDGE_THRESHOLD) and effective_position < anomaly_cap:
            ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))
            quantity = min(
                int(self.VEV4000_ANOMALY_ORDER_SIZE),
                ask_volume,
                anomaly_cap - effective_position,
            )
            if quantity > 0:
                orders.append(Order(self.VEV4000_SYMBOL, int(best_ask), int(quantity)))
                effective_position += int(quantity)

        if sell_edge > float(self.VEV4000_EDGE_THRESHOLD) and effective_position > -anomaly_cap:
            bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
            quantity = min(
                int(self.VEV4000_ANOMALY_ORDER_SIZE),
                bid_volume,
                anomaly_cap + effective_position,
            )
            if quantity > 0:
                orders.append(Order(self.VEV4000_SYMBOL, int(best_bid), -int(quantity)))
                effective_position -= int(quantity)

        return orders, effective_position

    def _vev4000_signal_orders(
        self,
        tape,
        signal_pos: int,
        signal_limit: int,
    ) -> Tuple[List[Order], int]:
        if signal_limit <= 0:
            return [], signal_pos

        signal, ref_price = self._vev4000_svd_signal(tape)
        signed_size = self._vev4000_size_from_signal(
            float(self.VEV4000_SIGNAL_SCALE) * float(signal)
        )
        if signed_size == 0 or ref_price <= 0.0:
            return [], signal_pos

        price = int(round(ref_price))
        if signed_size > 0:
            quantity = min(int(signed_size), signal_limit - signal_pos)
            if quantity > 0:
                return [Order(self.VEV4000_SYMBOL, price, quantity)], signal_pos + quantity
        else:
            quantity = min(int(-signed_size), signal_limit + signal_pos)
            if quantity > 0:
                return [Order(self.VEV4000_SYMBOL, price, -quantity)], signal_pos - quantity
        return [], signal_pos

    def _vev4000_svd_signal(self, tape) -> Tuple[float, float]:
        net = 0.0
        notional = 0.0
        gross = 0.0

        for trade in tape:
            qty = int(trade.quantity)
            price = float(trade.price)
            bin_index = self._vev4000_price_bin_index(price)
            if bin_index is None:
                continue

            buyer_alpha = self._vev4000_alpha(
                self.VEV4000_BUY_ALPHA, str(trade.buyer), bin_index
            )
            seller_alpha = self._vev4000_alpha(
                self.VEV4000_SELL_ALPHA, str(trade.seller), bin_index
            )
            score = buyer_alpha - seller_alpha
            if abs(score) < float(self.VEV4000_SCORE_THRESHOLD):
                continue

            contrib = float(qty) * float(score)
            if contrib == 0.0:
                continue

            net += contrib
            notional += abs(contrib) * price
            gross += abs(contrib)

        ref_price = notional / gross if gross else 0.0
        return net, ref_price

    def _vev4000_size_from_signal(self, signal: float) -> int:
        abs_signal = abs(float(signal))
        if abs_signal <= float(self.VEV4000_ENTRY_ABS_SIGNAL):
            return 0

        base_units = (
            abs_signal - float(self.VEV4000_ENTRY_ABS_SIGNAL)
        ) / max(float(self.VEV4000_SIGNAL_PER_LOT), 1e-9)
        raw_size = math.ceil(base_units ** float(self.VEV4000_SIZE_POWER))
        raw_size = max(int(self.VEV4000_MIN_ACTIVE_SIZE), raw_size)
        raw_size = min(int(self.VEV4000_SIGNAL_MAX_ORDER_SIZE), raw_size)

        if signal > 0.0:
            return raw_size
        if signal < 0.0:
            return -raw_size
        return 0

    def _vev4000_price_bin_index(self, price: float):
        if price < float(self.VEV4000_BIN_EDGES[0]) or price > float(self.VEV4000_BIN_EDGES[-1]):
            return None
        idx = bisect_right(self.VEV4000_BIN_EDGES, float(price)) - 1
        return max(0, min(len(self.VEV4000_BIN_EDGES) - 2, idx))

    def _vev4000_alpha(
        self,
        alpha_map: Dict[str, Tuple[float, ...]],
        trader: str,
        bin_index: int,
    ) -> float:
        values = alpha_map.get(trader)
        if values is None:
            return 0.0
        return float(values[bin_index])

    def _update_spot_state(
        self,
        order_depth: Optional[OrderDepth],
        trader_data: Dict[str, float],
    ) -> Tuple[Optional[float], float]:
        quote = self._quote(order_depth)
        if quote is None:
            return None, 0.0

        spot_mid = float(quote[2])
        previous_spot_mid = trader_data.get("prev_spot_mid")
        previous_spot_drift = trader_data.get("spot_drift_ema")

        raw_spot_move = 0.0 if previous_spot_mid is None else spot_mid - float(previous_spot_mid)
        raw_spot_move = self._clip(
            raw_spot_move,
            -float(self.ITM_BS_SPOT_MOVE_CLIP),
            float(self.ITM_BS_SPOT_MOVE_CLIP),
        )
        if previous_spot_drift is None:
            spot_drift_estimate = raw_spot_move
        else:
            alpha = float(self.ITM_BS_DRIFT_ALPHA)
            spot_drift_estimate = alpha * raw_spot_move + (1.0 - alpha) * float(previous_spot_drift)

        trader_data["prev_spot_mid"] = spot_mid
        trader_data["spot_drift_ema"] = float(spot_drift_estimate)
        return spot_mid, float(spot_drift_estimate)

    def _trade_vev4000_mm(
        self,
        order_depth: OrderDepth,
        spot_mid: float,
        spot_drift_estimate: float,
        position: int,
        previous_signal_fair: Optional[float],
        limit: int,
    ) -> Tuple[List[Order], Optional[float]]:
        quote = self._quote(order_depth)
        if quote is None or limit <= 0:
            return [], previous_signal_fair

        best_bid, best_ask, option_mid = quote
        bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
        ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))

        intrinsic = max(0.0, float(spot_mid) - float(self.VEV4000_STRIKE))
        raw_time_value = float(option_mid) - intrinsic
        clipped_update = self._clip(
            raw_time_value,
            float(self.TICK_MM_TV_UPDATE_MIN),
            float(self.TICK_MM_TV_UPDATE_MAX),
        )
        if previous_signal_fair is None:
            signal_fair = clipped_update
        else:
            signal_fair = (
                float(self._tick_tv_alpha) * clipped_update
                + (1.0 - float(self._tick_tv_alpha)) * float(previous_signal_fair)
            )

        fair_adjustment = self._itm_bs_drift_adjustment(
            spot_mid=float(spot_mid),
            strike=float(self.VEV4000_STRIKE),
            option_mid=float(option_mid),
            expected_dS=float(spot_drift_estimate),
        )

        fair_price = intrinsic + signal_fair + fair_adjustment
        working_limit = min(int(self.TICK_MM_ACTIVE_LIMIT), int(limit))
        effective_position = int(position)
        orders: List[Order] = []

        reservation_price = self._reservation_price(fair_price, effective_position)
        if best_ask <= reservation_price - float(self.TICK_MM_TAKE_EDGE) and effective_position < working_limit:
            buy_qty = min(
                ask_volume,
                int(self.TICK_MM_TAKE_SIZE),
                working_limit - effective_position,
            )
            if buy_qty > 0:
                orders.append(Order(self.VEV4000_SYMBOL, best_ask, buy_qty))
                effective_position += buy_qty

        reservation_price = self._reservation_price(fair_price, effective_position)
        if best_bid >= reservation_price + float(self.TICK_MM_TAKE_EDGE) and effective_position > -working_limit:
            sell_qty = min(
                bid_volume,
                int(self.TICK_MM_TAKE_SIZE),
                working_limit + effective_position,
            )
            if sell_qty > 0:
                orders.append(Order(self.VEV4000_SYMBOL, best_bid, -sell_qty))
                effective_position -= sell_qty

        reservation_price = self._reservation_price(fair_price, effective_position)
        bid_price, ask_price = self._tick_quotes(
            order_depth=order_depth,
            reservation_price=reservation_price,
        )

        buy_capacity = min(int(self.TICK_MM_ORDER_SIZE), max(0, working_limit - effective_position))
        sell_capacity = min(int(self.TICK_MM_ORDER_SIZE), max(0, working_limit + effective_position))
        if buy_capacity > 0 and bid_price > 0:
            orders.append(Order(self.VEV4000_SYMBOL, bid_price, buy_capacity))
        if sell_capacity > 0 and ask_price > 0:
            orders.append(Order(self.VEV4000_SYMBOL, ask_price, -sell_capacity))

        return orders, signal_fair

    # ---- VEV_6000 / VEV_6500 ----
    def _run_vev6k_symbol(self, state: TradingState, symbol: str) -> List[Order]:
        tape = state.market_trades.get(symbol, [])
        position = int(state.position.get(symbol, 0))
        limit = int(self.POSITION_LIMITS[symbol])
        return self._simple_mirror_orders(
            symbol=symbol,
            tape=tape,
            position=position,
            limit=limit,
            long_trader=self.VEV6K_LONG_TRADER,
            short_trader=self.VEV6K_SHORT_TRADER,
            long_coef=float(self.VEV6K_LONG_COEF),
            short_coef=float(self.VEV6K_SHORT_COEF),
        )

    # ---- Shared mirror helpers ----
    def _simple_mirror_orders(
        self,
        symbol: str,
        tape,
        position: int,
        limit: int,
        long_trader: str,
        short_trader: str,
        long_coef: float,
        short_coef: float,
    ) -> List[Order]:
        signal, ref_price = self._mirror_signal(
            tape=tape,
            long_trader=long_trader,
            short_trader=short_trader,
            long_coef=long_coef,
            short_coef=short_coef,
        )
        signal_int = int(round(signal))
        if signal_int == 0:
            return []

        price = int(round(ref_price))
        if signal_int > 0:
            qty = min(signal_int, limit - position)
            if qty > 0:
                return [Order(symbol, price, qty)]
        else:
            qty = min(-signal_int, limit + position)
            if qty > 0:
                return [Order(symbol, price, -qty)]
        return []

    def _subbudget_mirror_orders(
        self,
        symbol: str,
        tape,
        mirror_pos: int,
        mirror_limit: int,
        long_trader: str,
        short_trader: str,
        long_coef: float,
        short_coef: float,
    ) -> Tuple[List[Order], int]:
        if mirror_limit <= 0:
            return [], mirror_pos

        signal, ref_price = self._mirror_signal(
            tape=tape,
            long_trader=long_trader,
            short_trader=short_trader,
            long_coef=long_coef,
            short_coef=short_coef,
        )
        signal_int = int(round(signal))
        if signal_int == 0:
            return [], mirror_pos

        price = int(round(ref_price))
        if signal_int > 0:
            qty = min(signal_int, mirror_limit - mirror_pos)
            if qty > 0:
                return [Order(symbol, price, qty)], mirror_pos + qty
        else:
            qty = min(-signal_int, mirror_limit + mirror_pos)
            if qty > 0:
                return [Order(symbol, price, -qty)], mirror_pos - qty
        return [], mirror_pos

    def _mirror_signal(
        self,
        tape,
        long_trader: str,
        short_trader: str,
        long_coef: float,
        short_coef: float,
    ) -> Tuple[float, float]:
        net = 0.0
        notional = 0.0
        gross = 0.0

        for trade in tape:
            qty = int(trade.quantity)
            price = float(trade.price)
            contrib = 0.0

            if trade.buyer == long_trader:
                contrib += qty * long_coef
            if trade.seller == long_trader:
                contrib -= qty * long_coef
            if trade.buyer == short_trader:
                contrib -= qty * short_coef
            if trade.seller == short_trader:
                contrib += qty * short_coef

            if contrib != 0.0:
                net += contrib
                notional += abs(contrib) * price
                gross += abs(contrib)

        ref_price = notional / gross if gross else 0.0
        return net, ref_price

    def _truncate_toward_zero(self, value: float) -> int:
        if value > 0.0:
            return int(math.floor(value))
        if value < 0.0:
            return int(math.ceil(value))
        return 0

    def _clip_orders_to_limit(
        self,
        symbol: str,
        position: int,
        limit: int,
        orders: List[Order],
    ) -> List[Order]:
        buy_headroom = max(0, int(limit) - int(position))
        sell_headroom = max(0, int(limit) + int(position))
        used_buy = 0
        used_sell = 0
        clipped: List[Order] = []

        for order in orders:
            qty = int(order.quantity)
            px = int(order.price)
            if qty > 0:
                allowed = buy_headroom - used_buy
                if allowed <= 0:
                    continue
                take = min(qty, allowed)
                if take > 0:
                    clipped.append(Order(symbol, px, take))
                    used_buy += take
            elif qty < 0:
                allowed = sell_headroom - used_sell
                if allowed <= 0:
                    continue
                take = min(-qty, allowed)
                if take > 0:
                    clipped.append(Order(symbol, px, -take))
                    used_sell += take
        return clipped

    # ---- VEV_4000 pricing helpers ----
    def _itm_bs_drift_adjustment(
        self,
        spot_mid: float,
        strike: float,
        option_mid: float,
        expected_dS: float,
    ) -> float:
        spot = float(spot_mid)
        strike = float(strike)
        option_price = float(option_mid)
        tte_years = self._itm_bs_tte_years
        sqrt_tte = self._itm_bs_sqrt_tte

        if spot <= 0.0 or strike <= 0.0:
            return 0.0

        intrinsic = max(spot - strike, 0.0)
        if option_price < intrinsic - 1e-9:
            return 0.0

        sigma = self._itm_bs_implied_vol(spot, strike, option_price)
        if sigma is None or not math.isfinite(sigma):
            return 0.0

        expected_dS = self._clip(
            float(expected_dS),
            -float(self.ITM_BS_SPOT_MOVE_CLIP),
            float(self.ITM_BS_SPOT_MOVE_CLIP),
        )
        vol_time = sigma * sqrt_tte
        if vol_time <= 0.0:
            delta = 1.0 if spot > strike else 0.0
            gamma = 0.0
            theta = 0.0
        else:
            log_moneyness = math.log(spot / strike)
            half_tte = 0.5 * tte_years
            d1 = (log_moneyness + sigma * sigma * half_tte) / vol_time
            cdf_d1 = 0.5 * (1.0 + math.erf(d1 * self._inv_sqrt_two))
            pdf_d1 = math.exp(-0.5 * d1 * d1) * self._inv_sqrt_2pi
            delta = cdf_d1
            gamma = pdf_d1 / (spot * sigma * sqrt_tte)
            theta = -spot * pdf_d1 * sigma / (2.0 * sqrt_tte)

        drift = (
            delta * expected_dS
            + 0.5 * gamma * expected_dS * expected_dS
            + theta * self._itm_bs_dt_years
        )
        drift *= float(self.ITM_BS_DRIFT_SCALE)
        return self._clip(
            drift,
            -float(self.ITM_BS_FAIR_DRIFT_CLIP),
            float(self.ITM_BS_FAIR_DRIFT_CLIP),
        )

    def _itm_bs_implied_vol(
        self,
        spot: float,
        strike: float,
        option_price: float,
    ) -> Optional[float]:
        intrinsic = max(float(spot) - float(strike), 0.0)
        if option_price < intrinsic - 1e-9:
            return None

        min_sigma = float(self.ITM_BS_MIN_SIGMA)
        max_sigma = float(self.ITM_BS_MAX_SIGMA)
        if option_price <= intrinsic + 1e-9:
            return min_sigma

        tte_years = self._itm_bs_tte_years
        sqrt_tte = self._itm_bs_sqrt_tte
        low = 1e-6
        high = max(max_sigma, min_sigma)
        log_moneyness = math.log(float(spot) / float(strike))
        half_tte = 0.5 * tte_years

        def price_from_sigma(sigma: float) -> float:
            vol_time = sigma * sqrt_tte
            if vol_time <= 0.0:
                return intrinsic
            d1 = (log_moneyness + sigma * sigma * half_tte) / vol_time
            d2 = d1 - vol_time
            cdf_d1 = 0.5 * (1.0 + math.erf(d1 * self._inv_sqrt_two))
            cdf_d2 = 0.5 * (1.0 + math.erf(d2 * self._inv_sqrt_two))
            return float(spot) * cdf_d1 - float(strike) * cdf_d2

        high_price = price_from_sigma(high)
        while high_price < option_price and high < self._itm_bs_iv_high_cap:
            high *= 2.0
            high_price = price_from_sigma(high)
        if high_price < option_price:
            return None

        for _ in range(self._itm_bs_iv_iterations):
            mid = 0.5 * (low + high)
            mid_price = price_from_sigma(mid)
            if mid_price < option_price:
                low = mid
            else:
                high = mid
        return max(0.5 * (low + high), min_sigma)

    def _reservation_price(self, fair_price: float, position: int) -> float:
        inventory_shift = self._clip(
            float(self.TICK_MM_INVENTORY_SKEW) * float(position),
            -float(self.TICK_MM_MAX_SKEW),
            float(self.TICK_MM_MAX_SKEW),
        )
        return float(fair_price) - inventory_shift

    def _tick_quotes(
        self,
        order_depth: OrderDepth,
        reservation_price: float,
    ) -> Tuple[int, int]:
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)

        bid_price = int(math.floor(float(reservation_price) - float(self.TICK_MM_BID_TICKS)))
        ask_price = int(math.ceil(float(reservation_price) + float(self.TICK_MM_ASK_TICKS)))

        bid_price = min(bid_price, best_ask - 1)
        ask_price = max(ask_price, best_bid + 1)

        if bid_price >= ask_price:
            bid_price = int(math.floor(float(reservation_price) - 1.0))
            ask_price = int(math.ceil(float(reservation_price) + 1.0))
            bid_price = min(bid_price, best_ask - 1)
            ask_price = max(ask_price, best_bid + 1)

        return bid_price, ask_price

    # ---- Shared quoting / math helpers ----
    def _erf_target_inventory(self, mid: float) -> int:
        return int(round(-float(self.HYDR_ERF_TARGET_SCALE) * self._hydr_erf_value(mid)))

    def _is_hydr_tail(self, mid: float) -> bool:
        return abs(self._hydr_erf_value(mid)) >= float(self.HYDR_ERF_TAIL_ABS)

    def _hydr_erf_value(self, mid: float) -> float:
        width = max(1e-9, float(self.HYDR_ERF_WIDTH))
        z = (mid - float(self.HYDR_ERF_CENTER)) / width
        return math.erf(z)

    def _smooth_hydr_target(self, position: int, raw_target: int, limit: int, is_tail: bool) -> int:
        step = int(self.HYDR_TAIL_MAX_STEP if is_tail else self.HYDR_NORMAL_MAX_STEP)
        if abs(position) > limit:
            step = max(step, int(self.HYDR_OVER_LIMIT_UNWIND_STEP))
        target = position + int(self._clip(raw_target - position, -step, step))
        return max(-limit, min(limit, target))

    def _smooth_target(
        self,
        position: int,
        raw_target: int,
        limit: int,
        is_tail: bool,
        normal_max_step: int,
        tail_max_step: int,
        over_limit_unwind_step: int,
    ) -> int:
        step = int(tail_max_step if is_tail else normal_max_step)
        if abs(position) > limit:
            step = max(step, int(over_limit_unwind_step))
        target = position + int(self._clip(raw_target - position, -step, step))
        return max(-limit, min(limit, target))

    def _passive_quotes(
        self,
        order_depth: OrderDepth,
        reservation_price: float,
        quote_width: float,
    ) -> Tuple[int, int]:
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)

        bid_price = int(math.floor(reservation_price - quote_width))
        ask_price = int(math.ceil(reservation_price + quote_width))

        bid_price = min(bid_price, best_ask - 1)
        ask_price = max(ask_price, best_bid + 1)

        if bid_price >= ask_price:
            mid = 0.5 * (best_bid + best_ask)
            bid_price = int(math.floor(mid - 1.0))
            ask_price = int(math.ceil(mid + 1.0))

        return bid_price, ask_price

    def _quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int, float]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        return best_bid, best_ask, 0.5 * (best_bid + best_ask)

    def _erf_value(self, signal_value: float, center: float, width: float) -> float:
        width = max(1e-9, float(width))
        z = (float(signal_value) - float(center)) / width
        return math.erf(z)

    def _clip(self, value: float, low: float, high: float) -> float:
        return max(low, min(high, float(value)))

    # ---- traderData ----
    def _read_trader_data(self, raw: str) -> Dict[str, object]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except Exception:
            return {}
        if not isinstance(parsed, dict):
            return {}

        out: Dict[str, object] = {}
        allowed_keys = {
            "hydr_fair",
            "hydr_signal_pos",
            "velv_fair",
            "prev_spot_mid",
            "spot_drift_ema",
            "tv_fair_VEV_4000",
            "vev4000_ewm_fair",
            "vev4000_signal_pos",
        }
        for key, value in parsed.items():
            key_str = str(key)
            if key_str in allowed_keys:
                numeric = self._sanitize_number(value, default=None)
                if numeric is not None:
                    out[key_str] = numeric
                continue

            if key_str.startswith("parcels_"):
                symbol = key_str[len("parcels_") :]
                if symbol in self.VEV_OPTION_TRADE_PRODUCTS and isinstance(value, list):
                    out[key_str] = value
                continue

            if key_str.startswith("last_entry_ts_"):
                symbol = key_str[len("last_entry_ts_") :]
                if symbol in self.VEV_OPTION_TRADE_PRODUCTS:
                    numeric = self._sanitize_number(value, default=None)
                    if numeric is not None:
                        out[key_str] = numeric
        return out

    def _write_trader_data(self, trader_data: Dict[str, object]) -> str:
        compact: Dict[str, object] = {}

        for key in ("hydr_fair", "velv_fair", "prev_spot_mid", "spot_drift_ema", "tv_fair_VEV_4000", "vev4000_ewm_fair"):
            numeric = self._sanitize_number(trader_data.get(key), default=None)
            if numeric is not None:
                compact[key] = round(numeric, 6)

        for key in ("hydr_signal_pos", "vev4000_signal_pos"):
            numeric = self._sanitize_number(trader_data.get(key), default=None)
            if numeric is not None:
                compact[key] = int(round(numeric))

        for symbol in self.VEV_OPTION_TRADE_PRODUCTS:
            parcel_key = self._vev_option_parcel_key(symbol)
            parcels = trader_data.get(parcel_key)
            if isinstance(parcels, list):
                cleaned = self._vev_option_active_parcels(parcels, -1)
                if cleaned:
                    compact[parcel_key] = [
                        [int(expiry), int(quantity)]
                        for expiry, quantity in cleaned
                    ]

            last_entry_key = self._vev_option_last_entry_key(symbol)
            numeric = self._sanitize_number(trader_data.get(last_entry_key), default=None)
            if numeric is not None:
                compact[last_entry_key] = int(round(numeric))

        return json.dumps(compact, separators=(",", ":"))

    def _sanitize_number(self, value, default):
        try:
            numeric = float(value)
        except Exception:
            return default
        if not math.isfinite(numeric):
            return default
        return numeric
