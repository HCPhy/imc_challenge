"""
Round 4 VELVETFRUIT_EXTRACT bot: rank-1 SVD(A) signal with Hydro-style
score-aware sizing + tail-only ERF MM.

Compared with the earlier linear VELV signal sleeve, this variant maps the
aggregated SVD score into order size through a tunable score-to-size curve.
The goal is to keep low-confidence states from crowding inventory so that rare
high-score events still have room to trade.
"""
from pathlib import Path
import json
import math
import sys
from bisect import bisect_right
from typing import Dict, List, Tuple


CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parents[1]
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datamodel import Order, TradingState
from rounds.round_3.archived.inventory_erf_mm_base import BaseTrader


class Trader(BaseTrader):
    ENABLE_VELV_LAYER = False

    # ---- SVD signal sleeve ----
    SIGNAL_SCALE: float = 0.8
    SCORE_THRESHOLD: float = 0.0
    ENTRY_ABS_SIGNAL: float = 20.0
    SIGNAL_PER_LOT: float = 0.75
    SIZE_POWER: float = 1.0
    MIN_ACTIVE_SIZE: int = 2
    SIGNAL_MAX_ORDER_SIZE: int = 100

    BIN_EDGES = [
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
    ]

    BUY_ALPHA: Dict[str, List[float]] = {
        "Mark 01": [14.7888, 0.0, 13.0032, 11.1912, 9.5921, 5.2584, 0.0930, -3.2926, -9.9300, -18.1913, -22.8291, 0.0],
        "Mark 14": [15.2982, 13.8426, 15.5320, 9.7113, 7.8070, 4.9501, 0.0844, -2.9497, -11.2524, -20.2490, -16.6986, 0.0],
        "Mark 22": [0.0, 0.0, 0.0, 10.6503, 10.6785, 5.4716, 0.0, -3.1744, 0.0, 0.0, 0.0, 0.0],
        "Mark 38": [0.0] * 12,
        "Mark 49": [0.0, 0.0, 0.0, 0.0, 0.0, 4.3097, 0.0662, 0.0, -5.1955, 0.0, 0.0, 0.0],
        "Mark 55": [0.0, 15.3579, 19.1525, 13.5217, 10.2001, 5.5166, 0.0992, -2.9765, -9.5883, -14.6679, -17.3300, -15.1439],
        "Mark 67": [0.0, 0.0, 7.1398, 8.8583, 4.3083, 2.5384, 0.0390, -1.3413, -4.7219, -6.9293, -8.2912, 0.0],
    }
    SELL_ALPHA: Dict[str, List[float]] = {
        "Mark 01": [0.0, -19.0786, -21.2793, -14.7893, -10.4049, -5.7510, -0.2349, 3.0663, 10.1409, 14.5455, 16.7303, 0.0],
        "Mark 14": [0.0, -17.0917, -16.2571, -12.8535, -8.7882, -4.8193, -0.2168, 2.8248, 8.9013, 13.9020, 16.1888, 6.8191],
        "Mark 22": [0.0, 0.0, -7.4500, -11.1853, -5.8655, -3.2334, -0.1314, 1.9661, 6.1494, 9.3938, 8.3694, 0.0],
        "Mark 38": [0.0] * 12,
        "Mark 49": [0.0, 0.0, 0.0, -4.9948, -2.5165, -1.7129, -0.0639, 0.8110, 3.1709, 5.3061, 0.0, 0.0],
        "Mark 55": [-16.7480, -20.4820, -14.9552, -11.1117, -8.4439, -5.0612, -0.2177, 3.2566, 11.1210, 20.1594, 18.6389, 0.0],
        "Mark 67": [0.0] * 12,
    }

    # ---- Tail MM activation ----
    TAIL_MM_PRICE_TRIGGER: float = 25.0
    TAIL_MM_POSITION_TRIGGER: int = 0
    TAIL_MM_REQUIRE_BOTH: bool = True
    TAIL_MM_ACTIVE_LIMIT: int = 160

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {}

        symbol = self.UNDERLYING
        position = int(state.position.get(symbol, 0))
        limit = int(self.POSITION_LIMITS[symbol])

        signal_orders, signal_delta = self._signal_orders(
            tape=state.market_trades.get(symbol, []),
            position=position,
            limit=limit,
        )

        mm_orders: List[Order] = []
        order_depth = state.order_depths.get(symbol)
        quote = self._quote(order_depth)
        if quote is not None:
            _, _, mid = quote
            activation_position = position + signal_delta
            if self._tail_mm_should_activate(mid=float(mid), position=activation_position):
                mm_orders, signal_fair = self._trade_erf_mm(
                    product=symbol,
                    order_depth=order_depth,
                    position=activation_position,
                    previous_signal_fair=trader_data.get("velv_fair"),
                    signal_value=float(mid),
                    quote_offset=0.0,
                    fair_adjustment=0.0,
                    alpha=self._velv_alpha,
                    active_limit=int(self.TAIL_MM_ACTIVE_LIMIT),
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
                if signal_fair is not None:
                    trader_data["velv_fair"] = float(signal_fair)

        combined_orders = self._clip_orders_to_limit(
            position=position,
            limit=limit,
            orders=signal_orders + mm_orders,
        )
        if combined_orders:
            result[symbol] = combined_orders

        return result, 0, self._write_trader_data(trader_data)

    def _signal_orders(
        self,
        tape,
        position: int,
        limit: int,
    ) -> Tuple[List[Order], int]:
        signal, ref_price = self._signal(tape)
        signed_size = self._size_from_signal(float(self.SIGNAL_SCALE) * float(signal))

        if signed_size == 0 or ref_price <= 0.0:
            return [], 0

        price = int(round(ref_price))
        if signed_size > 0:
            quantity = min(signed_size, limit - position)
            if quantity > 0:
                return [Order(self.UNDERLYING, price, quantity)], quantity
        else:
            quantity = min(-signed_size, limit + position)
            if quantity > 0:
                return [Order(self.UNDERLYING, price, -quantity)], -quantity
        return [], 0

    def _signal(self, tape) -> Tuple[float, float]:
        net = 0.0
        notional = 0.0
        gross = 0.0

        for trade in tape:
            qty = int(trade.quantity)
            price = float(trade.price)
            bin_index = self._price_bin_index(price)
            if bin_index is None:
                continue

            buyer_alpha = self._alpha(self.BUY_ALPHA, str(trade.buyer), bin_index)
            seller_alpha = self._alpha(self.SELL_ALPHA, str(trade.seller), bin_index)
            score = buyer_alpha - seller_alpha
            if abs(score) < float(self.SCORE_THRESHOLD):
                continue

            contrib = float(qty) * float(score)
            net += contrib
            notional += abs(contrib) * price
            gross += abs(contrib)

        ref_price = notional / gross if gross else 0.0
        return net, ref_price

    def _size_from_signal(self, signal: float) -> int:
        abs_signal = abs(float(signal))
        if abs_signal <= float(self.ENTRY_ABS_SIGNAL):
            return 0

        base_units = (abs_signal - float(self.ENTRY_ABS_SIGNAL)) / max(float(self.SIGNAL_PER_LOT), 1e-9)
        raw_size = math.ceil(base_units ** float(self.SIZE_POWER))
        raw_size = max(int(self.MIN_ACTIVE_SIZE), raw_size)
        raw_size = min(int(self.SIGNAL_MAX_ORDER_SIZE), raw_size)

        if signal > 0.0:
            return raw_size
        if signal < 0.0:
            return -raw_size
        return 0

    def _tail_mm_should_activate(self, mid: float, position: int) -> bool:
        price_tail = abs(float(mid) - float(self.VELV_ERF_CENTER)) >= float(self.TAIL_MM_PRICE_TRIGGER)
        position_tail = abs(int(position)) >= int(self.TAIL_MM_POSITION_TRIGGER)
        if bool(self.TAIL_MM_REQUIRE_BOTH):
            return price_tail and position_tail
        return price_tail or position_tail

    def _clip_orders_to_limit(self, position: int, limit: int, orders: List[Order]) -> List[Order]:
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
                    clipped.append(Order(order.symbol, px, take))
                    used_buy += take
            elif qty < 0:
                allowed = sell_headroom - used_sell
                if allowed <= 0:
                    continue
                take = min(-qty, allowed)
                if take > 0:
                    clipped.append(Order(order.symbol, px, -take))
                    used_sell += take
        return clipped

    def _price_bin_index(self, price: float):
        if price < self.BIN_EDGES[0] or price > self.BIN_EDGES[-1]:
            return None
        idx = bisect_right(self.BIN_EDGES, price) - 1
        return max(0, min(len(self.BIN_EDGES) - 2, idx))

    def _alpha(self, alpha_map: Dict[str, List[float]], trader: str, bin_index: int) -> float:
        values = alpha_map.get(trader)
        if values is None:
            return 0.0
        return float(values[bin_index])

    def _read_trader_data(self, raw: str) -> Dict[str, float]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except Exception:
            return {}
        if not isinstance(parsed, dict):
            return {}

        out: Dict[str, float] = {}
        fair = self._sanitize_number(parsed.get("velv_fair"), default=None)
        if fair is not None:
            out["velv_fair"] = fair
        return out

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact: Dict[str, float] = {}
        fair = self._sanitize_number(trader_data.get("velv_fair"), default=None)
        if fair is not None:
            compact["velv_fair"] = round(fair, 6)
        return json.dumps(compact, separators=(",", ":"))

    def _sanitize_number(self, value, default):
        try:
            numeric = float(value)
        except Exception:
            return default
        if not math.isfinite(numeric):
            return default
        return numeric
