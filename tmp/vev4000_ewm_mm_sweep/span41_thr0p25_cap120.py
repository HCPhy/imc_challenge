"""
Round 4 VEV_4000 bot: EWM anomaly layer + tick MM.

This follows the round-1/2 anomaly-plus-MM structure:

1. Build an online EWM fair on VEV_4000's own BBO mid.
2. Aggressively capture cheap asks / rich bids against that fair,
   capped by an anomaly inventory band.
3. Let the existing VEV_4000 tick MM quote around the resulting inventory.

The anomaly layer uses a softer cap than the hard product limit so it does not
pin the book and crowd out the market maker.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parents[1]
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datamodel import Order, TradingState
from rounds.round_4.velv_4000_tick_mm import Trader as TickMMTrader


class Trader(TickMMTrader):
    SYMBOL = "VEV_4000"

    FAIR_SPAN: int = 41
    EDGE_THRESHOLD: float = 0.25
    ANOMALY_ORDER_SIZE: int = 10
    ANOMALY_CAP: int = 120

    def __init__(self):
        super().__init__()
        self._anomaly_alpha = 2.0 / (float(self.FAIR_SPAN) + 1.0)

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}

        order_depth = state.order_depths.get(self.SYMBOL)
        if order_depth is None:
            return result, 0, self._write_trader_data(trader_data)

        quote = self._quote(order_depth)
        if quote is None:
            return result, 0, self._write_trader_data(trader_data)

        best_bid, best_ask, mid_bbo = quote
        position = int(state.position.get(self.SYMBOL, 0))

        prev_fair = trader_data.get("ewm_fair")
        fair_price = float(mid_bbo) if prev_fair is None else (
            float(self._anomaly_alpha) * float(mid_bbo)
            + (1.0 - float(self._anomaly_alpha)) * float(prev_fair)
        )

        anomaly_orders, effective_position = self._anomaly_orders(
            order_depth=order_depth,
            position=position,
            fair_price=float(fair_price),
            best_bid=int(best_bid),
            best_ask=int(best_ask),
        )

        spot_mid, spot_drift_estimate = self._update_spot_state(
            order_depth=state.order_depths.get(self.UNDERLYING),
            trader_data=trader_data,
        )
        sigma_context = None
        if spot_mid is not None and bool(self.ITM_ENABLE_BS_DRIFT):
            sigma_context = self._build_itm_sigma_context(
                order_depths=state.order_depths,
                spot_mid=float(spot_mid),
            )

        mm_orders: List[Order] = []
        if spot_mid is not None:
            mm_orders, mm_fair = self._trade_itm(
                product=self.SYMBOL,
                order_depth=order_depth,
                spot_mid=float(spot_mid),
                spot_drift_estimate=float(spot_drift_estimate),
                position=int(effective_position),
                previous_signal_fair=trader_data.get(f"tv_fair_{self.SYMBOL}"),
                sigma_context=sigma_context,
            )
            if mm_fair is not None:
                trader_data[f"tv_fair_{self.SYMBOL}"] = float(mm_fair)

        trader_data["ewm_fair"] = float(fair_price)
        result[self.SYMBOL] = anomaly_orders + mm_orders
        return result, 0, self._write_trader_data(trader_data)

    def _anomaly_orders(
        self,
        order_depth,
        position: int,
        fair_price: float,
        best_bid: int,
        best_ask: int,
    ) -> Tuple[List[Order], int]:
        orders: List[Order] = []
        effective_position = int(position)

        buy_edge = float(fair_price) - float(best_ask)
        sell_edge = float(best_bid) - float(fair_price)

        if buy_edge > float(self.EDGE_THRESHOLD) and effective_position < int(self.ANOMALY_CAP):
            ask_volume = max(0, -int(order_depth.sell_orders.get(best_ask, 0)))
            buy_qty = min(
                int(self.ANOMALY_ORDER_SIZE),
                ask_volume,
                int(self.ANOMALY_CAP) - effective_position,
            )
            if buy_qty > 0:
                orders.append(Order(self.SYMBOL, int(best_ask), int(buy_qty)))
                effective_position += int(buy_qty)

        if sell_edge > float(self.EDGE_THRESHOLD) and effective_position > -int(self.ANOMALY_CAP):
            bid_volume = max(0, int(order_depth.buy_orders.get(best_bid, 0)))
            sell_qty = min(
                int(self.ANOMALY_ORDER_SIZE),
                bid_volume,
                int(self.ANOMALY_CAP) + effective_position,
            )
            if sell_qty > 0:
                orders.append(Order(self.SYMBOL, int(best_bid), -int(sell_qty)))
                effective_position -= int(sell_qty)

        return orders, effective_position

    def _read_trader_data(self, raw: str) -> Dict[str, float]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except Exception:
            return {}
        if not isinstance(parsed, dict):
            return {}

        compact: Dict[str, float] = {}
        allowed_base_keys = {"ewm_fair", "velv_fair", "prev_spot_mid", "spot_drift_ema"}
        for key, value in parsed.items():
            key_str = str(key)
            if key_str not in allowed_base_keys and not key_str.startswith("tv_fair_"):
                continue
            numeric = self._sanitize_number(value, default=None)
            if numeric is not None:
                compact[key_str] = numeric
        return compact

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact: Dict[str, float] = {}
        for key, value in trader_data.items():
            numeric = self._sanitize_number(value, default=None)
            if numeric is None:
                continue
            compact[str(key)] = numeric
        return json.dumps(compact, separators=(",", ":"))

    def _sanitize_number(self, value, default: Optional[float]):
        try:
            number = float(value)
        except Exception:
            return default
        if number != number:
            return default
        return number
