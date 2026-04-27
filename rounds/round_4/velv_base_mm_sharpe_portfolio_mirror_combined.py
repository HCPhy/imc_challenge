"""
Round 4 VELVETFRUIT_EXTRACT bot: base ERF MM + Sharpe-portfolio mirror.

The mirror layer follows a long/short portfolio of named traders using the
VELVETFRUIT_EXTRACT Sharpe weights from the research notebook, while the MM
layer reuses the archived VELV base market maker logic.

We split the 200-lot position cap:

    mirror_limit = round(MIRROR_BUDGET_FRACTION * 200)
    mm_limit     = 200 - mirror_limit

The mirror layer keeps its own position estimate and fractional signal carry in
traderData. The MM layer trades the residual budget.
"""
from pathlib import Path
import json
import math
import sys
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

    # 0.0 -> pure MM, 1.0 -> pure mirror. Round-4 sweep found the best tested
    # split at mirror_limit = 62 lots out of 200 total.
    MIRROR_BUDGET_FRACTION: float = 0.31

    # Keep the pure mirror's best-tested scale fixed while we tune the split.
    SIGNAL_SCALE: float = 1.9

    TRADER_WEIGHTS: Dict[str, float] = {
        "Mark 01": 0.2356,
        "Mark 14": 0.1876,
        "Mark 49": 0.0456,
        "Mark 22": 0.0372,
        "Mark 67": -0.0406,
        "Mark 55": -0.4534,
    }

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {}

        symbol = self.UNDERLYING
        full_limit = int(self.POSITION_LIMITS[symbol])
        mirror_share = self._clip(float(self.MIRROR_BUDGET_FRACTION), 0.0, 1.0)
        mirror_limit = int(round(mirror_share * full_limit))
        mm_limit = max(0, full_limit - mirror_limit)

        mirror_pos = int(round(trader_data.get("velv_mirror_pos", 0.0)))
        signal_carry = float(trader_data.get("velv_signal_carry", 0.0))

        tape = state.market_trades.get(symbol, [])
        mirror_orders, mirror_pos, signal_carry = self._mirror_orders(
            tape=tape,
            mirror_pos=mirror_pos,
            mirror_limit=mirror_limit,
            signal_carry=signal_carry,
        )
        trader_data["velv_mirror_pos"] = float(mirror_pos)
        trader_data["velv_signal_carry"] = float(signal_carry)

        mm_orders: List[Order] = []
        order_depth = state.order_depths.get(symbol)
        if order_depth is not None and mm_limit > 0:
            quote = self._quote(order_depth)
            if quote is not None:
                _, _, mid = quote
                full_pos = int(state.position.get(symbol, 0))
                mm_pos = full_pos - mirror_pos
                mm_orders, signal_fair = self._trade_erf_mm(
                    product=symbol,
                    order_depth=order_depth,
                    position=mm_pos,
                    previous_signal_fair=trader_data.get("velv_fair"),
                    signal_value=float(mid),
                    quote_offset=0.0,
                    fair_adjustment=0.0,
                    alpha=self._velv_alpha,
                    active_limit=int(mm_limit),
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
                    trader_data["velv_fair"] = signal_fair

        if mirror_orders or mm_orders:
            result[symbol] = mirror_orders + mm_orders

        return result, 0, self._write_trader_data(trader_data)

    def _mirror_orders(
        self,
        tape,
        mirror_pos: int,
        mirror_limit: int,
        signal_carry: float,
    ) -> Tuple[List[Order], int, float]:
        if mirror_limit <= 0:
            return [], mirror_pos, signal_carry

        signal, ref_price = self._mirror_signal(tape)
        raw_signal = float(self.SIGNAL_SCALE) * float(signal) + float(signal_carry)
        signal_int = self._truncate_toward_zero(raw_signal)
        new_carry = raw_signal - float(signal_int)

        if signal_int == 0 or ref_price <= 0.0:
            return [], mirror_pos, new_carry

        price = int(round(ref_price))
        if signal_int > 0:
            qty = min(signal_int, mirror_limit - mirror_pos)
            if qty > 0:
                return [Order(self.UNDERLYING, price, qty)], mirror_pos + qty, new_carry
        else:
            qty = min(-signal_int, mirror_limit + mirror_pos)
            if qty > 0:
                return [Order(self.UNDERLYING, price, -qty)], mirror_pos - qty, new_carry
        return [], mirror_pos, new_carry

    def _mirror_signal(self, tape) -> Tuple[float, float]:
        net = 0.0
        notional = 0.0
        gross = 0.0

        for trade in tape:
            qty = int(trade.quantity)
            price = float(trade.price)
            buyer_weight = float(self.TRADER_WEIGHTS.get(str(trade.buyer), 0.0))
            seller_weight = float(self.TRADER_WEIGHTS.get(str(trade.seller), 0.0))

            contrib = qty * (buyer_weight - seller_weight)
            if contrib == 0.0:
                continue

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
        allowed_keys = {"velv_fair", "velv_mirror_pos", "velv_signal_carry"}
        for key, value in parsed.items():
            key_str = str(key)
            if key_str not in allowed_keys:
                continue
            numeric = self._sanitize_number(value, default=None)
            if numeric is not None:
                out[key_str] = numeric
        return out

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact: Dict[str, float] = {}

        fair = self._sanitize_number(trader_data.get("velv_fair"), default=None)
        if fair is not None:
            compact["velv_fair"] = round(fair, 6)

        mirror_pos = self._sanitize_number(trader_data.get("velv_mirror_pos"), default=None)
        if mirror_pos is not None:
            compact["velv_mirror_pos"] = int(round(mirror_pos))

        signal_carry = self._sanitize_number(trader_data.get("velv_signal_carry"), default=None)
        if signal_carry is not None:
            compact["velv_signal_carry"] = round(signal_carry, 6)

        return json.dumps(compact, separators=(",", ":"))
