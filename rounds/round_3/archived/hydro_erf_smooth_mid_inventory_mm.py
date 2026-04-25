import json
from typing import Dict

from hydro_erf_inventory_mm import Trader as ErfTrader


class SmoothMidTargetMixin:
    # Marked suboptimal in docs/round3_hydro_strategy.md. Keep as a comparison
    # bot, not as the promoted HYDRO implementation.
    # Variant B: keep the tuned erf inventory curve, but feed it a smoothed mid.
    # Live BBO is still used by the execution logic; only the slow inventory
    # target is de-jittered.
    HYDR_TARGET_MID_SPAN = 20
    HYDR_TARGET_MID_USE_PREVIOUS = 1

    def __init__(self):
        super().__init__()
        self._hydr_target_mid_state = None
        self._hydr_target_mid_input = None

    def _trade_hydr(self, order_depth, position, previous_fair, previous_signal):
        self._hydr_target_mid_input = None
        if order_depth.buy_orders and order_depth.sell_orders:
            best_bid = max(order_depth.buy_orders)
            best_ask = min(order_depth.sell_orders)
            mid = 0.5 * (best_bid + best_ask)

            previous_target_mid = self._sanitize_number(
                getattr(self, "_hydr_target_mid_state", None),
                default=None,
            )
            updated_target_mid = self._update_hydr_target_mid_state(mid, previous_target_mid)

            use_previous = int(self.HYDR_TARGET_MID_USE_PREVIOUS) != 0
            if use_previous and previous_target_mid is not None:
                self._hydr_target_mid_input = previous_target_mid
            else:
                self._hydr_target_mid_input = updated_target_mid

        return super()._trade_hydr(
            order_depth=order_depth,
            position=position,
            previous_fair=previous_fair,
            previous_signal=previous_signal,
        )

    def _linear_hydr_target(self, mid: float) -> int:
        target_mid = self._sanitize_number(getattr(self, "_hydr_target_mid_input", None), default=mid)
        return super()._linear_hydr_target(target_mid)

    def _update_hydr_target_mid_state(self, mid: float, previous_target_mid):
        if previous_target_mid is None:
            target_mid = float(mid)
        else:
            alpha = 2.0 / (float(self.HYDR_TARGET_MID_SPAN) + 1.0)
            target_mid = alpha * float(mid) + (1.0 - alpha) * float(previous_target_mid)

        self._hydr_target_mid_state = target_mid
        return target_mid

    def _read_trader_data(self, raw: str) -> Dict[str, float]:
        trader_data = super()._read_trader_data(raw)
        if not raw:
            return trader_data

        try:
            parsed = json.loads(raw)
        except Exception:
            return trader_data
        if not isinstance(parsed, dict):
            return trader_data

        target_mid = self._sanitize_number(parsed.get("hydr_target_mid"), default=None)
        if target_mid is not None:
            self._hydr_target_mid_state = target_mid

        return trader_data

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        raw = super()._write_trader_data(trader_data)
        try:
            compact = json.loads(raw) if raw else {}
        except Exception:
            compact = {}
        if not isinstance(compact, dict):
            compact = {}

        target_mid = self._sanitize_number(getattr(self, "_hydr_target_mid_state", None), default=None)
        if target_mid is not None:
            compact["hydr_target_mid"] = round(target_mid, 6)

        return json.dumps(compact, separators=(",", ":"))


class Trader(SmoothMidTargetMixin, ErfTrader):
    pass
