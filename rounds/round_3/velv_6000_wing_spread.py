from pathlib import Path
import json
import math
import sys
from typing import Dict, List


CURRENT_DIR = Path(__file__).resolve().parent
ROOT = CURRENT_DIR.parents[1]
ARCHIVE_DIR = CURRENT_DIR / "archived" / "velv"
for path in (CURRENT_DIR, ARCHIVE_DIR, ROOT, ROOT / "schemas"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from datamodel import OrderDepth, TradingState
from velv_black_scholes_mm import Trader as BaseTrader


class Trader(BaseTrader):
    ROUND3_TRADING_DAY = 3
    ROUND3_TTE_BY_DAY = {
        0: 8.0,
        1: 7.0,
        2: 6.0,
        3: 5.0,
    }

    ENABLE_MM_LAYER = False
    ENABLE_BS_LAYER = True
    ENABLE_DELTA_HEDGE = True

    TTE_DAYS = ROUND3_TTE_BY_DAY[ROUND3_TRADING_DAY]
    BS_VOL_MODEL = "seg_core_pchip"

    LONG_SPREAD_LOW_PRODUCT = "VEV_5100"
    LONG_SPREAD_HIGH_PRODUCT = "VEV_6000"
    LONG_CALL_SPREAD_EDGE = 1.0
    ACTIVE_VOUCHER_LIMIT = 300
    SPREAD_ORDER_SIZE = 3
    HEDGE_DEADBAND = 12.0
    DELTA_HEDGE_PRODUCTS = ("VEV_5100", "VEV_6000")

    SHORT_5300_5400_EDGE = 999.0
    THEORY_SINGLE_EDGE = 999.0
    THEORY_BFLY_EDGE = 999.0

    # Historical round-3 files have 10,000 evenly spaced timestamps per day.
    RV_WINDOW_STEPS = 500.0
    RV_EMA_ALPHA = 2.0 / (RV_WINDOW_STEPS + 1.0)
    RV_STEPS_PER_DAY = 10000.0
    RV_ANNUAL_STEPS = 365.0 * RV_STEPS_PER_DAY
    WING_IV_GAP_MIN = 0.20
    WING_RV_GAP_MIN = 0.05
    # For a wing we intend to sell, signal on executable bid rather than a 0.5
    # mid from a fragile 0/1 quote. This is intentionally conservative.
    WING_SIGNAL_PRICE_MODE = "bid"
    WING_REQUIRE_POSITIVE_BID = True

    def _run_bs_layer(
        self,
        state: TradingState,
        result: Dict[str, List],
        trader_data: Dict[str, float],
        planned_positions: Dict[str, int],
    ) -> None:
        valuation = self._build_bs_valuation(state.order_depths, trader_data)
        if valuation is None:
            return
        fair, delta = valuation

        spot_quote = self._quote(state.order_depths.get(self.UNDERLYING))
        high_quote = self._quote(state.order_depths.get(self.LONG_SPREAD_HIGH_PRODUCT))
        if spot_quote is None or high_quote is None:
            return

        _, _, spot_mid = spot_quote
        high_bid, high_ask, high_mid = high_quote
        high_strike = self.STRIKES[self.LONG_SPREAD_HIGH_PRODUCT]
        signal_price = self._wing_signal_price(high_bid, high_ask, high_mid)
        raw_iv_high = self._implied_vol_call(spot_mid, high_strike, self._tte_years(), signal_price)
        if raw_iv_high is None or not math.isfinite(raw_iv_high):
            return
        raw_iv_high = self._clip(raw_iv_high, self.MIN_SIGMA, self.MAX_SIGMA)
        raw_iv_mid = self._implied_vol_call(spot_mid, high_strike, self._tte_years(), high_mid)
        if raw_iv_mid is not None and math.isfinite(raw_iv_mid):
            raw_iv_mid = self._clip(raw_iv_mid, self.MIN_SIGMA, self.MAX_SIGMA)
        else:
            raw_iv_mid = raw_iv_high

        model_sigma_high = trader_data.get(
            self._sigma_state_key_for_model(self.LONG_SPREAD_HIGH_PRODUCT),
            self.BASE_SIGMA,
        )
        wing_gap = raw_iv_high - float(model_sigma_high)

        rv_sigma = self._update_realized_vol_ema(trader_data, float(spot_mid))
        rv_gap = raw_iv_high - rv_sigma
        spread_fair = float(fair[self.LONG_SPREAD_LOW_PRODUCT]) - float(fair[self.LONG_SPREAD_HIGH_PRODUCT])
        low_quote = self._quote(state.order_depths.get(self.LONG_SPREAD_LOW_PRODUCT))
        if low_quote is None:
            return
        _, low_ask, _ = low_quote
        spread_market = float(low_ask) - float(high_bid)
        spread_edge = spread_fair - spread_market

        signal_pass = wing_gap >= float(self.WING_IV_GAP_MIN) and rv_gap >= float(self.WING_RV_GAP_MIN)
        self._update_wing_diagnostics(
            trader_data=trader_data,
            timestamp=int(state.timestamp),
            high_bid=float(high_bid),
            high_ask=float(high_ask),
            signal_price=float(signal_price),
            raw_iv_signal=float(raw_iv_high),
            raw_iv_mid=float(raw_iv_mid),
            model_sigma=float(model_sigma_high),
            rv_sigma=float(rv_sigma),
            wing_gap=float(wing_gap),
            rv_gap=float(rv_gap),
            spread_market=float(spread_market),
            spread_fair=float(spread_fair),
            spread_edge=float(spread_edge),
            signal_pass=bool(signal_pass),
        )

        order_accumulator: Dict[str, int] = {}
        # The wing gates are only a pre-filter. The inherited spread helper still
        # checks the actual protected spread edge:
        #   fair(5100-6000) - market_cost(5100-6000) >= LONG_CALL_SPREAD_EDGE
        if signal_pass:
            self._trade_long_spread(
                low_product=str(self.LONG_SPREAD_LOW_PRODUCT),
                high_product=str(self.LONG_SPREAD_HIGH_PRODUCT),
                edge_threshold=float(self.LONG_CALL_SPREAD_EDGE),
                order_depths=state.order_depths,
                fair=fair,
                planned_positions=planned_positions,
                order_accumulator=order_accumulator,
            )

        self._flush_accumulated_orders(state.order_depths, result, order_accumulator)

        if bool(self.ENABLE_DELTA_HEDGE):
            hedge_order = self._build_delta_hedge_order(
                order_depth=state.order_depths.get(self.UNDERLYING),
                planned_positions=planned_positions,
                delta=delta,
            )
            if hedge_order is not None:
                result[self.UNDERLYING].append(hedge_order)

    def _update_realized_vol_ema(self, trader_data: Dict[str, float], spot_mid: float) -> float:
        prev_spot = trader_data.get("wing_prev_spot")
        prev_var = trader_data.get("wing_var_ema")
        if prev_var is None:
            prev_var = self.BASE_SIGMA * self.BASE_SIGMA / float(self.RV_ANNUAL_STEPS)

        if prev_spot is not None and prev_spot > 0.0 and spot_mid > 0.0:
            log_ret = math.log(float(spot_mid) / float(prev_spot))
            step_var = log_ret * log_ret
            var_ema = float(self.RV_EMA_ALPHA) * step_var + (1.0 - float(self.RV_EMA_ALPHA)) * float(prev_var)
        else:
            var_ema = float(prev_var)

        trader_data["wing_prev_spot"] = float(spot_mid)
        trader_data["wing_var_ema"] = float(var_ema)

        sigma = math.sqrt(max(var_ema, 0.0) * float(self.RV_ANNUAL_STEPS))
        return self._clip(sigma, self.MIN_SIGMA, self.MAX_SIGMA)

    def _wing_signal_price(self, high_bid: int, high_ask: int, high_mid: float) -> float:
        mode = str(self.WING_SIGNAL_PRICE_MODE)
        if mode == "bid":
            if bool(self.WING_REQUIRE_POSITIVE_BID) and int(high_bid) <= 0:
                return 0.0
            return float(high_bid)
        if mode == "ask":
            return float(high_ask)
        return float(high_mid)

    def _update_wing_diagnostics(
        self,
        trader_data: Dict[str, float],
        timestamp: int,
        high_bid: float,
        high_ask: float,
        signal_price: float,
        raw_iv_signal: float,
        raw_iv_mid: float,
        model_sigma: float,
        rv_sigma: float,
        wing_gap: float,
        rv_gap: float,
        spread_market: float,
        spread_fair: float,
        spread_edge: float,
        signal_pass: bool,
    ) -> None:
        trader_data["wing_diag_timestamp"] = float(timestamp)
        trader_data["wing_diag_high_bid"] = float(high_bid)
        trader_data["wing_diag_high_ask"] = float(high_ask)
        trader_data["wing_diag_signal_price"] = float(signal_price)
        trader_data["wing_diag_raw_iv_signal"] = float(raw_iv_signal)
        trader_data["wing_diag_raw_iv_mid"] = float(raw_iv_mid)
        trader_data["wing_diag_model_sigma"] = float(model_sigma)
        trader_data["wing_diag_rv_sigma"] = float(rv_sigma)
        trader_data["wing_diag_wing_gap"] = float(wing_gap)
        trader_data["wing_diag_rv_gap"] = float(rv_gap)
        trader_data["wing_diag_spread_market"] = float(spread_market)
        trader_data["wing_diag_spread_fair"] = float(spread_fair)
        trader_data["wing_diag_spread_edge"] = float(spread_edge)
        trader_data["wing_diag_signal_pass"] = 1.0 if signal_pass else 0.0

    def _sigma_state_key_for_model(self, product: str) -> str:
        model = str(self.BS_VOL_MODEL)
        if model == "past_pchip_bins":
            return f"past_pchip_{product}"
        if model == "seg_core_pchip":
            return f"segcore_sigma_{product}"
        if model == "seg_no_itm_pchip":
            return f"segall_sigma_{product}"
        if model == "blend_eff_roll":
            return f"roll_{product}"
        if model == "smile_eff":
            return f"smile_{product}"
        return f"segcore_sigma_{product}"

    def _read_trader_data(self, raw: str) -> Dict[str, float]:
        output = super()._read_trader_data(raw)
        if not raw:
            return output
        try:
            parsed = json.loads(raw)
        except Exception:
            return output
        if not isinstance(parsed, dict):
            return output
        for key, value_raw in parsed.items():
            if not isinstance(key, str) or not key.startswith("wing_"):
                continue
            value = self._sanitize_number(value_raw, default=None)
            if value is not None:
                output[key] = value
        return output

    def _write_trader_data(self, trader_data: Dict[str, float]) -> str:
        compact = json.loads(super()._write_trader_data(trader_data))
        for key in sorted(trader_data):
            if not isinstance(key, str) or not key.startswith("wing_"):
                continue
            value = self._sanitize_number(trader_data.get(key), default=None)
            if value is not None:
                compact[key] = round(float(value), 8)
        return json.dumps(compact, separators=(",", ":"))
