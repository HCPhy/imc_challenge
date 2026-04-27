"""
Standalone round 4 option relative-value bot for the VEV strip.

Idea:
- build a core-call smile every tick from VEV_5000..VEV_5500
- for selected core strikes, compute a leave-one-out fair value from the
  other clean core strikes
- trade only when the current option mid is materially rich/cheap versus that
  fitted fair surface

The notebook validation showed:
- residual-close mean reversion is real
- short horizons do not survive spread
- medium horizons (roughly 5m-10m) do

So this bot opens small "parcels" of risk whenever the same strike still
looks rich/cheap, then lets those parcels age out after a fixed holding period.
That matches the notebook test much better than a single always-on target.
"""
from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Tuple

from bs_option_utils import bs_call_iv_and_greeks, bs_call_price
from datamodel import Order, OrderDepth, TradingState


class Trader:
    UNDERLYING = "VELVETFRUIT_EXTRACT"
    CORE_PRODUCTS: Tuple[str, ...] = (
        "VEV_5000",
        "VEV_5100",
        "VEV_5200",
        "VEV_5300",
        "VEV_5400",
        "VEV_5500",
    )
    TRADE_PRODUCTS: Tuple[str, ...] = ("VEV_5300", "VEV_5500")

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
    STRIKES = {
        "VEV_5000": 5000.0,
        "VEV_5100": 5100.0,
        "VEV_5200": 5200.0,
        "VEV_5300": 5300.0,
        "VEV_5400": 5400.0,
        "VEV_5500": 5500.0,
    }

    # Day-specific TTE is not available in TradingState. Use a constant tenor
    # near the center of the round-4 sample; the signal is primarily
    # cross-sectional, so this approximation is good enough for the RV fit.
    TTE_DAYS = 4.0
    IV_MIN_SIGMA = 0.12
    IV_MAX_SIGMA = 5.0

    MIN_TIME_VALUE = 2.0
    MAX_CORE_SPREAD = 6.0
    MAX_TRADE_SPREAD = 4.0
    MIN_OTHER_POINTS = 4

    # Product-level residual scales calibrated from day 1 in the notebook.
    RESIDUAL_SCALES = {
        "VEV_5200": 1.331755,
        "VEV_5300": 1.651938,
        "VEV_5500": 0.660982,
    }

    ENTRY_Z_BY_SYMBOL = {
        "VEV_5200": 2.4,
        "VEV_5300": 1.5,
        "VEV_5500": 2.25,
    }
    HOLD_TICKS_BY_SYMBOL = {
        "VEV_5200": 300_000,
        "VEV_5300": 600_000,
        "VEV_5500": 600_000,
    }
    ENTRY_COOLDOWN_BY_SYMBOL = {
        "VEV_5200": 10_000,
        "VEV_5300": 10_000,
        "VEV_5500": 20_000,
    }
    MAX_NET_TARGET_BY_SYMBOL = {
        "VEV_5200": 70,
        "VEV_5300": 140,
        "VEV_5500": 140,
    }

    BASE_PARCEL_SIZE_BY_SYMBOL = {
        "VEV_5200": 4,
        "VEV_5300": 6,
        "VEV_5500": 4,
    }
    SIZE_PER_Z_BY_SYMBOL = {
        "VEV_5200": 3.0,
        "VEV_5300": 5.0,
        "VEV_5500": 3.0,
    }
    MAX_PARCEL_SIZE_BY_SYMBOL = {
        "VEV_5200": 16,
        "VEV_5300": 35,
        "VEV_5500": 20,
    }
    ALLOW_LONG_BY_SYMBOL = {
        "VEV_5200": True,
        "VEV_5300": True,
        "VEV_5500": False,
    }
    ALLOW_SHORT_BY_SYMBOL = {
        "VEV_5200": True,
        "VEV_5300": True,
        "VEV_5500": True,
    }

    DAY_END_TS = 999_900
    PRICE_TOL = 1e-6

    def __init__(self):
        self._tte_years = max(float(self.TTE_DAYS) / 365.0, 1e-9)
        self._sqrt_tte = math.sqrt(self._tte_years)

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}

        timestamp = int(state.timestamp)
        spot_quote = self._quote(state.order_depths.get(self.UNDERLYING))
        if spot_quote is None:
            return result, 0, self._write_trader_data(trader_data)
        _, _, spot_mid = spot_quote

        core_snapshot = self._build_core_snapshot(state.order_depths, float(spot_mid))

        for symbol in self.TRADE_PRODUCTS:
            order_depth = state.order_depths.get(symbol)
            if order_depth is None:
                continue

            signal = self._loo_signal_for_symbol(symbol, core_snapshot)
            orders = self._trade_symbol(
                symbol=symbol,
                order_depth=order_depth,
                position=int(state.position.get(symbol, 0)),
                signal=signal,
                trader_data=trader_data,
                timestamp=timestamp,
            )
            if orders:
                result[symbol] = orders

        return result, 0, self._write_trader_data(trader_data)

    def _trade_symbol(
        self,
        symbol: str,
        order_depth: OrderDepth,
        position: int,
        signal: Optional[Dict[str, float]],
        trader_data: Dict[str, float],
        timestamp: int,
    ) -> List[Order]:
        quote = self._quote(order_depth)
        if quote is None:
            return []
        best_bid, best_ask, _ = quote

        pos = int(position)
        limit = int(self.POSITION_LIMITS[symbol])
        parcel_key = self._parcel_key(symbol)
        last_entry_key = self._last_entry_key(symbol)

        active_parcels = self._active_parcels(trader_data.get(parcel_key), timestamp)
        if signal is not None and self._can_open_new_parcel(symbol, trader_data, timestamp):
            z = float(signal["z"])
            if abs(z) >= float(self.ENTRY_Z_BY_SYMBOL[symbol]):
                if z < 0.0 and not bool(self.ALLOW_LONG_BY_SYMBOL[symbol]):
                    z = 0.0
                if z > 0.0 and not bool(self.ALLOW_SHORT_BY_SYMBOL[symbol]):
                    z = 0.0
            if abs(z) >= float(self.ENTRY_Z_BY_SYMBOL[symbol]):
                current_target = sum(quantity for _, quantity in active_parcels)
                signed_qty = self._size_from_z(abs(z), symbol)
                signed_qty = signed_qty if z < 0.0 else -signed_qty
                capped_target = self._clip_target_after_entry(symbol, current_target, signed_qty)
                add_qty = int(capped_target - current_target)
                if add_qty != 0:
                    expiry_ts = int(timestamp) + int(self.HOLD_TICKS_BY_SYMBOL[symbol])
                    active_parcels.append((int(expiry_ts), int(add_qty)))
                    trader_data[last_entry_key] = float(timestamp)

        trader_data[parcel_key] = [[int(expiry), int(quantity)] for expiry, quantity in active_parcels]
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

    def _build_core_snapshot(
        self,
        order_depths: Dict[str, OrderDepth],
        spot_mid: float,
    ) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        if spot_mid <= 0.0:
            return out

        for symbol in self.CORE_PRODUCTS:
            quote = self._quote(order_depths.get(symbol))
            if quote is None:
                continue

            best_bid, best_ask, mid = quote
            strike = float(self.STRIKES[symbol])
            spread = float(best_ask - best_bid)
            intrinsic = max(float(spot_mid) - strike, 0.0)
            time_value = float(mid) - intrinsic

            greeks = bs_call_iv_and_greeks(
                spot=float(spot_mid),
                strike=strike,
                tte_years=self._tte_years,
                option_price=float(mid),
                min_sigma=float(self.IV_MIN_SIGMA),
                max_sigma=float(self.IV_MAX_SIGMA),
            )
            iv = float(greeks.sigma) if greeks is not None else math.nan
            delta = float(greeks.delta) if greeks is not None else math.nan

            lower_bound_violation = float(mid) < intrinsic - float(self.PRICE_TOL)
            upper_bound_violation = float(mid) > float(spot_mid) + float(self.PRICE_TOL)
            quality_gate = (
                greeks is not None
                and spread > 0.0
                and time_value >= float(self.MIN_TIME_VALUE)
                and not lower_bound_violation
                and not upper_bound_violation
            )
            x_mny = math.log(strike / float(spot_mid)) / self._sqrt_tte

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
                "delta": delta,
                "x_mny": x_mny,
                "surface_eligible": bool(quality_gate and spread <= float(self.MAX_CORE_SPREAD)),
                "trade_eligible": bool(quality_gate and spread <= float(self.MAX_TRADE_SPREAD)),
            }
        return out

    def _loo_signal_for_symbol(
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
        if len(other_rows) < int(self.MIN_OTHER_POINTS):
            return None

        unique_strikes = {float(row["strike"]) for row in other_rows}
        if len(unique_strikes) < int(self.MIN_OTHER_POINTS):
            return None

        coeffs = self._solve_weighted_quadratic_fit(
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
            float(self.IV_MIN_SIGMA),
            float(self.IV_MAX_SIGMA),
        )
        fair_price = bs_call_price(
            spot=float(target["spot_mid"]),
            strike=float(target["strike"]),
            tte_years=self._tte_years,
            sigma=float(fair_sigma),
        )
        residual = float(target["mid"]) - float(fair_price)

        scale = self._sanitize_number(self.RESIDUAL_SCALES.get(symbol), default=None)
        if scale is None or scale <= 0.0:
            return None
        z = residual / scale
        desired_size = self._size_from_z(abs(z), symbol)
        return {
            "fair_price": float(fair_price),
            "residual": float(residual),
            "z": float(z),
            "delta": float(target["delta"]),
            "desired_size": float(desired_size),
        }

    def _size_from_z(self, abs_z: float, symbol: str) -> int:
        entry_z = float(self.ENTRY_Z_BY_SYMBOL[symbol])
        if abs_z < entry_z:
            return 0
        base_size = float(self.BASE_PARCEL_SIZE_BY_SYMBOL[symbol])
        size_per_z = float(self.SIZE_PER_Z_BY_SYMBOL[symbol])
        max_size = int(self.MAX_PARCEL_SIZE_BY_SYMBOL[symbol])
        size = int(
            math.ceil(
                base_size
                + max(0.0, abs_z - entry_z) * size_per_z
            )
        )
        return max(int(base_size), min(max_size, size))

    def _quote(self, order_depth: Optional[OrderDepth]) -> Optional[Tuple[int, int, float]]:
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        return best_bid, best_ask, 0.5 * (best_bid + best_ask)

    def _solve_weighted_quadratic_fit(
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

    def _parcel_key(self, symbol: str) -> str:
        return f"parcels_{symbol}"

    def _last_entry_key(self, symbol: str) -> str:
        return f"last_entry_ts_{symbol}"

    def _active_parcels(self, raw_value, timestamp: int) -> List[Tuple[int, int]]:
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

    def _can_open_new_parcel(
        self,
        symbol: str,
        trader_data: Dict[str, object],
        timestamp: int,
    ) -> bool:
        hold_ticks = int(self.HOLD_TICKS_BY_SYMBOL[symbol])
        if int(timestamp) + hold_ticks > int(self.DAY_END_TS):
            return False

        last_entry = self._sanitize_number(trader_data.get(self._last_entry_key(symbol)), default=None)
        if last_entry is None:
            return True
        cooldown = int(self.ENTRY_COOLDOWN_BY_SYMBOL[symbol])
        return int(timestamp) - int(round(last_entry)) >= cooldown

    def _clip_target_after_entry(self, symbol: str, current_target: int, add_qty: int) -> int:
        limit = int(self.MAX_NET_TARGET_BY_SYMBOL[symbol])
        proposed = int(current_target) + int(add_qty)
        return max(-limit, min(limit, proposed))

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
        for symbol in self.TRADE_PRODUCTS:
            parcel_key = self._parcel_key(symbol)
            if isinstance(parsed.get(parcel_key), list):
                out[parcel_key] = parsed.get(parcel_key)

            last_entry_key = self._last_entry_key(symbol)
            numeric = self._sanitize_number(parsed.get(last_entry_key), default=None)
            if numeric is not None:
                out[last_entry_key] = numeric
        return out

    def _write_trader_data(self, trader_data: Dict[str, object]) -> str:
        compact: Dict[str, object] = {}
        for symbol in self.TRADE_PRODUCTS:
            parcel_key = self._parcel_key(symbol)
            parcels = trader_data.get(parcel_key)
            if isinstance(parcels, list):
                cleaned = self._active_parcels(parcels, -1)
                if cleaned:
                    compact[parcel_key] = [[int(expiry), int(quantity)] for expiry, quantity in cleaned]

            last_entry_key = self._last_entry_key(symbol)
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

    def _clip(self, value: float, low: float, high: float) -> float:
        return max(float(low), min(float(high), float(value)))
