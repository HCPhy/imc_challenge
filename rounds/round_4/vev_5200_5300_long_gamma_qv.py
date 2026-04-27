"""
Round 4 prototype long-gamma VEV options bot.

Research conclusions baked into this file:
- trade only VEV_5200 and VEV_5300
- use a surface-relative IV residual
      x_t = (C_entry - C_fair) / Vega_entry
  as a cheap/rich filter
- use a round-consistent price-variance forecast
      QV_forecast = mean(dS^2 over past window) * steps_left
  as the gamma-carry driver
- enter when total edge
      gammaCarry + vegaMR - costs
  is positive enough
- hedge with the base commodity using a rebalance band
- hold parcels until day-end

This is intentionally long-gamma only. There is no short-gamma branch.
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
    TRADE_PRODUCTS: Tuple[str, ...] = ("VEV_5200", "VEV_5300")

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

    # TradingState does not expose the round-day tenor directly.
    # Use a centered round-4 approximation for the standalone prototype.
    TTE_DAYS = 6.0
    IV_MIN_SIGMA = 0.12
    IV_MAX_SIGMA = 5.0
    MIN_TIME_VALUE = 2.0
    MAX_CORE_SPREAD = 6.0
    MAX_TRADE_SPREAD = 4.0
    MIN_OTHER_POINTS = 4
    PRICE_TOL = 1e-6

    DAY_END_TS = 999_900
    TIMESTAMP_STEP = 100
    STEPS_PER_DAY = DAY_END_TS // TIMESTAMP_STEP

    QV_LOOKBACK = 600
    QV_MIN_POINTS = 60
    VEGA_MR_RHO = 0.0
    ENTRY_MODE = "taker"  # one of: taker, passive, hybrid
    PASSIVE_PRICE_IMPROVEMENT = 1

    TOTAL_EDGE_BUFFER_BY_SYMBOL = {
        "VEV_5200": 1.00,
        "VEV_5300": 2.00,
    }
    CROSS_TOTAL_EDGE_BUFFER_BY_SYMBOL = {
        "VEV_5200": 4.00,
        "VEV_5300": 5.00,
    }
    EXIT_TOTAL_EDGE_BY_SYMBOL = {
        "VEV_5200": -0.25,
        "VEV_5300": -0.25,
    }
    X_CAP_BY_SYMBOL = {
        "VEV_5200": 0.0,
        "VEV_5300": 0.0,
    }
    EXIT_X_BY_SYMBOL = {
        "VEV_5200": 0.010,
        "VEV_5300": 0.020,
    }
    RICH_EXIT_GAMMA_CARRY_BY_SYMBOL = {
        "VEV_5200": 1.00,
        "VEV_5300": 1.50,
    }
    VEGA_FLOOR_BY_SYMBOL = {
        "VEV_5200": 120.0,
        "VEV_5300": 120.0,
    }
    MIN_STEPS_LEFT_BY_SYMBOL = {
        "VEV_5200": 1000,
        "VEV_5300": 1000,
    }
    ENTRY_COOLDOWN_BY_SYMBOL = {
        "VEV_5200": 5_000,
        "VEV_5300": 5_000,
    }
    MAX_NET_TARGET_BY_SYMBOL = {
        "VEV_5200": 48,
        "VEV_5300": 36,
    }
    BASE_PARCEL_SIZE_BY_SYMBOL = {
        "VEV_5200": 4,
        "VEV_5300": 3,
    }
    SIZE_PER_EDGE_BY_SYMBOL = {
        "VEV_5200": 2.0,
        "VEV_5300": 1.5,
    }
    MAX_PARCEL_SIZE_BY_SYMBOL = {
        "VEV_5200": 14,
        "VEV_5300": 10,
    }

    DELTA_REBALANCE_BAND = 6

    def __init__(self):
        self._tte_years = max(float(self.TTE_DAYS) / 365.0, 1e-9)
        self._sqrt_tte = math.sqrt(self._tte_years)

    def run(self, state: TradingState):
        trader_data = self._read_trader_data(state.traderData)
        timestamp = int(state.timestamp)

        self._reset_for_new_day_if_needed(trader_data, timestamp)

        result: Dict[str, List[Order]] = {product: [] for product in state.order_depths}

        spot_quote = self._quote(state.order_depths.get(self.UNDERLYING))
        if spot_quote is None:
            trader_data["prev_ts"] = timestamp
            return result, 0, self._write_trader_data(trader_data)
        spot_bid, spot_ask, spot_mid = spot_quote

        self._update_spot_history(trader_data, float(spot_mid))
        core_snapshot = self._build_core_snapshot(state.order_depths, float(spot_mid))

        for symbol in self.TRADE_PRODUCTS:
            order_depth = state.order_depths.get(symbol)
            if order_depth is None:
                continue

            signal = self._signal_for_symbol(
                symbol=symbol,
                core_snapshot=core_snapshot,
                spot_bid=float(spot_bid),
                spot_ask=float(spot_ask),
                trader_data=trader_data,
                timestamp=timestamp,
            )
            orders, _ = self._trade_symbol(
                symbol=symbol,
                order_depth=order_depth,
                position=int(state.position.get(symbol, 0)),
                signal=signal,
                trader_data=trader_data,
                timestamp=timestamp,
            )
            if orders:
                result[symbol] = orders

        actual_option_pos = {
            symbol: int(state.position.get(symbol, 0))
            for symbol in self.TRADE_PRODUCTS
        }
        hedge_orders = self._hedge_underlying(
            order_depth=state.order_depths.get(self.UNDERLYING),
            current_base_pos=int(state.position.get(self.UNDERLYING, 0)),
            option_positions=actual_option_pos,
            core_snapshot=core_snapshot,
        )
        if hedge_orders:
            result[self.UNDERLYING] = hedge_orders

        trader_data["prev_ts"] = timestamp
        return result, 0, self._write_trader_data(trader_data)

    def _signal_for_symbol(
        self,
        symbol: str,
        core_snapshot: Dict[str, Dict[str, float]],
        spot_bid: float,
        spot_ask: float,
        trader_data: Dict[str, object],
        timestamp: int,
    ) -> Optional[Dict[str, float]]:
        target = core_snapshot.get(symbol)
        if target is None or not bool(target["trade_eligible"]):
            return None

        hist = trader_data.get("spot_dS2_hist", [])
        if not isinstance(hist, list) or len(hist) < int(self.QV_MIN_POINTS):
            return None

        steps_left = max(0, int((self.DAY_END_TS - int(timestamp)) // self.TIMESTAMP_STEP))
        if steps_left < int(self.MIN_STEPS_LEFT_BY_SYMBOL[symbol]):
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

        mean_dS2 = float(sum(float(x) for x in hist) / len(hist))
        qv_forecast = mean_dS2 * float(steps_left)
        h_years_round = (float(steps_left) / float(self.STEPS_PER_DAY)) / 365.0
        return {
            "fair_price": float(fair_price),
            "fair_sigma": float(fair_sigma),
            "spot_mid": float(target["spot_mid"]),
            "strike": float(target["strike"]),
            "book_bid": float(target["bid"]),
            "book_ask": float(target["ask"]),
            "spread": float(target["spread"]),
            "base_bid": float(spot_bid),
            "base_ask": float(spot_ask),
            "qv_forecast": float(qv_forecast),
            "h_years_round": float(h_years_round),
            "steps_left": float(steps_left),
        }

    def _trade_symbol(
        self,
        symbol: str,
        order_depth: OrderDepth,
        position: int,
        signal: Optional[Dict[str, float]],
        trader_data: Dict[str, object],
        timestamp: int,
    ) -> Tuple[List[Order], int]:
        quote = self._quote(order_depth)
        if quote is None:
            return [], int(position)
        best_bid, best_ask, _ = quote

        pos = int(position)
        limit = int(self.POSITION_LIMITS[symbol])
        parcel_key = self._parcel_key(symbol)
        last_entry_key = self._last_entry_key(symbol)

        active_parcels = self._active_parcels(trader_data.get(parcel_key), timestamp)
        ask_signal = self._entry_signal_at_price(signal, float(best_ask), taker=True) if signal is not None else None
        if active_parcels and ask_signal is not None and self._should_exit_active_parcels(symbol, ask_signal):
            active_parcels = []
        entry_signal = self._choose_entry_signal(symbol, quote, signal)
        if entry_signal is not None and self._can_open_new_parcel(symbol, trader_data, timestamp):
            total_edge = float(entry_signal["total_edge"])
            x_t = float(entry_signal["x_t"])
            if (
                total_edge > float(self.TOTAL_EDGE_BUFFER_BY_SYMBOL[symbol])
                and x_t < float(self.X_CAP_BY_SYMBOL[symbol])
                and float(entry_signal["entry_vega"]) >= float(self.VEGA_FLOOR_BY_SYMBOL[symbol])
            ):
                current_target = sum(quantity for _, quantity in active_parcels)
                add_qty = self._size_from_edge(
                    edge_excess=total_edge - float(self.TOTAL_EDGE_BUFFER_BY_SYMBOL[symbol]),
                    symbol=symbol,
                )
                capped_target = min(
                    int(self.MAX_NET_TARGET_BY_SYMBOL[symbol]),
                    int(current_target) + int(add_qty),
                )
                new_qty = int(capped_target - current_target)
                if new_qty > 0:
                    active_parcels.append((int(self.DAY_END_TS), int(new_qty)))
                    trader_data[last_entry_key] = float(timestamp)

        trader_data[parcel_key] = [[int(expiry), int(quantity)] for expiry, quantity in active_parcels]
        target = sum(quantity for _, quantity in active_parcels)
        target = max(0, min(limit, int(target)))
        delta = target - pos
        if delta == 0:
            return [], int(target)

        if delta > 0:
            buy_qty = min(int(delta), limit - pos)
            if buy_qty > 0:
                if entry_signal is None:
                    return [], int(target)
                buy_price = int(entry_signal["entry_price"])
                return [Order(symbol, buy_price, int(buy_qty))], int(target)
            return [], int(target)

        sell_qty = min(int(-delta), pos)
        if sell_qty > 0:
            return [Order(symbol, int(best_bid), -int(sell_qty))], int(target)
        return [], int(target)

    def _hedge_underlying(
        self,
        order_depth: Optional[OrderDepth],
        current_base_pos: int,
        option_positions: Dict[str, int],
        core_snapshot: Dict[str, Dict[str, float]],
    ) -> List[Order]:
        quote = self._quote(order_depth)
        if quote is None:
            return []
        best_bid, best_ask, _ = quote

        target_base = 0.0
        for symbol in self.TRADE_PRODUCTS:
            qty = int(option_positions.get(symbol, 0))
            row = core_snapshot.get(symbol)
            if qty == 0 or row is None:
                continue
            delta = self._sanitize_number(row.get("delta"), default=None)
            if delta is None:
                continue
            target_base -= qty * float(delta)

        base_limit = int(self.POSITION_LIMITS[self.UNDERLYING])
        target_base_int = int(round(max(-base_limit, min(base_limit, target_base))))
        base_pos = int(current_base_pos)
        gap = int(target_base_int - base_pos)
        if abs(gap) <= int(self.DELTA_REBALANCE_BAND):
            return []

        if gap > 0:
            buy_qty = min(int(gap), base_limit - base_pos)
            if buy_qty > 0:
                return [Order(self.UNDERLYING, int(best_ask), int(buy_qty))]
            return []

        sell_qty = min(int(-gap), base_limit + base_pos)
        if sell_qty > 0:
            return [Order(self.UNDERLYING, int(best_bid), -int(sell_qty))]
        return []

    def _update_spot_history(self, trader_data: Dict[str, object], spot_mid: float) -> None:
        prev_mid = self._sanitize_number(trader_data.get("prev_spot_mid"), default=None)
        hist = trader_data.get("spot_dS2_hist")
        if not isinstance(hist, list):
            hist = []
        clean_hist = []
        for item in hist[-int(self.QV_LOOKBACK):]:
            numeric = self._sanitize_number(item, default=None)
            if numeric is not None:
                clean_hist.append(float(numeric))

        if prev_mid is not None:
            dS = float(spot_mid) - float(prev_mid)
            clean_hist.append(float(dS * dS))
            if len(clean_hist) > int(self.QV_LOOKBACK):
                clean_hist = clean_hist[-int(self.QV_LOOKBACK):]

        trader_data["spot_dS2_hist"] = clean_hist
        trader_data["prev_spot_mid"] = float(spot_mid)

    def _reset_for_new_day_if_needed(self, trader_data: Dict[str, object], timestamp: int) -> None:
        prev_ts = self._sanitize_number(trader_data.get("prev_ts"), default=None)
        if prev_ts is not None and int(timestamp) < int(prev_ts):
            trader_data.clear()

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
            gamma = float(greeks.gamma) if greeks is not None else math.nan
            vega = float(greeks.vega) if greeks is not None else math.nan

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
                "gamma": gamma,
                "vega": vega,
                "x_mny": x_mny,
                "surface_eligible": bool(quality_gate and spread <= float(self.MAX_CORE_SPREAD)),
                "trade_eligible": bool(quality_gate and spread <= float(self.MAX_TRADE_SPREAD)),
            }
        return out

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

    def _size_from_edge(self, edge_excess: float, symbol: str) -> int:
        base_size = float(self.BASE_PARCEL_SIZE_BY_SYMBOL[symbol])
        size_per_edge = float(self.SIZE_PER_EDGE_BY_SYMBOL[symbol])
        max_size = int(self.MAX_PARCEL_SIZE_BY_SYMBOL[symbol])
        size = int(math.ceil(base_size + max(0.0, float(edge_excess)) * size_per_edge))
        return max(int(base_size), min(max_size, size))

    def _choose_entry_signal(
        self,
        symbol: str,
        quote: Tuple[int, int, float],
        signal: Optional[Dict[str, float]],
    ) -> Optional[Dict[str, float]]:
        if signal is None:
            return None

        best_bid, best_ask, _ = quote
        ask_signal = self._entry_signal_at_price(signal, float(best_ask), taker=True)
        if ask_signal is None:
            return None

        spread = int(best_ask - best_bid)
        passive_signal: Optional[Dict[str, float]] = None
        if spread >= 2:
            passive_price = float(best_bid + int(self.PASSIVE_PRICE_IMPROVEMENT))
            if passive_price < float(best_ask):
                passive_signal = self._entry_signal_at_price(signal, passive_price, taker=False)

        mode = str(self.ENTRY_MODE)
        if mode == "taker":
            return ask_signal
        if mode == "passive":
            return passive_signal
        if mode == "hybrid":
            cross_buffer = float(self.CROSS_TOTAL_EDGE_BUFFER_BY_SYMBOL[symbol])
            if ask_signal["total_edge"] > cross_buffer:
                return ask_signal
            return passive_signal
        return ask_signal

    def _entry_signal_at_price(
        self,
        signal: Dict[str, float],
        entry_price: float,
        taker: bool,
    ) -> Optional[Dict[str, float]]:
        spot_mid = float(signal["spot_mid"])
        strike = float(signal["strike"])
        greeks = bs_call_iv_and_greeks(
            spot=spot_mid,
            strike=strike,
            tte_years=self._tte_years,
            option_price=float(entry_price),
            min_sigma=float(self.IV_MIN_SIGMA),
            max_sigma=float(self.IV_MAX_SIGMA),
        )
        if greeks is None or greeks.vega <= 1e-12:
            return None

        fair_price = float(signal["fair_price"])
        x_t = (float(entry_price) - fair_price) / float(greeks.vega)
        h_years_round = float(signal["h_years_round"])
        qv_implied = (spot_mid ** 2) * (float(greeks.sigma) ** 2) * h_years_round
        gamma_carry = 0.5 * float(greeks.gamma) * (float(signal["qv_forecast"]) - qv_implied)

        option_cost = 0.5 * float(signal["spread"]) if taker else 0.0
        base_half_spread = 0.5 * max(0.0, float(signal["base_ask"]) - float(signal["base_bid"]))
        hedge_cost = abs(float(greeks.delta)) * base_half_spread
        costs = option_cost + hedge_cost + hedge_cost
        vega_mr = -float(self.VEGA_MR_RHO) * float(greeks.vega) * x_t
        total_edge = gamma_carry + vega_mr - costs

        return {
            "entry_price": float(entry_price),
            "entry_sigma": float(greeks.sigma),
            "entry_delta": float(greeks.delta),
            "entry_gamma": float(greeks.gamma),
            "entry_vega": float(greeks.vega),
            "x_t": float(x_t),
            "qv_implied": float(qv_implied),
            "gamma_carry": float(gamma_carry),
            "vega_mr": float(vega_mr),
            "costs": float(costs),
            "total_edge": float(total_edge),
        }

    def _should_exit_active_parcels(
        self,
        symbol: str,
        signal: Dict[str, float],
    ) -> bool:
        total_edge = float(signal["total_edge"])
        if total_edge < float(self.EXIT_TOTAL_EDGE_BY_SYMBOL[symbol]):
            return True

        x_t = float(signal["x_t"])
        gamma_carry = float(signal["gamma_carry"])
        return (
            x_t > float(self.EXIT_X_BY_SYMBOL[symbol])
            and gamma_carry < float(self.RICH_EXIT_GAMMA_CARRY_BY_SYMBOL[symbol])
        )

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
        steps_left = max(0, int((self.DAY_END_TS - int(timestamp)) // self.TIMESTAMP_STEP))
        if steps_left < int(self.MIN_STEPS_LEFT_BY_SYMBOL[symbol]):
            return False

        last_entry = self._sanitize_number(trader_data.get(self._last_entry_key(symbol)), default=None)
        if last_entry is None:
            return True
        cooldown = int(self.ENTRY_COOLDOWN_BY_SYMBOL[symbol])
        return int(timestamp) - int(round(last_entry)) >= cooldown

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
        hist = parsed.get("spot_dS2_hist")
        if isinstance(hist, list):
            out["spot_dS2_hist"] = hist

        prev_spot_mid = self._sanitize_number(parsed.get("prev_spot_mid"), default=None)
        if prev_spot_mid is not None:
            out["prev_spot_mid"] = prev_spot_mid

        prev_ts = self._sanitize_number(parsed.get("prev_ts"), default=None)
        if prev_ts is not None:
            out["prev_ts"] = int(round(prev_ts))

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

        hist = trader_data.get("spot_dS2_hist")
        if isinstance(hist, list):
            clean_hist = []
            for item in hist[-int(self.QV_LOOKBACK):]:
                numeric = self._sanitize_number(item, default=None)
                if numeric is not None:
                    clean_hist.append(float(numeric))
            if clean_hist:
                compact["spot_dS2_hist"] = clean_hist

        prev_spot_mid = self._sanitize_number(trader_data.get("prev_spot_mid"), default=None)
        if prev_spot_mid is not None:
            compact["prev_spot_mid"] = float(prev_spot_mid)

        prev_ts = self._sanitize_number(trader_data.get("prev_ts"), default=None)
        if prev_ts is not None:
            compact["prev_ts"] = int(round(prev_ts))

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
