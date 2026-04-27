#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rounds.round_4.bs_option_utils import bs_call_iv_and_greeks, bs_call_price


UNDERLYING = "VELVETFRUIT_EXTRACT"
CORE_SURFACE_PRODUCTS = [
    "VEV_5000",
    "VEV_5100",
    "VEV_5200",
    "VEV_5300",
    "VEV_5400",
    "VEV_5500",
]
TTE_DAYS_BY_DAY = {1: 7.0, 2: 6.0, 3: 5.0}
DEFAULT_CACHE_PATH = ROOT / "outputs" / "round4_option_cache" / "core_rv_round4.pkl"
DEFAULT_OUT_DIR = ROOT / "outputs" / "round4_option_gamma_scalp"
HORIZON_OFFSETS = {
    "1m": 60_000,
    "5m": 300_000,
    "10m": 600_000,
}

NO_ARB_TOL = 1e-6
IV_MIN_SIGMA = 0.12
IV_MAX_SIGMA = 5.0
MAX_CORE_SPREAD = 6.0
MAX_TRADE_SPREAD = 4.0
MIN_TIME_VALUE = 2.0
RV_MIN_OTHER_POINTS = 4
RV_SCALE_CALIBRATION_DAYS = [1]
RV_SIGNAL_Z_THRESHOLD = 1.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone round-4 VEV gamma-scalp simulator with cached LOO smile inputs."
    )
    parser.add_argument("--product", choices=CORE_SURFACE_PRODUCTS, default="VEV_5200")
    parser.add_argument("--signal", choices=["buy_cheap", "sell_rich"], default="buy_cheap")
    parser.add_argument("--days", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--horizons", choices=sorted(HORIZON_OFFSETS), nargs="+", default=["5m", "10m"])
    parser.add_argument("--delta-bands", type=float, nargs="+", default=[0.05, 0.10, 0.15])
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--plot-horizon", choices=sorted(HORIZON_OFFSETS), default="5m")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def load_prices(day: int) -> pd.DataFrame:
    path = ROOT / "data" / "rounds" / "ROUND_4" / f"prices_round_4_day_{day}.csv"
    df = pd.read_csv(path, sep=";")
    df["day"] = int(day)
    return df


def robust_mad_scale(series: pd.Series) -> float:
    arr = series.to_numpy(dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad <= 1e-12:
        std = float(np.nanstd(arr))
        return std if std > 1e-12 else np.nan
    return 1.4826 * mad


def sign_flip_rate(series: pd.Series) -> float:
    arr = pd.Series(series).dropna().to_numpy(dtype=float)
    if len(arr) < 2:
        return np.nan
    signs = np.sign(arr)
    signs = signs[signs != 0]
    if len(signs) < 2:
        return np.nan
    flips = np.sum(signs[1:] * signs[:-1] < 0)
    return float(flips / (len(signs) - 1))


def build_core_rv_frame() -> pd.DataFrame:
    prices = pd.concat([load_prices(day) for day in (1, 2, 3)], ignore_index=True)

    spot = (
        prices.loc[
            prices["product"] == UNDERLYING,
            ["day", "timestamp", "mid_price", "bid_price_1", "ask_price_1"],
        ]
        .rename(
            columns={
                "mid_price": "spot_mid",
                "bid_price_1": "spot_bid",
                "ask_price_1": "spot_ask",
            }
        )
    )

    options = prices.loc[prices["product"].isin(CORE_SURFACE_PRODUCTS)].copy()
    options["strike"] = options["product"].str.split("_").str[-1].astype(float)
    vev = options.merge(spot, on=["day", "timestamp"], how="left")

    vev["tte_days"] = vev["day"].map(TTE_DAYS_BY_DAY).astype(float)
    vev["tte_years"] = vev["tte_days"] / 365.0
    vev["intrinsic"] = np.maximum(vev["spot_mid"] - vev["strike"], 0.0)
    vev["time_value"] = vev["mid_price"] - vev["intrinsic"]
    vev["lower_bound_violation"] = vev["mid_price"] < vev["intrinsic"] - NO_ARB_TOL
    vev["upper_bound_violation"] = vev["mid_price"] > vev["spot_mid"] + NO_ARB_TOL

    greek_rows = []
    for row in vev[["spot_mid", "strike", "tte_years", "mid_price"]].itertuples(index=False):
        greeks = bs_call_iv_and_greeks(
            spot=row.spot_mid,
            strike=row.strike,
            tte_years=row.tte_years,
            option_price=row.mid_price,
            min_sigma=IV_MIN_SIGMA,
            max_sigma=IV_MAX_SIGMA,
        )
        if greeks is None:
            greek_rows.append((np.nan,) * 9)
        else:
            greek_rows.append(
                (
                    greeks.price,
                    greeks.sigma,
                    greeks.delta,
                    greeks.gamma,
                    greeks.theta,
                    greeks.vega,
                    greeks.d1,
                    greeks.d2,
                    greeks.time_value,
                )
            )

    greek_cols = [
        "model_price",
        "iv",
        "delta",
        "gamma",
        "theta",
        "vega",
        "d1",
        "d2",
        "model_time_value",
    ]
    vev = pd.concat([vev.reset_index(drop=True), pd.DataFrame(greek_rows, columns=greek_cols)], axis=1)
    vev["iv_success"] = vev["iv"].notna()
    vev["model_error"] = vev["mid_price"] - vev["model_price"]

    vev["spread"] = vev["ask_price_1"] - vev["bid_price_1"]
    vev["x_mny"] = np.log(vev["strike"] / vev["spot_mid"]) / np.sqrt(vev["tte_years"])
    vev["in_core_surface"] = vev["product"].isin(CORE_SURFACE_PRODUCTS)
    vev["quality_gate"] = (
        (~vev["lower_bound_violation"])
        & (~vev["upper_bound_violation"])
        & vev["iv_success"]
        & (vev["spread"] > 0)
        & (vev["time_value"] >= MIN_TIME_VALUE)
    )
    vev["surface_eligible"] = vev["in_core_surface"] & vev["quality_gate"] & (vev["spread"] <= MAX_CORE_SPREAD)
    vev["trade_eligible"] = vev["in_core_surface"] & vev["quality_gate"] & (vev["spread"] <= MAX_TRADE_SPREAD)

    def build_loo_surface_for_timestamp(group: pd.DataFrame) -> pd.DataFrame:
        group = group.copy()
        n = len(group)
        product = group["product"].to_numpy()
        strike = group["strike"].to_numpy(dtype=float)
        x_mny = group["x_mny"].to_numpy(dtype=float)
        iv = group["iv"].to_numpy(dtype=float)
        spread = group["spread"].to_numpy(dtype=float)
        spot_mid = group["spot_mid"].to_numpy(dtype=float)
        tte_years = group["tte_years"].to_numpy(dtype=float)
        fit_mask = group["surface_eligible"].to_numpy(dtype=bool)
        trade_mask = group["trade_eligible"].to_numpy(dtype=bool)

        loo_iv = np.full(n, np.nan)
        loo_fair = np.full(n, np.nan)
        loo_fit_points = np.zeros(n, dtype=int)
        loo_fit_success = np.zeros(n, dtype=bool)

        fit_idx = np.flatnonzero(fit_mask)
        for pos in range(n):
            if not trade_mask[pos]:
                continue
            other_idx = fit_idx[product[fit_idx] != product[pos]]
            loo_fit_points[pos] = len(other_idx)
            if len(other_idx) < RV_MIN_OTHER_POINTS or np.unique(strike[other_idx]).size < RV_MIN_OTHER_POINTS:
                continue

            weights = 1.0 / np.maximum(spread[other_idx], 1.0)
            poly = np.polyfit(x_mny[other_idx], iv[other_idx], 2, w=weights)
            sigma = float(
                np.clip(
                    poly[0] * x_mny[pos] ** 2 + poly[1] * x_mny[pos] + poly[2],
                    IV_MIN_SIGMA,
                    IV_MAX_SIGMA,
                )
            )
            loo_iv[pos] = sigma
            loo_fair[pos] = bs_call_price(spot_mid[pos], strike[pos], tte_years[pos], sigma)
            loo_fit_success[pos] = True

        group["loo_surface_iv"] = loo_iv
        group["loo_surface_fair"] = loo_fair
        group["loo_surface_residual"] = group["mid_price"] - group["loo_surface_fair"]
        group["loo_fit_points"] = loo_fit_points
        group["loo_fit_success"] = loo_fit_success
        return group

    core_rv = vev.sort_values(["day", "timestamp", "strike"]).reset_index(drop=True)
    groups = []
    for (day, timestamp), grp in core_rv.groupby(["day", "timestamp"], sort=True):
        out = build_loo_surface_for_timestamp(grp)
        out["day"] = day
        out["timestamp"] = timestamp
        groups.append(out)
    core_rv = pd.concat(groups, ignore_index=True)

    rv_scale_by_product = (
        core_rv.loc[
            core_rv["day"].isin(RV_SCALE_CALIBRATION_DAYS)
            & core_rv["trade_eligible"]
            & core_rv["loo_fit_success"]
        ]
        .groupby("product")["loo_surface_residual"]
        .apply(robust_mad_scale)
    )
    core_rv["loo_resid_scale"] = core_rv["product"].map(rv_scale_by_product)
    core_rv["loo_residual_z"] = core_rv["loo_surface_residual"] / core_rv["loo_resid_scale"]
    core_rv["rv_signal_loo"] = np.select(
        [
            core_rv["loo_residual_z"] <= -RV_SIGNAL_Z_THRESHOLD,
            core_rv["loo_residual_z"] >= RV_SIGNAL_Z_THRESHOLD,
        ],
        ["buy_cheap", "sell_rich"],
        default="flat",
    )
    core_rv["rv_side"] = np.select(
        [
            core_rv["rv_signal_loo"] == "buy_cheap",
            core_rv["rv_signal_loo"] == "sell_rich",
        ],
        [1.0, -1.0],
        default=np.nan,
    )
    core_rv["rv_trade_flag_loo"] = (
        core_rv["trade_eligible"]
        & core_rv["loo_fit_success"]
        & core_rv["loo_resid_scale"].notna()
        & (core_rv["rv_signal_loo"] != "flat")
    )
    core_rv["loo_iv_residual"] = core_rv["iv"] - core_rv["loo_surface_iv"]
    return core_rv


def load_or_build_core_rv(cache_path: Path, rebuild_cache: bool) -> pd.DataFrame:
    if cache_path.exists() and not rebuild_cache:
        print(f"Loading cached core RV frame from {cache_path}")
        return pd.read_pickle(cache_path)

    print("Building core RV frame from raw round-4 prices...")
    started = time.perf_counter()
    core_rv = build_core_rv_frame()
    elapsed = time.perf_counter() - started
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    core_rv.to_pickle(cache_path)
    print(f"Built and cached core RV frame in {elapsed:.2f}s -> {cache_path}")
    return core_rv


def hedge_trade_price(row: pd.Series, qty: float) -> float:
    # Mid-price hedge by default for a clean gamma-scalp diagnostic.
    return float(row["spot_mid"])


def simulate_option_underlying_event(
    path: pd.DataFrame,
    entry_idx: int,
    exit_idx: int,
    option_side: float,
    mode: str,
    delta_band: float | None = None,
) -> dict:
    entry = path.iloc[entry_idx]
    exit_row = path.iloc[exit_idx]

    entry_px = float(entry["ask_price_1"]) if option_side > 0 else float(entry["bid_price_1"])
    option_cash = -option_side * entry_px
    spot_pos = 0.0
    spot_cash = 0.0
    hedge_trades = 0

    def rebalance(target_spot_pos: float, row: pd.Series):
        nonlocal spot_pos, spot_cash, hedge_trades
        trade_qty = float(target_spot_pos - spot_pos)
        if abs(trade_qty) <= 1e-12:
            return
        px = hedge_trade_price(row, trade_qty)
        spot_cash -= trade_qty * px
        spot_pos = target_spot_pos
        hedge_trades += 1

    if mode != "option_only":
        rebalance(-option_side * float(entry["delta"]), entry)

    if mode == "dynamic_tick":
        for pos in range(entry_idx + 1, exit_idx):
            row = path.iloc[pos]
            rebalance(-option_side * float(row["delta"]), row)
    elif mode.startswith("dynamic_band"):
        band = float(delta_band)
        for pos in range(entry_idx + 1, exit_idx):
            row = path.iloc[pos]
            net_delta = float(option_side * row["delta"] + spot_pos)
            if abs(net_delta) >= band:
                rebalance(-option_side * float(row["delta"]), row)

    option_exit_mid = float(exit_row["mid_price"])
    option_cash += option_side * option_exit_mid

    if mode != "option_only":
        rebalance(0.0, exit_row)

    option_only_pnl = option_side * (option_exit_mid - entry_px)
    static_hedge_component = -option_side * float(entry["delta"]) * (
        float(exit_row["spot_mid"]) - float(entry["spot_mid"])
    )

    return {
        "entry_day": int(entry["day"]),
        "entry_ts": int(entry["timestamp"]),
        "exit_ts": int(exit_row["timestamp"]),
        "mode": mode,
        "delta_band": delta_band,
        "option_side": option_side,
        "entry_mid": float(entry["mid_price"]),
        "entry_px": entry_px,
        "exit_mid": option_exit_mid,
        "entry_delta": float(entry["delta"]),
        "entry_iv_resid": float(entry["loo_iv_residual"]),
        "entry_price_resid": float(entry["loo_surface_residual"]),
        "option_only_pnl": option_only_pnl,
        "static_hedge_component": static_hedge_component,
        "total_pnl": option_cash + spot_cash,
        "hedge_pnl_component": spot_cash,
        "hedge_trades": hedge_trades,
    }


def run_gamma_scalp_sim(
    core_rv: pd.DataFrame,
    product: str,
    signal: str,
    days: list[int],
    horizons: list[str],
    delta_bands: list[float],
    max_events: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    option_side = 1.0 if signal == "buy_cheap" else -1.0
    product_path = (
        core_rv.loc[
            (core_rv["product"] == product)
            & core_rv["day"].isin(days)
            & core_rv["loo_fit_success"]
        ]
        .copy()
        .sort_values(["day", "timestamp"])
        .reset_index(drop=True)
    )
    signal_events = product_path.loc[
        product_path["rv_trade_flag_loo"] & (product_path["rv_signal_loo"] == signal),
        ["day", "timestamp"],
    ].copy()
    if max_events is not None:
        signal_events = signal_events.head(max_events)

    path_by_day = {
        day: grp.sort_values("timestamp").reset_index(drop=True)
        for day, grp in product_path.groupby("day", sort=True)
    }
    lookup_by_day = {
        day: {int(ts): idx for idx, ts in enumerate(grp["timestamp"].tolist())}
        for day, grp in path_by_day.items()
    }

    sim_rows = []
    for horizon_label in horizons:
        offset = HORIZON_OFFSETS[horizon_label]
        for event in signal_events.itertuples(index=False):
            day = int(event.day)
            entry_ts = int(event.timestamp)
            path = path_by_day[day]
            lookup = lookup_by_day[day]
            exit_ts = entry_ts + offset
            if exit_ts not in lookup:
                continue
            entry_idx = lookup[entry_ts]
            exit_idx = lookup[exit_ts]
            if exit_idx <= entry_idx:
                continue

            for mode in ["option_only", "static_delta", "dynamic_tick"]:
                row = simulate_option_underlying_event(
                    path=path,
                    entry_idx=entry_idx,
                    exit_idx=exit_idx,
                    option_side=option_side,
                    mode=mode,
                )
                row["horizon"] = horizon_label
                sim_rows.append(row)

            for band in delta_bands:
                row = simulate_option_underlying_event(
                    path=path,
                    entry_idx=entry_idx,
                    exit_idx=exit_idx,
                    option_side=option_side,
                    mode=f"dynamic_band_{band:.2f}",
                    delta_band=float(band),
                )
                row["horizon"] = horizon_label
                sim_rows.append(row)

    gamma_sim = pd.DataFrame(sim_rows)
    gamma_summary = (
        gamma_sim.groupby(["horizon", "mode"])
        .agg(
            events=("total_pnl", "size"),
            mean_total_pnl=("total_pnl", "mean"),
            total_pnl=("total_pnl", "sum"),
            win_rate=("total_pnl", lambda s: float(np.mean(np.asarray(s, dtype=float) > 0.0)) if len(s) else np.nan),
            mean_hedge_component=("hedge_pnl_component", "mean"),
            mean_option_only=("option_only_pnl", "mean"),
            mean_hedge_trades=("hedge_trades", "mean"),
        )
        .reset_index()
        .sort_values(["horizon", "mean_total_pnl"], ascending=[True, False])
    )

    iv_summary = (
        product_path.groupby("product")
        .agg(
            rows=("product", "size"),
            mean_iv_residual=("loo_iv_residual", "mean"),
            median_abs_iv_residual=("loo_iv_residual", lambda s: float(np.nanmedian(np.abs(s))) if np.isfinite(s).any() else np.nan),
            zero_cross_rate=("loo_iv_residual", sign_flip_rate),
        )
        .reset_index()
    )
    return gamma_sim, gamma_summary, iv_summary


def main() -> None:
    args = parse_args()
    started = time.perf_counter()

    core_rv = load_or_build_core_rv(args.cache, args.rebuild_cache)
    gamma_sim, gamma_summary, iv_summary = run_gamma_scalp_sim(
        core_rv=core_rv,
        product=args.product,
        signal=args.signal,
        days=[int(day) for day in args.days],
        horizons=list(args.horizons),
        delta_bands=[float(band) for band in args.delta_bands],
        max_events=args.max_events,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    gamma_sim.to_csv(args.out / "gamma_events.csv", index=False)
    gamma_summary.to_csv(args.out / "gamma_summary.csv", index=False)
    iv_summary.to_csv(args.out / "iv_summary.csv", index=False)

    run_meta = {
        "product": args.product,
        "signal": args.signal,
        "days": [int(day) for day in args.days],
        "horizons": list(args.horizons),
        "delta_bands": [float(band) for band in args.delta_bands],
        "max_events": args.max_events,
        "cache": str(args.cache),
        "out_dir": str(args.out),
        "elapsed_sec": time.perf_counter() - started,
        "num_events_rows": int(len(gamma_sim)),
    }
    with open(args.out / "run_meta.json", "w", encoding="utf-8") as handle:
        json.dump(run_meta, handle, indent=2)

    print("\nIV summary:")
    print(iv_summary.round(5).to_string(index=False))
    print("\nGamma-scalp summary:")
    print(gamma_summary.round(4).to_string(index=False))
    print(f"\nWrote outputs to {args.out}")


if __name__ == "__main__":
    main()
