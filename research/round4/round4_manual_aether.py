from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np


TRADING_DAYS_PER_YEAR = 252
STEPS_PER_DAY = 4
CONTRACT_SIZE = 3000
SIGMA = 2.51
SPOT_MID = 50.0
T14_DAYS = 14
T21_DAYS = 21


@dataclass(frozen=True)
class Instrument:
    symbol: str
    kind: str
    bid: float
    ask: float
    max_volume: int
    strike: float | None = None
    payout: float | None = None
    barrier: float | None = None


LIVE_QUOTES: tuple[Instrument, ...] = (
    Instrument("AC", "spot", bid=49.975, ask=50.025, max_volume=200),
    Instrument("AC_50_P", "put21", bid=12.0, ask=12.05, max_volume=50, strike=50.0),
    Instrument("AC_50_C", "call21", bid=12.0, ask=12.05, max_volume=50, strike=50.0),
    Instrument("AC_35_P", "put21", bid=4.33, ask=4.35, max_volume=50, strike=35.0),
    Instrument("AC_40_P", "put21", bid=6.5, ask=6.55, max_volume=50, strike=40.0),
    Instrument("AC_45_P", "put21", bid=9.05, ask=9.10, max_volume=50, strike=45.0),
    Instrument("AC_60_C", "call21", bid=8.8, ask=8.85, max_volume=50, strike=60.0),
    Instrument("AC_50_P_2", "put14", bid=9.7, ask=9.75, max_volume=50, strike=50.0),
    Instrument("AC_50_C_2", "call14", bid=9.7, ask=9.75, max_volume=50, strike=50.0),
    Instrument("AC_50_CO", "chooser", bid=22.2, ask=22.3, max_volume=50, strike=50.0),
    Instrument("AC_40_BP", "binary_put", bid=5.0, ask=5.1, max_volume=50, strike=40.0, payout=10.0),
    Instrument("AC_45_KO", "ko_put", bid=0.15, ask=0.175, max_volume=500, strike=45.0, barrier=35.0),
)


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call(spot: float, strike: float, t_years: float, sigma: float) -> float:
    if t_years <= 0.0:
        return max(spot - strike, 0.0)
    vol_term = sigma * math.sqrt(t_years)
    d1 = (math.log(spot / strike) + 0.5 * sigma * sigma * t_years) / vol_term
    d2 = d1 - vol_term
    return spot * normal_cdf(d1) - strike * normal_cdf(d2)


def bs_put(spot: float, strike: float, t_years: float, sigma: float) -> float:
    if t_years <= 0.0:
        return max(strike - spot, 0.0)
    vol_term = sigma * math.sqrt(t_years)
    d1 = (math.log(spot / strike) + 0.5 * sigma * sigma * t_years) / vol_term
    d2 = d1 - vol_term
    return strike * normal_cdf(-d2) - spot * normal_cdf(-d1)


def simulate_paths(n_paths: int, seed: int) -> np.ndarray:
    n_steps = T21_DAYS * STEPS_PER_DAY
    dt = 1.0 / (TRADING_DAYS_PER_YEAR * STEPS_PER_DAY)
    drift = -0.5 * SIGMA * SIGMA * dt
    diff = SIGMA * math.sqrt(dt)

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, n_steps), dtype=np.float64)
    log_paths = np.log(SPOT_MID) + np.cumsum(drift + diff * z, axis=1)
    return np.exp(log_paths)


def mc_fair_values(n_paths: int, seed: int) -> dict[str, float]:
    paths = simulate_paths(n_paths=n_paths, seed=seed)
    step14 = T14_DAYS * STEPS_PER_DAY - 1
    st14 = paths[:, step14]
    st21 = paths[:, -1]

    fair: dict[str, float] = {
        "AC": SPOT_MID,
        "AC_50_P": bs_put(SPOT_MID, 50.0, T21_DAYS / TRADING_DAYS_PER_YEAR, SIGMA),
        "AC_50_C": bs_call(SPOT_MID, 50.0, T21_DAYS / TRADING_DAYS_PER_YEAR, SIGMA),
        "AC_35_P": bs_put(SPOT_MID, 35.0, T21_DAYS / TRADING_DAYS_PER_YEAR, SIGMA),
        "AC_40_P": bs_put(SPOT_MID, 40.0, T21_DAYS / TRADING_DAYS_PER_YEAR, SIGMA),
        "AC_45_P": bs_put(SPOT_MID, 45.0, T21_DAYS / TRADING_DAYS_PER_YEAR, SIGMA),
        "AC_60_C": bs_call(SPOT_MID, 60.0, T21_DAYS / TRADING_DAYS_PER_YEAR, SIGMA),
        "AC_50_P_2": bs_put(SPOT_MID, 50.0, T14_DAYS / TRADING_DAYS_PER_YEAR, SIGMA),
        "AC_50_C_2": bs_call(SPOT_MID, 50.0, T14_DAYS / TRADING_DAYS_PER_YEAR, SIGMA),
    }

    fair["AC_50_CO"] = np.where(
        st14 >= 50.0,
        np.maximum(st21 - 50.0, 0.0),
        np.maximum(50.0 - st21, 0.0),
    ).mean()
    fair["AC_40_BP"] = (10.0 * (st21 < 40.0)).mean()
    fair["AC_45_KO"] = np.where(
        (paths < 35.0).any(axis=1),
        0.0,
        np.maximum(45.0 - st21, 0.0),
    ).mean()
    return fair


def recommend_positions(fair: dict[str, float]) -> dict[str, int]:
    positions: dict[str, int] = {}
    for inst in LIVE_QUOTES:
        buy_edge = fair[inst.symbol] - inst.ask
        sell_edge = inst.bid - fair[inst.symbol]
        if buy_edge > 0.0 and buy_edge >= sell_edge:
            positions[inst.symbol] = inst.max_volume
        elif sell_edge > 0.0:
            positions[inst.symbol] = -inst.max_volume
        else:
            positions[inst.symbol] = 0
    return positions


def simulate_contract_values(n_paths: int, seed: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    paths = simulate_paths(n_paths=n_paths, seed=seed)
    step14 = T14_DAYS * STEPS_PER_DAY - 1
    st14 = paths[:, step14]
    st21 = paths[:, -1]

    values: dict[str, np.ndarray] = {
        "AC": st21,
        "AC_50_P": np.maximum(50.0 - st21, 0.0),
        "AC_50_C": np.maximum(st21 - 50.0, 0.0),
        "AC_35_P": np.maximum(35.0 - st21, 0.0),
        "AC_40_P": np.maximum(40.0 - st21, 0.0),
        "AC_45_P": np.maximum(45.0 - st21, 0.0),
        "AC_60_C": np.maximum(st21 - 60.0, 0.0),
        "AC_50_P_2": np.maximum(50.0 - st14, 0.0),
        "AC_50_C_2": np.maximum(st14 - 50.0, 0.0),
        "AC_50_CO": np.where(
            st14 >= 50.0,
            np.maximum(st21 - 50.0, 0.0),
            np.maximum(50.0 - st21, 0.0),
        ),
        "AC_40_BP": 10.0 * (st21 < 40.0),
        "AC_45_KO": np.where(
            (paths < 35.0).any(axis=1),
            0.0,
            np.maximum(45.0 - st21, 0.0),
        ),
    }
    return st21, values


def portfolio_pnl_from_values(
    positions: dict[str, int],
    st21: np.ndarray,
    values: dict[str, np.ndarray],
    hedge_spot: int,
) -> np.ndarray:
    quotes = {inst.symbol: inst for inst in LIVE_QUOTES}
    pnl = np.zeros(st21.shape[0], dtype=np.float64)
    for symbol, qty in positions.items():
        if qty == 0:
            continue
        quote = quotes[symbol]
        trade_price = quote.ask if qty > 0 else quote.bid
        pnl += qty * CONTRACT_SIZE * (values[symbol] - trade_price)

    if hedge_spot != 0:
        hedge_quote = quotes["AC"]
        hedge_price = hedge_quote.ask if hedge_spot > 0 else hedge_quote.bid
        pnl += hedge_spot * CONTRACT_SIZE * (st21 - hedge_price)

    return pnl


def rolling_100_average(values: np.ndarray) -> np.ndarray:
    usable = (values.size // 100) * 100
    return values[:usable].reshape(-1, 100).mean(axis=1)


def hedge_summary(
    positions: dict[str, int],
    st21: np.ndarray,
    values: dict[str, np.ndarray],
    hedge_grid: Iterable[int],
) -> tuple[int, float, float, float]:
    best: tuple[int, float, float, float] | None = None
    for hedge in hedge_grid:
        pnl = portfolio_pnl_from_values(
            positions=positions,
            st21=st21,
            values=values,
            hedge_spot=hedge,
        )
        avg100 = rolling_100_average(pnl)
        neg_prob = float((avg100 < 0.0).mean())
        avg100_std = float(avg100.std(ddof=1))
        mean_pnl = float(pnl.mean())
        candidate = (hedge, neg_prob, avg100_std, mean_pnl)
        if best is None:
            best = candidate
            continue
        _, best_neg_prob, best_std, best_mean = best
        if (
            neg_prob < best_neg_prob
            or (neg_prob == best_neg_prob and avg100_std < best_std)
            or (
                neg_prob == best_neg_prob
                and avg100_std == best_std
                and mean_pnl > best_mean
            )
        ):
            best = candidate
    assert best is not None
    return best


def print_edge_table(fair: dict[str, float], positions: dict[str, int]) -> None:
    print("Fair value / edge summary (per-unit):")
    print(
        f"{'symbol':10s} {'fair':>8s} {'bid':>8s} {'ask':>8s} "
        f"{'buy_edge':>10s} {'sell_edge':>10s} {'rec':>8s}"
    )
    for inst in LIVE_QUOTES:
        buy_edge = fair[inst.symbol] - inst.ask
        sell_edge = inst.bid - fair[inst.symbol]
        qty = positions[inst.symbol]
        if qty > 0:
            rec = f"BUY {qty}"
        elif qty < 0:
            rec = f"SELL {-qty}"
        else:
            rec = "SKIP"
        print(
            f"{inst.symbol:10s} {fair[inst.symbol]:8.4f} {inst.bid:8.3f} {inst.ask:8.3f} "
            f"{buy_edge:10.4f} {sell_edge:10.4f} {rec:>8s}"
        )


def print_order_ticket(positions: dict[str, int], hedge_spot: int) -> None:
    print("\nSuggested ticket:")
    for inst in LIVE_QUOTES:
        qty = positions[inst.symbol]
        if qty > 0:
            print(f"BUY  {qty:>3d}  {inst.symbol}")
        elif qty < 0:
            print(f"SELL {(-qty):>3d}  {inst.symbol}")
    if hedge_spot > 0:
        print(f"BUY  {hedge_spot:>3d}  AC   # risk hedge")
    elif hedge_spot < 0:
        print(f"SELL {(-hedge_spot):>3d}  AC   # risk hedge")


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 4 manual Aether pricing.")
    parser.add_argument("--fair-paths", type=int, default=600_000)
    parser.add_argument("--portfolio-paths", type=int, default=600_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    fair = mc_fair_values(n_paths=args.fair_paths, seed=args.seed)
    positions = recommend_positions(fair)

    print_edge_table(fair, positions)

    st21, values = simulate_contract_values(
        n_paths=args.portfolio_paths,
        seed=args.seed + 1,
    )
    best_hedge, neg_prob, avg100_std, mean_pnl = hedge_summary(
        positions=positions,
        st21=st21,
        values=values,
        hedge_grid=range(-100, 101),
    )

    no_hedge_pnl = portfolio_pnl_from_values(
        positions=positions,
        st21=st21,
        values=values,
        hedge_spot=0,
    )
    no_hedge_avg100 = rolling_100_average(no_hedge_pnl)

    print("\nPortfolio summary:")
    print(
        "No hedge:"
        f" mean={no_hedge_pnl.mean():,.0f}"
        f" std={no_hedge_pnl.std(ddof=1):,.0f}"
        f" avg100_std={no_hedge_avg100.std(ddof=1):,.0f}"
        f" avg100_neg_prob={(no_hedge_avg100 < 0).mean():.4f}"
    )
    print(
        "Best spot hedge:"
        f" hedge={best_hedge:+d}"
        f" mean={mean_pnl:,.0f}"
        f" avg100_std={avg100_std:,.0f}"
        f" avg100_neg_prob={neg_prob:.4f}"
    )

    print_order_ticket(positions, hedge_spot=best_hedge)


if __name__ == "__main__":
    main()
