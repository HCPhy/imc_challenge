from __future__ import annotations

"""
python3 research/round4/round4_manual_aether.py \
  --portfolio-spec 'AC_50_P=2,AC_50_C=3,AC_35_P=-50,AC_45_P=50,AC_50_P_2=2,AC_50_CO=-3,AC_40_BP=-50,AC_45_KO=14' \
  --threads 8 \
  --portfolio-paths 2000000 \
  --fair-paths 600000 \
  --label custom_ticket \
  --plot-path outputs/round4_manual/custom_ticket.png

"""

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads


TRADING_DAYS_PER_YEAR = 252
STEPS_PER_DAY = 4
CONTRACT_SIZE = 3000
SIGMA = 2.51
SPOT_MID = 50.0
T14_DAYS = 14
T21_DAYS = 21
ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "round4_manual"
OPTION_ORDER = (
    "AC_50_P",
    "AC_50_C",
    "AC_35_P",
    "AC_40_P",
    "AC_45_P",
    "AC_60_C",
    "AC_50_P_2",
    "AC_50_C_2",
    "AC_50_CO",
    "AC_40_BP",
    "AC_45_KO",
)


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
VALID_SYMBOLS = tuple(inst.symbol for inst in LIVE_QUOTES)
QUOTE_MAP = {inst.symbol: inst for inst in LIVE_QUOTES}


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


def zero_portfolio() -> dict[str, int]:
    return {symbol: 0 for symbol in VALID_SYMBOLS}


def normalize_positions(positions: dict[str, int]) -> dict[str, int]:
    merged = zero_portfolio()
    for symbol, qty in positions.items():
        if symbol not in QUOTE_MAP:
            raise ValueError(f"Unknown symbol {symbol!r}. Valid symbols: {', '.join(VALID_SYMBOLS)}")
        merged[symbol] = int(qty)
    return merged


def validate_positions(positions: dict[str, int]) -> None:
    for symbol, qty in positions.items():
        limit = QUOTE_MAP[symbol].max_volume
        if abs(qty) > limit:
            raise ValueError(f"{symbol} volume {qty} exceeds displayed max volume {limit}.")


def parse_portfolio_spec(spec: str) -> dict[str, int]:
    positions = zero_portfolio()
    if not spec.strip():
        return positions
    for raw_entry in spec.split(","):
        entry = raw_entry.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise ValueError(
                f"Invalid portfolio entry {entry!r}. Use comma-separated SYMBOL=QTY pairs."
            )
        symbol, qty_text = entry.split("=", 1)
        symbol = symbol.strip()
        qty_text = qty_text.strip()
        if symbol not in QUOTE_MAP:
            raise ValueError(f"Unknown symbol {symbol!r}. Valid symbols: {', '.join(VALID_SYMBOLS)}")
        try:
            qty = int(qty_text)
        except ValueError as exc:
            raise ValueError(f"Quantity for {symbol!r} must be an integer, got {qty_text!r}.") from exc
        positions[symbol] = qty
    validate_positions(positions)
    return positions


def load_portfolio_json(path: Path) -> dict[str, int]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Portfolio JSON must be an object mapping symbol to integer quantity.")
    positions = normalize_positions({str(k): int(v) for k, v in data.items()})
    validate_positions(positions)
    return positions


def resolve_portfolio(args: argparse.Namespace, fair: dict[str, float]) -> tuple[str, dict[str, int]]:
    if args.portfolio_json is not None and args.portfolio_spec is not None:
        raise ValueError("Use only one of --portfolio-spec or --portfolio-json.")
    if args.portfolio_json is not None:
        return f"portfolio_json:{args.portfolio_json.stem}", load_portfolio_json(args.portfolio_json)
    if args.portfolio_spec is not None:
        return "portfolio_spec", parse_portfolio_spec(args.portfolio_spec)
    if args.use_recommended:
        return "recommended", normalize_positions(recommend_positions(fair))
    raise ValueError(
        "No portfolio provided. Pass --portfolio-spec, --portfolio-json, or --use-recommended."
    )


def build_option_vectors(positions: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    quantities = np.zeros(len(OPTION_ORDER), dtype=np.int64)
    entry_prices = np.zeros(len(OPTION_ORDER), dtype=np.float64)
    for idx, symbol in enumerate(OPTION_ORDER):
        qty = positions.get(symbol, 0)
        quantities[idx] = qty
        if qty > 0:
            entry_prices[idx] = QUOTE_MAP[symbol].ask
        elif qty < 0:
            entry_prices[idx] = QUOTE_MAP[symbol].bid
    return quantities, entry_prices


@njit(cache=True, fastmath=True, parallel=True)
def simulate_base_portfolio_numba(
    n_paths: int,
    seed: int,
    option_quantities: np.ndarray,
    entry_prices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    np.random.seed(seed)
    base_pnl = np.empty(n_paths, dtype=np.float64)
    st21 = np.empty(n_paths, dtype=np.float64)

    n_steps = T21_DAYS * STEPS_PER_DAY
    step14 = T14_DAYS * STEPS_PER_DAY - 1
    dt = 1.0 / (TRADING_DAYS_PER_YEAR * STEPS_PER_DAY)
    drift = -0.5 * SIGMA * SIGMA * dt
    diff = SIGMA * math.sqrt(dt)

    for path_idx in prange(n_paths):
        spot = SPOT_MID
        spot14 = SPOT_MID
        min_spot = SPOT_MID

        for step_idx in range(n_steps):
            z = np.random.standard_normal()
            spot *= math.exp(drift + diff * z)
            if spot < min_spot:
                min_spot = spot
            if step_idx == step14:
                spot14 = spot

        st21[path_idx] = spot

        payoff_50_put = max(50.0 - spot, 0.0)
        payoff_50_call = max(spot - 50.0, 0.0)
        payoff_35_put = max(35.0 - spot, 0.0)
        payoff_40_put = max(40.0 - spot, 0.0)
        payoff_45_put = max(45.0 - spot, 0.0)
        payoff_60_call = max(spot - 60.0, 0.0)
        payoff_50_put_2 = max(50.0 - spot14, 0.0)
        payoff_50_call_2 = max(spot14 - 50.0, 0.0)
        payoff_chooser = payoff_50_call if spot14 >= 50.0 else payoff_50_put
        payoff_binary = 10.0 if spot < 40.0 else 0.0
        payoff_ko = 0.0 if min_spot < 35.0 else payoff_45_put

        payoffs = np.empty(len(OPTION_ORDER), dtype=np.float64)
        payoffs[0] = payoff_50_put
        payoffs[1] = payoff_50_call
        payoffs[2] = payoff_35_put
        payoffs[3] = payoff_40_put
        payoffs[4] = payoff_45_put
        payoffs[5] = payoff_60_call
        payoffs[6] = payoff_50_put_2
        payoffs[7] = payoff_50_call_2
        payoffs[8] = payoff_chooser
        payoffs[9] = payoff_binary
        payoffs[10] = payoff_ko

        pnl = 0.0
        for option_idx in range(len(OPTION_ORDER)):
            qty = option_quantities[option_idx]
            if qty != 0:
                pnl += qty * CONTRACT_SIZE * (payoffs[option_idx] - entry_prices[option_idx])
        base_pnl[path_idx] = pnl

    return base_pnl, st21


def portfolio_pnl_from_base(base_pnl: np.ndarray, st21: np.ndarray, hedge_spot: int) -> np.ndarray:
    if hedge_spot == 0:
        return base_pnl.copy()

    hedge_quote = QUOTE_MAP["AC"]
    hedge_price = hedge_quote.ask if hedge_spot > 0 else hedge_quote.bid
    return base_pnl + hedge_spot * CONTRACT_SIZE * (st21 - hedge_price)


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


def summarize_distribution(values: np.ndarray) -> dict[str, float]:
    q01, q05, q25, q50, q75, q95, q99 = np.quantile(
        values,
        [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99],
    )
    avg100 = rolling_100_average(values)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "q01": float(q01),
        "q05": float(q05),
        "q25": float(q25),
        "q50": float(q50),
        "q75": float(q75),
        "q95": float(q95),
        "q99": float(q99),
        "prob_loss": float((values < 0.0).mean()),
        "avg100_mean": float(avg100.mean()),
        "avg100_std": float(avg100.std(ddof=1)),
        "avg100_q05": float(np.quantile(avg100, 0.05)),
        "avg100_q50": float(np.quantile(avg100, 0.50)),
        "avg100_q95": float(np.quantile(avg100, 0.95)),
        "prob_avg100_loss": float((avg100 < 0.0).mean()),
    }


def hedge_summary(
    base_pnl: np.ndarray,
    st21: np.ndarray,
    hedge_grid: Iterable[int],
) -> tuple[int, float, float, float]:
    best: tuple[int, float, float, float] | None = None
    for hedge in hedge_grid:
        pnl = portfolio_pnl_from_base(base_pnl=base_pnl, st21=st21, hedge_spot=hedge)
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


def print_distribution_summary(label: str, summary: dict[str, float]) -> None:
    print(label)
    print(
        "  single-path:"
        f" mean={summary['mean']:,.0f}"
        f" std={summary['std']:,.0f}"
        f" q05={summary['q05']:,.0f}"
        f" median={summary['q50']:,.0f}"
        f" q95={summary['q95']:,.0f}"
        f" prob_loss={summary['prob_loss']:.4f}"
    )
    print(
        "  avg(100 paths):"
        f" mean={summary['avg100_mean']:,.0f}"
        f" std={summary['avg100_std']:,.0f}"
        f" q05={summary['avg100_q05']:,.0f}"
        f" median={summary['avg100_q50']:,.0f}"
        f" q95={summary['avg100_q95']:,.0f}"
        f" prob_loss={summary['prob_avg100_loss']:.4f}"
    )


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


def print_portfolio_ticket(title: str, positions: dict[str, int], hedge_spot: int = 0) -> None:
    print(f"\n{title}:")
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


def print_leg_ev(positions: dict[str, int], fair: dict[str, float]) -> None:
    print("\nLeg EV decomposition:")
    total_ev = 0.0
    for inst in LIVE_QUOTES:
        qty = positions[inst.symbol]
        if qty == 0:
            continue
        entry = inst.ask if qty > 0 else inst.bid
        leg_ev = qty * CONTRACT_SIZE * (fair[inst.symbol] - entry)
        total_ev += leg_ev
        print(
            f"  {inst.symbol:10s} qty={qty:>4d}"
            f" fair={fair[inst.symbol]:8.4f}"
            f" entry={entry:8.4f}"
            f" ev={leg_ev:>12,.0f}"
        )
    print(f"  {'TOTAL':10s} {'':>4s} {'':>8s} {'':>8s} ev={total_ev:>12,.0f}")


def plot_single_portfolio_distribution(
    pnl: np.ndarray,
    label: str,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    avg100 = rolling_100_average(pnl) / 1_000_000.0
    single = pnl / 1_000_000.0

    single_lo, single_hi = np.quantile(single, [0.005, 0.995])
    avg_lo, avg_hi = np.quantile(avg100, [0.005, 0.995])

    fig, axes = plt.subplots(2, 1, figsize=(12, 9), constrained_layout=True)

    axes[0].hist(
        single,
        bins=180,
        range=(single_lo, single_hi),
        density=True,
        histtype="step",
        linewidth=2.0,
        label=label,
        color="#4c72b0",
    )
    axes[0].set_title("Single-Simulation PnL Distribution")
    axes[0].set_xlabel("PnL (millions of XIRECs)")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].hist(
        avg100,
        bins=120,
        range=(avg_lo, avg_hi),
        density=True,
        histtype="step",
        linewidth=2.0,
        label=f"{label} avg(100)",
        color="#4c72b0",
    )
    axes[1].set_title("Contest Score Distribution: Average Over 100 Simulations")
    axes[1].set_xlabel("Average PnL over 100 runs (millions of XIRECs)")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle(f"Round 4 Manual Aether Portfolio Distribution: {label}", fontsize=15)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="High-performance Round 4 manual Aether portfolio simulator."
    )
    parser.add_argument("--fair-paths", type=int, default=600_000)
    parser.add_argument("--portfolio-paths", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument(
        "--portfolio-spec",
        type=str,
        default=None,
        help="Comma-separated SYMBOL=QTY pairs, e.g. 'AC_50_P=2,AC_50_C=3,AC_35_P=-50'.",
    )
    parser.add_argument(
        "--portfolio-json",
        type=Path,
        default=None,
        help="JSON file mapping symbol to integer quantity.",
    )
    parser.add_argument(
        "--use-recommended",
        action="store_true",
        help="Use the script's recommended max-edge portfolio.",
    )
    parser.add_argument(
        "--auto-hedge",
        action="store_true",
        help="Also search for the best AC spot hedge for the given option portfolio.",
    )
    parser.add_argument("--hedge-min", type=int, default=-100)
    parser.add_argument("--hedge-max", type=int, default=100)
    parser.add_argument(
        "--label",
        type=str,
        default="portfolio",
        help="Label used in the plot title and console output.",
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=OUTPUT_DIR / "aether_manual_pnl_distribution.png",
    )
    args = parser.parse_args()

    if args.threads > 0:
        set_num_threads(args.threads)

    fair = mc_fair_values(n_paths=args.fair_paths, seed=args.seed)
    portfolio_source, positions = resolve_portfolio(args, fair)

    print_edge_table(fair, positions)
    print_leg_ev(positions, fair)

    option_quantities, option_entry_prices = build_option_vectors(positions)
    base_pnl, st21 = simulate_base_portfolio_numba(
        n_paths=args.portfolio_paths,
        seed=args.seed + 1,
        option_quantities=option_quantities,
        entry_prices=option_entry_prices,
    )
    base_spot_qty = positions.get("AC", 0)
    portfolio_pnl = portfolio_pnl_from_base(base_pnl=base_pnl, st21=st21, hedge_spot=base_spot_qty)
    portfolio_summary = summarize_distribution(portfolio_pnl)

    print("\nPortfolio summary:")
    print(f"  numba threads={get_num_threads()}  paths={args.portfolio_paths:,}")
    print_distribution_summary(args.label, portfolio_summary)

    print_portfolio_ticket(f"Input ticket ({portfolio_source})", positions, hedge_spot=0)

    plot_single_portfolio_distribution(
        pnl=portfolio_pnl,
        label=args.label,
        out_path=args.plot_path,
    )
    print(f"\nSaved distribution plot to {args.plot_path}")

    if args.auto_hedge:
        best_hedge, neg_prob, avg100_std, mean_pnl = hedge_summary(
            base_pnl=portfolio_pnl,
            st21=st21,
            hedge_grid=range(args.hedge_min, args.hedge_max + 1),
        )
        hedged_pnl = portfolio_pnl_from_base(base_pnl=portfolio_pnl, st21=st21, hedge_spot=best_hedge)
        print("\nBest AC hedge on top of the supplied option book:")
        print_distribution_summary(
            f"{args.label} + hedge ({best_hedge:+d} AC)",
            summarize_distribution(hedged_pnl),
        )
        print(
            "  hedge selector:"
            f" hedge={best_hedge:+d}"
            f" avg100_std={avg100_std:,.0f}"
            f" avg100_neg_prob={neg_prob:.4f}"
            f" hedged_mean={mean_pnl:,.0f}"
        )
        hedge_positions = positions.copy()
        hedge_positions["AC"] = hedge_positions.get("AC", 0) + best_hedge
        print_portfolio_ticket("Ticket with best extra AC hedge", hedge_positions, hedge_spot=0)


if __name__ == "__main__":
    main()
