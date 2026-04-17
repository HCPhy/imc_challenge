"""
pep_recycle_sweep.py  —  parallelised full-long recycle parameter sweep for PEP.

Run from the repo root:
    python research/round1/pep_recycle_sweep.py
    python research/round1/pep_recycle_sweep.py --sell-edges 5.0 5.5 6.0 --min-cores 70 72
    python research/round1/pep_recycle_sweep.py --source-modes all --exit-modes capped_exit
    python research/round1/pep_recycle_sweep.py --caps 2 5 10 --timeouts 5000 10000 50000

Results are saved to research/round1/pep_recycle_sweep_results.csv by default.
"""

import argparse
import re
import time
import multiprocessing as mp
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Fixed config
# ---------------------------------------------------------------------------
ROOT          = Path(__file__).resolve().parents[2]
ROUND_ID      = 1
DATA_DIR      = ROOT / f"data/rounds/ROUND_{ROUND_ID}"
PEP_PRODUCT   = "INTARIAN_PEPPER_ROOT"
PEP_K         = 0.001
HARD_LIMIT    = 80
ORDER_SIZE    = 10
HOLDOUT_DAYS  = [0]
BACKTEST_DAYS = [-2, -1, 0]

EXIT_CFGS = {
    "bnh_exit":    {"sell_start": 999_000, "sell_width": None, "sell_cap": 10},
    "capped_exit": {"sell_start": 998_000, "sell_width": 7.5,  "sell_cap": 6},
}

# ---------------------------------------------------------------------------
# Default sweep domains
# ---------------------------------------------------------------------------
DEFAULT_SOURCE_MODES = ["all"]
DEFAULT_SELL_EDGES   = [5.0, 5.5, 6.0, 6.5, 7.0]
DEFAULT_MIN_CORES    = [70, 72, 74, 76]
DEFAULT_CAPS         = None          # None → derive as HARD_LIMIT - min_core
DEFAULT_TIMEOUTS     = [999_900]
DEFAULT_WIDTH        = 8.0
DEFAULT_EXIT_MODES   = ["capped_exit"]
DEFAULT_OUT          = Path(__file__).resolve().parent / "pep_recycle_sweep_results.csv"

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _day_from_path(p: Path) -> int:
    m = re.search(r"day_(-?\d+)\.csv$", p.name)
    if not m:
        raise ValueError(f"Cannot parse day from {p}")
    return int(m.group(1))


def load_data():
    price_frames, trade_frames = [], []
    for pp in sorted(DATA_DIR.glob(f"prices_round_{ROUND_ID}_day_*.csv"), key=_day_from_path):
        df = pd.read_csv(pp, sep=";"); df["day"] = _day_from_path(pp)
        price_frames.append(df)
    for tp in sorted(DATA_DIR.glob(f"trades_round_{ROUND_ID}_day_*.csv"), key=_day_from_path):
        df = pd.read_csv(tp, sep=";"); df["day"] = _day_from_path(tp)
        trade_frames.append(df)
    prices = pd.concat(price_frames, ignore_index=True)
    trades = pd.concat(trade_frames, ignore_index=True)
    prices.columns = [c.strip() for c in prices.columns]
    trades.columns = [c.strip() for c in trades.columns]
    prices = prices[prices["product"] == PEP_PRODUCT].copy()
    trades = trades[trades["symbol"] == PEP_PRODUCT].copy()
    return (prices.sort_values(["day", "timestamp"]).reset_index(drop=True),
            trades.sort_values(["day", "timestamp"]).reset_index(drop=True))


def build_day_inputs(prices: pd.DataFrame, trades: pd.DataFrame) -> dict:
    has_bid = prices["bid_price_1"].notna()
    has_ask = prices["ask_price_1"].notna()
    prices["mid_bbo"] = np.where(has_bid & has_ask,
                                  (prices["bid_price_1"] + prices["ask_price_1"]) / 2,
                                  np.nan)
    prices["mid_for_analysis"] = (
        prices.groupby("day", sort=False)["mid_bbo"]
        .transform(lambda s: s.ffill().bfill())
    )
    tape_by_day: dict = {}
    for day in BACKTEST_DAYS:
        sub = trades[trades["day"] == day][["timestamp", "price", "quantity"]].copy()
        tape: dict = {}
        for ts, grp in sub.groupby("timestamp"):
            tape[int(ts)] = [[float(r.price), int(r.quantity)]
                             for r in grp.itertuples(index=False) if int(r.quantity) > 0]
        tape_by_day[day] = tape

    day_inputs = {}
    for day in BACKTEST_DAYS:
        day_df = (prices[prices["day"] == day]
                  .dropna(subset=["mid_for_analysis"])
                  .sort_values("timestamp").reset_index(drop=True))
        day_tape = tape_by_day[day]
        records = []
        for row in day_df.itertuples(index=False):
            ts  = int(row.timestamp)
            mid = float(row.mid_for_analysis)
            bids, asks = [], []
            for lvl in (1, 2, 3):
                bp = getattr(row, f"bid_price_{lvl}", None)
                bv = getattr(row, f"bid_volume_{lvl}", None)
                ap = getattr(row, f"ask_price_{lvl}", None)
                av = getattr(row, f"ask_volume_{lvl}", None)
                if bp is not None and bv is not None and not np.isnan(bp) and bv > 0:
                    bids.append([int(bp), int(bv)])
                if ap is not None and av is not None and not np.isnan(ap) and av > 0:
                    asks.append([int(ap), int(av)])
            bids.sort(key=lambda x: -x[0])
            asks.sort(key=lambda x:  x[0])
            records.append({
                "timestamp": ts,
                "mid":       mid,
                "mid_c":     mid - PEP_K * ts,
                "bids":      bids,
                "asks":      asks,
                "tape":      list(day_tape.get(ts, [])),
            })
        day_inputs[day] = records
    return day_inputs

# ---------------------------------------------------------------------------
# Simulation helpers
# ---------------------------------------------------------------------------

def _mutating_take_buy(asks, tape, want, limit_price, use_tape):
    got, cash = 0, 0.0
    rem = int(want)
    for level in asks:
        ap, aq = level
        if rem <= 0 or aq <= 0 or ap > limit_price: continue
        fq = min(rem, aq)
        got += fq; cash -= ap * fq; rem -= fq; level[1] -= fq
    if use_tape and rem > 0:
        for trade in tape:
            p, q = trade
            if rem <= 0 or q <= 0 or p > limit_price: continue
            fq = min(rem, int(q))
            got += fq; cash -= limit_price * fq; rem -= fq; trade[1] -= fq
    return got, cash


def _mutating_take_sell(bids, tape, want, limit_price, use_tape):
    got, cash = 0, 0.0
    rem = int(want)
    for level in bids:
        bp, bq = level
        if rem <= 0 or bq <= 0 or bp < limit_price: continue
        fq = min(rem, bq)
        got += fq; cash += bp * fq; rem -= fq; level[1] -= fq
    if use_tape and rem > 0:
        for trade in tape:
            p, q = trade
            if rem <= 0 or q <= 0 or p < limit_price: continue
            fq = min(rem, int(q))
            got += fq; cash += limit_price * fq; rem -= fq; trade[1] -= fq
    return got, cash


def _best_sell_price(bids, tape, limit_price, use_tape):
    prices = [p for p, q in bids if q > 0 and p >= limit_price]
    if use_tape:
        prices.extend([p for p, q in tape if q > 0 and p >= limit_price])
    return max(prices) if prices else None


def _simulate_day(day_records, sell_edge_min, min_core, recycle_cap,
                  buyback_timeout, buyback_width, use_tape, exit_cfg):
    final_sell_start = exit_cfg["sell_start"]
    final_sell_width = exit_cfg["sell_width"]
    final_sell_cap   = exit_cfg["sell_cap"]

    position = cash = 0
    mid0_est = n_obs = 0
    buy_done = sell_done = under_since = None
    last_mid = 0.0
    sell_vol = buy_vol = timeout_vol = 0
    sell_events = buy_events = 0
    max_recycled = max_pos = 0

    for rec in day_records:
        ts       = int(rec["timestamp"])
        last_mid = rec["mid"]
        n_obs   += 1
        mid0_est = (rec["mid_c"] if mid0_est == 0 and n_obs == 1
                    else mid0_est + (rec["mid_c"] - mid0_est) / n_obs)
        fair = mid0_est + PEP_K * ts

        asks = [list(x) for x in rec["asks"]]
        bids = [list(x) for x in rec["bids"]]
        tape = [list(x) for x in rec["tape"]]

        if ts >= final_sell_start:
            if position > 0 and bids:
                if final_sell_width is None:
                    # bnh_exit: take best available bid
                    lim  = max(b[0] for b in bids if b[1] > 0)
                    want = min(final_sell_cap, position)
                    got, delta = _mutating_take_sell(bids, tape, want, lim, use_tape)
                    position -= got; cash += delta
                else:
                    # capped_exit: anomaly sweep then width sweep
                    tick_cap    = min(final_sell_cap, position)
                    anomaly_lim = int(np.floor(fair) + 1)
                    got, delta  = _mutating_take_sell(bids, tape, tick_cap, anomaly_lim, use_tape)
                    position -= got; cash += delta; tick_cap -= got
                    if tick_cap > 0 and position > 0:
                        w_lim     = int(np.ceil(fair - final_sell_width))
                        rem_bids  = [b for b in bids if b[1] > 0]
                        if rem_bids and max(b[0] for b in rem_bids) >= w_lim:
                            got, delta = _mutating_take_sell(
                                bids, tape, min(tick_cap, position), w_lim, use_tape)
                            position -= got; cash += delta
                if position == 0 and sell_done is None:
                    sell_done = ts
        else:
            if position < HARD_LIMIT and asks:
                buy_lim = int(np.ceil(fair) - 1)
                want    = min(recycle_cap, HARD_LIMIT - position)
                got, delta = _mutating_take_buy(asks, tape, want, buy_lim, use_tape)
                if got:
                    position += got; cash += delta
                    buy_vol += got; buy_events += 1
                    if position == HARD_LIMIT:
                        under_since = None

                if position < HARD_LIMIT:
                    if under_since is None:
                        under_since = ts
                    timed_out     = (ts - under_since) >= buyback_timeout
                    still_entering = buy_done is None
                    if timed_out or still_entering:
                        w_lim = int(np.floor(fair + buyback_width))
                        want  = min(ORDER_SIZE if still_entering else recycle_cap,
                                    HARD_LIMIT - position)
                        got, delta = _mutating_take_buy(asks, tape, want, w_lim, use_tape)
                        if got:
                            position += got; cash += delta
                            if not still_entering:
                                timeout_vol += got
                            if position == HARD_LIMIT:
                                under_since = None

            if position == HARD_LIMIT and buy_done is None:
                buy_done = ts; under_since = None

            if position > min_core and bids:
                s_lim = int(np.floor(fair + sell_edge_min) + 1)
                best  = _best_sell_price(bids, tape, s_lim, use_tape)
                if best is not None:
                    want = min(recycle_cap, position - min_core)
                    got, delta = _mutating_take_sell(bids, tape, want, s_lim, use_tape)
                    if got:
                        position -= got; cash += delta
                        sell_vol += got; sell_events += 1
                        under_since = ts if under_since is None else under_since

        if buy_done is not None and ts < final_sell_start:
            max_recycled = max(max_recycled, HARD_LIMIT - position)
        max_pos = max(max_pos, position)

    return {
        "final_equity":   cash + position * last_mid,
        "final_position": position,
        "max_position":   max_pos,
        "sell_vol":       sell_vol,
        "buy_vol":        buy_vol,
        "timeout_vol":    timeout_vol,
        "sell_events":    sell_events,
        "buy_events":     buy_events,
        "max_recycled":   max_recycled,
    }

# ---------------------------------------------------------------------------
# Worker (top-level for multiprocessing pickling)
# ---------------------------------------------------------------------------
_DAY_INPUTS:    dict  = {}
_BUYBACK_WIDTH: float = DEFAULT_WIDTH

def _worker(args):
    source_mode, sell_edge, min_core, cap, timeout, exit_mode = args
    use_tape  = (source_mode == "all")
    exit_cfg  = EXIT_CFGS[exit_mode]
    day_results = {
        day: _simulate_day(
            _DAY_INPUTS[day],
            sell_edge_min=sell_edge,
            min_core=min_core,
            recycle_cap=cap,
            buyback_timeout=timeout,
            buyback_width=_BUYBACK_WIDTH,
            use_tape=use_tape,
            exit_cfg=exit_cfg,
        )
        for day in BACKTEST_DAYS
    }
    total_equity   = sum(r["final_equity"] for r in day_results.values())
    holdout_equity = sum(r["final_equity"] for d, r in day_results.items()
                         if d in HOLDOUT_DAYS)
    return {
        "source_mode":   source_mode,
        "sell_edge":     sell_edge,
        "min_core":      min_core,
        "recycle_cap":   cap,
        "timeout":       timeout,
        "exit_mode":     exit_mode,
        "total_equity":  total_equity,
        "holdout_equity": holdout_equity,
        "all_flat":      all(r["final_position"] == 0 for r in day_results.values()),
        "all_reached_80": all(r["max_position"] >= HARD_LIMIT for r in day_results.values()),
        "sell_vol":      sum(r["sell_vol"]     for r in day_results.values()),
        "buy_vol":       sum(r["buy_vol"]       for r in day_results.values()),
        "timeout_vol":   sum(r["timeout_vol"]   for r in day_results.values()),
        "sell_events":   sum(r["sell_events"]   for r in day_results.values()),
        "max_recycled":  max(r["max_recycled"]  for r in day_results.values()),
    }

def _init_worker(day_inputs, buyback_width):
    global _DAY_INPUTS, _BUYBACK_WIDTH
    _DAY_INPUTS    = day_inputs
    _BUYBACK_WIDTH = buyback_width

# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------

def _simulate_baseline_day(day_records):
    position = cash = 0; last_mid = 0.0
    for rec in day_records:
        ts = int(rec["timestamp"]); last_mid = rec["mid"]
        asks = [list(x) for x in rec["asks"]]
        bids = [list(x) for x in rec["bids"]]
        tape = [list(x) for x in rec["tape"]]
        if ts < 999_000 and position < HARD_LIMIT and asks:
            got, delta = _mutating_take_buy(asks, tape,
                                            min(ORDER_SIZE, HARD_LIMIT - position),
                                            asks[0][0], use_tape=True)
            position += got; cash += delta
        elif ts >= 999_000 and position > 0 and bids:
            got, delta = _mutating_take_sell(bids, tape,
                                             min(ORDER_SIZE, position),
                                             bids[0][0], use_tape=True)
            position -= got; cash += delta
    return cash + position * last_mid

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Parallelised PEP recycle sweep.")
    p.add_argument("--source-modes", nargs="+", choices=["book", "all"],
                   default=DEFAULT_SOURCE_MODES, metavar="M",
                   help="book | all  (all includes same-timestamp tape)")
    p.add_argument("--sell-edges",   nargs="+", type=float,
                   default=DEFAULT_SELL_EDGES,   metavar="F")
    p.add_argument("--min-cores",    nargs="+", type=int,
                   default=DEFAULT_MIN_CORES,    metavar="N")
    p.add_argument("--caps",         nargs="+", type=int,
                   default=DEFAULT_CAPS,         metavar="N",
                   help="recycle_cap values; default: HARD_LIMIT - min_core per combo")
    p.add_argument("--timeouts",     nargs="+", type=int,
                   default=DEFAULT_TIMEOUTS,     metavar="N")
    p.add_argument("--buyback-width", type=float, default=DEFAULT_WIDTH, metavar="F")
    p.add_argument("--exit-modes",   nargs="+", choices=list(EXIT_CFGS),
                   default=DEFAULT_EXIT_MODES,   metavar="M")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, metavar="PATH")
    return p.parse_args()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = _parse_args()
    source_modes = args.source_modes
    sell_edges   = sorted(set(args.sell_edges))
    min_cores    = sorted(set(args.min_cores))
    timeouts     = sorted(set(args.timeouts))
    width        = args.buyback_width
    exit_modes   = args.exit_modes
    out_csv      = args.out

    # build cap list per combo: explicit --caps or derive as HARD_LIMIT - min_core
    explicit_caps = sorted(set(args.caps)) if args.caps else None

    def caps_for(min_core):
        if explicit_caps is not None:
            return explicit_caps
        return [HARD_LIMIT - min_core]

    combos = [
        (sm, se, mc, cap, to, em)
        for sm, se, mc, to, em
        in product(source_modes, sell_edges, min_cores, timeouts, exit_modes)
        for cap in caps_for(mc)
        if HARD_LIMIT - mc > 0 and cap > 0
    ]

    print(f"Sweep domains:")
    print(f"  source_modes  = {source_modes}")
    print(f"  sell_edges    = {sell_edges}")
    print(f"  min_cores     = {min_cores}")
    print(f"  caps          = {explicit_caps if explicit_caps else '[derived: 80 - min_core]'}")
    print(f"  timeouts      = {timeouts}")
    print(f"  buyback_width = {width}")
    print(f"  exit_modes    = {exit_modes}")
    print(f"  combinations  = {len(combos)}")
    print(f"  output        = {out_csv}", flush=True)

    t0 = time.time()
    print("\nLoading data ...", flush=True)
    prices, trades = load_data()
    day_inputs     = build_day_inputs(prices, trades)

    baseline_total   = sum(_simulate_baseline_day(day_inputs[d]) for d in BACKTEST_DAYS)
    holdout_baseline = sum(_simulate_baseline_day(day_inputs[d]) for d in HOLDOUT_DAYS)
    print(f"Baseline total: {baseline_total:,.1f}  holdout: {holdout_baseline:,.1f}", flush=True)

    n = len(combos)
    print(f"Running {n} combos on {mp.cpu_count()} cores ...", flush=True)
    rows = []
    done = 0
    with mp.Pool(processes=mp.cpu_count(),
                 initializer=_init_worker, initargs=(day_inputs, width)) as pool:
        for row in pool.imap_unordered(_worker, combos, chunksize=8):
            row["delta_vs_baseline"] = row["total_equity"]  - baseline_total
            row["holdout_delta"]     = row["holdout_equity"] - holdout_baseline
            rows.append(row)
            done += 1
            if done % 20 == 0 or done == n:
                print(f"  {done}/{n}  ({time.time()-t0:.1f}s)", flush=True)

    df    = pd.DataFrame(rows)
    valid = df[df["all_flat"] & df["all_reached_80"]].copy()

    print("\nTop 10 by total equity:")
    if valid.empty:
        print("No valid rows found where all days finished flat and reached +80.")
    else:
        top10 = valid.sort_values("total_equity", ascending=False).head(10).reset_index(drop=True)
        print(top10[["source_mode", "sell_edge", "min_core", "recycle_cap", "timeout",
                      "exit_mode", "total_equity", "holdout_delta",
                      "sell_vol", "timeout_vol"]].to_string(index=False))

        best_t = valid.sort_values("total_equity",  ascending=False).iloc[0]
        best_h = valid.sort_values("holdout_delta", ascending=False).iloc[0]
        print(f"\nBest total:   {dict(best_t[['source_mode','sell_edge','min_core','recycle_cap','exit_mode','total_equity','holdout_delta']])}")
        print(f"Best holdout: {dict(best_h[['source_mode','sell_edge','min_core','recycle_cap','exit_mode','total_equity','holdout_delta']])}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values("total_equity", ascending=False).to_csv(out_csv, index=False)
    print(f"\nSaved {len(df)} rows → {out_csv}  ({time.time()-t0:.1f}s)")


def cli():
    mp.set_start_method("spawn", force=True)
    main()


if __name__ == "__main__":
    cli()
