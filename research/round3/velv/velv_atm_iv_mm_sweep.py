#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = ROOT / "outputs" / "velv_atm_iv_mm_sweep"
BACKTEST_SCRIPT = ROOT / "scripts" / "run_backtest.py"
ROUND3_DATA_DIR = ROOT / "data" / "rounds" / "ROUND_3"
TTE_BY_DAY = {0: 8.0, 1: 7.0, 2: 6.0}
PRODUCT_SETS = {
    "central2": ("VEV_5200", "VEV_5300"),
    "low3": ("VEV_5100", "VEV_5200", "VEV_5300"),
    "high3": ("VEV_5200", "VEV_5300", "VEV_5400"),
    "core4": ("VEV_5100", "VEV_5200", "VEV_5300", "VEV_5400"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest sweep for ATM fair-IV market making with delta hedge."
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--day", type=int, choices=[0, 1, 2], default=None)
    parser.add_argument("--iv-alphas", type=float, nargs="+", default=[0.04, 0.08, 0.16])
    parser.add_argument("--quote-widths", type=float, nargs="+", default=[1.0, 1.5, 2.0])
    parser.add_argument("--take-edges", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    parser.add_argument("--inventory-skews", type=float, nargs="+", default=[0.0, 0.02])
    parser.add_argument("--active-limits", type=int, nargs="+", default=[60, 100])
    parser.add_argument("--order-sizes", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--hedge-deadbands", type=float, nargs="+", default=[8.0, 16.0])
    parser.add_argument("--hedges", type=int, nargs="+", choices=[0, 1], default=[1])
    parser.add_argument("--product-sets", nargs="+", choices=sorted(PRODUCT_SETS), default=["core4"])
    parser.add_argument("--iv-modes", nargs="+", choices=["flat_median", "surface_quad"], default=["flat_median"])
    parser.add_argument("--progress-every", type=int, default=16)
    return parser.parse_args()


def render_bot(
    bot_path: Path,
    trading_day: int,
    iv_alpha: float,
    quote_width: float,
    take_edge: float,
    inventory_skew: float,
    active_limit: int,
    order_size: int,
    hedge_deadband: float,
    hedge: int,
    product_set: str,
    iv_mode: str,
) -> None:
    root_path = ROOT.as_posix()
    atm_products = PRODUCT_SETS[str(product_set)]
    source = f"""from pathlib import Path
import sys

ROOT = Path({root_path!r})
ROUND_DIR = ROOT / "rounds" / "round_3"
for candidate in (ROOT, ROUND_DIR):
    candidate_str = str(candidate)
    if candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

from velv_atm_iv_mm import Trader as BaseAtmIvTrader


class Trader(BaseAtmIvTrader):
    ATM_PRODUCTS = {atm_products!r}
    ATM_IV_PRODUCTS = {atm_products!r}
    IV_MODE = {str(iv_mode)!r}
    TTE_DAYS = {float(TTE_BY_DAY[int(trading_day)])!r}
    FAIR_IV_ALPHA = {float(iv_alpha)!r}
    ATM_QUOTE_WIDTH = {float(quote_width)!r}
    ATM_TAKE_EDGE = {float(take_edge)!r}
    ATM_INVENTORY_SKEW = {float(inventory_skew)!r}
    ATM_ACTIVE_LIMIT = {int(active_limit)!r}
    ATM_ORDER_SIZE = {int(order_size)!r}
    ATM_TAKE_SIZE = {int(order_size)!r}
    HEDGE_DEADBAND = {float(hedge_deadband)!r}
    ENABLE_DELTA_HEDGE = {bool(int(hedge))!r}
"""
    bot_path.write_text(source, encoding="utf-8")


def run_one_day(
    combo_tag: str,
    trading_day: int,
    iv_alpha: float,
    quote_width: float,
    take_edge: float,
    inventory_skew: float,
    active_limit: int,
    order_size: int,
    hedge_deadband: float,
    hedge: int,
    product_set: str,
    iv_mode: str,
    out_root: Path,
    tmp_dir: Path,
) -> dict:
    bot_path = tmp_dir / f"{combo_tag}_day{trading_day}.py"
    render_bot(
        bot_path=bot_path,
        trading_day=trading_day,
        iv_alpha=iv_alpha,
        quote_width=quote_width,
        take_edge=take_edge,
        inventory_skew=inventory_skew,
        active_limit=active_limit,
        order_size=order_size,
        hedge_deadband=hedge_deadband,
        hedge=hedge,
        product_set=product_set,
        iv_mode=iv_mode,
    )

    backtest_out = out_root / combo_tag / f"day{trading_day}"
    command = [
        sys.executable,
        str(BACKTEST_SCRIPT),
        "--bot",
        str(bot_path),
        "--out",
        str(backtest_out),
        "--round",
        "3",
        "--prices",
        str(ROUND3_DATA_DIR / f"prices_round_3_day_{trading_day}.csv"),
        "--trades",
        str(ROUND3_DATA_DIR / f"trades_round_3_day_{trading_day}.csv"),
    ]
    subprocess.run(
        command,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )

    with open(backtest_out / "summary.json", "r", encoding="utf-8") as handle:
        summary = json.load(handle)
    return {
        "day": int(trading_day),
        "final_total_equity": float(summary["final_total_equity"]),
        "num_fills": int(summary["num_fills"]),
        "final_positions": summary.get("final_positions", {}),
    }


def evaluate_combo(payload: tuple[int, int | None, float, float, float, float, int, int, float, int, str, str, str]) -> dict:
    (
        combo_id,
        requested_day,
        iv_alpha,
        quote_width,
        take_edge,
        inventory_skew,
        active_limit,
        order_size,
        hedge_deadband,
        hedge,
        product_set,
        iv_mode,
        out_root_raw,
    ) = payload
    out_root = Path(out_root_raw)
    combo_tag = (
        f"combo_{combo_id:04d}_a{iv_alpha:.2f}_qw{quote_width:.1f}_te{take_edge:.1f}"
        f"_sk{inventory_skew:.2f}_lim{active_limit}_sz{order_size}_hd{hedge_deadband:.0f}_hg{hedge}_{product_set}_{iv_mode}"
    ).replace(".", "p")
    days = [int(requested_day)] if requested_day is not None else [0, 1, 2]

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="velv_atm_iv_mm_", dir="/tmp") as tmp_dir_raw:
        tmp_dir = Path(tmp_dir_raw)
        day_rows = [
            run_one_day(
                combo_tag=combo_tag,
                trading_day=day,
                iv_alpha=iv_alpha,
                quote_width=quote_width,
                take_edge=take_edge,
                inventory_skew=inventory_skew,
                active_limit=active_limit,
                order_size=order_size,
                hedge_deadband=hedge_deadband,
                hedge=hedge,
                product_set=product_set,
                iv_mode=iv_mode,
                out_root=out_root,
                tmp_dir=tmp_dir,
            )
            for day in days
        ]
    elapsed = time.perf_counter() - started

    day_equity = {row["day"]: row["final_total_equity"] for row in day_rows}
    equities = [row["final_total_equity"] for row in day_rows]
    total_fills = sum(row["num_fills"] for row in day_rows)
    tracked_products = ("VELVETFRUIT_EXTRACT", *PRODUCT_SETS[str(product_set)])
    final_positions = {
        row["day"]: {
            product: int(row["final_positions"].get(product, 0))
            for product in tracked_products
        }
        for row in day_rows
    }
    row = {
        "combo_id": combo_id,
        "trading_day": -1 if requested_day is None else int(requested_day),
        "iv_alpha": iv_alpha,
        "quote_width": quote_width,
        "take_edge": take_edge,
        "inventory_skew": inventory_skew,
        "active_limit": active_limit,
        "order_size": order_size,
        "hedge_deadband": hedge_deadband,
        "hedge": int(hedge),
        "product_set": str(product_set),
        "iv_mode": str(iv_mode),
        "elapsed_sec": elapsed,
        "total_equity": float(sum(equities)),
        "min_day_equity": float(min(equities)),
        "mean_day_equity": float(sum(equities) / len(equities)),
        "std_day_equity": float(pd.Series(equities).std(ddof=0)),
        "total_fills": int(total_fills),
        "day0_equity": float(day_equity.get(0, float("nan"))),
        "day1_equity": float(day_equity.get(1, float("nan"))),
        "day2_equity": float(day_equity.get(2, float("nan"))),
        "final_positions": json.dumps(final_positions, sort_keys=True),
    }
    row["robust_score"] = row["min_day_equity"] + 0.35 * row["mean_day_equity"] - 0.15 * row["std_day_equity"]
    return row


def build_payloads(args: argparse.Namespace, out_root: Path) -> list[tuple[int, int | None, float, float, float, float, int, int, float, int, str, str, str]]:
    payloads: list[tuple[int, int | None, float, float, float, float, int, int, float, int, str, str, str]] = []
    combo_id = 0
    for iv_alpha, quote_width, take_edge, inventory_skew, active_limit, order_size, hedge_deadband, hedge, product_set, iv_mode in itertools.product(
        args.iv_alphas,
        args.quote_widths,
        args.take_edges,
        args.inventory_skews,
        args.active_limits,
        args.order_sizes,
        args.hedge_deadbands,
        args.hedges,
        args.product_sets,
        args.iv_modes,
    ):
        payloads.append(
            (
                combo_id,
                None if args.day is None else int(args.day),
                float(iv_alpha),
                float(quote_width),
                float(take_edge),
                float(inventory_skew),
                int(active_limit),
                int(order_size),
                float(hedge_deadband),
                int(hedge),
                str(product_set),
                str(iv_mode),
                str(out_root),
            )
        )
        combo_id += 1
    return payloads


def main() -> None:
    args = parse_args()
    out_root = args.out if args.out is not None else DEFAULT_OUT_DIR
    out_root.mkdir(parents=True, exist_ok=True)

    payloads = build_payloads(args, out_root=out_root)
    jobs = int(args.jobs) if int(args.jobs) > 0 else min(os.cpu_count() or 1, len(payloads))
    jobs = max(1, min(jobs, len(payloads)))
    progress_every = max(1, int(args.progress_every))
    total_payloads = len(payloads)

    started = time.perf_counter()
    rows = []
    if jobs == 1:
        for idx, payload in enumerate(payloads, start=1):
            rows.append(evaluate_combo(payload))
            if idx % progress_every == 0 or idx == total_payloads:
                elapsed = time.perf_counter() - started
                print(f"[{idx}/{total_payloads}] elapsed={elapsed:.1f}s", flush=True)
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=jobs) as pool:
            for idx, row in enumerate(pool.imap_unordered(evaluate_combo, payloads), start=1):
                rows.append(row)
                if idx % progress_every == 0 or idx == total_payloads:
                    elapsed = time.perf_counter() - started
                    print(f"[{idx}/{total_payloads}] elapsed={elapsed:.1f}s", flush=True)
    finished = time.perf_counter()

    results = pd.DataFrame(rows)
    results = results.sort_values(
        ["robust_score", "total_equity", "min_day_equity", "std_day_equity"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    results.insert(0, "rank", range(1, len(results) + 1))

    out_csv = out_root / "summary.csv"
    results.to_csv(out_csv, index=False)

    print(f"Variants: {len(payloads)}", flush=True)
    print(f"Jobs: {jobs}", flush=True)
    if args.day is not None:
        print(f"Historical day: {args.day}", flush=True)
    print(f"Wrote: {out_csv}", flush=True)
    print(f"Elapsed: {finished - started:.2f}s", flush=True)
    cols = [
        "rank",
        "robust_score",
        "total_equity",
        "min_day_equity",
        "mean_day_equity",
        "std_day_equity",
        "day0_equity",
        "day1_equity",
        "day2_equity",
        "total_fills",
        "iv_alpha",
        "quote_width",
        "take_edge",
        "inventory_skew",
        "active_limit",
        "order_size",
        "hedge_deadband",
        "hedge",
        "product_set",
        "iv_mode",
        "elapsed_sec",
    ]
    print(results[cols].head(int(args.top)).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
