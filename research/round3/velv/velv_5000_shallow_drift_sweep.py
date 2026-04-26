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
DEFAULT_OUT_DIR = ROOT / "outputs" / "velv_5000_shallow_drift_sweep"
BACKTEST_SCRIPT = ROOT / "scripts" / "run_backtest.py"
ROUND3_DATA_DIR = ROOT / "data" / "rounds" / "ROUND_3"
TTE_BY_DAY = {0: 8.0, 1: 7.0, 2: 6.0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Focused backtest sweep for VEV_5000 shallow-ITM surface-fair + delta-drift idea."
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--day", type=int, choices=[0, 1, 2], default=None)
    parser.add_argument("--fair-spans", type=int, nargs="+", default=[1, 5])
    parser.add_argument("--quote-ticks", type=float, nargs="+", default=[3.0, 5.0])
    parser.add_argument("--take-edges", type=float, nargs="+", default=[3.0, 5.0])
    parser.add_argument("--inventory-skews", type=float, nargs="+", default=[0.04])
    parser.add_argument("--active-limits", type=int, nargs="+", default=[60])
    parser.add_argument("--drift-scales", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    parser.add_argument("--hedges", type=int, nargs="+", choices=[0, 1], default=[0])
    parser.add_argument("--progress-every", type=int, default=4)
    return parser.parse_args()


def render_bot(
    bot_path: Path,
    trading_day: int,
    fair_span: int,
    quote_ticks: float,
    take_edge: float,
    inventory_skew: float,
    active_limit: int,
    drift_scale: float,
    hedge: int,
) -> None:
    root_path = ROOT.as_posix()
    source = f"""from pathlib import Path
import sys

ROOT = Path({root_path!r})
ROUND_DIR = ROOT / "rounds" / "round_3"
for candidate in (ROOT, ROUND_DIR):
    candidate_str = str(candidate)
    if candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

from velv_5000_shallow_drift_mm import Trader as BaseShallowTrader


class Trader(BaseShallowTrader):
    ITM_BS_TTE_DAYS = {float(TTE_BY_DAY[int(trading_day)])!r}
    SHALLOW_FAIR_SPAN = {int(fair_span)!r}
    SHALLOW_BID_TICKS = {float(quote_ticks)!r}
    SHALLOW_ASK_TICKS = {float(quote_ticks)!r}
    SHALLOW_TAKE_EDGE = {float(take_edge)!r}
    SHALLOW_INVENTORY_SKEW = {float(inventory_skew)!r}
    SHALLOW_ACTIVE_LIMIT = {int(active_limit)!r}
    ITM_BS_DRIFT_SCALE = {float(drift_scale)!r}
    ENABLE_SHALLOW_DELTA_HEDGE = {bool(int(hedge))!r}
"""
    bot_path.write_text(source, encoding="utf-8")


def run_one_day(
    combo_tag: str,
    trading_day: int,
    fair_span: int,
    quote_ticks: float,
    take_edge: float,
    inventory_skew: float,
    active_limit: int,
    drift_scale: float,
    hedge: int,
    out_root: Path,
    tmp_dir: Path,
) -> dict:
    bot_path = tmp_dir / f"{combo_tag}_day{trading_day}.py"
    render_bot(
        bot_path=bot_path,
        trading_day=trading_day,
        fair_span=fair_span,
        quote_ticks=quote_ticks,
        take_edge=take_edge,
        inventory_skew=inventory_skew,
        active_limit=active_limit,
        drift_scale=drift_scale,
        hedge=hedge,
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
    }


def evaluate_combo(payload: tuple[int, int | None, int, float, float, float, int, float, int, str]) -> dict:
    combo_id, requested_day, fair_span, quote_ticks, take_edge, inventory_skew, active_limit, drift_scale, hedge, out_root_raw = payload
    out_root = Path(out_root_raw)
    combo_tag = (
        f"combo_{combo_id:03d}_fs{fair_span}_qt{quote_ticks:.1f}_te{take_edge:.1f}"
        f"_sk{inventory_skew:.2f}_lim{active_limit}_ds{drift_scale:.2f}_hg{hedge}"
    ).replace(".", "p")
    days = [int(requested_day)] if requested_day is not None else [0, 1, 2]

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="velv_5000_shallow_", dir="/tmp") as tmp_dir_raw:
        tmp_dir = Path(tmp_dir_raw)
        day_rows = [
            run_one_day(
                combo_tag=combo_tag,
                trading_day=day,
                fair_span=fair_span,
                quote_ticks=quote_ticks,
                take_edge=take_edge,
                inventory_skew=inventory_skew,
                active_limit=active_limit,
                drift_scale=drift_scale,
                hedge=hedge,
                out_root=out_root,
                tmp_dir=tmp_dir,
            )
            for day in days
        ]
    elapsed = time.perf_counter() - started

    day_equity = {row["day"]: row["final_total_equity"] for row in day_rows}
    equities = [row["final_total_equity"] for row in day_rows]
    total_fills = sum(row["num_fills"] for row in day_rows)
    row = {
        "combo_id": combo_id,
        "trading_day": -1 if requested_day is None else int(requested_day),
        "fair_span": fair_span,
        "quote_ticks": quote_ticks,
        "take_edge": take_edge,
        "inventory_skew": inventory_skew,
        "active_limit": active_limit,
        "drift_scale": drift_scale,
        "hedge": int(hedge),
        "elapsed_sec": elapsed,
        "total_equity": float(sum(equities)),
        "min_day_equity": float(min(equities)),
        "mean_day_equity": float(sum(equities) / len(equities)),
        "std_day_equity": float(pd.Series(equities).std(ddof=0)),
        "total_fills": int(total_fills),
        "day0_equity": float(day_equity.get(0, float("nan"))),
        "day1_equity": float(day_equity.get(1, float("nan"))),
        "day2_equity": float(day_equity.get(2, float("nan"))),
    }
    row["robust_score"] = row["min_day_equity"] + 0.35 * row["mean_day_equity"] - 0.15 * row["std_day_equity"]
    return row


def build_payloads(args: argparse.Namespace, out_root: Path) -> list[tuple[int, int | None, int, float, float, float, int, float, int, str]]:
    payloads: list[tuple[int, int | None, int, float, float, float, int, float, int, str]] = []
    combo_id = 0
    for fair_span, quote_ticks, take_edge, inventory_skew, active_limit, drift_scale, hedge in itertools.product(
        args.fair_spans,
        args.quote_ticks,
        args.take_edges,
        args.inventory_skews,
        args.active_limits,
        args.drift_scales,
        args.hedges,
    ):
        payloads.append(
            (
                combo_id,
                None if args.day is None else int(args.day),
                int(fair_span),
                float(quote_ticks),
                float(take_edge),
                float(inventory_skew),
                int(active_limit),
                float(drift_scale),
                int(hedge),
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
        "fair_span",
        "quote_ticks",
        "take_edge",
        "inventory_skew",
        "active_limit",
        "drift_scale",
        "hedge",
        "elapsed_sec",
    ]
    print(results[cols].head(int(args.top)).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
