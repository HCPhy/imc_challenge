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
DEFAULT_OUT_DIR = ROOT / "outputs" / "velv_4500_accumulation_sweep"
BACKTEST_SCRIPT = ROOT / "scripts" / "run_backtest.py"
ROUND3_DATA_DIR = ROOT / "data" / "rounds" / "ROUND_3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Focused parallel backtest sweep for the standalone VEV_4500 biased accumulation bot."
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--day", type=int, choices=[0, 1, 2], default=1)
    parser.add_argument("--fair-spans", type=int, nargs="+", default=[4, 8, 12])
    parser.add_argument("--bid-ticks", type=float, nargs="+", default=[5.0, 6.0, 7.0, 8.0])
    parser.add_argument("--buy-edges", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    parser.add_argument("--sell-edges", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    parser.add_argument("--target-limits", type=int, nargs="+", default=[60, 100, 140])
    parser.add_argument("--bias-per-units", type=float, nargs="+", default=[0.02, 0.05])
    parser.add_argument("--progress-every", type=int, default=16)
    return parser.parse_args()


def render_bot(
    bot_path: Path,
    trading_day: int,
    fair_span: int,
    bid_ticks: float,
    buy_edge: float,
    sell_edge: float,
    target_limit: int,
    bias_per_unit: float,
) -> None:
    root_path = ROOT.as_posix()
    tte_days = {0: 8.0, 1: 7.0, 2: 6.0}[int(trading_day)]
    source = f"""from pathlib import Path
import sys

CURRENT_DIR = Path(__file__).resolve().parent
ROOT = Path({root_path!r})
ROUND_DIR = ROOT / "rounds" / "round_3"
for candidate in (ROOT, ROUND_DIR):
    candidate_str = str(candidate)
    if candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

from velv_4500_accumulation import Trader as BaseAccumTrader


class Trader(BaseAccumTrader):
    ITM_BS_TTE_DAYS = {tte_days!r}
    ACCUM_TV_FAIR_SPAN = {fair_span!r}
    ACCUM_PASSIVE_BUY_TICKS = {bid_ticks!r}
    ACCUM_BUY_EDGE = {buy_edge!r}
    ACCUM_RICH_SELL_EDGE = {sell_edge!r}
    ACCUM_ACTIVE_LIMIT = {target_limit!r}
    ACCUM_TARGET_BIAS_PER_UNIT = {bias_per_unit!r}
"""
    bot_path.write_text(source, encoding="utf-8")


def evaluate_combo(payload: tuple[int, int, int, float, float, float, int, float, str]) -> dict:
    combo_id, trading_day, fair_span, bid_ticks, buy_edge, sell_edge, target_limit, bias_per_unit, out_root_raw = payload
    out_root = Path(out_root_raw)
    combo_tag = (
        f"day{trading_day}_combo_{combo_id:03d}_fs{fair_span}_bt{bid_ticks:.1f}_be{buy_edge:.1f}"
        f"_se{sell_edge:.1f}_lim{target_limit}_bp{bias_per_unit:.2f}"
    ).replace(".", "p")

    with tempfile.TemporaryDirectory(prefix="velv_4500_accum_", dir="/tmp") as tmp_dir_raw:
        tmp_dir = Path(tmp_dir_raw)
        bot_path = tmp_dir / f"{combo_tag}.py"
        render_bot(
            bot_path=bot_path,
            trading_day=trading_day,
            fair_span=fair_span,
            bid_ticks=bid_ticks,
            buy_edge=buy_edge,
            sell_edge=sell_edge,
            target_limit=target_limit,
            bias_per_unit=bias_per_unit,
        )

        backtest_out = out_root / combo_tag
        command = [
            sys.executable,
            str(BACKTEST_SCRIPT),
            "--bot",
            str(bot_path),
            "--round",
            "3",
            "--prices",
            str(ROUND3_DATA_DIR / f"prices_round_3_day_{trading_day}.csv"),
            "--trades",
            str(ROUND3_DATA_DIR / f"trades_round_3_day_{trading_day}.csv"),
            "--out",
            str(backtest_out),
        ]
        started = time.perf_counter()
        subprocess.run(
            command,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        elapsed = time.perf_counter() - started

    with open(backtest_out / "summary.json", "r", encoding="utf-8") as handle:
        summary = json.load(handle)

    final_positions = summary.get("final_positions", {})
    row = {
        "combo_id": combo_id,
        "trading_day": int(trading_day),
        "fair_span": fair_span,
        "bid_ticks": bid_ticks,
        "buy_edge": buy_edge,
        "sell_edge": sell_edge,
        "target_limit": target_limit,
        "bias_per_unit": bias_per_unit,
        "elapsed_sec": elapsed,
        "total_equity": float(summary["final_total_equity"]),
        "total_fills": int(summary["num_fills"]),
        "final_position": int(final_positions.get("VEV_4500", 0)),
    }
    row["equity_per_fill"] = row["total_equity"] / max(1, row["total_fills"])
    row["carry_score"] = row["total_equity"] - 1.5 * abs(row["final_position"] - row["target_limit"])
    return row


def build_payloads(args: argparse.Namespace, out_root: Path) -> list[tuple[int, int, int, float, float, float, int, float, str]]:
    payloads: list[tuple[int, int, int, float, float, float, int, float, str]] = []
    combo_id = 0
    for fair_span, bid_ticks, buy_edge, sell_edge, target_limit, bias_per_unit in itertools.product(
        args.fair_spans,
        args.bid_ticks,
        args.buy_edges,
        args.sell_edges,
        args.target_limits,
        args.bias_per_units,
    ):
        payloads.append(
            (
                combo_id,
                int(args.day),
                int(fair_span),
                float(bid_ticks),
                float(buy_edge),
                float(sell_edge),
                int(target_limit),
                float(bias_per_unit),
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
    jobs = max(1, min(int(args.jobs), len(payloads)))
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
        ["carry_score", "total_equity", "equity_per_fill", "final_position"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    results.insert(0, "rank", range(1, len(results) + 1))

    out_csv = out_root / "summary.csv"
    results.to_csv(out_csv, index=False)

    print(f"Variants: {len(payloads)}", flush=True)
    print(f"Jobs: {jobs}", flush=True)
    print(f"Historical day: {args.day}", flush=True)
    print(f"Wrote: {out_csv}", flush=True)
    print(f"Elapsed: {finished - started:.2f}s", flush=True)
    cols = [
        "rank",
        "carry_score",
        "total_equity",
        "equity_per_fill",
        "final_position",
        "total_fills",
        "fair_span",
        "bid_ticks",
        "buy_edge",
        "sell_edge",
        "target_limit",
        "bias_per_unit",
        "elapsed_sec",
    ]
    print(results[cols].head(int(args.top)).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
