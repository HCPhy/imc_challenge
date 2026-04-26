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
import threading
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = ROOT / "outputs" / "velv_6500_wing_spread_sweep"
BACKTEST_SCRIPT = ROOT / "scripts" / "run_backtest.py"
ROUND3_DATA_DIR = ROOT / "data" / "rounds" / "ROUND_3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Day-aware parallel backtest sweep for the standalone VEV_6500 wing spread bot."
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--day", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--models", type=str, nargs="+", default=["seg_core_pchip", "past_pchip_bins"])
    parser.add_argument("--wing-iv-gap-mins", type=float, nargs="+", default=[0.00, 0.05, 0.10, 0.15])
    parser.add_argument("--wing-rv-gap-mins", type=float, nargs="+", default=[-0.05, 0.00, 0.05, 0.10])
    parser.add_argument("--rv-windows", type=int, nargs="+", default=[100, 500, 2000])
    parser.add_argument("--edges", type=float, nargs="+", default=[0.25, 0.5, 1.0, 1.5])
    parser.add_argument("--sizes", type=int, nargs="+", default=[3, 5, 8])
    parser.add_argument("--deadbands", type=float, nargs="+", default=[6.0, 12.0])
    parser.add_argument("--active-limits", type=int, nargs="+", default=[100, 300])
    parser.add_argument(
        "--signal-modes",
        type=str,
        nargs="+",
        default=["mid"],
        choices=["mid", "bid", "ask"],
        help="VEV_6500 wing signal price mode. Default mirrors the bot default ('mid').",
    )
    parser.add_argument("--progress-every", type=int, default=24)
    parser.add_argument(
        "--heartbeat-seconds",
        type=float,
        default=30.0,
        help="Print elapsed/completed status while waiting for slow combos. Use <=0 to disable.",
    )
    return parser.parse_args()


def alpha_from_window(window: int) -> float:
    return 2.0 / (float(window) + 1.0)


def tte_days_for_day(day: int) -> float:
    return {0: 8.0, 1: 7.0, 2: 6.0}[int(day)]


def render_bot(
    bot_path: Path,
    trading_day: int,
    model: str,
    wing_iv_gap_min: float,
    wing_rv_gap_min: float,
    rv_window: int,
    edge: float,
    size: int,
    deadband: float,
    active_limit: int,
    signal_mode: str,
) -> None:
    root_path = ROOT.as_posix()
    tte_days = tte_days_for_day(trading_day)
    rv_alpha = alpha_from_window(rv_window)
    source = f"""from pathlib import Path
import sys

CURRENT_DIR = Path(__file__).resolve().parent
ROOT = Path({root_path!r})
ROUND_DIR = ROOT / "rounds" / "round_3"
for candidate in (ROOT, ROUND_DIR):
    candidate_str = str(candidate)
    if candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

from velv_6500_wing_spread import Trader as BaseWingTrader


class Trader(BaseWingTrader):
    ROUND3_TRADING_DAY = {int(trading_day)!r}
    TTE_DAYS = {float(tte_days)!r}
    BS_VOL_MODEL = {model!r}
    LONG_CALL_SPREAD_EDGE = {float(edge)!r}
    SPREAD_ORDER_SIZE = {int(size)!r}
    HEDGE_DEADBAND = {float(deadband)!r}
    ACTIVE_VOUCHER_LIMIT = {int(active_limit)!r}
    WING_IV_GAP_MIN = {float(wing_iv_gap_min)!r}
    WING_RV_GAP_MIN = {float(wing_rv_gap_min)!r}
    RV_EMA_ALPHA = {float(rv_alpha)!r}
    WING_SIGNAL_PRICE_MODE = {str(signal_mode)!r}
"""
    bot_path.write_text(source, encoding="utf-8")


def evaluate_combo(payload: tuple[int, int, str, float, float, int, float, int, float, int, str, str]) -> dict:
    (
        combo_id,
        trading_day,
        model,
        wing_iv_gap_min,
        wing_rv_gap_min,
        rv_window,
        edge,
        size,
        deadband,
        active_limit,
        signal_mode,
        out_root_raw,
    ) = payload
    out_root = Path(out_root_raw)
    combo_tag = (
        f"day{trading_day}_combo_{combo_id:04d}_{model}"
        f"_ivg{wing_iv_gap_min:.2f}_rvg{wing_rv_gap_min:.2f}_rvw{rv_window}"
        f"_e{edge:.1f}_sz{size}_db{deadband:.1f}_lim{active_limit}_sm{signal_mode}"
    ).replace(".", "p")

    with tempfile.TemporaryDirectory(prefix="velv_6500_wing_", dir="/tmp") as tmp_dir_raw:
        tmp_dir = Path(tmp_dir_raw)
        bot_path = tmp_dir / f"{combo_tag}.py"
        render_bot(
            bot_path=bot_path,
            trading_day=trading_day,
            model=model,
            wing_iv_gap_min=wing_iv_gap_min,
            wing_rv_gap_min=wing_rv_gap_min,
            rv_window=rv_window,
            edge=edge,
            size=size,
            deadband=deadband,
            active_limit=active_limit,
            signal_mode=signal_mode,
        )

        backtest_out = out_root / combo_tag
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

    total_equity = float(summary["final_total_equity"])
    total_fills = int(summary["num_fills"])
    return {
        "combo_id": combo_id,
        "trading_day": int(trading_day),
        "model": model,
        "wing_iv_gap_min": wing_iv_gap_min,
        "wing_rv_gap_min": wing_rv_gap_min,
        "rv_window": rv_window,
        "rv_alpha": alpha_from_window(rv_window),
        "edge": edge,
        "size": size,
        "deadband": deadband,
        "active_limit": active_limit,
        "signal_mode": signal_mode,
        "elapsed_sec": elapsed,
        "total_equity": total_equity,
        "total_fills": total_fills,
        "robust_score": total_equity,
    }


def build_payloads(args: argparse.Namespace, out_root: Path) -> list[tuple[int, int, str, float, float, int, float, int, float, int, str, str]]:
    payloads: list[tuple[int, int, str, float, float, int, float, int, float, int, str, str]] = []
    combo_id = 0
    for model, wing_iv_gap_min, wing_rv_gap_min, rv_window, edge, size, deadband, active_limit, signal_mode in itertools.product(
        args.models,
        args.wing_iv_gap_mins,
        args.wing_rv_gap_mins,
        args.rv_windows,
        args.edges,
        args.sizes,
        args.deadbands,
        args.active_limits,
        args.signal_modes,
    ):
        payloads.append(
            (
                combo_id,
                int(args.day),
                str(model),
                float(wing_iv_gap_min),
                float(wing_rv_gap_min),
                int(rv_window),
                float(edge),
                int(size),
                float(deadband),
                int(active_limit),
                str(signal_mode),
                str(out_root),
            )
        )
        combo_id += 1
    return payloads


def main() -> None:
    args = parse_args()
    out_root = args.out if args.out is not None else DEFAULT_OUT_DIR / f"day{int(args.day)}"
    out_root.mkdir(parents=True, exist_ok=True)

    payloads = build_payloads(args, out_root=out_root)
    jobs = int(args.jobs) if int(args.jobs) > 0 else min(os.cpu_count() or 1, len(payloads))
    jobs = max(1, min(jobs, len(payloads)))
    progress_every = max(1, int(args.progress_every))
    total_payloads = len(payloads)
    completed_count = 0

    started = time.perf_counter()
    heartbeat_stop = threading.Event()
    heartbeat_thread = None
    heartbeat_seconds = float(args.heartbeat_seconds)
    if heartbeat_seconds > 0.0:
        def emit_heartbeat() -> None:
            while not heartbeat_stop.wait(heartbeat_seconds):
                elapsed = time.perf_counter() - started
                print(
                    f"[heartbeat] completed={completed_count}/{total_payloads} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

        heartbeat_thread = threading.Thread(target=emit_heartbeat, daemon=True)
        heartbeat_thread.start()

    rows = []
    try:
        if jobs == 1:
            for idx, payload in enumerate(payloads, start=1):
                rows.append(evaluate_combo(payload))
                completed_count = idx
                if idx % progress_every == 0 or idx == total_payloads:
                    elapsed = time.perf_counter() - started
                    print(f"[{idx}/{total_payloads}] elapsed={elapsed:.1f}s", flush=True)
        else:
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=jobs) as pool:
                for idx, row in enumerate(pool.imap_unordered(evaluate_combo, payloads), start=1):
                    rows.append(row)
                    completed_count = idx
                    if idx % progress_every == 0 or idx == total_payloads:
                        elapsed = time.perf_counter() - started
                        print(f"[{idx}/{total_payloads}] elapsed={elapsed:.1f}s", flush=True)
    finally:
        heartbeat_stop.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=1.0)
    finished = time.perf_counter()

    results = pd.DataFrame(rows)
    results = results.sort_values(
        ["robust_score", "total_equity", "total_fills"],
        ascending=[False, False, True],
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
        "total_equity",
        "total_fills",
        "model",
        "wing_iv_gap_min",
        "wing_rv_gap_min",
        "rv_window",
        "edge",
        "size",
        "deadband",
        "active_limit",
        "signal_mode",
        "elapsed_sec",
    ]
    print(results.loc[:, cols].head(int(args.top)).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
