#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = ROOT / "outputs" / "velv_4000_bs_drift_sweep"
BASE_BOT = ROOT / "rounds" / "round_3" / "archived" / "velv" / "velv_4000_mm.py"
BACKTEST_SCRIPT = ROOT / "scripts" / "run_backtest.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Focused parallel backtest sweep for the VEV_4000 BS-drift overlay."
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.20, 0.35, 0.50])
    parser.add_argument("--scales", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20])
    parser.add_argument("--fair-clips", type=float, nargs="+", default=[2.0, 4.0, 8.0])
    parser.add_argument("--spot-move-clips", type=float, nargs="+", default=[12.0])
    parser.add_argument("--top", type=int, default=12)
    return parser.parse_args()


def render_bot(bot_path: Path, alpha: float, scale: float, fair_clip: float, spot_move_clip: float) -> None:
    root_path = ROOT.as_posix()
    source = f"""from pathlib import Path
import sys

CURRENT_DIR = Path(__file__).resolve().parent
ROOT = Path({root_path!r})
ROUND_DIR = ROOT / "rounds" / "round_3"
ARCHIVED_VELV_DIR = ROUND_DIR / "archived" / "velv"
for candidate in (ROOT, ROUND_DIR, ARCHIVED_VELV_DIR):
    candidate_str = str(candidate)
    if candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

from velv_4000_mm import Trader as Base4000Trader


class Trader(Base4000Trader):
    ITM_ENABLE_BS_DRIFT = True
    ITM_BS_DRIFT_ALPHA = {alpha!r}
    ITM_BS_DRIFT_SCALE = {scale!r}
    ITM_BS_FAIR_DRIFT_CLIP = {fair_clip!r}
    ITM_BS_SPOT_MOVE_CLIP = {spot_move_clip!r}
"""
    bot_path.write_text(source, encoding="utf-8")


def evaluate_combo(payload: tuple[int, float, float, float, float, str]) -> dict:
    combo_id, alpha, scale, fair_clip, spot_move_clip, out_root_raw = payload
    out_root = Path(out_root_raw)
    combo_tag = (
        f"combo_{combo_id:03d}_a{alpha:.2f}_s{scale:.2f}_fc{fair_clip:.1f}_sm{spot_move_clip:.1f}"
        .replace(".", "p")
    )

    with tempfile.TemporaryDirectory(prefix="velv_4000_bs_drift_", dir="/tmp") as tmp_dir_raw:
        tmp_dir = Path(tmp_dir_raw)
        bot_path = tmp_dir / f"{combo_tag}.py"
        render_bot(bot_path, alpha=alpha, scale=scale, fair_clip=fair_clip, spot_move_clip=spot_move_clip)

        backtest_out = out_root / combo_tag
        command = [
            sys.executable,
            str(BACKTEST_SCRIPT),
            "--bot",
            str(bot_path),
            "--round",
            "3",
            "--out",
            str(backtest_out),
        ]
        started = time.perf_counter()
        run = subprocess.run(
            command,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        elapsed = time.perf_counter() - started

    aggregate = pd.read_csv(backtest_out / "aggregate_summary.csv")
    row = {
        "combo_id": combo_id,
        "alpha": alpha,
        "scale": scale,
        "fair_clip": fair_clip,
        "spot_move_clip": spot_move_clip,
        "elapsed_sec": elapsed,
        "total_equity": float(aggregate["final_total_equity"].sum()),
        "min_day_equity": float(aggregate["final_total_equity"].min()),
        "mean_day_equity": float(aggregate["final_total_equity"].mean()),
        "std_day_equity": float(aggregate["final_total_equity"].std(ddof=0)),
        "total_fills": int(aggregate["num_fills"].sum()),
        "day0_equity": float(aggregate.loc[0, "final_total_equity"]),
        "day1_equity": float(aggregate.loc[1, "final_total_equity"]),
        "day2_equity": float(aggregate.loc[2, "final_total_equity"]),
        "stdout_tail": run.stdout.strip().splitlines()[-1] if run.stdout.strip() else "",
    }
    row["robust_score"] = row["min_day_equity"] + 0.35 * row["mean_day_equity"] - 0.15 * row["std_day_equity"]
    return row


def build_payloads(args: argparse.Namespace, out_root: Path) -> list[tuple[int, float, float, float, float, str]]:
    payloads = [(0, 0.0, 0.0, 0.0, 0.0, str(out_root))]
    combo_id = 1
    for alpha, scale, fair_clip, spot_move_clip in itertools.product(
        args.alphas,
        args.scales,
        args.fair_clips,
        args.spot_move_clips,
    ):
        payloads.append((combo_id, float(alpha), float(scale), float(fair_clip), float(spot_move_clip), str(out_root)))
        combo_id += 1
    return payloads


def main() -> None:
    args = parse_args()
    out_root = args.out if args.out is not None else DEFAULT_OUT_DIR
    out_root.mkdir(parents=True, exist_ok=True)

    payloads = build_payloads(args, out_root=out_root)
    jobs = int(args.jobs) if int(args.jobs) > 0 else min(os.cpu_count() or 1, len(payloads))
    jobs = max(1, min(jobs, len(payloads)))

    started = time.perf_counter()
    if jobs == 1:
        rows = [evaluate_combo(payload) for payload in payloads]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=jobs) as pool:
            rows = list(pool.imap_unordered(evaluate_combo, payloads))
    finished = time.perf_counter()

    results = pd.DataFrame(rows)
    results = results.sort_values(
        ["robust_score", "total_equity", "min_day_equity", "std_day_equity"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    results.insert(0, "rank", range(1, len(results) + 1))

    out_csv = out_root / "summary.csv"
    results.to_csv(out_csv, index=False)

    print(f"Base bot: {BASE_BOT}")
    print(f"Variants: {len(payloads)}")
    print(f"Jobs: {jobs}")
    print(f"Wrote: {out_csv}")
    print(f"Elapsed: {finished - started:.2f}s")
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
        "alpha",
        "scale",
        "fair_clip",
        "spot_move_clip",
        "elapsed_sec",
    ]
    print(results[cols].head(int(args.top)).to_string(index=False))


if __name__ == "__main__":
    main()
