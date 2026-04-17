#!/usr/bin/env python3
"""
Run a focused one-day market-access synthesis experiment and plot the results.

By default this uses ROUND_1 day -1 and ROUND_2 day -1. You can pass
--aux-day/--main-day to test other day pairs, including ROUND_1 day -2 mapped
to ROUND_2 day 1.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Iterable

MPLCONFIGDIR = Path(tempfile.gettempdir()) / "imc_challenge_matplotlib"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ROUND2_RESEARCH_ROOT = ROOT / "research" / "round2"
DEFAULT_OUT_ROOT = ROUND2_RESEARCH_ROOT / "outputs" / "market_access_synth"


def round_dir(data_root: Path, round_id: int) -> Path:
    return data_root / f"ROUND_{round_id}"


def prices_path(data_root: Path, round_id: int, day: int) -> Path:
    return round_dir(data_root, round_id) / f"prices_round_{round_id}_day_{day}.csv"


def trades_path(data_root: Path, round_id: int, day: int) -> Path:
    return round_dir(data_root, round_id) / f"trades_round_{round_id}_day_{day}.csv"


def available_days(data_root: Path, round_id: int) -> list[int]:
    days = []
    for path in round_dir(data_root, round_id).glob(f"prices_round_{round_id}_day_*.csv"):
        days.append(int(path.stem.split("_day_")[-1]))
    return sorted(days)


def resolve_main_day(data_root: Path, aux_day: int, main_round: int, requested_day: int | None) -> int:
    if requested_day is not None:
        return requested_day

    main_days = available_days(data_root, main_round)
    if aux_day in main_days:
        return aux_day

    if aux_day == -2 and 1 in main_days:
        return 1

    raise FileNotFoundError(
        f"Could not infer a main day for ROUND_{main_round}. "
        f"Available days: {main_days}. Pass --main-day explicitly."
    )


def require_day_files(data_root: Path, round_id: int, day: int) -> None:
    missing = [
        path
        for path in (
            prices_path(data_root, round_id, day),
            trades_path(data_root, round_id, day),
        )
        if not path.exists()
    ]
    if missing:
        missing_text = "\n  ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing required data files:\n  {missing_text}")


def run_synthesizer(args: argparse.Namespace, output_root: Path, main_day: int) -> None:
    command = [
        sys.executable,
        str(ROOT / "research" / "round2" / "market_access_synth.py"),
        "--bot",
        str(args.bot),
        "--data-root",
        str(args.data_root),
        "--aux-round",
        str(args.aux_round),
        "--main-round",
        str(args.main_round),
        f"--day-pairs={args.aux_day}:{main_day}",
        "--seeds",
        str(args.seeds),
        "--seed-start",
        str(args.seed_start),
        "--jobs",
        str(args.jobs),
        "--combine-mode",
        args.combine_mode,
        "--observed-fraction",
        str(args.observed_fraction),
        "--reduced-fraction",
        str(args.reduced_fraction),
        "--align-aux-prices",
        args.align_aux_prices,
        "--trades-source",
        args.trades_source,
        "--out",
        str(output_root),
        "--keep-generated",
    ]
    if args.no_cache_full:
        command.append("--no-cache-full")

    print("Running synthesizer:")
    print("  " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def read_price_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    return df.replace("", np.nan)


def finite_series(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values[np.isfinite(values)]


def generated_price_path(root: Path, view: str, round_id: int, day: int) -> Path:
    return root / view / f"ROUND_{round_id}" / f"prices_round_{round_id}_day_{day}.csv"


def seed_number(path: Path) -> int:
    return int(path.name.split("_")[-1])


def find_full_price_files(output_root: Path, round_id: int, day: int) -> list[tuple[str, Path]]:
    generated = output_root / "generated"
    files: list[tuple[str, Path]] = []

    cache_file = generated_price_path(generated / "full_cache", "full", round_id, day)
    if cache_file.exists():
        files.append(("full_cache", cache_file))

    for seed_root in sorted(generated.glob("seed_*")):
        path = generated_price_path(seed_root, "full", round_id, day)
        if path.exists():
            files.append((seed_root.name, path))
    return files


def iter_reduced_price_files(output_root: Path, round_id: int, day: int) -> Iterable[tuple[int, Path]]:
    for seed_root in sorted((output_root / "generated").glob("seed_*")):
        path = generated_price_path(seed_root, "reduced", round_id, day)
        if path.exists():
            yield seed_number(seed_root), path


def read_full_price_frame(output_root: Path, round_id: int, day: int) -> pd.DataFrame:
    full_files = find_full_price_files(output_root, round_id, day)
    if not full_files:
        raise FileNotFoundError(f"No generated full price file found under {output_root / 'generated'}")

    label, path = full_files[0]
    df = read_price_csv(path)
    df["source"] = label
    return df


def read_reduced_price_frame(output_root: Path, round_id: int, day: int) -> pd.DataFrame:
    frames = []
    for seed, path in iter_reduced_price_files(output_root, round_id, day):
        df = read_price_csv(path)
        df["seed"] = seed
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No generated reduced price files found under {output_root / 'generated'}")
    return pd.concat(frames, ignore_index=True)


def spread(df: pd.DataFrame) -> pd.Series:
    ask = pd.to_numeric(df["ask_price_1"], errors="coerce")
    bid = pd.to_numeric(df["bid_price_1"], errors="coerce")
    return ask - bid


def plot_access_distribution(seed_df: pd.DataFrame, output_root: Path) -> Path:
    path = output_root / "access_value_distribution.png"
    full = finite_series(seed_df["full_total_equity"])
    reduced = finite_series(seed_df["reduced_total_equity"])
    access = finite_series(seed_df["access_value"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    bins_equity = max(8, min(30, int(math.sqrt(max(len(seed_df), 1))) * 2))
    axes[0].hist(full, bins=bins_equity, alpha=0.60, label="Full access", color="#2f6fbb")
    axes[0].hist(reduced, bins=bins_equity, alpha=0.60, label="Reduced access", color="#d05a4e")
    axes[0].set_title("Final PnL Distribution")
    axes[0].set_xlabel("Final total equity")
    axes[0].set_ylabel("Simulation count")
    axes[0].legend()

    bins_access = max(8, min(30, int(math.sqrt(max(len(access), 1))) * 2))
    axes[1].hist(access, bins=bins_access, alpha=0.75, color="#3f8f5f")
    axes[1].axvline(access.mean(), color="#222222", linewidth=1.5, label=f"mean={access.mean():.1f}")
    axes[1].axvline(access.median(), color="#8a3ffc", linewidth=1.5, label=f"median={access.median():.1f}")
    axes[1].set_title("Access Value Gap")
    axes[1].set_xlabel("Full access PnL - reduced access PnL")
    axes[1].set_ylabel("Simulation count")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_book_price_distribution(full_df: pd.DataFrame, reduced_df: pd.DataFrame, output_root: Path) -> Path:
    path = output_root / "book_price_gap_distribution.png"

    key_cols = ["timestamp", "product"]
    full_cols = key_cols + ["mid_price", "bid_price_1", "ask_price_1"]
    full_small = full_df[full_cols].copy()
    reduced_small = reduced_df[["seed", *full_cols]].copy()
    merged = reduced_small.merge(full_small, on=key_cols, suffixes=("_reduced", "_full"), how="inner")

    for col in ["mid_price", "bid_price_1", "ask_price_1"]:
        merged[f"{col}_gap"] = (
            pd.to_numeric(merged[f"{col}_full"], errors="coerce")
            - pd.to_numeric(merged[f"{col}_reduced"], errors="coerce")
        )

    full_mid = finite_series(full_df["mid_price"])
    reduced_mid = finite_series(reduced_df["mid_price"])
    full_spread = finite_series(spread(full_df))
    reduced_spread = finite_series(spread(reduced_df))
    mid_gap = finite_series(merged["mid_price_gap"])
    bid_gap = finite_series(merged["bid_price_1_gap"])
    ask_gap = finite_series(merged["ask_price_1_gap"])
    spread_gap = finite_series(
        (
            pd.to_numeric(merged["ask_price_1_reduced"], errors="coerce")
            - pd.to_numeric(merged["bid_price_1_reduced"], errors="coerce")
        )
        - (
            pd.to_numeric(merged["ask_price_1_full"], errors="coerce")
            - pd.to_numeric(merged["bid_price_1_full"], errors="coerce")
        )
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    axes[0, 0].hist(full_mid, bins=80, density=True, alpha=0.55, label="Full access", color="#2f6fbb")
    axes[0, 0].hist(reduced_mid, bins=80, density=True, alpha=0.55, label="Reduced access", color="#d05a4e")
    axes[0, 0].set_title("Synthetic Mid Price")
    axes[0, 0].set_xlabel("mid_price")
    axes[0, 0].set_ylabel("density")
    axes[0, 0].legend()

    axes[0, 1].hist(full_spread, bins=60, density=True, alpha=0.55, label="Full access", color="#2f6fbb")
    axes[0, 1].hist(reduced_spread, bins=60, density=True, alpha=0.55, label="Reduced access", color="#d05a4e")
    axes[0, 1].set_title("Synthetic BBO Spread")
    axes[0, 1].set_xlabel("ask_price_1 - bid_price_1")
    axes[0, 1].set_ylabel("density")
    axes[0, 1].legend()

    axes[1, 0].hist(mid_gap, bins=80, density=True, alpha=0.75, color="#3f8f5f")
    axes[1, 0].axvline(0, color="#222222", linewidth=1.2)
    axes[1, 0].set_title("Mid Price Gap")
    axes[1, 0].set_xlabel("full mid_price - reduced mid_price")
    axes[1, 0].set_ylabel("density")

    axes[1, 1].hist(bid_gap, bins=80, density=True, alpha=0.45, label="Best bid gap", color="#2f6fbb")
    axes[1, 1].hist(ask_gap, bins=80, density=True, alpha=0.45, label="Best ask gap", color="#d05a4e")
    axes[1, 1].hist(spread_gap, bins=80, density=True, alpha=0.45, label="Reduced spread - full spread", color="#3f8f5f")
    axes[1, 1].axvline(0, color="#222222", linewidth=1.2)
    axes[1, 1].set_title("Top-Of-Book Price Gaps")
    axes[1, 1].set_xlabel("price gap")
    axes[1, 1].set_ylabel("density")
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def write_plot_summary(seed_df: pd.DataFrame, full_df: pd.DataFrame, reduced_df: pd.DataFrame, output_root: Path) -> Path:
    full_mid = finite_series(full_df["mid_price"])
    reduced_mid = finite_series(reduced_df["mid_price"])
    summary = {
        "num_seeds": int(len(seed_df)),
        "access_value_mean": float(seed_df["access_value"].mean()),
        "access_value_median": float(seed_df["access_value"].median()),
        "access_value_p25": float(seed_df["access_value"].quantile(0.25)),
        "access_value_p75": float(seed_df["access_value"].quantile(0.75)),
        "full_mid_mean": float(full_mid.mean()),
        "reduced_mid_mean": float(reduced_mid.mean()),
        "full_mid_std": float(full_mid.std(ddof=1)),
        "reduced_mid_std": float(reduced_mid.std(ddof=1)),
    }
    path = output_root / "plot_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one-day synthesis and plot distributions.")
    parser.add_argument("--bot", type=Path, default=ROOT / "rounds" / "round_2" / "bot_v0.py")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "rounds")
    parser.add_argument("--aux-round", type=int, default=1)
    parser.add_argument("--main-round", type=int, default=2)
    parser.add_argument("--aux-day", type=int, default=-1)
    parser.add_argument(
        "--main-day",
        type=int,
        default=None,
        help="Defaults to the same day when available; otherwise ROUND_2 day 1 for aux day -2.",
    )
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--combine-mode", choices=["max", "mean", "scaled_sum", "balanced"], default="balanced")
    parser.add_argument("--observed-fraction", type=float, default=0.8)
    parser.add_argument("--reduced-fraction", type=float, default=0.8)
    parser.add_argument("--align-aux-prices", choices=["none", "auto", "always"], default="auto")
    parser.add_argument("--trades-source", choices=["main", "aux"], default="main")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--skip-run", action="store_true", help="Only plot an existing --out directory.")
    parser.add_argument("--no-cache-full", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    main_day = resolve_main_day(args.data_root, args.aux_day, args.main_round, args.main_day)
    require_day_files(args.data_root, args.aux_round, args.aux_day)
    require_day_files(args.data_root, args.main_round, main_day)

    if args.out is None:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_root = DEFAULT_OUT_ROOT / stamp
    else:
        output_root = args.out
    output_root.mkdir(parents=True, exist_ok=True)

    print(
        f"Using day pair ROUND_{args.aux_round} day {args.aux_day} "
        f"-> ROUND_{args.main_round} day {main_day}"
    )
    if not args.skip_run:
        run_synthesizer(args, output_root, main_day)

    seed_path = output_root / "seed_summary.csv"
    if not seed_path.exists():
        raise FileNotFoundError(f"Missing {seed_path}. Run without --skip-run first.")

    seed_df = pd.read_csv(seed_path)
    full_df = read_full_price_frame(output_root, args.main_round, main_day)
    reduced_df = read_reduced_price_frame(output_root, args.main_round, main_day)

    access_plot = plot_access_distribution(seed_df, output_root)
    book_plot = plot_book_price_distribution(full_df, reduced_df, output_root)
    summary_path = write_plot_summary(seed_df, full_df, reduced_df, output_root)

    print("Wrote plots:")
    print(f"  {access_plot}")
    print(f"  {book_plot}")
    print(f"  {summary_path}")


if __name__ == "__main__":
    main()
