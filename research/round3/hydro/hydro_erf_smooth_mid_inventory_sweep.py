#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from backtester.backtester import (  # noqa: E402
    find_round_datasets,
    load_trader_class,
    prepare_backtest_dataset,
)
from hydro_linear_inventory_sweep import (  # noqa: E402
    Variant,
    add_split_metrics,
    evaluate_variant,
    infer_dataset_days,
    init_worker,
    resolve_train_proof_days,
    run_variant_worker,
)


DEFAULT_BOT = ROOT / "rounds" / "round_3" / "hydro_erf_smooth_mid_inventory_mm.py"
DEFAULT_OUT_ROOT = ROOT / "outputs" / "hydro_erf_smooth_mid_inventory_sweep"

PARAMETER_COLUMNS = [
    "HYDR_TARGET_MID_SPAN",
    "HYDR_TARGET_MID_USE_PREVIOUS",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep HYDR erf target smoothing parameters.")
    parser.add_argument("--bot", type=Path, default=DEFAULT_BOT)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "rounds")
    parser.add_argument("--round", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--train-days", type=int, nargs="*", default=None)
    parser.add_argument("--proof-days", type=int, nargs="*", default=None)

    parser.add_argument("--target-mid-spans", type=int, nargs="+", default=[1, 2, 3, 5, 8, 13, 20, 30, 50, 80, 120])
    parser.add_argument("--use-previous", type=int, nargs="+", default=[0, 1])

    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--sort-by", choices=["robust_score", "total_hydr_equity"], default="robust_score")
    parser.add_argument("--top", type=int, default=15)
    return parser.parse_args()


def build_variants(args: argparse.Namespace) -> list[Variant]:
    variants: list[Variant] = []
    seen = set()

    for span, use_previous in itertools.product(args.target_mid_spans, args.use_previous):
        if span < 1:
            continue
        overrides = {
            "HYDR_TARGET_MID_SPAN": int(span),
            "HYDR_TARGET_MID_USE_PREVIOUS": int(use_previous),
        }
        key = json.dumps(overrides, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        name = f"tspan{span}_prev{int(use_previous)}"
        variants.append(Variant(name=name, overrides=overrides))

    return variants


def main() -> None:
    args = parse_args()
    output_root = args.out
    if output_root is None:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_root = DEFAULT_OUT_ROOT / stamp
    output_root.mkdir(parents=True, exist_ok=True)

    variants = build_variants(args)
    base_class = load_trader_class(args.bot)
    datasets = find_round_datasets(args.data_root, [args.round])
    dataset_days = infer_dataset_days(datasets)
    train_days, proof_days = resolve_train_proof_days(dataset_days, args.train_days, args.proof_days)
    sort_metric = "train_robust_score" if args.sort_by == "robust_score" else "train_total_equity"

    config = {
        "bot": str(args.bot),
        "data_root": str(args.data_root),
        "round": int(args.round),
        "sort_by": str(args.sort_by),
        "sort_metric": sort_metric,
        "jobs": int(args.jobs),
        "dataset_days": dataset_days,
        "train_days": train_days,
        "proof_days": proof_days,
        "parameter_columns": PARAMETER_COLUMNS,
        "variants": [{"name": variant.name, "overrides": variant.overrides} for variant in variants],
    }
    (output_root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    prepared_datasets = [
        (
            int(round_no),
            prices_path,
            trades_path,
            prepare_backtest_dataset(prices_path, trades_path, use_cache=False),
        )
        for round_no, prices_path, trades_path in datasets
    ]

    print("HYDR erf smooth-mid target sweep")
    print(f"  bot      = {args.bot}")
    print(f"  days     = {dataset_days}")
    print(f"  train    = {train_days}")
    print(f"  proof    = {proof_days}")
    print(f"  variants = {len(variants)}")
    jobs = args.jobs if args.jobs > 0 else min(os.cpu_count() or 1, len(variants))
    jobs = max(1, min(jobs, len(variants)))
    print(f"  jobs     = {jobs}")
    print(f"  metric   = {sort_metric}")
    print(f"  output   = {output_root}", flush=True)

    variant_rows: list[dict] = []
    day_rows: list[dict] = []

    if jobs == 1:
        for idx, variant in enumerate(variants, start=1):
            row, rows = evaluate_variant(base_class, prepared_datasets, variant)
            variant_rows.append(row)
            day_rows.extend(rows)
            print(
                f"  {idx:>4}/{len(variants)} {variant.name:<18} "
                f"total={row['total_hydr_equity']:>9.1f} "
                f"min_day={row['min_day_equity']:>8.1f} "
                f"fills={row['total_fills']:>5d}",
                flush=True,
            )
    else:
        dataset_payload = [
            (int(round_no), str(prices_path), str(trades_path))
            for round_no, prices_path, trades_path in datasets
        ]
        payloads = [(variant.name, variant.overrides) for variant in variants]
        ctx = mp.get_context("fork")
        with ctx.Pool(
            processes=jobs,
            initializer=init_worker,
            initargs=(str(args.bot), dataset_payload),
        ) as pool:
            for completed, (row, rows) in enumerate(pool.imap_unordered(run_variant_worker, payloads), start=1):
                variant_rows.append(row)
                day_rows.extend(rows)
                print(
                    f"  {completed:>4}/{len(variants)} {row['variant']:<18} "
                    f"total={row['total_hydr_equity']:>9.1f} "
                    f"min_day={row['min_day_equity']:>8.1f} "
                    f"fills={row['total_fills']:>5d}",
                    flush=True,
                )

    variant_df = pd.DataFrame(variant_rows)
    day_df = pd.DataFrame(day_rows).sort_values(["variant", "round", "day"]).reset_index(drop=True)
    variant_df = add_split_metrics(variant_df, day_df, train_days=train_days, proof_days=proof_days)
    ranking_columns = list(dict.fromkeys([sort_metric, "train_min_day_equity", "train_total_equity"]))
    variant_df = variant_df.sort_values(ranking_columns, ascending=[False] * len(ranking_columns)).reset_index(drop=True)

    variant_df.to_csv(output_root / "variant_summary.csv", index=False)
    day_df.to_csv(output_root / "variant_day_breakdown.csv", index=False)

    cols = [
        "variant",
        sort_metric,
        "train_total_equity",
        "train_min_day_equity",
        "proof_total_equity",
        "total_hydr_equity",
        "min_day_equity",
        "mean_day_equity",
        "robust_score",
        "total_fills",
        "max_abs_position",
    ]
    print("\nTop variants")
    print(variant_df[cols].head(int(args.top)).to_string(index=False))
    print(f"\nWrote: {output_root / 'variant_summary.csv'}")
    print(f"Wrote: {output_root / 'variant_day_breakdown.csv'}")


if __name__ == "__main__":
    main()
