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


DEFAULT_BOT = ROOT / "rounds" / "round_3" / "hydro_erf_z_inventory_mm.py"
DEFAULT_OUT_ROOT = ROOT / "outputs" / "hydro_erf_z_inventory_sweep"

PARAMETER_COLUMNS = [
    "HYDR_Z_SPAN",
    "HYDR_Z_WARMUP_TICKS",
    "HYDR_Z_ENTRY",
    "HYDR_Z_MAX_ABS",
    "HYDR_Z_MIN_STD",
    "HYDR_Z_TARGET_PER_Z",
    "HYDR_Z_MAX_OVERLAY",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep HYDR erf + rolling-z inventory overlay parameters.")
    parser.add_argument("--bot", type=Path, default=DEFAULT_BOT)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "rounds")
    parser.add_argument("--round", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--train-days", type=int, nargs="*", default=None)
    parser.add_argument("--proof-days", type=int, nargs="*", default=None)

    parser.add_argument("--z-spans", type=int, nargs="+", default=[40, 80, 120])
    parser.add_argument("--z-warmups", type=int, nargs="+", default=[20, 30])
    parser.add_argument("--z-entries", type=float, nargs="+", default=[0.75, 1.0, 1.25, 1.5])
    parser.add_argument("--z-max-abs", type=float, nargs="+", default=[2.5, 3.0])
    parser.add_argument("--z-min-stds", type=float, nargs="+", default=[1.0])
    parser.add_argument("--z-target-per-z", type=float, nargs="+", default=[10.0, 20.0, 30.0, 40.0])
    parser.add_argument("--z-max-overlays", type=int, nargs="+", default=[20, 40, 60])

    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--sort-by", choices=["robust_score", "total_hydr_equity"], default="robust_score")
    parser.add_argument("--top", type=int, default=15)
    return parser.parse_args()


def build_variants(args: argparse.Namespace) -> list[Variant]:
    variants: list[Variant] = []
    seen = set()

    for span, warmup, entry, max_abs, min_std, target_per_z, max_overlay in itertools.product(
        args.z_spans,
        args.z_warmups,
        args.z_entries,
        args.z_max_abs,
        args.z_min_stds,
        args.z_target_per_z,
        args.z_max_overlays,
    ):
        if span <= 1 or warmup < 0 or max_overlay < 0:
            continue
        if max_abs <= entry:
            continue

        overrides = {
            "HYDR_Z_SPAN": int(span),
            "HYDR_Z_WARMUP_TICKS": int(warmup),
            "HYDR_Z_ENTRY": float(entry),
            "HYDR_Z_MAX_ABS": float(max_abs),
            "HYDR_Z_MIN_STD": float(min_std),
            "HYDR_Z_TARGET_PER_Z": float(target_per_z),
            "HYDR_Z_MAX_OVERLAY": int(max_overlay),
        }
        key = json.dumps(overrides, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)

        name = (
            f"zs{span}"
            f"_zw{warmup}"
            f"_ze{entry:g}"
            f"_za{max_abs:g}"
            f"_zstd{min_std:g}"
            f"_zp{target_per_z:g}"
            f"_zm{max_overlay}"
        )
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

    print("HYDR erf + rolling-z inventory sweep")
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
                f"  {idx:>4}/{len(variants)} {variant.name:<44} "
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
                    f"  {completed:>4}/{len(variants)} {row['variant']:<44} "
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
