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


DEFAULT_BOT = ROOT / "rounds" / "round_3" / "hydro_hybrid_inventory_mm.py"
DEFAULT_OUT_ROOT = ROOT / "outputs" / "hydro_hybrid_inventory_sweep"

PARAMETER_COLUMNS = [
    "HYDR_DIRECTIONAL_INVENTORY_FRACTION",
    "HYDR_DIRECTIONAL_TARGET_SKEW",
    "HYDR_SMALL_SIGNAL_SHIFT",
    "HYDR_SIGNAL_DECAY",
    "HYDR_MAX_SIGNAL_SHIFT",
    "HYDR_SMALL_VOL_THRESHOLD",
    "HYDR_HUGE_VOL_THRESHOLD",
    "HYDR_COMBO_BONUS",
    "HYDR_NON_SMALL_IMB_MULT",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep HYDR hybrid linear + small-volume directional inventory.")
    parser.add_argument("--bot", type=Path, default=DEFAULT_BOT)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "rounds")
    parser.add_argument("--round", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--train-days", type=int, nargs="*", default=None)
    parser.add_argument("--proof-days", type=int, nargs="*", default=None)

    parser.add_argument("--directional-fractions", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    parser.add_argument("--directional-target-skews", type=float, nargs="+", default=[0.03, 0.04])
    parser.add_argument("--small-signal-shifts", type=float, nargs="+", default=[2.0, 4.0])
    parser.add_argument("--signal-decays", type=float, nargs="+", default=[0.6, 0.8])
    parser.add_argument("--max-signal-shifts", type=float, nargs="+", default=[8.0])
    parser.add_argument("--small-vol-thresholds", type=int, nargs="+", default=[9])
    parser.add_argument("--huge-vol-thresholds", type=int, nargs="+", default=[15])
    parser.add_argument("--combo-bonuses", type=float, nargs="+", default=[0.0])
    parser.add_argument("--non-small-imb-mults", type=float, nargs="+", default=[0.0])

    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--sort-by", choices=["robust_score", "total_hydr_equity"], default="robust_score")
    parser.add_argument("--top", type=int, default=15)
    return parser.parse_args()


def build_variants(args: argparse.Namespace) -> list[Variant]:
    variants: list[Variant] = []
    seen = set()

    for (
        directional_fraction,
        directional_target_skew,
        small_signal_shift,
        signal_decay,
        max_signal_shift,
        small_vol_threshold,
        huge_vol_threshold,
        combo_bonus,
        non_small_imb_mult,
    ) in itertools.product(
        args.directional_fractions,
        args.directional_target_skews,
        args.small_signal_shifts,
        args.signal_decays,
        args.max_signal_shifts,
        args.small_vol_thresholds,
        args.huge_vol_thresholds,
        args.combo_bonuses,
        args.non_small_imb_mults,
    ):
        overrides = {
            "HYDR_DIRECTIONAL_INVENTORY_FRACTION": float(directional_fraction),
            "HYDR_DIRECTIONAL_TARGET_SKEW": float(directional_target_skew),
            "HYDR_SMALL_SIGNAL_SHIFT": float(small_signal_shift),
            "HYDR_SIGNAL_DECAY": float(signal_decay),
            "HYDR_MAX_SIGNAL_SHIFT": float(max_signal_shift),
            "HYDR_SMALL_VOL_THRESHOLD": int(small_vol_threshold),
            "HYDR_HUGE_VOL_THRESHOLD": int(huge_vol_threshold),
            "HYDR_COMBO_BONUS": float(combo_bonus),
            "HYDR_NON_SMALL_IMB_MULT": float(non_small_imb_mult),
        }
        key = json.dumps(overrides, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        name = (
            f"p{directional_fraction:g}"
            f"_dsk{directional_target_skew:g}"
            f"_ss{small_signal_shift:g}"
            f"_dec{signal_decay:g}"
            f"_mx{max_signal_shift:g}"
            f"_sv{small_vol_threshold}"
            f"_hv{huge_vol_threshold}"
            f"_cb{combo_bonus:g}"
            f"_imb{non_small_imb_mult:g}"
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

    print("HYDR hybrid inventory sweep")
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
                f"  {idx:>4}/{len(variants)} {variant.name:<48} "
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
                    f"  {completed:>4}/{len(variants)} {row['variant']:<48} "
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
