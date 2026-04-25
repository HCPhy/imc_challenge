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


DEFAULT_BOT = ROOT / "rounds" / "round_3" / "hydro_erf_inventory_mm.py"
DEFAULT_OUT_ROOT = ROOT / "outputs" / "hydro_erf_inventory_sweep"

PARAMETER_COLUMNS = [
    "HYDR_FAIR_SPAN",
    "HYDR_QUOTE_WIDTH",
    "HYDR_ORDER_SIZE",
    "HYDR_TARGET_SKEW",
    "HYDR_MAX_TARGET_SHIFT",
    "HYDR_ERF_CENTER",
    "HYDR_ERF_WIDTH",
    "HYDR_ERF_TARGET_SCALE",
    "HYDR_ERF_TAIL_ABS",
    "HYDR_TAKE_LOW_PRICE",
    "HYDR_TAKE_HIGH_PRICE",
    "HYDR_TAKE_EDGE",
    "HYDR_TAKE_SIZE",
    "HYDR_TAKE_TARGET_GAP",
    "HYDR_NORMAL_MAX_STEP",
    "HYDR_TAIL_MAX_STEP",
    "HYDR_OVER_LIMIT_UNWIND_STEP",
    "HYDR_TAIL_TAKE_SIZE",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep HYDR erf-inventory market-making parameters.")
    parser.add_argument("--bot", type=Path, default=DEFAULT_BOT)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "rounds")
    parser.add_argument("--round", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--train-days", type=int, nargs="*", default=None)
    parser.add_argument("--proof-days", type=int, nargs="*", default=None)

    parser.add_argument("--fair-spans", type=int, nargs="+", default=[30])
    parser.add_argument("--quote-widths", type=float, nargs="+", default=[7.0])
    parser.add_argument("--order-sizes", type=int, nargs="+", default=[10])
    parser.add_argument("--target-skews", type=float, nargs="+", default=[0.04])
    parser.add_argument("--max-target-shifts", type=float, nargs="+", default=[12.0])
    parser.add_argument("--centers", type=float, nargs="+", default=[9997.0])
    parser.add_argument("--widths", type=float, nargs="+", default=[32.0])
    parser.add_argument("--scales", type=int, nargs="+", default=[400])
    parser.add_argument("--tail-abs", type=float, nargs="+", default=[0.90])
    parser.add_argument("--take-low-prices", type=float, nargs="+", default=[9954.0])
    parser.add_argument("--take-high-prices", type=float, nargs="+", default=[10013.0])
    parser.add_argument("--take-edges", type=float, nargs="+", default=[0.0])
    parser.add_argument("--take-sizes", type=int, nargs="+", default=[15])
    parser.add_argument("--take-gaps", type=int, nargs="+", default=[20])
    parser.add_argument("--normal-max-steps", type=int, nargs="+", default=[40])
    parser.add_argument("--tail-max-steps", type=int, nargs="+", default=[80])
    parser.add_argument("--over-limit-unwind-steps", type=int, nargs="+", default=[40])
    parser.add_argument("--tail-take-sizes", type=int, nargs="+", default=[30])

    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--sort-by", choices=["robust_score", "total_hydr_equity"], default="robust_score")
    parser.add_argument("--top", type=int, default=15)
    return parser.parse_args()


def build_variants(args: argparse.Namespace) -> list[Variant]:
    variants: list[Variant] = []
    seen = set()

    for (
        fair_span,
        quote_width,
        order_size,
        target_skew,
        max_shift,
        center,
        width,
        scale,
        tail_abs,
        take_low_price,
        take_high_price,
        take_edge,
        take_size,
        take_gap,
        normal_step,
        tail_step,
        over_limit_step,
        tail_take_size,
    ) in itertools.product(
        args.fair_spans,
        args.quote_widths,
        args.order_sizes,
        args.target_skews,
        args.max_target_shifts,
        args.centers,
        args.widths,
        args.scales,
        args.tail_abs,
        args.take_low_prices,
        args.take_high_prices,
        args.take_edges,
        args.take_sizes,
        args.take_gaps,
        args.normal_max_steps,
        args.tail_max_steps,
        args.over_limit_unwind_steps,
        args.tail_take_sizes,
    ):
        if fair_span <= 0 or width <= 0 or scale < 0:
            continue
        if order_size < 0 or take_size < 0 or tail_take_size < 0:
            continue
        if not (0.0 <= tail_abs <= 1.0):
            continue
        if take_low_price >= take_high_price:
            continue

        overrides = {
            "HYDR_FAIR_SPAN": int(fair_span),
            "HYDR_QUOTE_WIDTH": float(quote_width),
            "HYDR_ORDER_SIZE": int(order_size),
            "HYDR_TARGET_SKEW": float(target_skew),
            "HYDR_MAX_TARGET_SHIFT": float(max_shift),
            "HYDR_ERF_CENTER": float(center),
            "HYDR_ERF_WIDTH": float(width),
            "HYDR_ERF_TARGET_SCALE": int(scale),
            "HYDR_ERF_TAIL_ABS": float(tail_abs),
            "HYDR_TAKE_LOW_PRICE": float(take_low_price),
            "HYDR_TAKE_HIGH_PRICE": float(take_high_price),
            "HYDR_TAKE_EDGE": float(take_edge),
            "HYDR_TAKE_SIZE": int(take_size),
            "HYDR_TAKE_TARGET_GAP": int(take_gap),
            "HYDR_NORMAL_MAX_STEP": int(normal_step),
            "HYDR_TAIL_MAX_STEP": int(tail_step),
            "HYDR_OVER_LIMIT_UNWIND_STEP": int(over_limit_step),
            "HYDR_TAIL_TAKE_SIZE": int(tail_take_size),
        }
        key = json.dumps(overrides, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        name = (
            f"fs{fair_span:g}"
            f"_qw{quote_width:g}"
            f"_os{order_size:g}"
            f"_sk{target_skew:g}"
            f"_ms{max_shift:g}"
            f"_c{center:g}"
            f"_w{width:g}"
            f"_s{scale}"
            f"_ta{tail_abs:g}"
            f"_tl{take_low_price:g}"
            f"_th{take_high_price:g}"
            f"_ts{take_size:g}"
            f"_tg{take_gap:g}"
            f"_ns{normal_step:g}"
            f"_xs{tail_step:g}"
            f"_tts{tail_take_size:g}"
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

    print("HYDR erf-inventory sweep")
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
                f"  {idx:>4}/{len(variants)} {variant.name:<38} "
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
                    f"  {completed:>4}/{len(variants)} {row['variant']:<38} "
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
