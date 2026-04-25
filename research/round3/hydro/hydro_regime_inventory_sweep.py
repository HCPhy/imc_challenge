#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing as mp
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtester.backtester import (  # noqa: E402
    find_round_datasets,
    load_trader_class,
    prepare_backtest_dataset,
    run_backtest_single_dataset,
)


HYDR_PRODUCT = "HYDROGEL_PACK"
DEFAULT_BOT = ROOT / "rounds" / "round_3" / "hydro_regime_inventory_mm.py"
DEFAULT_OUT_ROOT = ROOT / "outputs" / "hydro_regime_inventory_sweep"

PARAMETER_COLUMNS = [
    "HYDR_FAIR_SPAN",
    "HYDR_QUOTE_WIDTH",
    "HYDR_ORDER_SIZE",
    "HYDR_ACTIVE_LIMIT",
    "HYDR_REGIME_BUFFER",
    "HYDR_LOW_TARGET",
    "HYDR_HIGH_TARGET",
    "HYDR_TARGET_SKEW",
    "HYDR_MAX_TARGET_SHIFT",
    "HYDR_LOW_MODE_PRICE",
    "HYDR_HIGH_MODE_PRICE",
    "HYDR_OUTER_TARGET_PER_TICK",
    "HYDR_OUTER_TARGET_CAP",
    "HYDR_OUTER_TAKE_EDGE",
    "HYDR_OUTER_TAKE_SIZE",
    "HYDR_ULTRA_LOW_PRICE",
    "HYDR_ULTRA_HIGH_PRICE",
    "HYDR_ULTRA_ACTIVE_LIMIT",
    "HYDR_ULTRA_TARGET_PER_TICK",
    "HYDR_ULTRA_TARGET_CAP",
    "HYDR_ULTRA_TAKE_EDGE",
    "HYDR_ULTRA_TAKE_SIZE",
    "HYDR_ULTRA_QUOTE_WIDTH",
]

_WORKER_BASE_CLASS = None
_WORKER_DATASETS = ()


@dataclass(frozen=True)
class Variant:
    name: str
    overrides: dict[str, float | int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep HYDR regime-inventory market-making parameters.")
    parser.add_argument("--bot", type=Path, default=DEFAULT_BOT)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "rounds")
    parser.add_argument("--round", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--train-days", type=int, nargs="*", default=None)
    parser.add_argument("--proof-days", type=int, nargs="*", default=None)

    parser.add_argument("--fair-spans", type=int, nargs="+", default=[30])
    parser.add_argument("--quote-widths", type=float, nargs="+", default=[9.0])
    parser.add_argument("--order-sizes", type=int, nargs="+", default=[10])
    parser.add_argument("--active-limits", type=int, nargs="+", default=[120, 150, 180])
    parser.add_argument("--buffers", type=float, nargs="+", default=[5.0])
    parser.add_argument("--target-abs", type=int, nargs="+", default=[60, 80, 100])
    parser.add_argument("--target-skews", type=float, nargs="+", default=[0.04])
    parser.add_argument("--max-target-shifts", type=float, nargs="+", default=[12.0])
    parser.add_argument("--low-modes", type=float, nargs="+", default=[9993.0])
    parser.add_argument("--high-modes", type=float, nargs="+", default=[10006.0])
    parser.add_argument("--outer-target-per-ticks", type=float, nargs="+", default=[1.5, 3.0])
    parser.add_argument("--outer-target-caps", type=int, nargs="+", default=[20, 40])
    parser.add_argument("--outer-take-edges", type=float, nargs="+", default=[2.0])
    parser.add_argument("--outer-take-sizes", type=int, nargs="+", default=[15])
    parser.add_argument("--ultra-low-prices", type=float, nargs="+", default=[9942.0, 9935.0])
    parser.add_argument("--ultra-high-prices", type=float, nargs="+", default=[10046.0, 10058.0])
    parser.add_argument("--ultra-active-limits", type=int, nargs="+", default=[200])
    parser.add_argument("--ultra-target-per-ticks", type=float, nargs="+", default=[2.0, 4.0])
    parser.add_argument("--ultra-target-caps", type=int, nargs="+", default=[40, 80])
    parser.add_argument("--ultra-take-edges", type=float, nargs="+", default=[0.0])
    parser.add_argument("--ultra-take-sizes", type=int, nargs="+", default=[15, 30])
    parser.add_argument("--ultra-quote-widths", type=float, nargs="+", default=[5.0, 9.0])

    parser.add_argument("--split", type=float, default=9994.0)
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--sort-by", choices=["robust_score", "total_hydr_equity"], default="robust_score")
    parser.add_argument("--top", type=int, default=15)
    return parser.parse_args()


def make_variant_class(base_class, variant: Variant):
    attrs = dict(variant.overrides)
    attrs["__module__"] = base_class.__module__
    return type(f"Trader_{variant.name}", (base_class,), attrs)


def robust_score(day_equities: list[float]) -> float:
    if not day_equities:
        return 0.0
    series = pd.Series(day_equities, dtype=float)
    return float(series.min() + 0.35 * series.mean() - 0.15 * series.std(ddof=0))


def infer_dataset_days(datasets: list[tuple[int, Path, Path]]) -> list[int]:
    return sorted(int(prices_path.stem.rsplit("_day_", 1)[-1]) for _, prices_path, _ in datasets)


def resolve_train_proof_days(
    dataset_days: list[int],
    train_days_arg: list[int] | None,
    proof_days_arg: list[int] | None,
) -> tuple[list[int], list[int]]:
    day_set = set(dataset_days)

    if train_days_arg is None and proof_days_arg is None:
        if len(dataset_days) < 2:
            raise ValueError("Need at least two datasets to form train/proof splits.")
        return list(dataset_days[:-1]), [dataset_days[-1]]

    train_days = list(train_days_arg) if train_days_arg is not None else [
        day for day in dataset_days if day not in set(proof_days_arg or [])
    ]
    proof_days = list(proof_days_arg) if proof_days_arg is not None else [
        day for day in dataset_days if day not in set(train_days_arg or [])
    ]

    if not train_days:
        raise ValueError("Training split is empty.")
    if not proof_days:
        raise ValueError("Proof split is empty.")
    if set(train_days) & set(proof_days):
        raise ValueError(f"Train/proof days must be disjoint: train={train_days}, proof={proof_days}")
    if not set(train_days).issubset(day_set):
        raise ValueError(f"Unknown train day(s): {sorted(set(train_days) - day_set)}")
    if not set(proof_days).issubset(day_set):
        raise ValueError(f"Unknown proof day(s): {sorted(set(proof_days) - day_set)}")

    return sorted(train_days), sorted(proof_days)


def build_variants(args: argparse.Namespace) -> list[Variant]:
    variants: list[Variant] = []
    seen = set()

    for (
        fair_span,
        quote_width,
        order_size,
        active_limit,
        buffer,
        target_abs,
        target_skew,
        max_shift,
        low_mode,
        high_mode,
        outer_target_per_tick,
        outer_target_cap,
        outer_take_edge,
        outer_take_size,
        ultra_low_price,
        ultra_high_price,
        ultra_active_limit,
        ultra_target_per_tick,
        ultra_target_cap,
        ultra_take_edge,
        ultra_take_size,
        ultra_quote_width,
    ) in itertools.product(
        args.fair_spans,
        args.quote_widths,
        args.order_sizes,
        args.active_limits,
        args.buffers,
        args.target_abs,
        args.target_skews,
        args.max_target_shifts,
        args.low_modes,
        args.high_modes,
        args.outer_target_per_ticks,
        args.outer_target_caps,
        args.outer_take_edges,
        args.outer_take_sizes,
        args.ultra_low_prices,
        args.ultra_high_prices,
        args.ultra_active_limits,
        args.ultra_target_per_ticks,
        args.ultra_target_caps,
        args.ultra_take_edges,
        args.ultra_take_sizes,
        args.ultra_quote_widths,
    ):
        target_abs = int(target_abs)
        active_limit = int(active_limit)
        ultra_active_limit = int(ultra_active_limit)
        low_target = min(target_abs, active_limit)
        high_target = -min(target_abs, active_limit)

        overrides = {
            "HYDR_FAIR_SPAN": int(fair_span),
            "HYDR_QUOTE_WIDTH": float(quote_width),
            "HYDR_ORDER_SIZE": int(order_size),
            "HYDR_ACTIVE_LIMIT": active_limit,
            "HYDR_REGIME_SPLIT": float(args.split),
            "HYDR_REGIME_BUFFER": float(buffer),
            "HYDR_LOW_TARGET": int(low_target),
            "HYDR_HIGH_TARGET": int(high_target),
            "HYDR_TARGET_SKEW": float(target_skew),
            "HYDR_MAX_TARGET_SHIFT": float(max_shift),
            "HYDR_LOW_MODE_PRICE": float(low_mode),
            "HYDR_HIGH_MODE_PRICE": float(high_mode),
            "HYDR_OUTER_TARGET_PER_TICK": float(outer_target_per_tick),
            "HYDR_OUTER_TARGET_CAP": int(outer_target_cap),
            "HYDR_OUTER_TAKE_EDGE": float(outer_take_edge),
            "HYDR_OUTER_TAKE_SIZE": int(outer_take_size),
            "HYDR_ULTRA_LOW_PRICE": float(ultra_low_price),
            "HYDR_ULTRA_HIGH_PRICE": float(ultra_high_price),
            "HYDR_ULTRA_ACTIVE_LIMIT": ultra_active_limit,
            "HYDR_ULTRA_TARGET_PER_TICK": float(ultra_target_per_tick),
            "HYDR_ULTRA_TARGET_CAP": int(ultra_target_cap),
            "HYDR_ULTRA_TAKE_EDGE": float(ultra_take_edge),
            "HYDR_ULTRA_TAKE_SIZE": int(ultra_take_size),
            "HYDR_ULTRA_QUOTE_WIDTH": float(ultra_quote_width),
        }
        key = json.dumps(overrides, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        name = (
            f"fs{int(fair_span)}"
            f"_w{quote_width:g}"
            f"_sz{int(order_size)}"
            f"_lim{active_limit}"
            f"_buf{buffer:g}"
            f"_t{target_abs}"
            f"_sk{target_skew:g}"
            f"_mx{max_shift:g}"
            f"_lm{low_mode:g}"
            f"_hm{high_mode:g}"
            f"_op{outer_target_per_tick:g}"
            f"_oc{outer_target_cap:g}"
            f"_te{outer_take_edge:g}"
            f"_ts{outer_take_size:g}"
            f"_ul{ultra_low_price:g}"
            f"_uh{ultra_high_price:g}"
            f"_ual{ultra_active_limit:g}"
            f"_up{ultra_target_per_tick:g}"
            f"_uc{ultra_target_cap:g}"
            f"_ute{ultra_take_edge:g}"
            f"_uts{ultra_take_size:g}"
            f"_uw{ultra_quote_width:g}"
        )
        variants.append(Variant(name=name, overrides=overrides))

    return variants


def evaluate_variant(
    base_class,
    datasets: list[tuple[int, Path, Path, object]],
    variant: Variant,
) -> tuple[dict, list[dict]]:
    trader_class = make_variant_class(base_class, variant)
    day_equities: list[float] = []
    total_fills = 0
    max_abs_position = 0
    day_rows: list[dict] = []

    for round_no, prices_path, trades_path, prepared_dataset in datasets:
        summary, equity_df, _ = run_backtest_single_dataset(
            prices_path=prices_path,
            trades_path=trades_path,
            TraderClass=trader_class,
            round_no=int(round_no),
            prepared_dataset=prepared_dataset,
            collect_equity=True,
            collect_fills=False,
        )
        hydr_equity = float(summary["final_equity_by_product"].get(HYDR_PRODUCT, 0.0))
        day_equities.append(hydr_equity)
        total_fills += int(summary["num_fills"])

        pos_col = f"position_{HYDR_PRODUCT}"
        if pos_col in equity_df:
            max_abs_position = max(
                max_abs_position,
                int(pd.to_numeric(equity_df[pos_col], errors="coerce").abs().max()),
            )

        day_rows.append(
            {
                "variant": variant.name,
                "round": int(round_no),
                "day": int(prices_path.stem.rsplit("_day_", 1)[-1]),
                "prices_file": str(prices_path),
                "trades_file": str(trades_path),
                "hydr_final_equity": hydr_equity,
                "num_fills": int(summary["num_fills"]),
                "final_position": int(summary["final_positions"].get(HYDR_PRODUCT, 0)),
                "overrides": json.dumps(variant.overrides, sort_keys=True),
            }
        )

    stats = pd.Series(day_equities, dtype=float)
    row = {
        "variant": variant.name,
        "total_hydr_equity": float(stats.sum()),
        "mean_day_equity": float(stats.mean()),
        "min_day_equity": float(stats.min()),
        "max_day_equity": float(stats.max()),
        "std_day_equity": float(stats.std(ddof=0)),
        "robust_score": robust_score(day_equities),
        "total_fills": int(total_fills),
        "max_abs_position": int(max_abs_position),
        "overrides": json.dumps(variant.overrides, sort_keys=True),
    }
    row.update(variant.overrides)
    return row, day_rows


def add_split_metrics(
    variant_df: pd.DataFrame,
    day_df: pd.DataFrame,
    *,
    train_days: list[int],
    proof_days: list[int],
) -> pd.DataFrame:
    rows = []
    for variant, group in day_df.groupby("variant", sort=False):
        train = group[group["day"].isin(train_days)]
        proof = group[group["day"].isin(proof_days)]
        train_equities = pd.to_numeric(train["hydr_final_equity"], errors="coerce").dropna().tolist()
        proof_equities = pd.to_numeric(proof["hydr_final_equity"], errors="coerce").dropna().tolist()
        train_series = pd.Series(train_equities, dtype=float)
        proof_series = pd.Series(proof_equities, dtype=float)
        rows.append(
            {
                "variant": variant,
                "train_days": ",".join(str(day) for day in train_days),
                "proof_days": ",".join(str(day) for day in proof_days),
                "train_total_equity": float(train_series.sum()) if not train_series.empty else math.nan,
                "train_mean_day_equity": float(train_series.mean()) if not train_series.empty else math.nan,
                "train_min_day_equity": float(train_series.min()) if not train_series.empty else math.nan,
                "train_std_day_equity": float(train_series.std(ddof=0)) if not train_series.empty else math.nan,
                "train_robust_score": robust_score(train_equities) if train_equities else math.nan,
                "proof_total_equity": float(proof_series.sum()) if not proof_series.empty else math.nan,
                "proof_mean_day_equity": float(proof_series.mean()) if not proof_series.empty else math.nan,
                "proof_min_day_equity": float(proof_series.min()) if not proof_series.empty else math.nan,
                "proof_std_day_equity": float(proof_series.std(ddof=0)) if not proof_series.empty else math.nan,
                "proof_robust_score": robust_score(proof_equities) if proof_equities else math.nan,
            }
        )

    return variant_df.merge(pd.DataFrame(rows), on="variant", how="left")


def init_worker(bot_path_str: str, dataset_payload: list[tuple[int, str, str]]) -> None:
    global _WORKER_BASE_CLASS, _WORKER_DATASETS
    _WORKER_BASE_CLASS = load_trader_class(Path(bot_path_str))
    _WORKER_DATASETS = tuple(
        (
            int(round_no),
            Path(prices_str),
            Path(trades_str),
            prepare_backtest_dataset(Path(prices_str), Path(trades_str), use_cache=True),
        )
        for round_no, prices_str, trades_str in dataset_payload
    )


def run_variant_worker(variant_payload: tuple[str, dict[str, float | int]]) -> tuple[dict, list[dict]]:
    if _WORKER_BASE_CLASS is None:
        raise RuntimeError("Worker base class is not initialized.")
    variant = Variant(name=str(variant_payload[0]), overrides=dict(variant_payload[1]))
    return evaluate_variant(_WORKER_BASE_CLASS, list(_WORKER_DATASETS), variant)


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

    print("HYDR regime-inventory sweep")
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
    # Keep the proof split as a true holdout: it is reported, but never used
    # to rank/select parameters.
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
