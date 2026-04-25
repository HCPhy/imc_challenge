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
DEFAULT_BOT = ROOT / "rounds" / "round_3" / "hydro_directional_mm.py"
DEFAULT_OUT_ROOT = ROOT / "outputs" / "hydro_directional_sweep"
PARAMETER_COLUMNS = [
    "HYDR_FAIR_SPAN",
    "HYDR_QUOTE_WIDTH",
    "HYDR_SMALL_SIGNAL_SHIFT",
    "HYDR_COMBO_BONUS",
    "HYDR_NON_SMALL_IMB_MULT",
    "HYDR_SIGNAL_DECAY",
]
PARAMETER_FLOORS = {
    "HYDR_FAIR_SPAN": 1.0,
    "HYDR_QUOTE_WIDTH": 0.0,
    "HYDR_SMALL_SIGNAL_SHIFT": 0.0,
    "HYDR_COMBO_BONUS": 0.0,
    "HYDR_NON_SMALL_IMB_MULT": 0.0,
    "HYDR_SIGNAL_DECAY": 0.0,
}
_WORKER_BASE_CLASS = None
_WORKER_DATASETS = ()


@dataclass(frozen=True)
class Variant:
    name: str
    overrides: dict[str, float | int]


def make_variant_class(base_class, variant: Variant):
    attrs = dict(variant.overrides)
    attrs["__module__"] = base_class.__module__
    return type(f"Trader_{variant.name}", (base_class,), attrs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep HYDR directional market-making parameters.")
    parser.add_argument("--bot", type=Path, default=DEFAULT_BOT)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "rounds")
    parser.add_argument("--round", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--train-days", type=int, nargs="*", default=None)
    parser.add_argument("--proof-days", type=int, nargs="*", default=None)

    parser.add_argument("--fair-spans", type=int, nargs="+", default=[20, 50])
    parser.add_argument("--quote-widths", type=float, nargs="+", default=[7.0, 8.0, 9.0])
    parser.add_argument("--small-shifts", type=float, nargs="+", default=[4.0, 6.0])
    parser.add_argument("--combo-bonuses", type=float, nargs="+", default=[0.0, 1.0])
    parser.add_argument("--non-small-mults", type=float, nargs="+", default=[0.0, 24.0])
    parser.add_argument("--signal-decays", type=float, nargs="+", default=[0.0, 0.8])

    parser.add_argument("--order-size", type=int, default=15)
    parser.add_argument("--active-limit", type=int, default=150)
    parser.add_argument("--inventory-skew", type=float, default=0.03)
    parser.add_argument("--small-threshold", type=int, default=9)
    parser.add_argument("--huge-threshold", type=int, default=15)
    parser.add_argument("--max-shift", type=float, default=8.0)
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--sort-by", choices=["robust_score", "total_hydr_equity"], default="robust_score")
    parser.add_argument("--boundary-top-k", type=int, default=12)
    return parser.parse_args()


def sweep_domains(args: argparse.Namespace) -> dict[str, list[float]]:
    return {
        "HYDR_FAIR_SPAN": sorted(float(v) for v in set(args.fair_spans)),
        "HYDR_QUOTE_WIDTH": sorted(float(v) for v in set(args.quote_widths)),
        "HYDR_SMALL_SIGNAL_SHIFT": sorted(float(v) for v in set(args.small_shifts)),
        "HYDR_COMBO_BONUS": sorted(float(v) for v in set(args.combo_bonuses)),
        "HYDR_NON_SMALL_IMB_MULT": sorted(float(v) for v in set(args.non_small_mults)),
        "HYDR_SIGNAL_DECAY": sorted(float(v) for v in set(args.signal_decays)),
    }


def build_variants(args: argparse.Namespace) -> list[Variant]:
    baseline = Variant(
        name="baseline_mm",
        overrides={
            "HYDR_FAIR_SPAN": int(args.fair_spans[0]),
            "HYDR_QUOTE_WIDTH": float(args.quote_widths[0]),
            "HYDR_ORDER_SIZE": int(args.order_size),
            "HYDR_ACTIVE_LIMIT": int(args.active_limit),
            "HYDR_INVENTORY_SKEW": float(args.inventory_skew),
            "HYDR_SMALL_VOL_THRESHOLD": int(args.small_threshold),
            "HYDR_HUGE_VOL_THRESHOLD": int(args.huge_threshold),
            "HYDR_SMALL_SIGNAL_SHIFT": 0.0,
            "HYDR_COMBO_BONUS": 0.0,
            "HYDR_NON_SMALL_IMB_MULT": 0.0,
            "HYDR_SIGNAL_DECAY": 0.0,
            "HYDR_MAX_SIGNAL_SHIFT": float(args.max_shift),
        },
    )

    variants = [baseline]
    seen = {json.dumps(baseline.overrides, sort_keys=True)}

    for fair_span, quote_width, small_shift, combo_bonus, non_small_mult, signal_decay in itertools.product(
        args.fair_spans,
        args.quote_widths,
        args.small_shifts,
        args.combo_bonuses,
        args.non_small_mults,
        args.signal_decays,
    ):
        overrides = {
            "HYDR_FAIR_SPAN": int(fair_span),
            "HYDR_QUOTE_WIDTH": float(quote_width),
            "HYDR_ORDER_SIZE": int(args.order_size),
            "HYDR_ACTIVE_LIMIT": int(args.active_limit),
            "HYDR_INVENTORY_SKEW": float(args.inventory_skew),
            "HYDR_SMALL_VOL_THRESHOLD": int(args.small_threshold),
            "HYDR_HUGE_VOL_THRESHOLD": int(args.huge_threshold),
            "HYDR_SMALL_SIGNAL_SHIFT": float(small_shift),
            "HYDR_COMBO_BONUS": float(combo_bonus),
            "HYDR_NON_SMALL_IMB_MULT": float(non_small_mult),
            "HYDR_SIGNAL_DECAY": float(signal_decay),
            "HYDR_MAX_SIGNAL_SHIFT": float(args.max_shift),
        }
        key = json.dumps(overrides, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        name = (
            f"fs{int(fair_span)}"
            f"_w{quote_width:g}"
            f"_ss{small_shift:g}"
            f"_cb{combo_bonus:g}"
            f"_ns{non_small_mult:g}"
            f"_d{signal_decay:g}"
        )
        variants.append(Variant(name=name, overrides=overrides))

    return variants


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

    train_days = list(train_days_arg) if train_days_arg is not None else [day for day in dataset_days if day not in set(proof_days_arg or [])]
    proof_days = list(proof_days_arg) if proof_days_arg is not None else [day for day in dataset_days if day not in set(train_days_arg or [])]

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


def add_split_metrics(
    variant_df: pd.DataFrame,
    day_df: pd.DataFrame,
    *,
    train_days: list[int],
    proof_days: list[int],
) -> pd.DataFrame:
    if variant_df.empty or day_df.empty:
        return variant_df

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
                "train_max_day_equity": float(train_series.max()) if not train_series.empty else math.nan,
                "train_std_day_equity": float(train_series.std(ddof=0)) if not train_series.empty else math.nan,
                "train_robust_score": robust_score(train_equities) if train_equities else math.nan,
                "proof_total_equity": float(proof_series.sum()) if not proof_series.empty else math.nan,
                "proof_mean_day_equity": float(proof_series.mean()) if not proof_series.empty else math.nan,
                "proof_min_day_equity": float(proof_series.min()) if not proof_series.empty else math.nan,
                "proof_max_day_equity": float(proof_series.max()) if not proof_series.empty else math.nan,
                "proof_std_day_equity": float(proof_series.std(ddof=0)) if not proof_series.empty else math.nan,
                "proof_robust_score": robust_score(proof_equities) if proof_equities else math.nan,
            }
        )

    return variant_df.merge(pd.DataFrame(rows), on="variant", how="left")


def build_boundary_report(
    variant_df: pd.DataFrame,
    domains: dict[str, list[float]],
    *,
    metric: str,
    top_k: int,
) -> pd.DataFrame:
    if variant_df.empty:
        return pd.DataFrame()

    ranked = variant_df.sort_values([metric, "total_hydr_equity"], ascending=[False, False]).head(top_k).copy()
    best = ranked.iloc[0]
    rows = []

    for param in PARAMETER_COLUMNS:
        values = domains[param]
        grid_min = float(min(values))
        grid_max = float(max(values))
        best_value = float(best[param])
        top_values = pd.to_numeric(ranked[param], errors="coerce")
        hits_lower = math.isclose(best_value, grid_min)
        hits_upper = math.isclose(best_value, grid_max)
        lower_floor = PARAMETER_FLOORS.get(param)

        if math.isclose(grid_min, grid_max):
            if lower_floor is not None and math.isclose(grid_min, float(lower_floor)):
                recommendation = "single_value_at_floor"
            else:
                recommendation = "single_value_expand_both"
        elif hits_upper:
            recommendation = "expand_upper"
        elif hits_lower and lower_floor is not None and not math.isclose(grid_min, float(lower_floor)):
            recommendation = "expand_lower"
        elif hits_lower and lower_floor is not None and math.isclose(grid_min, float(lower_floor)):
            recommendation = "at_natural_floor"
        else:
            recommendation = "interior"

        rows.append(
            {
                "parameter": param,
                "metric": metric,
                "top_k": int(len(ranked)),
                "best_variant": str(best["variant"]),
                "best_value": best_value,
                "grid_min": grid_min,
                "grid_max": grid_max,
                "best_hits_lower": bool(hits_lower),
                "best_hits_upper": bool(hits_upper),
                "top_k_min_share": float((top_values == grid_min).mean()),
                "top_k_max_share": float((top_values == grid_max).mean()),
                "recommendation": recommendation,
            }
        )

    return pd.DataFrame(rows)


def evaluate_variant(
    base_class,
    datasets: list[tuple[int, Path, Path, object]],
    variant: Variant,
) -> tuple[dict, list[dict]]:
    trader_class = make_variant_class(base_class, variant)
    day_equities: list[float] = []
    max_abs_position = 0
    total_fills = 0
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
        fills = int(summary["num_fills"])
        total_fills += fills
        day_equities.append(hydr_equity)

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
                "num_fills": fills,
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

    domains = sweep_domains(args)
    variants = build_variants(args)
    base_class = load_trader_class(args.bot)
    datasets = find_round_datasets(args.data_root, [args.round])
    dataset_days = infer_dataset_days(datasets)
    train_days, proof_days = resolve_train_proof_days(dataset_days, args.train_days, args.proof_days)
    sort_metric = "train_robust_score" if args.sort_by == "robust_score" else "train_total_equity"
    prepared = {
        (int(round_no), prices_path.name, trades_path.name): prepare_backtest_dataset(
            prices_path,
            trades_path,
            use_cache=False,
        )
        for round_no, prices_path, trades_path in datasets
    }

    config = {
        "bot": str(args.bot),
        "data_root": str(args.data_root),
        "round": int(args.round),
        "sort_by": str(args.sort_by),
        "sort_metric": sort_metric,
        "boundary_top_k": int(args.boundary_top_k),
        "jobs": int(args.jobs),
        "dataset_days": dataset_days,
        "train_days": train_days,
        "proof_days": proof_days,
        "domains": domains,
        "datasets": [
            {
                "round": int(round_no),
                "prices": str(prices_path),
                "trades": str(trades_path),
            }
            for round_no, prices_path, trades_path in datasets
        ],
        "variants": [{"name": variant.name, "overrides": variant.overrides} for variant in variants],
    }
    (output_root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    variant_rows: list[dict] = []
    day_rows: list[dict] = []

    print("HYDR directional market-making sweep")
    print(f"  bot      = {args.bot}")
    print(f"  round    = {args.round}")
    print(f"  datasets = {len(datasets)}")
    print(f"  days     = {dataset_days}")
    print(f"  train    = {train_days}")
    print(f"  proof    = {proof_days}")
    print(f"  variants = {len(variants)}")
    jobs = args.jobs if args.jobs > 0 else min(os.cpu_count() or 1, len(variants))
    jobs = max(1, min(jobs, len(variants)))
    print(f"  jobs     = {jobs}")
    print(f"  metric   = {sort_metric}")
    print(f"  output   = {output_root}", flush=True)
    prepared_datasets = [
        (
            int(round_no),
            prices_path,
            trades_path,
            prepared[(int(round_no), prices_path.name, trades_path.name)],
        )
        for round_no, prices_path, trades_path in datasets
    ]

    if jobs == 1:
        for idx, variant in enumerate(variants, start=1):
            row, rows = evaluate_variant(base_class, prepared_datasets, variant)
            variant_rows.append(row)
            day_rows.extend(rows)
            print(
                f"  {idx:>3}/{len(variants)} {variant.name:<32} "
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
        ctx = mp.get_context("fork")
        payloads = [(variant.name, variant.overrides) for variant in variants]
        with ctx.Pool(
            processes=jobs,
            initializer=init_worker,
            initargs=(str(args.bot), dataset_payload),
        ) as pool:
            for completed, (row, rows) in enumerate(pool.imap_unordered(run_variant_worker, payloads), start=1):
                variant_rows.append(row)
                day_rows.extend(rows)
                print(
                    f"  {completed:>3}/{len(variants)} {row['variant']:<32} "
                    f"total={row['total_hydr_equity']:>9.1f} "
                    f"min_day={row['min_day_equity']:>8.1f} "
                    f"fills={row['total_fills']:>5d}",
                    flush=True,
                )

    variant_df = pd.DataFrame(variant_rows)
    day_df = pd.DataFrame(day_rows).sort_values(["variant", "round", "day"]).reset_index(drop=True)
    variant_df = add_split_metrics(
        variant_df,
        day_df,
        train_days=train_days,
        proof_days=proof_days,
    )
    variant_df = variant_df.sort_values(
        [sort_metric, "proof_total_equity", "total_hydr_equity"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    boundary_df = build_boundary_report(
        variant_df,
        domains,
        metric=sort_metric,
        top_k=int(args.boundary_top_k),
    )

    variant_df.to_csv(output_root / "variant_summary.csv", index=False)
    day_df.to_csv(output_root / "variant_day_breakdown.csv", index=False)
    boundary_df.to_csv(output_root / "boundary_report.csv", index=False)

    print("\nTop variants")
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
    print(variant_df[cols].head(12).to_string(index=False))
    if not boundary_df.empty:
        print("\nBoundary report")
        boundary_cols = [
            "parameter",
            "best_value",
            "grid_min",
            "grid_max",
            "best_hits_lower",
            "best_hits_upper",
            "recommendation",
        ]
        print(boundary_df[boundary_cols].to_string(index=False))
    print(f"\nWrote: {output_root / 'variant_summary.csv'}")
    print(f"Wrote: {output_root / 'variant_day_breakdown.csv'}")
    print(f"Wrote: {output_root / 'boundary_report.csv'}")


if __name__ == "__main__":
    main()
