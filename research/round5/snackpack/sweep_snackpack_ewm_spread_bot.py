#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SCHEMAS_ROOT = ROOT / "schemas"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCHEMAS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCHEMAS_ROOT))

from backtester.backtester import (  # noqa: E402
    find_round_datasets,
    prepare_backtest_dataset,
    run_backtest_single_dataset,
)
from rounds.round_5.archive.bot_ewm_spread import Trader as BaseTrader  # noqa: E402


DEFAULT_OUT = ROOT / "research" / "round5" / "snackpack" / "cache" / "snackpack_ewm_spread_bot_sweep.csv"
BACKTEST_PRODUCTS = BaseTrader.SNACKPACK_PRODUCTS
PARAMETER_ORDER = [
    "EWM_SPAN",
    "EWM_WARMUP",
    "TIGHT_MEDIAN_SPREAD",
    "TAKER_EDGE",
    "TAKER_SIZE",
    "TARGET_EDGE",
    "TARGET_LIMIT_FRACTION",
    "MIN_TARGET_SCALE_TO_KEEP_TARGET",
    "TARGET_STEP",
    "PASSIVE_HALF_SPREAD",
    "PASSIVE_ORDER_SIZE",
    "INVENTORY_SKEW",
]
_WORKER_DATASETS: Tuple[Tuple[int, Path, Path, object], ...] = ()
_WORKER_TRAIN_DAYS: Tuple[int, ...] = ()
_WORKER_VALIDATION_DAYS: Tuple[int, ...] = ()


def parameter_grid(preset: str) -> List[Dict[str, Any]]:
    if preset == "quick":
        grid = {
            "EWM_SPAN": [200],
            "EWM_WARMUP": [20],
            "TIGHT_MEDIAN_SPREAD": [10.0],
            "TAKER_EDGE": [40.0, 60.0],
            "TAKER_SIZE": [1],
            "TARGET_EDGE": [20.0, 30.0, 40.0],
            "TARGET_LIMIT_FRACTION": [0.90, 0.95, 1.00],
            "MIN_TARGET_SCALE_TO_KEEP_TARGET": [0.0, 0.35, 0.50, 0.65],
            "TARGET_STEP": [1],
            "PASSIVE_HALF_SPREAD": [7.0, 9.0, 11.0],
            "PASSIVE_ORDER_SIZE": [1],
            "INVENTORY_SKEW": [0.5, 0.8, 1.2],
        }
    elif preset == "cap":
        grid = {
            "EWM_SPAN": [100, 200, 300],
            "EWM_WARMUP": [20],
            "TIGHT_MEDIAN_SPREAD": [8.0, 10.0],
            "TAKER_EDGE": [40.0, 60.0],
            "TAKER_SIZE": [1],
            "TARGET_EDGE": [20.0, 30.0, 40.0, 50.0],
            "TARGET_LIMIT_FRACTION": [0.80, 0.85, 0.90, 0.95, 1.00],
            "MIN_TARGET_SCALE_TO_KEEP_TARGET": [0.0, 0.25, 0.40, 0.55, 0.70],
            "TARGET_STEP": [1, 2],
            "PASSIVE_HALF_SPREAD": [7.0, 9.0, 11.0],
            "PASSIVE_ORDER_SIZE": [1],
            "INVENTORY_SKEW": [0.5, 0.8, 1.2],
        }
    elif preset == "focused":
        grid = {
            "EWM_SPAN": [75, 100, 150, 200, 300],
            "EWM_WARMUP": [20, 50],
            "TIGHT_MEDIAN_SPREAD": [8.0, 9.0, 10.0],
            "TAKER_EDGE": [30.0, 40.0, 60.0],
            "TAKER_SIZE": [1, 2],
            "TARGET_EDGE": [20.0, 25.0, 30.0, 40.0, 50.0, 80.0],
            "TARGET_LIMIT_FRACTION": [0.75, 0.80, 0.85, 0.90, 0.95, 1.00],
            "MIN_TARGET_SCALE_TO_KEEP_TARGET": [0.0, 0.25, 0.40, 0.55, 0.70],
            "TARGET_STEP": [1, 2, 3],
            "PASSIVE_HALF_SPREAD": [5.0, 7.0, 9.0, 11.0],
            "PASSIVE_ORDER_SIZE": [1],
            "INVENTORY_SKEW": [0.5, 0.8, 1.0, 1.2, 1.5],
        }
    else:
        raise ValueError("preset must be quick, cap, or focused")

    keys = list(grid)
    combos = []
    for values in itertools.product(*(grid[key] for key in keys)):
        combo = dict(zip(keys, values))
        combo["TAKER_REQUIRES_TIGHT_SPREAD"] = True
        combo["FLATTEN_ORDER_SIZE"] = 10
        if combo["EWM_WARMUP"] > combo["EWM_SPAN"]:
            continue
        combos.append(combo)
    return combos


def short_variant_name(params: Dict[str, Any]) -> str:
    fields = {
        "ewm": params["EWM_SPAN"],
        "take": params["TAKER_EDGE"],
        "edge": params["TARGET_EDGE"],
        "frac": params["TARGET_LIMIT_FRACTION"],
        "scale": params["MIN_TARGET_SCALE_TO_KEEP_TARGET"],
        "step": params["TARGET_STEP"],
        "half": params["PASSIVE_HALF_SPREAD"],
        "skew": params["INVENTORY_SKEW"],
    }
    return "_".join(f"{key}{str(value).replace('.', 'p')}" for key, value in fields.items())


def build_variant_trader(params: Dict[str, Any]):
    attrs = dict(params)
    attrs["__module__"] = BaseTrader.__module__
    return type(f"SnackpackPc1Mm_{short_variant_name(params)}", (BaseTrader,), attrs)


def robust_score(day_equities: Sequence[float]) -> float:
    if not day_equities:
        return float("nan")
    stats = pd.Series(day_equities, dtype=float)
    return float(stats.mean() - 0.5 * stats.std(ddof=0) + 0.5 * stats.min())


def dataset_day(prices_path: Path) -> int:
    return int(prices_path.stem.rsplit("_day_", 1)[-1])


def add_split_metrics(row: Dict[str, Any], prefix: str, day_equities: Sequence[float]) -> None:
    if not day_equities:
        row[f"{prefix}_total_equity"] = float("nan")
        row[f"{prefix}_mean_day_equity"] = float("nan")
        row[f"{prefix}_min_day_equity"] = float("nan")
        row[f"{prefix}_robust_score"] = float("nan")
        row[f"{prefix}_positive_days"] = 0
        return
    stats = pd.Series(day_equities, dtype=float)
    row[f"{prefix}_total_equity"] = float(stats.sum())
    row[f"{prefix}_mean_day_equity"] = float(stats.mean())
    row[f"{prefix}_min_day_equity"] = float(stats.min())
    row[f"{prefix}_robust_score"] = robust_score(day_equities)
    row[f"{prefix}_positive_days"] = int((stats > 0).sum())


def run_combo(
    params: Dict[str, Any],
    datasets: Sequence[Tuple[int, Path, Path, object]],
    *,
    train_days: Sequence[int],
    validation_days: Sequence[int],
) -> Dict[str, Any]:
    TraderClass = build_variant_trader(params)
    row: Dict[str, Any] = {"variant": short_variant_name(params), **params}
    day_equities: List[float] = []
    day_to_equity: Dict[int, float] = {}
    total_fills = 0

    for round_no, prices_path, trades_path, prepared_dataset in datasets:
        summary, _, _ = run_backtest_single_dataset(
            prices_path=prices_path,
            trades_path=trades_path,
            TraderClass=TraderClass,
            round_no=round_no,
            prepared_dataset=prepared_dataset,
            collect_equity=False,
            collect_fills=False,
        )
        dataset_key = prices_path.stem.replace("prices_", "")
        equity = float(summary["final_total_equity"])
        fills = int(summary["num_fills"])
        row[f"equity_{dataset_key}"] = equity
        row[f"fills_{dataset_key}"] = fills
        day_equities.append(equity)
        day_to_equity[dataset_day(prices_path)] = equity
        total_fills += fills

    stats = pd.Series(day_equities, dtype=float)
    row["total_final_equity"] = float(stats.sum())
    row["mean_day_equity"] = float(stats.mean())
    row["min_day_equity"] = float(stats.min())
    row["max_day_equity"] = float(stats.max())
    row["std_day_equity"] = float(stats.std(ddof=0))
    row["positive_days"] = int((stats > 0).sum())
    row["robust_score"] = robust_score(day_equities)
    row["total_fills"] = int(total_fills)

    train_equities = [
        equity
        for day, equity in sorted(day_to_equity.items())
        if not train_days or int(day) in set(int(v) for v in train_days)
    ]
    validation_equities = [
        equity
        for day, equity in sorted(day_to_equity.items())
        if int(day) in set(int(v) for v in validation_days)
    ]
    add_split_metrics(row, "train", train_equities)
    add_split_metrics(row, "validation", validation_equities)
    return row


def init_worker(
    dataset_payload: Sequence[Tuple[int, str, str]],
    train_days: Sequence[int],
    validation_days: Sequence[int],
) -> None:
    global _WORKER_DATASETS, _WORKER_TRAIN_DAYS, _WORKER_VALIDATION_DAYS
    _WORKER_DATASETS = tuple(
        (
            int(round_no),
            Path(prices_str),
            Path(trades_str),
            prepare_backtest_dataset(
                Path(prices_str),
                Path(trades_str),
                use_cache=True,
                product_filter=BACKTEST_PRODUCTS,
            ),
        )
        for round_no, prices_str, trades_str in dataset_payload
    )
    _WORKER_TRAIN_DAYS = tuple(int(day) for day in train_days)
    _WORKER_VALIDATION_DAYS = tuple(int(day) for day in validation_days)


def run_combo_worker(params: Dict[str, Any]) -> Dict[str, Any]:
    if not _WORKER_DATASETS:
        raise RuntimeError("Worker datasets are not initialized.")
    return run_combo(
        params,
        _WORKER_DATASETS,
        train_days=_WORKER_TRAIN_DAYS,
        validation_days=_WORKER_VALIDATION_DAYS,
    )


def run_sweep(
    *,
    preset: str,
    limit: int | None,
    out_path: Path,
    progress_every: int,
    workers: int,
    chunksize: int,
    sort_by: str,
    sample: int | None,
    seed: int,
    train_days: Sequence[int],
    validation_days: Sequence[int],
) -> pd.DataFrame:
    dataset_payload = [
        (round_no, str(prices_path), str(trades_path))
        for round_no, prices_path, trades_path in find_round_datasets(ROOT / "data" / "rounds", [5])
    ]
    if not dataset_payload:
        raise RuntimeError("No Round 5 datasets found.")

    combos = parameter_grid(preset)
    if sample is not None and sample < len(combos):
        rng = random.Random(int(seed))
        combos = rng.sample(combos, int(sample))
    elif limit is not None:
        combos = combos[:limit]
    if not combos:
        raise RuntimeError("Sweep grid is empty.")

    workers = max(1, min(int(workers), len(combos)))
    chunksize = max(1, int(chunksize))

    print("SNACKPACK PC1 vol-price-neutral market-making sweep")
    print(f"  preset   = {preset}")
    print(f"  combos   = {len(combos)}")
    print(f"  datasets = {len(dataset_payload)}")
    print(f"  workers  = {workers}")
    print(f"  chunksize= {chunksize}")
    print(f"  sort_by  = {sort_by}")
    if train_days:
        print(f"  train    = {','.join(str(day) for day in train_days)}")
    if validation_days:
        print(f"  valid    = {','.join(str(day) for day in validation_days)}")
    if sample is not None:
        print(f"  sample   = {sample} (seed={seed})")
    print(f"  output   = {out_path}", flush=True)

    rows: List[Dict[str, Any]] = []
    if workers == 1:
        init_worker(dataset_payload, train_days, validation_days)
        for idx, params in enumerate(combos, start=1):
            row = run_combo(
                params,
                _WORKER_DATASETS,
                train_days=_WORKER_TRAIN_DAYS,
                validation_days=_WORKER_VALIDATION_DAYS,
            )
            rows.append(row)
            if progress_every and (idx == 1 or idx == len(combos) or idx % int(progress_every) == 0):
                print_progress(idx, len(combos), row)
    else:
        try:
            ctx = mp.get_context("fork")
        except ValueError:
            ctx = mp.get_context()
        with ctx.Pool(
            processes=workers,
            initializer=init_worker,
            initargs=(dataset_payload, train_days, validation_days),
        ) as pool:
            iterator = pool.imap_unordered(run_combo_worker, combos, chunksize=chunksize)
            for idx, row in enumerate(iterator, start=1):
                rows.append(row)
                if progress_every and (idx == 1 or idx == len(combos) or idx % int(progress_every) == 0):
                    print_progress(idx, len(combos), row)

    results = pd.DataFrame(rows).sort_values(sort_by, ascending=False).reset_index(drop=True)
    ordered_columns = [
        "variant",
        "train_robust_score",
        "train_total_equity",
        "train_min_day_equity",
        "train_positive_days",
        "validation_total_equity",
        "validation_min_day_equity",
        "validation_robust_score",
        "validation_positive_days",
        "robust_score",
        "total_final_equity",
        "mean_day_equity",
        "min_day_equity",
        "max_day_equity",
        "std_day_equity",
        "positive_days",
        "total_fills",
    ]
    day_columns = sorted(column for column in results.columns if column.startswith(("equity_", "fills_")))
    parameter_columns = [column for column in PARAMETER_ORDER if column in results.columns]
    remaining_columns = [
        column
        for column in results.columns
        if column not in set(ordered_columns + day_columns + parameter_columns)
    ]
    results = results[ordered_columns + day_columns + parameter_columns + remaining_columns]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    return results


def print_progress(completed: int, total: int, row: Dict[str, Any]) -> None:
    print(
        f"[{completed:04d}/{total:04d}] "
        f"robust={row['robust_score']:9.2f} "
        f"total={row['total_final_equity']:9.2f} "
        f"min_day={row['min_day_equity']:9.2f} "
        f"fills={row['total_fills']:4d} "
        f"variant={row['variant']}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep Round 5 SNACKPACK PC1-neutral MM parameters.")
    parser.add_argument("--preset", choices=["quick", "cap", "focused"], default="quick")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of combos; 0 means no cap.")
    parser.add_argument("--sample", type=int, default=0, help="Randomly sample N combos from the full grid; 0 means no sampling.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--workers", "--jobs", dest="workers", type=int, default=0)
    parser.add_argument("--chunksize", type=int, default=1)
    parser.add_argument(
        "--sort-by",
        choices=[
            "robust_score",
            "total_final_equity",
            "min_day_equity",
            "train_robust_score",
            "train_total_equity",
            "train_min_day_equity",
            "validation_total_equity",
        ],
        default="robust_score",
    )
    parser.add_argument("--train-days", type=int, nargs="*", default=[])
    parser.add_argument("--validation-days", "--proof-days", dest="validation_days", type=int, nargs="*", default=[])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    workers = int(args.workers) if int(args.workers) > 0 else min(8, os.cpu_count() or 1)
    results = run_sweep(
        preset=args.preset,
        limit=args.limit or None,
        out_path=args.out,
        progress_every=args.progress_every,
        workers=workers,
        chunksize=args.chunksize,
        sort_by=args.sort_by,
        sample=args.sample or None,
        seed=args.seed,
        train_days=args.train_days,
        validation_days=args.validation_days,
    )
    print(f"\nWrote: {args.out}")
    print("\nTop results:")
    print(results.head(args.top).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
