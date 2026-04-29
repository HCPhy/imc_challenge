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
from rounds.round_5.snackpack_DONE import Trader as BaseTrader  # noqa: E402


DEFAULT_OUT = ROOT / "research" / "round5" / "snackpack" / "cache" / "snackpack_pc1_basket_mm_bot_sweep.csv"
BACKTEST_PRODUCTS = BaseTrader.SNACKPACK_PRODUCTS
PARAMETER_ORDER = [
    "CALIBRATION_STEPS",
    "LOOKBACK",
    "COMPONENT_UNIT_SCALE",
    "WIDTH_MULT",
    "SKEW_MULT",
    "PASSIVE_LOT_SIZE",
    "MAX_BASKET_LOTS",
    "RESIDUAL_HEDGE_THRESHOLD",
    "HEDGE_ORDER_SIZE",
    "FLATTEN_ORDER_SIZE",
    "EWM_SPAN",
    "EWM_WARMUP",
    "TIGHT_MEDIAN_SPREAD",
    "TAKER_EDGE",
    "TAKER_SIZE",
    "TAKER_REQUIRES_TIGHT_SPREAD",
]
_WORKER_DATASETS: Tuple[Tuple[int, Path, Path, object], ...] = ()
_WORKER_TRAIN_DAYS: Tuple[int, ...] = ()
_WORKER_TEST_DAYS: Tuple[int, ...] = ()


def parameter_grid(preset: str) -> List[Dict[str, Any]]:
    if preset == "quick":
        grid = {
            "CALIBRATION_STEPS": [300, 600],
            "COMPONENT_UNIT_SCALE": [2, 3],
            "WIDTH_MULT": [1.0, 1.5, 2.0, 2.5],
            "SKEW_MULT": [0.0, 0.1, 0.25],
            "PASSIVE_LOT_SIZE": [1],
            "MAX_BASKET_LOTS": [2, 3],
            "RESIDUAL_HEDGE_THRESHOLD": [999],
            "HEDGE_ORDER_SIZE": [2],
        }
    elif preset == "focused":
        grid = {
            "CALIBRATION_STEPS": [250, 300, 450, 600, 900],
            "COMPONENT_UNIT_SCALE": [1, 2, 3],
            "WIDTH_MULT": [0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0],
            "SKEW_MULT": [0.0, 0.05, 0.1, 0.25, 0.5],
            "PASSIVE_LOT_SIZE": [1],
            "MAX_BASKET_LOTS": [1, 2, 3],
            "RESIDUAL_HEDGE_THRESHOLD": [4, 999],
            "HEDGE_ORDER_SIZE": [2],
        }
    elif preset == "wide":
        grid = {
            "CALIBRATION_STEPS": [150, 250, 300, 450, 600, 900, 1200],
            "COMPONENT_UNIT_SCALE": [1, 2, 3, 4],
            "WIDTH_MULT": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0],
            "SKEW_MULT": [0.0, 0.05, 0.1, 0.25, 0.5, 0.8],
            "PASSIVE_LOT_SIZE": [1],
            "MAX_BASKET_LOTS": [1, 2, 3],
            "RESIDUAL_HEDGE_THRESHOLD": [3, 4, 6, 999],
            "HEDGE_ORDER_SIZE": [1, 2, 4],
        }
    elif preset == "taker":
        grid = {
            "CALIBRATION_STEPS": [250, 300, 450, 600],
            "COMPONENT_UNIT_SCALE": [2, 3],
            "WIDTH_MULT": [1.0],
            "SKEW_MULT": [0.0, 0.25],
            "PASSIVE_LOT_SIZE": [1],
            "MAX_BASKET_LOTS": [1, 3],
            "RESIDUAL_HEDGE_THRESHOLD": [4],
            "HEDGE_ORDER_SIZE": [2],
            "EWM_SPAN": [100, 200, 300],
            "EWM_WARMUP": [20],
            "TIGHT_MEDIAN_SPREAD": [8.0, 10.0],
            "TAKER_EDGE": [30.0, 40.0, 50.0, 60.0, 80.0, 9999.0],
            "TAKER_SIZE": [1, 2],
            "TAKER_REQUIRES_TIGHT_SPREAD": [True],
        }
    else:
        raise ValueError("preset must be quick, focused, wide, or taker")

    keys = list(grid)
    combos: List[Dict[str, Any]] = []
    for values in itertools.product(*(grid[key] for key in keys)):
        combo = dict(zip(keys, values))
        combo["LOOKBACK"] = int(combo["CALIBRATION_STEPS"])
        combo["FLATTEN_ORDER_SIZE"] = 10
        combo.setdefault("EWM_SPAN", 300)
        combo.setdefault("EWM_WARMUP", 20)
        combo.setdefault("TIGHT_MEDIAN_SPREAD", 10.0)
        combo.setdefault("TAKER_EDGE", 9999.0)
        combo.setdefault("TAKER_SIZE", 1)
        combo.setdefault("TAKER_REQUIRES_TIGHT_SPREAD", True)
        if combo["HEDGE_ORDER_SIZE"] > combo["FLATTEN_ORDER_SIZE"]:
            continue
        if combo["EWM_WARMUP"] > combo["EWM_SPAN"]:
            continue
        combos.append(combo)
    return combos


def fmt_value(value: Any) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def short_variant_name(params: Dict[str, Any]) -> str:
    fields = {
        "cal": params["CALIBRATION_STEPS"],
        "scale": params["COMPONENT_UNIT_SCALE"],
        "w": params["WIDTH_MULT"],
        "skew": params["SKEW_MULT"],
        "lots": params["MAX_BASKET_LOTS"],
        "hedge": params["RESIDUAL_HEDGE_THRESHOLD"],
        "ewm": params.get("EWM_SPAN", 300),
        "warm": params.get("EWM_WARMUP", 20),
        "tight": params.get("TIGHT_MEDIAN_SPREAD", 10.0),
        "take": params.get("TAKER_EDGE", 9999.0),
        "size": params.get("TAKER_SIZE", 1),
    }
    return "_".join(f"{key}{fmt_value(value)}" for key, value in fields.items())


def build_variant_trader(params: Dict[str, Any]):
    attrs = dict(params)
    attrs["__module__"] = BaseTrader.__module__
    return type(f"SnackpackPc1BasketMm_{short_variant_name(params)}", (BaseTrader,), attrs)


def dataset_day(prices_path: Path) -> int:
    return int(prices_path.stem.rsplit("_day_", 1)[-1])


def robust_score(day_equities: Sequence[float]) -> float:
    if not day_equities:
        return float("nan")
    stats = pd.Series(day_equities, dtype=float)
    return float(stats.mean() - 0.5 * stats.std(ddof=0) + 0.5 * stats.min())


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
    test_days: Sequence[int],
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

    train_set = {int(day) for day in train_days}
    test_set = {int(day) for day in test_days}
    add_split_metrics(
        row,
        "train",
        [equity for day, equity in sorted(day_to_equity.items()) if int(day) in train_set],
    )
    add_split_metrics(
        row,
        "test",
        [equity for day, equity in sorted(day_to_equity.items()) if int(day) in test_set],
    )
    return row


def init_worker(
    dataset_payload: Sequence[Tuple[int, str, str]],
    train_days: Sequence[int],
    test_days: Sequence[int],
) -> None:
    global _WORKER_DATASETS, _WORKER_TRAIN_DAYS, _WORKER_TEST_DAYS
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
    _WORKER_TEST_DAYS = tuple(int(day) for day in test_days)


def run_combo_worker(params: Dict[str, Any]) -> Dict[str, Any]:
    if not _WORKER_DATASETS:
        raise RuntimeError("Worker datasets are not initialized.")
    return run_combo(
        params,
        _WORKER_DATASETS,
        train_days=_WORKER_TRAIN_DAYS,
        test_days=_WORKER_TEST_DAYS,
    )


def run_sweep(
    *,
    preset: str,
    limit: int | None,
    sample: int | None,
    seed: int,
    out_path: Path,
    progress_every: int,
    workers: int,
    chunksize: int,
    sort_by: str,
    train_days: Sequence[int],
    test_days: Sequence[int],
    save_top_curves: int,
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

    print("SNACKPACK PC1 basket market-making bot sweep")
    print(f"  preset   = {preset}")
    print(f"  combos   = {len(combos)}")
    print(f"  datasets = {len(dataset_payload)}")
    print(f"  train    = {','.join(str(day) for day in train_days)}")
    print(f"  test     = {','.join(str(day) for day in test_days)}")
    print(f"  workers  = {workers}")
    print(f"  chunksize= {chunksize}")
    print(f"  sort_by  = {sort_by}")
    if sample is not None:
        print(f"  sample   = {sample} (seed={seed})")
    print(f"  output   = {out_path}", flush=True)

    rows: List[Dict[str, Any]] = []
    if workers == 1:
        init_worker(dataset_payload, train_days, test_days)
        for idx, params in enumerate(combos, start=1):
            row = run_combo(
                params,
                _WORKER_DATASETS,
                train_days=_WORKER_TRAIN_DAYS,
                test_days=_WORKER_TEST_DAYS,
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
            initargs=(dataset_payload, train_days, test_days),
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
        "test_total_equity",
        "test_min_day_equity",
        "test_robust_score",
        "test_positive_days",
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
    if save_top_curves > 0:
        curve_results = results.drop_duplicates(
            subset=["train_total_equity", "test_total_equity", "total_fills"]
        )
        save_equity_curves(
            curve_results.head(int(save_top_curves)),
            dataset_payload,
            out_path=out_path.with_name(out_path.stem + "_top_curves.csv.gz"),
        )
    return results


def save_equity_curves(
    top_results: pd.DataFrame,
    dataset_payload: Sequence[Tuple[int, str, str]],
    *,
    out_path: Path,
) -> None:
    datasets = [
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
    ]
    rows: List[pd.DataFrame] = []
    for row in top_results.to_dict("records"):
        params = {key: row[key] for key in PARAMETER_ORDER if key in row}
        TraderClass = build_variant_trader(params)
        for round_no, prices_path, trades_path, prepared_dataset in datasets:
            summary, equity_df, _ = run_backtest_single_dataset(
                prices_path=prices_path,
                trades_path=trades_path,
                TraderClass=TraderClass,
                round_no=round_no,
                prepared_dataset=prepared_dataset,
                collect_equity=True,
                collect_fills=False,
            )
            day = dataset_day(prices_path)
            curve = equity_df[["timestamp", "fills_this_tick", "total_equity"]].copy()
            curve["variant"] = row["variant"]
            curve["day"] = int(day)
            curve["day_final_equity"] = float(summary["final_total_equity"])
            rows.append(curve)
    if not rows:
        return
    curves = pd.concat(rows, ignore_index=True)
    min_day = int(curves["day"].min())
    curves["plot_time"] = (curves["day"].astype(int) - min_day) * 1_000_000 + curves["timestamp"].astype(int)
    curves.to_csv(out_path, index=False, compression="gzip")
    print(f"  top curves = {out_path}", flush=True)


def print_progress(completed: int, total: int, row: Dict[str, Any]) -> None:
    print(
        f"[{completed:05d}/{total:05d}] "
        f"train={row['train_total_equity']:9.2f} "
        f"test={row['test_total_equity']:9.2f} "
        f"fills={row['total_fills']:4d} "
        f"variant={row['variant']}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep Round 5 SNACKPACK PC1 basket market-making bot parameters.")
    parser.add_argument("--preset", choices=["quick", "focused", "wide", "taker"], default="focused")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of combos; 0 means no cap.")
    parser.add_argument("--sample", type=int, default=0, help="Randomly sample N combos from the grid; 0 means no sampling.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--workers", "--jobs", dest="workers", type=int, default=0)
    parser.add_argument("--chunksize", type=int, default=1)
    parser.add_argument("--save-top-curves", type=int, default=5)
    parser.add_argument(
        "--sort-by",
        choices=[
            "train_robust_score",
            "train_total_equity",
            "train_min_day_equity",
            "test_total_equity",
            "robust_score",
            "total_final_equity",
            "min_day_equity",
        ],
        default="train_robust_score",
    )
    parser.add_argument("--train-days", type=int, nargs="*", default=[2, 3])
    parser.add_argument("--test-days", type=int, nargs="*", default=[4])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    workers = int(args.workers) if int(args.workers) > 0 else min(8, os.cpu_count() or 1)
    results = run_sweep(
        preset=args.preset,
        limit=args.limit or None,
        sample=args.sample or None,
        seed=args.seed,
        out_path=args.out,
        progress_every=args.progress_every,
        workers=workers,
        chunksize=args.chunksize,
        sort_by=args.sort_by,
        train_days=args.train_days,
        test_days=args.test_days,
        save_top_curves=args.save_top_curves,
    )
    print(f"\nWrote: {args.out}")
    print("\nTop results:")
    print(results.head(args.top).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
