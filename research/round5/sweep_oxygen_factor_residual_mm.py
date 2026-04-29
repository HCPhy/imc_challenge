#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtester.backtester import (  # noqa: E402
    find_round_datasets,
    prepare_backtest_dataset,
    run_backtest_single_dataset,
)
from rounds.round_5.archive.oxygen_factor_residual_mm import Trader as BaseTrader  # noqa: E402


OXYGEN_PRODUCTS = BaseTrader.OXYGEN_PRODUCTS
DEFAULT_OUT = ROOT / "research" / "round5" / "cache" / "oxygen_factor_residual_mm_sweep.csv"


def parameter_grid(preset: str) -> List[Dict[str, Any]]:
    if preset == "quick":
        grid = {
            "CALIBRATION_STEPS": [300, 600],
            "LOOKBACK": [600, 900],
            "RESIDUAL_ENTRY_Z": [0.75, 1.25, 1.75],
            "TARGET_SCALE": [2.0, 4.0],
            "PASSIVE_EDGE": [2.0, 6.0, 9999.0],
            "ACTIVE_EDGE": [30.0, 80.0, 150.0, 9999.0],
            "REBALANCE_THRESHOLD": [999],
        }
    elif preset == "focused":
        grid = {
            "CALIBRATION_STEPS": [250, 300, 450, 600, 900],
            "LOOKBACK": [300, 600, 900, 1200],
            "RESIDUAL_ENTRY_Z": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
            "TARGET_SCALE": [1.5, 2.0, 3.0, 4.0, 6.0],
            "PASSIVE_EDGE": [1.0, 2.0, 4.0, 8.0, 9999.0],
            "ACTIVE_EDGE": [20.0, 40.0, 80.0, 120.0, 200.0, 9999.0],
            "REBALANCE_THRESHOLD": [999],
        }
    else:
        raise ValueError("preset must be quick or focused")

    keys = list(grid)
    combos: List[Dict[str, Any]] = []
    for values in itertools.product(*(grid[key] for key in keys)):
        params = dict(zip(keys, values))
        params["REFIT_INTERVAL"] = 50
        params["ACTIVE_ORDER_SIZE"] = 2
        params["PASSIVE_ORDER_SIZE"] = 1
        params["REBALANCE_ORDER_SIZE"] = 2
        if int(params["LOOKBACK"]) < int(params["CALIBRATION_STEPS"]):
            continue
        combos.append(params)
    return combos


def fmt_value(value: Any) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def variant_name(params: Dict[str, Any]) -> str:
    fields = {
        "cal": params["CALIBRATION_STEPS"],
        "lb": params["LOOKBACK"],
        "z": params["RESIDUAL_ENTRY_Z"],
        "scale": params["TARGET_SCALE"],
        "pe": params["PASSIVE_EDGE"],
        "ae": params["ACTIVE_EDGE"],
    }
    return "_".join(f"{key}{fmt_value(value)}" for key, value in fields.items())


def build_variant_trader(params: Dict[str, Any]):
    attrs = dict(params)
    attrs["__module__"] = BaseTrader.__module__
    return type(f"OxygenFactorResidualMm_{variant_name(params)}", (BaseTrader,), attrs)


def dataset_day(path: Path) -> int:
    return int(path.stem.rsplit("_day_", 1)[-1])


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
    row: Dict[str, Any] = {"variant": variant_name(params), **params}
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
        day = dataset_day(prices_path)
        dataset_key = prices_path.stem.replace("prices_", "")
        equity = float(summary["final_total_equity"])
        fills = int(summary["num_fills"])
        row[f"equity_{dataset_key}"] = equity
        row[f"fills_{dataset_key}"] = fills
        day_equities.append(equity)
        day_to_equity[day] = equity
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
        [equity for day, equity in sorted(day_to_equity.items()) if day in train_set],
    )
    add_split_metrics(
        row,
        "test",
        [equity for day, equity in sorted(day_to_equity.items()) if day in test_set],
    )
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep Oxygen PC1-residual market-making parameters.")
    parser.add_argument("--preset", choices=["quick", "focused"], default="quick")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--train-days", default="2,3")
    parser.add_argument("--test-days", default="4")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of variants.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    train_days = tuple(int(value) for value in args.train_days.split(",") if value.strip())
    test_days = tuple(int(value) for value in args.test_days.split(",") if value.strip())
    datasets = [
        (
            round_no,
            prices_path,
            trades_path,
            prepare_backtest_dataset(
                prices_path,
                trades_path,
                use_cache=True,
                product_filter=OXYGEN_PRODUCTS,
            ),
        )
        for round_no, prices_path, trades_path in find_round_datasets(ROOT / "data" / "rounds", [5])
    ]

    combos = parameter_grid(args.preset)
    if args.limit > 0:
        combos = combos[: int(args.limit)]

    rows = []
    for i, params in enumerate(combos, start=1):
        row = run_combo(params, datasets, train_days=train_days, test_days=test_days)
        rows.append(row)
        if i % 25 == 0 or i == len(combos):
            current = pd.DataFrame(rows).sort_values("robust_score", ascending=False)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            current.to_csv(args.out, index=False)
            best = current.iloc[0]
            print(
                f"{i}/{len(combos)} best robust={best['robust_score']:.1f} "
                f"total={best['total_final_equity']:.1f} variant={best['variant']}",
                flush=True,
            )

    result = pd.DataFrame(rows).sort_values("robust_score", ascending=False).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f"wrote: {args.out}")
    print(result.head(20).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
