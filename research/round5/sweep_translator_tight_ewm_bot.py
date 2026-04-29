#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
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
from rounds.round_5.translator_tight_ewm import Trader as BaseTrader  # noqa: E402


DEFAULT_OUT = ROOT / "research" / "round5" / "cache" / "translator_tight_ewm_actual_backtester_sweep.csv"
BACKTEST_PRODUCTS = BaseTrader.TRANSLATOR_PRODUCTS


def parse_int_list(raw: str) -> list[int]:
    return [int(part) for part in raw.split(",") if part]


def parameter_grid(args: argparse.Namespace) -> list[Dict[str, Any]]:
    combos = []
    for span, edge, size, hold, tight in itertools.product(
        args.spans,
        args.edges,
        args.sizes,
        args.holds,
        args.tight_spreads,
    ):
        combos.append(
            {
                "EWM_SPAN": int(span),
                "TAKER_EDGE": float(edge),
                "TAKER_SIZE": int(size),
                "HOLD_TICKS": int(hold),
                "TIGHT_SPREAD": int(tight),
            }
        )
    return combos


def build_variant(params: Dict[str, Any]):
    short = "_".join(
        [
            f"span{params['EWM_SPAN']}",
            f"edge{int(params['TAKER_EDGE'])}",
            f"size{params['TAKER_SIZE']}",
            f"hold{params['HOLD_TICKS']}",
            f"tight{params['TIGHT_SPREAD']}",
        ]
    )
    return type(
        f"TranslatorTightEwm_{short}",
        (BaseTrader,),
        {**params, "__module__": BaseTrader.__module__},
    )


def dataset_day(path: Path) -> int:
    return int(path.stem.rsplit("_day_", 1)[-1])


def add_scores(row: Dict[str, Any], days: Sequence[int]) -> None:
    day_values = [float(row[f"day{day}"]) for day in days if f"day{day}" in row]
    row["total"] = float(sum(day_values))
    row["min_day"] = float(min(day_values)) if day_values else float("nan")
    row["positive_days"] = int(sum(value > 0 for value in day_values))
    row["train23"] = float(row.get("day2", 0.0) + row.get("day3", 0.0))


def add_split_scores(row: Dict[str, Any], prefix: str, days: Sequence[int]) -> None:
    values = [float(row[f"day{day}"]) for day in days if f"day{day}" in row]
    row[f"{prefix}_total"] = float(sum(values)) if values else float("nan")
    row[f"{prefix}_min"] = float(min(values)) if values else float("nan")
    row[f"{prefix}_positive_days"] = int(sum(value > 0 for value in values))


def run_sweep(args: argparse.Namespace) -> pd.DataFrame:
    datasets = []
    for round_no, prices_path, trades_path in find_round_datasets(ROOT / "data" / "rounds", [5]):
        prepared = prepare_backtest_dataset(
            prices_path,
            trades_path,
            use_cache=True,
            product_filter=BACKTEST_PRODUCTS,
        )
        datasets.append((dataset_day(prices_path), round_no, prices_path, trades_path, prepared))
    if not datasets:
        raise RuntimeError("No Round 5 datasets found.")

    combos = parameter_grid(args)
    if args.limit:
        combos = combos[: int(args.limit)]
    rows = []
    print(f"Translator tight-EWM sweep: combos={len(combos)} datasets={len(datasets)} out={args.out}", flush=True)

    for idx, params in enumerate(combos, start=1):
        TraderClass = build_variant(params)
        row: Dict[str, Any] = {
            "span": int(params["EWM_SPAN"]),
            "edge": float(params["TAKER_EDGE"]),
            "size": int(params["TAKER_SIZE"]),
            "hold": int(params["HOLD_TICKS"]),
            "tight": int(params["TIGHT_SPREAD"]),
        }
        total_fills = 0
        for day, round_no, prices_path, trades_path, prepared in datasets:
            summary, _, _ = run_backtest_single_dataset(
                prices_path=prices_path,
                trades_path=trades_path,
                TraderClass=TraderClass,
                round_no=round_no,
                prepared_dataset=prepared,
                collect_equity=False,
                collect_fills=False,
            )
            row[f"day{day}"] = float(summary["final_total_equity"])
            total_fills += int(summary["num_fills"])
        row["fills"] = int(total_fills)
        add_scores(row, sorted(day for day, *_ in datasets))
        add_split_scores(row, "train", args.train_days)
        add_split_scores(row, "validation", args.validation_days)
        rows.append(row)

        if args.progress_every and (idx == 1 or idx == len(combos) or idx % int(args.progress_every) == 0):
            print(
                f"[{idx:04d}/{len(combos):04d}] "
                f"total={row['total']:9.1f} min_day={row['min_day']:8.1f} "
                f"fills={row['fills']:4d} params={row}",
                flush=True,
            )

    results = pd.DataFrame(rows).sort_values(args.sort_by, ascending=False).reset_index(drop=True)
    leading_columns = [
        "span",
        "edge",
        "size",
        "hold",
        "tight",
        "train_total",
        "train_min",
        "train_positive_days",
        "validation_total",
        "validation_min",
        "validation_positive_days",
        "total",
        "min_day",
        "positive_days",
        "fills",
    ]
    day_columns = sorted(column for column in results.columns if column.startswith("day"))
    remaining_columns = [
        column
        for column in results.columns
        if column not in set(leading_columns + day_columns)
    ]
    results = results[[column for column in leading_columns if column in results.columns] + day_columns + remaining_columns]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep Round 5 Instant Translator tight-spread EWM taker bot.")
    parser.add_argument("--spans", type=parse_int_list, default=parse_int_list("100,200,300"))
    parser.add_argument("--edges", type=parse_int_list, default=parse_int_list("40,60,80,100,120"))
    parser.add_argument("--sizes", type=parse_int_list, default=parse_int_list("1,2,5"))
    parser.add_argument("--holds", type=parse_int_list, default=parse_int_list("250,500,1000"))
    parser.add_argument("--tight-spreads", type=parse_int_list, default=parse_int_list("5,6"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=40)
    parser.add_argument(
        "--sort-by",
        choices=[
            "total",
            "min_day",
            "train23",
            "train_total",
            "train_min",
            "validation_total",
            "validation_min",
        ],
        default="train_min",
    )
    parser.add_argument("--train-days", type=int, nargs="*", default=[2, 3])
    parser.add_argument("--validation-days", type=int, nargs="*", default=[4])
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results = run_sweep(args)
    print(f"\nWrote: {args.out}")
    print("\nTop results:")
    print(results.head(int(args.top)).round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
