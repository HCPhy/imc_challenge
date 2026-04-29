#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any, Dict, List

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
from rounds.round_5.bot_ewm_spread import Trader as BaseTrader  # noqa: E402


DEFAULT_OUT = ROOT / "research" / "round5" / "cache" / "snackpack_ewm_spread_bot_sweep.csv"
BACKTEST_PRODUCTS = BaseTrader.SNACKPACK_PRODUCTS


def parameter_grid(preset: str) -> List[Dict[str, Any]]:
    if preset == "quick":
        grid = {
            "EWM_SPAN": [20, 50, 100, 200],
            "EWM_WARMUP": [20],
            "TIGHT_MEDIAN_SPREAD": [8.0, 9.0, 10.0],
            "ENTRY_EDGE": [2.0, 5.0, 10.0, 20.0, 40.0],
            "TAKE_PROFIT_EDGE": [0.0, 2.0, 5.0],
            "TARGET_POSITION": [1, 2, 5, 10],
            "MAX_HOLD_TICKS": [10, 50, 100, 250],
        }
    elif preset == "focused":
        grid = {
            "EWM_SPAN": [50, 100, 150, 200, 300],
            "EWM_WARMUP": [20, 50],
            "TIGHT_MEDIAN_SPREAD": [8.0, 9.0, 10.0],
            "ENTRY_EDGE": [10.0, 15.0, 20.0, 30.0, 40.0, 60.0],
            "TAKE_PROFIT_EDGE": [0.0, 2.0, 5.0, 10.0],
            "TARGET_POSITION": [1, 2, 3, 5],
            "MAX_HOLD_TICKS": [10, 25, 50, 100, 250],
        }
    else:
        raise ValueError("preset must be quick or focused")

    keys = list(grid)
    combos = []
    for values in itertools.product(*(grid[key] for key in keys)):
        combo = dict(zip(keys, values))
        combo["MAX_ORDER_SIZE"] = combo["TARGET_POSITION"]
        if combo["EWM_WARMUP"] > combo["EWM_SPAN"]:
            continue
        combos.append(combo)
    return combos


def build_variant_trader(params: Dict[str, Any]):
    class_name = "SnackpackEwmSpread_" + "_".join(
        f"{key}{str(value).replace('.', 'p')}" for key, value in sorted(params.items())
    )
    return type(class_name, (BaseTrader,), params)


def run_combo(params: Dict[str, Any], datasets) -> Dict[str, Any]:
    TraderClass = build_variant_trader(params)
    row: Dict[str, Any] = dict(params)
    total_equity = 0.0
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
        total_equity += equity
        total_fills += fills

    row["total_final_equity"] = total_equity
    row["total_fills"] = total_fills
    return row


def run_sweep(
    *,
    preset: str,
    limit: int | None,
    out_path: Path,
    progress_every: int,
) -> pd.DataFrame:
    datasets = [
        (
            round_no,
            prices_path,
            trades_path,
            prepare_backtest_dataset(
                prices_path,
                trades_path,
                product_filter=BACKTEST_PRODUCTS,
            ),
        )
        for round_no, prices_path, trades_path in find_round_datasets(ROOT / "data" / "rounds", [5])
    ]

    combos = parameter_grid(preset)
    if limit is not None:
        combos = combos[:limit]

    rows = []
    for idx, params in enumerate(combos, start=1):
        row = run_combo(params, datasets)
        rows.append(row)
        if progress_every and (idx == 1 or idx == len(combos) or idx % int(progress_every) == 0):
            print(
                f"[{idx:04d}/{len(combos):04d}] total={row['total_final_equity']:9.2f} "
                f"fills={row['total_fills']:4d} params={params}"
            )

    results = pd.DataFrame(rows).sort_values("total_final_equity", ascending=False).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep Round 5 SNACKPACK EWM + tight-spread bot parameters.")
    parser.add_argument("--preset", choices=["quick", "focused"], default="quick")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of combos; 0 means no cap.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results = run_sweep(
        preset=args.preset,
        limit=args.limit or None,
        out_path=args.out,
        progress_every=args.progress_every,
    )
    print(f"\nWrote: {args.out}")
    print("\nTop results:")
    print(results.head(args.top).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
