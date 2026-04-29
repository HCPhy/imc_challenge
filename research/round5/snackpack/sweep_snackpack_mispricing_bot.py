#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any, Dict, List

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
from rounds.round_5.archive.bot_pca_residual import Trader as BaseTrader  # noqa: E402


DEFAULT_OUT = ROOT / "research" / "round5" / "snackpack" / "cache" / "snackpack_mispricing_bot_sweep.csv"
BACKTEST_PRODUCTS = BaseTrader.SNACKPACK_PRODUCTS


def parameter_grid(preset: str) -> List[Dict[str, Any]]:
    if preset == "quick":
        grid = {
            "ENTRY_Z": [2.0, 2.5, 3.0],
            "EXIT_Z": [0.5, 0.75, 1.0],
            "TARGET_SCALE": [1.5, 2.0, 2.5],
            "REBALANCE_INTERVAL": [50, 100],
            "FIT_INTERVAL": [50],
            "LOOKBACK": [600],
            "MIN_PERIODS": [300],
        }
    elif preset == "refine":
        grid = {
            "ENTRY_Z": [2.5, 2.75, 3.0],
            "EXIT_Z": [1.0, 1.25],
            "TARGET_SCALE": [2.0, 2.5, 3.0],
            "REBALANCE_INTERVAL": [100, 150],
            "FIT_INTERVAL": [50],
            "LOOKBACK": [600],
            "MIN_PERIODS": [300],
        }
    elif preset == "focused":
        grid = {
            "ENTRY_Z": [2.25, 2.5, 2.75, 3.0],
            "EXIT_Z": [0.5, 0.75, 1.0],
            "TARGET_SCALE": [1.5, 2.0, 2.5],
            "REBALANCE_INTERVAL": [75, 100, 150],
            "FIT_INTERVAL": [50, 100],
            "LOOKBACK": [500, 600, 800],
            "MIN_PERIODS": [300],
        }
    else:
        raise ValueError("preset must be quick, refine, or focused")

    keys = list(grid)
    combos = []
    for values in itertools.product(*(grid[key] for key in keys)):
        combo = dict(zip(keys, values))
        if combo["EXIT_Z"] >= combo["ENTRY_Z"]:
            continue
        if combo["MIN_PERIODS"] > combo["LOOKBACK"]:
            continue
        combos.append(combo)
    return combos


def build_variant_trader(params: Dict[str, Any]):
    class_name = "SnackpackMispricing_" + "_".join(f"{key}{value}" for key, value in sorted(params.items()))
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
        print(
            f"[{idx:03d}/{len(combos):03d}] total={row['total_final_equity']:8.2f} "
            f"fills={row['total_fills']:3d} params={params}"
        )

    results = pd.DataFrame(rows).sort_values("total_final_equity", ascending=False).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep Round 5 snack-pack PCA mispricing bot parameters.")
    parser.add_argument("--preset", choices=["quick", "refine", "focused"], default="quick")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of combos; 0 means no cap.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top", type=int, default=15)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results = run_sweep(
        preset=args.preset,
        limit=args.limit or None,
        out_path=args.out,
    )
    print(f"\nWrote: {args.out}")
    print("\nTop results:")
    print(results.head(args.top).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
