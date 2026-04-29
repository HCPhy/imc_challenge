#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BEST_MOVES_DIR = ROOT / "rounds" / "round_5" / "best_moves"
SCHEMAS_ROOT = ROOT / "schemas"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(BEST_MOVES_DIR) not in sys.path:
    sys.path.insert(0, str(BEST_MOVES_DIR))
if str(SCHEMAS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCHEMAS_ROOT))

from backtester.backtester import (  # noqa: E402
    find_round_datasets,
    prepare_backtest_dataset,
    run_backtest_single_dataset,
)
from GalaxySounds import Trader as BaseTrader  # noqa: E402


BACKTEST_PRODUCTS = BaseTrader.PRODUCTS
DEFAULT_OUT = ROOT / "research" / "round5" / "cache" / "galaxy_pca_uv_style_sweep.csv"


def parse_int_list(raw: str) -> list[int]:
    return [int(part) for part in raw.split(",") if part]


def parse_float_list(raw: str) -> list[float]:
    return [float(part) for part in raw.split(",") if part]


def dataset_day(path: Path) -> int:
    return int(path.stem.rsplit("_day_", 1)[-1])


def fmt_value(value: Any) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def parameter_grid(args: argparse.Namespace) -> list[Dict[str, Any]]:
    combos: list[Dict[str, Any]] = []
    for entry_z, target_scale, order_size, max_spread, thin_max, thin_edge, thin_size in itertools.product(
        args.entry_z,
        args.target_scale,
        args.order_size,
        args.max_spread,
        args.thin_max,
        args.thin_edge,
        args.thin_size,
    ):
        combos.append(
            {
                "PC_ENTRY_Z": float(entry_z),
                "PC_TARGET_SCALE": float(target_scale),
                "PC_ORDER_SIZE": int(order_size),
                "PC_MAX_SPREAD": int(max_spread),
                "THIN_SPREAD_BUY": int(thin_max) >= 0,
                "THIN_SPREAD_MAX": abs(int(thin_max)),
                "THIN_CHEAP_ASK_EDGE": float(thin_edge),
                "THIN_BUY_SIZE": int(thin_size),
                "CALIBRATION_STEPS": int(args.calibration_steps),
                "LOOKBACK": int(args.lookback),
                "REFIT_INTERVAL": int(args.refit_interval),
                "DAY_END_TIMESTAMP": int(args.day_end_timestamp),
            }
        )
    return combos


def variant_name(params: Dict[str, Any]) -> str:
    fields = {
        "z": params["PC_ENTRY_Z"],
        "scale": params["PC_TARGET_SCALE"],
        "pcsz": params["PC_ORDER_SIZE"],
        "pcspr": params["PC_MAX_SPREAD"],
        "thin": params["THIN_SPREAD_MAX"] if params["THIN_SPREAD_BUY"] else "off",
        "tedge": params["THIN_CHEAP_ASK_EDGE"],
        "tsz": params["THIN_BUY_SIZE"],
        "cal": params["CALIBRATION_STEPS"],
        "lb": params["LOOKBACK"],
    }
    return "_".join(f"{key}{fmt_value(value)}" for key, value in fields.items())


def build_variant(params: Dict[str, Any]):
    return type(
        f"GalaxyPcaUvStyle_{variant_name(params)}",
        (BaseTrader,),
        {**params, "__module__": BaseTrader.__module__},
    )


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
    print(f"Galaxy PCA UV-style sweep: combos={len(combos)} datasets={len(datasets)} out={args.out}", flush=True)

    for idx, params in enumerate(combos, start=1):
        TraderClass = build_variant(params)
        row: Dict[str, Any] = {
            "variant": variant_name(params),
            "entry_z": float(params["PC_ENTRY_Z"]),
            "target_scale": float(params["PC_TARGET_SCALE"]),
            "order_size": int(params["PC_ORDER_SIZE"]),
            "max_spread": int(params["PC_MAX_SPREAD"]),
            "thin_enabled": bool(params["THIN_SPREAD_BUY"]),
            "thin_max": int(params["THIN_SPREAD_MAX"]),
            "thin_edge": float(params["THIN_CHEAP_ASK_EDGE"]),
            "thin_size": int(params["THIN_BUY_SIZE"]),
            "calibration_steps": int(params["CALIBRATION_STEPS"]),
            "lookback": int(params["LOOKBACK"]),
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

        day_values = [float(row[f"day{day}"]) for day, *_ in datasets]
        row["total"] = float(sum(day_values))
        row["min_day"] = float(min(day_values))
        row["positive_days"] = int(sum(value > 0 for value in day_values))
        row["fills"] = int(total_fills)
        add_split_scores(row, "train", args.train_days)
        add_split_scores(row, "validation", args.validation_days)
        rows.append(row)

        if args.progress_every and (idx == 1 or idx == len(combos) or idx % int(args.progress_every) == 0):
            print(
                f"[{idx:04d}/{len(combos):04d}] "
                f"total={row['total']:9.1f} train={row['train_total']:9.1f} "
                f"val={row['validation_total']:9.1f} fills={row['fills']:4d} "
                f"variant={row['variant']}",
                flush=True,
            )

    results = pd.DataFrame(rows).sort_values(args.sort_by, ascending=False).reset_index(drop=True)
    leading = [
        "variant",
        "entry_z",
        "target_scale",
        "order_size",
        "max_spread",
        "thin_enabled",
        "thin_max",
        "thin_edge",
        "thin_size",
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
    remaining = [column for column in results.columns if column not in set(leading + day_columns)]
    results = results[[column for column in leading if column in results.columns] + day_columns + remaining]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep Galaxy Sounds with the UV-style PC1 passive market maker.")
    parser.add_argument("--entry-z", type=parse_float_list, default=parse_float_list("0.75,1.0,1.15,1.35"))
    parser.add_argument("--target-scale", type=parse_float_list, default=parse_float_list("2.0,3.0,4.0"))
    parser.add_argument("--order-size", type=parse_int_list, default=parse_int_list("1,2"))
    parser.add_argument("--max-spread", type=parse_int_list, default=parse_int_list("16,22"))
    parser.add_argument(
        "--thin-max",
        type=parse_int_list,
        default=parse_int_list("-9,8,9,10"),
        help="Thin-spread max values. Use negative values to disable thin-spread overlay.",
    )
    parser.add_argument("--thin-edge", type=parse_float_list, default=parse_float_list("0.0,5.0"))
    parser.add_argument("--thin-size", type=parse_int_list, default=parse_int_list("1,2"))
    parser.add_argument("--calibration-steps", type=int, default=400)
    parser.add_argument("--lookback", type=int, default=800)
    parser.add_argument("--refit-interval", type=int, default=50)
    parser.add_argument("--day-end-timestamp", type=int, default=999900)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=48)
    parser.add_argument(
        "--sort-by",
        choices=["total", "min_day", "train_total", "train_min", "validation_total", "validation_min"],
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
