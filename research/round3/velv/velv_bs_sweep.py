#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtester.backtester import (  # noqa: E402
    load_trader_class,
    prepare_backtest_dataset,
    run_backtest_single_dataset,
)


DEFAULT_BOT = ROOT / "rounds" / "round_3" / "velv_black_scholes_mm.py"
DEFAULT_OUT = ROOT / "outputs" / "velv_bs_sweep" / "summary.csv"


@dataclass(frozen=True)
class Variant:
    name: str
    attrs: Dict[str, float | int]


_BASE_TRADER_CLASS = None
_PREPARED_DATASETS = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parallel sweep for VELV Black-Scholes strategy parameters.")
    parser.add_argument("--bot", type=Path, default=DEFAULT_BOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--max-variants", type=int, default=0, help="Optional quick-test cap on variants.")
    return parser.parse_args()


def build_variants() -> List[Variant]:
    variants: List[Variant] = []

    active_limits = [20, 40, 80, 120]
    sizes = [1, 3, 5, 8]
    long_edges = [2.2, 2.8, 3.2, 3.4, 3.6, 4.2, 5.0]
    short_edges = [2.4, 3.0, 3.6, 4.5, 5.5]
    single_edges = [3.0, 4.0, 5.0, 6.0]

    for active_limit in active_limits:
        for size in sizes:
            for edge in long_edges:
                variants.append(
                    Variant(
                        name=f"long5400_5500_a{active_limit}_s{size}_e{edge}",
                        attrs={
                            "ACTIVE_VOUCHER_LIMIT": active_limit,
                            "SPREAD_ORDER_SIZE": size,
                            "SINGLE_ORDER_SIZE": size,
                            "LONG_5400_5500_EDGE": edge,
                            "SHORT_5300_5400_EDGE": 999.0,
                            "LONG_5400_SINGLE_EDGE": 999.0,
                        },
                    )
                )

            for edge in short_edges:
                variants.append(
                    Variant(
                        name=f"short5300_5400_a{active_limit}_s{size}_e{edge}",
                        attrs={
                            "ACTIVE_VOUCHER_LIMIT": active_limit,
                            "SPREAD_ORDER_SIZE": size,
                            "SINGLE_ORDER_SIZE": size,
                            "LONG_5400_5500_EDGE": 999.0,
                            "SHORT_5300_5400_EDGE": edge,
                            "LONG_5400_SINGLE_EDGE": 999.0,
                        },
                    )
                )

            for edge in single_edges:
                variants.append(
                    Variant(
                        name=f"single5400_a{active_limit}_s{size}_e{edge}",
                        attrs={
                            "ACTIVE_VOUCHER_LIMIT": active_limit,
                            "SPREAD_ORDER_SIZE": size,
                            "SINGLE_ORDER_SIZE": size,
                            "LONG_5400_5500_EDGE": 999.0,
                            "SHORT_5300_5400_EDGE": 999.0,
                            "LONG_5400_SINGLE_EDGE": edge,
                        },
                    )
                )

    combos = [
        (20, 1, 3.4, 3.6, 999.0),
        (20, 1, 4.2, 4.5, 999.0),
        (40, 1, 3.4, 3.6, 999.0),
        (40, 3, 4.2, 4.5, 999.0),
        (20, 1, 999.0, 3.6, 5.0),
        (40, 1, 999.0, 4.5, 5.0),
        (20, 1, 4.2, 999.0, 5.0),
        (40, 1, 4.2, 999.0, 5.0),
    ]
    for active_limit, size, long_edge, short_edge, single_edge in combos:
        variants.append(
            Variant(
                name=f"combo_a{active_limit}_s{size}_l{long_edge}_sh{short_edge}_sg{single_edge}",
                attrs={
                    "ACTIVE_VOUCHER_LIMIT": active_limit,
                    "SPREAD_ORDER_SIZE": size,
                    "SINGLE_ORDER_SIZE": size,
                    "LONG_5400_5500_EDGE": long_edge,
                    "SHORT_5300_5400_EDGE": short_edge,
                    "LONG_5400_SINGLE_EDGE": single_edge,
                },
            )
        )

    return variants


def _dataset_paths() -> List[tuple[int, str, str]]:
    rows = []
    data_root = ROOT / "data" / "rounds" / "ROUND_3"
    for day in (0, 1, 2):
        rows.append(
            (
                day,
                str(data_root / f"prices_round_3_day_{day}.csv"),
                str(data_root / f"trades_round_3_day_{day}.csv"),
            )
        )
    return rows


def init_worker(bot_path_str: str) -> None:
    global _BASE_TRADER_CLASS, _PREPARED_DATASETS

    bot_path = Path(bot_path_str)
    _BASE_TRADER_CLASS = load_trader_class(bot_path)
    prepared_rows = []
    for day, prices_str, trades_str in _dataset_paths():
        prices_path = Path(prices_str)
        trades_path = Path(trades_str)
        prepared_rows.append(
            (
                day,
                prices_path,
                trades_path,
                prepare_backtest_dataset(prices_path, trades_path, use_cache=False),
            )
        )
    _PREPARED_DATASETS = tuple(prepared_rows)


def evaluate_variant(variant: Variant) -> Dict[str, float | int | str]:
    if _BASE_TRADER_CLASS is None or _PREPARED_DATASETS is None:
        raise RuntimeError("Worker was not initialized")

    base_class = _BASE_TRADER_CLASS
    trader_class = type(f"Trader_{variant.name}", (base_class,), dict(variant.attrs))

    row: Dict[str, float | int | str] = {"variant": variant.name, **variant.attrs}
    total_equity = 0.0
    total_fills = 0

    for day, prices_path, trades_path, prepared in _PREPARED_DATASETS:
        summary, _, _ = run_backtest_single_dataset(
            prices_path=prices_path,
            trades_path=trades_path,
            TraderClass=trader_class,
            round_no=3,
            prepared_dataset=prepared,
            use_dataset_cache=False,
            collect_equity=False,
            collect_fills=False,
        )
        equity = float(summary["final_total_equity"])
        fills = int(summary["num_fills"])
        row[f"day{day}_equity"] = equity
        row[f"day{day}_fills"] = fills
        total_equity += equity
        total_fills += fills

    row["total_equity"] = total_equity
    row["mean_equity"] = total_equity / 3.0
    row["min_day_equity"] = min(float(row[f"day{day}_equity"]) for day in (0, 1, 2))
    row["total_fills"] = total_fills
    return row


def run_parallel(bot_path: Path, variants: Iterable[Variant], workers: int) -> pd.DataFrame:
    variants = list(variants)
    worker_count = max(1, min(int(workers), len(variants)))
    context = mp.get_context("fork")

    rows = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=context,
        initializer=init_worker,
        initargs=(str(bot_path),),
    ) as executor:
        futures = [
            executor.submit(evaluate_variant, variant)
            for variant in variants
        ]
        for idx, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            if idx % 20 == 0 or idx == len(futures):
                best = max(rows, key=lambda r: float(r["total_equity"]))
                print(
                    f"[{idx:>3}/{len(futures)}] best={best['variant']} "
                    f"total={float(best['total_equity']):.2f}",
                    flush=True,
                )

    return pd.DataFrame(rows).sort_values(
        ["total_equity", "min_day_equity", "total_fills"],
        ascending=[False, False, True],
    )


def main() -> None:
    args = parse_args()
    variants = build_variants()
    if args.max_variants > 0:
        variants = variants[: int(args.max_variants)]
    print(f"Variants: {len(variants)}")
    print(f"Workers: {args.workers}")
    print(f"Bot: {args.bot}")

    started = time.perf_counter()
    results = run_parallel(args.bot, variants, args.workers)
    elapsed = time.perf_counter() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)

    print(f"\nWrote {args.out}")
    print(f"Elapsed: {elapsed:.2f}s ({elapsed / max(len(variants), 1):.3f}s/variant)")
    print("\nTop variants:")
    print(results.head(int(args.top)).to_string(index=False))


if __name__ == "__main__":
    main()
