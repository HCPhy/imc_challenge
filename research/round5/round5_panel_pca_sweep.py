#!/usr/bin/env python3
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from concurrent.futures import as_completed
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ROUND5_BOTS = ROOT / "rounds" / "round_5"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROUND5_BOTS) not in sys.path:
    sys.path.insert(0, str(ROUND5_BOTS))

from backtester.backtester import find_round_datasets, prepare_backtest_dataset, run_backtest_single_dataset
from oxygen_shakes import Trader as SimpleEwmTrader
from construction_panels_pca import Trader as PcaTrader


PANEL_PRODUCTS = ("PANEL_1X2", "PANEL_2X2", "PANEL_1X4", "PANEL_2X4", "PANEL_4X4")
_PREPARED: list[tuple[int, Any, Path, Path]] = []


class OldTrader(SimpleEwmTrader):
    PRODUCTS = PANEL_PRODUCTS
    EWM_SPAN = 50
    EWM_WARMUP = 20
    TAKER_EDGE = 80.0
    TAKER_SIZE = 5


def init_worker() -> None:
    global _PREPARED
    datasets = find_round_datasets(ROOT / "data" / "rounds", [5])
    _PREPARED = [
        (
            round_no,
            prepare_backtest_dataset(prices, trades, product_filter=PANEL_PRODUCTS),
            prices,
            trades,
        )
        for round_no, prices, trades in datasets
    ]


def eval_config(config: dict[str, Any]) -> dict[str, Any]:
    if config["kind"] == "old":
        trader_class = OldTrader
    else:
        attrs = {
            "PCA_FILTER_EWM": bool(config.get("filter", False)),
            "PCA_FILTER_GAP_TOLERANCE": int(config.get("tol") or 0),
            "PCA_RESIDUAL_ORDERS": bool(config.get("direct", False)),
            "PCA_ORDER_SIZE": int(config.get("order") or 1),
            "PCA_MIN_TARGET_GAP": int(config.get("gap") or 2),
            "RESIDUAL_ENTRY_Z": float(config["entry"]),
            "RESIDUAL_TARGET_SCALE": float(config["scale"]),
            "RESIDUAL_DEVIATION_LIMIT": float(config["limit"]),
        }
        trader_class = type("PanelPcaSweepTrader", (PcaTrader,), attrs)

    row = dict(config)
    total = 0.0
    fills = 0
    for round_no, dataset, prices, trades in _PREPARED:
        summary, _, _ = run_backtest_single_dataset(
            prices_path=prices,
            trades_path=trades,
            TraderClass=trader_class,
            round_no=round_no,
            prepared_dataset=dataset,
            collect_equity=False,
            collect_fills=False,
        )
        day = int(prices.stem.rsplit("_", 1)[-1])
        equity = float(summary["final_total_equity"])
        day_fills = int(summary["num_fills"])
        row[f"d{day}"] = equity
        row[f"f{day}"] = day_fills
        total += equity
        fills += day_fills

    row["total"] = total
    row["fills"] = fills
    return row


def build_configs() -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = [
        {
            "kind": "old",
            "filter": False,
            "direct": False,
            "entry": None,
            "scale": None,
            "limit": None,
            "tol": None,
            "gap": None,
            "order": None,
        }
    ]

    for entry in (0.75, 1.0, 1.25, 1.5, 2.0):
        for scale in (1.0, 2.0, 3.0):
            for limit in (2.0, 4.0, 6.0, 8.0):
                configs.append(
                    {
                        "kind": "guard",
                        "filter": False,
                        "direct": False,
                        "entry": entry,
                        "scale": scale,
                        "limit": limit,
                        "tol": None,
                        "gap": None,
                        "order": None,
                    }
                )

    for entry in (1.5, 2.0, 2.5):
        for scale in (1.0, 2.0):
            for tol in (2, 4, 8):
                configs.append(
                    {
                        "kind": "filter",
                        "filter": True,
                        "direct": False,
                        "entry": entry,
                        "scale": scale,
                        "limit": 9999.0,
                        "tol": tol,
                        "gap": None,
                        "order": None,
                    }
                )

    for entry in (3.0, 3.5):
        for scale in (1.0, 2.0):
            for gap in (6, 8, 10):
                configs.append(
                    {
                        "kind": "rare_direct",
                        "filter": False,
                        "direct": True,
                        "entry": entry,
                        "scale": scale,
                        "limit": 9999.0,
                        "tol": None,
                        "gap": gap,
                        "order": 1,
                    }
                )

    return configs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, min(6, mp.cpu_count() - 1)))
    parser.add_argument(
        "--out",
        default=str(ROOT / "research" / "round5" / "cache" / "construction_panel_pca_guard_sweep.csv"),
    )
    args = parser.parse_args()

    configs = build_configs()
    ctx = mp.get_context("fork")
    started_at = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers)), mp_context=ctx, initializer=init_worker) as executor:
        futures = [executor.submit(eval_config, config) for config in configs]
        total_configs = len(futures)
        for completed, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            if completed == 1 or completed == total_configs or completed % 10 == 0:
                elapsed = time.monotonic() - started_at
                best = max(rows, key=lambda item: float(item["total"]))
                print(
                    f"[heartbeat] {completed}/{total_configs} configs "
                    f"in {elapsed:.1f}s; best={best['kind']} total={float(best['total']):.1f}",
                    flush=True,
                )

    result = pd.DataFrame(rows).sort_values("total", ascending=False).reset_index(drop=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    print(result.head(30).round(2).to_string(index=False))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
