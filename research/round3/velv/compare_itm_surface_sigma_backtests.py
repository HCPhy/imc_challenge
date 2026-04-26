#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
BACKTEST_SCRIPT = ROOT / "scripts" / "run_backtest.py"
ROUND3_DATA_DIR = ROOT / "data" / "rounds" / "ROUND_3"
OUT_DIR = ROOT / "outputs" / "velv_surface_sigma_compare"

SCENARIOS = (
    {
        "name": "vev4000_tick_day1",
        "base_bot": "rounds/round_3/velv_4000_tick_mm.py",
        "day": 1,
        "tte_days": 7.0,
    },
    {
        "name": "vev4500_accum_day0",
        "base_bot": "rounds/round_3/velv_4500_accumulation.py",
        "day": 0,
        "tte_days": 8.0,
    },
    {
        "name": "vev4500_accum_day1",
        "base_bot": "rounds/round_3/velv_4500_accumulation.py",
        "day": 1,
        "tte_days": 7.0,
    },
)

SIGMA_SOURCES = ("raw", "core_surface_quad")


def render_wrapper(wrapper_path: Path, base_module: str, tte_days: float, sigma_source: str) -> None:
    root_path = ROOT.as_posix()
    round_dir = (ROOT / "rounds" / "round_3").as_posix()
    source = f"""from pathlib import Path
import sys

ROOT = Path({root_path!r})
ROUND_DIR = Path({round_dir!r})
for candidate in (ROOT, ROUND_DIR):
    candidate_str = str(candidate)
    if candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

from {base_module} import Trader as BaseTrader


class Trader(BaseTrader):
    ITM_BS_TTE_DAYS = {tte_days!r}
    ITM_BS_SIGMA_SOURCE = {sigma_source!r}
"""
    wrapper_path.write_text(source, encoding="utf-8")


def run_one(scenario: dict, sigma_source: str) -> dict:
    base_bot_path = Path(str(scenario["base_bot"]))
    base_module = base_bot_path.stem
    day = int(scenario["day"])
    tte_days = float(scenario["tte_days"])

    with tempfile.TemporaryDirectory(prefix="velv_surface_sigma_compare_", dir="/tmp") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        wrapper_path = tmp_dir / f"{scenario['name']}_{sigma_source}.py"
        render_wrapper(wrapper_path, base_module=base_module, tte_days=tte_days, sigma_source=sigma_source)

        out_dir = OUT_DIR / f"{scenario['name']}_{sigma_source}"
        cmd = [
            sys.executable,
            str(BACKTEST_SCRIPT),
            "--bot",
            str(wrapper_path),
            "--round",
            "3",
            "--prices",
            str(ROUND3_DATA_DIR / f"prices_round_3_day_{day}.csv"),
            "--trades",
            str(ROUND3_DATA_DIR / f"trades_round_3_day_{day}.csv"),
            "--out",
            str(out_dir),
        ]
        subprocess.run(cmd, cwd=str(ROOT), check=True, capture_output=True, text=True)

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    return {
        "scenario": str(scenario["name"]),
        "day": day,
        "sigma_source": sigma_source,
        "total_equity": float(summary["final_total_equity"]),
        "num_fills": int(summary["num_fills"]),
        "final_position_vev4000": int(summary["final_positions"].get("VEV_4000", 0)),
        "final_position_vev4500": int(summary["final_positions"].get("VEV_4500", 0)),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for scenario in SCENARIOS:
        for sigma_source in SIGMA_SOURCES:
            rows.append(run_one(scenario, sigma_source))

    results = pd.DataFrame(rows)
    pivot = results.pivot(index=["scenario", "day"], columns="sigma_source", values="total_equity").reset_index()
    if "core_surface_quad" in pivot.columns and "raw" in pivot.columns:
        pivot["surface_minus_raw"] = pivot["core_surface_quad"] - pivot["raw"]

    results.to_csv(OUT_DIR / "results_long.csv", index=False)
    pivot.to_csv(OUT_DIR / "results_pivot.csv", index=False)

    print(results.to_string(index=False))
    print()
    print(pivot.to_string(index=False))
    print()
    print(f"Wrote: {OUT_DIR / 'results_long.csv'}")
    print(f"Wrote: {OUT_DIR / 'results_pivot.csv'}")


if __name__ == "__main__":
    main()
