#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtester.backtester import BacktestError
from util.first_ticks_smoke import discover_round_bots, run_first_ticks_for_bot, write_report


def main() -> int:
    parser = argparse.ArgumentParser(description="CI smoke check using the first N historical timestamps")
    parser.add_argument("--max-timestamps", type=int, default=100, help="How many timestamps to replay")
    parser.add_argument("--report", default="", help="Optional JSON report path")
    args = parser.parse_args()

    bots = discover_round_bots()
    if not bots:
        raise BacktestError("No rounds/round_X/bot.py files were found.")

    reports = []
    failures = []

    for bot_path in bots:
        report = run_first_ticks_for_bot(
            bot_path=bot_path,
            max_timestamps=args.max_timestamps,
            dataset_limit=None,
            print_orders=False,
        )
        reports.append(report)

        total_datasets = len(report["datasets"])
        total_fills = sum(dataset["num_fills"] for dataset in report["datasets"])
        total_order_events = sum(dataset["num_order_events"] for dataset in report["datasets"])
        total_stdout_lines = sum(dataset["stdout_line_count"] for dataset in report["datasets"])

        if report["failures"]:
            failures.extend(f"{report['bot_file']}: {failure}" for failure in report["failures"])
            print(f"[fail] {report['bot_file']}: {'; '.join(report['failures'])}")
        else:
            print(
                f"[pass] {report['bot_file']}: datasets={total_datasets}, "
                f"order_events={total_order_events}, fills={total_fills}, "
                f"captured_stdout={total_stdout_lines}"
            )

    final_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "max_timestamps": args.max_timestamps,
        "success": not failures,
        "bot_reports": reports,
    }

    if args.report:
        write_report(Path(args.report), final_report)
        print(f"[info] report: wrote {args.report}")

    if failures:
        print("\nFirst-100-ticks CI smoke checks failed.")
        for failure in failures:
            print(f" - {failure}")
        return 1

    print("\nFirst-100-ticks CI smoke checks passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BacktestError as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
