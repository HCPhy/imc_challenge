#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtester.backtester import BacktestError
from backtester.first_ticks import discover_latest_bot, run_first_ticks_for_bot, write_report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a quick historical smoke backtest on the first N timestamps and print submitted orders."
    )
    parser.add_argument("--bot", default="", help="Optional path to rounds/round_X/bot.py")
    parser.add_argument("--max-timestamps", type=int, default=500, help="How many timestamps to replay")
    parser.add_argument(
        "--all-datasets",
        action="store_true",
        help="Run every dataset for the bot's round instead of just the first dataset",
    )
    parser.add_argument("--report", default="", help="Optional JSON report path")
    args = parser.parse_args()

    bot_path = Path(args.bot) if args.bot else discover_latest_bot()
    dataset_limit = None if args.all_datasets else 1

    print(f"Bot: {bot_path}")
    print(f"Max timestamps: {args.max_timestamps}")
    print(f"Datasets: {'all' if dataset_limit is None else 'first matching dataset'}")
    print("")

    report = run_first_ticks_for_bot(
        bot_path=bot_path,
        max_timestamps=args.max_timestamps,
        dataset_limit=dataset_limit,
        print_orders=True,
    )

    print("")
    for dataset in report["datasets"]:
        print(
            f"{dataset['dataset_name']}: ticks={dataset['ticks_run']}, "
            f"order_events={dataset['num_order_events']}, fills={dataset['num_fills']}, "
            f"final_equity={dataset['final_total_equity']:.2f}"
        )
        print(f"final_positions={dataset['final_positions']}")
        if dataset["stdout_line_count"] > 0:
            print(f"captured_bot_stdout={dataset['stdout_line_count']} lines")
        if dataset["stderr_line_count"] > 0:
            print(f"captured_bot_stderr={dataset['stderr_line_count']} lines")

    if args.report:
        write_report(Path(args.report), report)
        print(f"\nWrote report: {args.report}")

    if report["failures"]:
        print("\nSmoke check failures:")
        for failure in report["failures"]:
            print(f"- {failure}")
        return 1

    print("\nQuick first-ticks run passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BacktestError as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
