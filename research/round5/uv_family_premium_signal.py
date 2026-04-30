#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


UV_PRODUCTS = (
    "UV_VISOR_YELLOW",
    "UV_VISOR_AMBER",
    "UV_VISOR_ORANGE",
    "UV_VISOR_RED",
    "UV_VISOR_MAGENTA",
)

TRAIN_DAYS = (2, 3)
VALIDATION_DAYS = (4,)
HORIZONS = (1, 5, 10, 50, 100, 500, 1000)


@dataclass(frozen=True)
class SignalParams:
    name: str
    entry_z: float
    exit_z: float
    target_position: int
    scale_mult: float
    flatten_at_end: bool


PARAMS = (
    SignalParams(
        name="train23_baseline",
        entry_z=2.0,
        exit_z=0.25,
        target_position=10,
        scale_mult=1.0,
        flatten_at_end=False,
    ),
    SignalParams(
        name="train23_tuned",
        entry_z=1.7,
        exit_z=0.0,
        target_position=10,
        scale_mult=1.15,
        flatten_at_end=True,
    ),
)


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "data" / "rounds").exists() and (parent / "research").exists():
            return parent
    raise RuntimeError("Could not locate repository root.")


def parse_int(raw: str) -> int | None:
    if raw is None or raw == "":
        return None
    try:
        return int(float(raw))
    except ValueError:
        return None


def load_uv_rows(root: Path, days: Iterable[int]) -> list[dict]:
    rows: list[dict] = []
    for day in days:
        path = root / "data" / "rounds" / "ROUND_5" / f"prices_round_5_day_{day}.csv"
        by_timestamp: dict[int, dict[str, dict]] = {}
        with path.open() as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                product = row.get("product", "")
                if product not in UV_PRODUCTS:
                    continue

                bid = parse_int(row.get("bid_price_1", ""))
                ask = parse_int(row.get("ask_price_1", ""))
                bid_volume = parse_int(row.get("bid_volume_1", "")) or 0
                ask_volume = parse_int(row.get("ask_volume_1", "")) or 0
                timestamp = parse_int(row.get("timestamp", ""))
                if timestamp is None or bid is None or ask is None:
                    continue
                if bid_volume <= 0 or ask_volume <= 0:
                    continue

                by_timestamp.setdefault(timestamp, {})[product] = {
                    "day": day,
                    "timestamp": timestamp,
                    "product": product,
                    "best_bid": bid,
                    "best_ask": ask,
                    "bid_volume": bid_volume,
                    "ask_volume": ask_volume,
                    "mid": 0.5 * (bid + ask),
                    "spread": ask - bid,
                }

        for timestamp in sorted(by_timestamp):
            snapshot = by_timestamp[timestamp]
            if len(snapshot) != len(UV_PRODUCTS):
                continue
            mids = {product: snapshot[product]["mid"] for product in UV_PRODUCTS}
            for product in UV_PRODUCTS:
                record = dict(snapshot[product])
                family_mid = sum(mids[other] for other in UV_PRODUCTS if other != product) / 4.0
                record["family_mid"] = family_mid
                record["premium"] = record["mid"] - family_mid
                rows.append(record)
    return rows


def train_premium_stats(rows: list[dict]) -> tuple[dict[str, float], dict[str, float]]:
    centers: dict[str, float] = {}
    scales: dict[str, float] = {}
    for product in UV_PRODUCTS:
        values = [
            float(row["premium"])
            for row in rows
            if row["product"] == product and int(row["day"]) in TRAIN_DAYS
        ]
        if len(values) < 2:
            raise ValueError(f"Not enough training rows for {product}")
        center = sum(values) / len(values)
        variance = sum((value - center) ** 2 for value in values) / (len(values) - 1)
        centers[product] = center
        scales[product] = math.sqrt(variance)
    return centers, scales


def annotate_z(rows: list[dict], centers: dict[str, float], scales: dict[str, float]) -> None:
    for row in rows:
        product = row["product"]
        row["premium_center_train23"] = centers[product]
        row["premium_scale_train23"] = scales[product]
        row["premium_z"] = (float(row["premium"]) - centers[product]) / scales[product]


def add_forward_mids(rows: list[dict], horizons: Iterable[int]) -> None:
    by_product_day: dict[tuple[int, str], list[dict]] = {}
    for row in rows:
        by_product_day.setdefault((int(row["day"]), row["product"]), []).append(row)
    for group in by_product_day.values():
        group.sort(key=lambda row: int(row["timestamp"]))
        for idx, row in enumerate(group):
            for horizon in horizons:
                future_idx = idx + int(horizon)
                row[f"future_mid_{horizon}"] = (
                    float(group[future_idx]["mid"]) if future_idx < len(group) else None
                )


def split_name(day: int) -> str:
    if day in TRAIN_DAYS:
        return "train"
    if day in VALIDATION_DAYS:
        return "validation"
    return "other"


def entry_markout_summary(rows: list[dict], params: SignalParams) -> list[dict]:
    out: list[dict] = []
    for horizon in HORIZONS:
        groups: dict[tuple[str, str, str], list[float]] = {}
        counts: dict[tuple[str, str, str], int] = {}
        for row in rows:
            z = float(row["premium_z"]) / params.scale_mult
            if z >= params.entry_z:
                side = "short_rich"
                future_mid = row.get(f"future_mid_{horizon}")
                if future_mid is None:
                    continue
                markout = float(row["best_bid"]) - float(future_mid)
            elif z <= -params.entry_z:
                side = "long_cheap"
                future_mid = row.get(f"future_mid_{horizon}")
                if future_mid is None:
                    continue
                markout = float(future_mid) - float(row["best_ask"])
            else:
                continue

            key = (split_name(int(row["day"])), row["product"], side)
            groups.setdefault(key, []).append(markout)
            counts[key] = counts.get(key, 0) + 1

        for key, values in sorted(groups.items()):
            split, product, side = key
            mean = sum(values) / len(values)
            sorted_values = sorted(values)
            median = sorted_values[len(sorted_values) // 2]
            out.append(
                {
                    "params": params.name,
                    "split": split,
                    "product": product,
                    "side": side,
                    "horizon": horizon,
                    "events": len(values),
                    "mean_cross_markout": mean,
                    "median_cross_markout": median,
                    "sum_cross_markout": sum(values),
                    "positive_rate": sum(value > 0 for value in values) / len(values),
                }
            )
    return out


def stateful_strategy_summary(rows: list[dict], params: SignalParams) -> list[dict]:
    by_day_timestamp: dict[tuple[int, int], dict[str, dict]] = {}
    for row in rows:
        by_day_timestamp.setdefault((int(row["day"]), int(row["timestamp"])), {})[row["product"]] = row

    out: list[dict] = []
    for day in sorted({int(row["day"]) for row in rows}):
        position = {product: 0 for product in UV_PRODUCTS}
        cash = {product: 0.0 for product in UV_PRODUCTS}
        fills = 0
        last_mid = {product: 0.0 for product in UV_PRODUCTS}

        for timestamp in sorted(ts for d, ts in by_day_timestamp if d == day):
            snapshot = by_day_timestamp[(day, timestamp)]
            if len(snapshot) != len(UV_PRODUCTS):
                continue
            for product in UV_PRODUCTS:
                last_mid[product] = float(snapshot[product]["mid"])

            if params.flatten_at_end and timestamp >= 999_900:
                for product in UV_PRODUCTS:
                    current = position[product]
                    if current > 0:
                        qty = min(current, 10, int(snapshot[product]["bid_volume"]))
                        if qty > 0:
                            position[product] -= qty
                            cash[product] += qty * float(snapshot[product]["best_bid"])
                            fills += 1
                    elif current < 0:
                        qty = min(-current, 10, int(snapshot[product]["ask_volume"]))
                        if qty > 0:
                            position[product] += qty
                            cash[product] -= qty * float(snapshot[product]["best_ask"])
                            fills += 1
                continue

            targets: dict[str, int] = {}
            for product in UV_PRODUCTS:
                row = snapshot[product]
                z = float(row["premium_z"]) / params.scale_mult
                current = position[product]
                target = current
                if z >= params.entry_z:
                    target = -params.target_position
                elif z <= -params.entry_z:
                    target = params.target_position
                elif current > 0 and z >= -params.exit_z:
                    target = 0
                elif current < 0 and z <= params.exit_z:
                    target = 0
                targets[product] = max(-10, min(10, int(target)))

            for product, target in targets.items():
                row = snapshot[product]
                current = position[product]
                delta = target - current
                if delta > 0:
                    qty = min(delta, int(row["ask_volume"]), 10 - current)
                    if qty > 0:
                        position[product] += qty
                        cash[product] -= qty * float(row["best_ask"])
                        fills += 1
                elif delta < 0:
                    qty = min(-delta, int(row["bid_volume"]), 10 + current)
                    if qty > 0:
                        position[product] -= qty
                        cash[product] += qty * float(row["best_bid"])
                        fills += 1

        equity_by_product = {
            product: cash[product] + position[product] * last_mid[product]
            for product in UV_PRODUCTS
        }
        out.append(
            {
                "params": params.name,
                "split": split_name(day),
                "day": day,
                "fills": fills,
                "total_equity": sum(equity_by_product.values()),
                **{f"position_{product}": position[product] for product in UV_PRODUCTS},
                **{f"equity_{product}": equity_by_product[product] for product in UV_PRODUCTS},
            }
        )
    return out


def z_distribution(rows: list[dict], params: SignalParams) -> list[dict]:
    out: list[dict] = []
    for split in ("train", "validation"):
        for product in UV_PRODUCTS:
            values = [
                float(row["premium_z"]) / params.scale_mult
                for row in rows
                if row["product"] == product and split_name(int(row["day"])) == split
            ]
            if not values:
                continue
            ordered = sorted(values)
            out.append(
                {
                    "params": params.name,
                    "split": split,
                    "product": product,
                    "n": len(values),
                    "mean_z": sum(values) / len(values),
                    "min_z": ordered[0],
                    "p01_z": ordered[int(0.01 * (len(ordered) - 1))],
                    "p05_z": ordered[int(0.05 * (len(ordered) - 1))],
                    "p50_z": ordered[int(0.50 * (len(ordered) - 1))],
                    "p95_z": ordered[int(0.95 * (len(ordered) - 1))],
                    "p99_z": ordered[int(0.99 * (len(ordered) - 1))],
                    "max_z": ordered[-1],
                    "entry_rows": sum(abs(value) >= params.entry_z for value in values),
                }
            )
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    path: Path,
    *,
    centers: dict[str, float],
    scales: dict[str, float],
    strategy_rows: list[dict],
    entry_rows: list[dict],
) -> None:
    tuned = [row for row in strategy_rows if row["params"] == "train23_tuned"]
    baseline = [row for row in strategy_rows if row["params"] == "train23_baseline"]

    def total(rows: list[dict], split: str | None = None) -> float:
        selected = rows if split is None else [row for row in rows if row["split"] == split]
        return sum(float(row["total_equity"]) for row in selected)

    h100 = [
        row for row in entry_rows
        if row["params"] == "train23_tuned" and int(row["horizon"]) == 100
    ]
    train_h100 = [row for row in h100 if row["split"] == "train"]
    val_h100 = [row for row in h100 if row["split"] == "validation"]

    lines = [
        "# UV Family Premium Signal Test",
        "",
        "## Signal",
        "",
        "For each UV visor, compute a leave-one-out family premium:",
        "",
        "```text",
        "family_mid_i = average(mid_j for the other four UV visors)",
        "premium_i = mid_i - family_mid_i",
        "z_i = (premium_i - train_center_i) / train_scale_i",
        "```",
        "",
        "High positive `z_i` means that visor is rich versus the family, so the strategy sells it.",
        "High negative `z_i` means that visor is cheap versus the family, so the strategy buys it.",
        "",
        "Centers and scales are fit on days 2 and 3 only; day 4 is holdout validation.",
        "",
        "## Train-Fit Constants",
        "",
        "| Product | Center | Scale |",
        "|---|---:|---:|",
    ]
    for product in UV_PRODUCTS:
        lines.append(f"| {product} | {centers[product]:.6f} | {scales[product]:.6f} |")

    lines.extend(
        [
            "",
            "## Stateful Strategy Check",
            "",
            "| Params | Train PnL | Validation PnL | Total PnL | Fills |",
            "|---|---:|---:|---:|---:|",
            (
                f"| train23_baseline | {total(baseline, 'train'):.1f} | "
                f"{total(baseline, 'validation'):.1f} | {total(baseline):.1f} | "
                f"{sum(int(row['fills']) for row in baseline)} |"
            ),
            (
                f"| train23_tuned | {total(tuned, 'train'):.1f} | "
                f"{total(tuned, 'validation'):.1f} | {total(tuned):.1f} | "
                f"{sum(int(row['fills']) for row in tuned)} |"
            ),
            "",
            "## Cross-Markout Sanity",
            "",
            "The entry-event test crosses at the visible BBO when `|z|` exceeds the entry threshold,",
            "then marks the trade against future mids. Positive mean means the rich/cheap direction",
            "was right after paying the spread.",
            "",
            "Tuned params, horizon 100:",
            "",
            "| Split | Events | Mean Cross Markout | Positive Rate |",
            "|---|---:|---:|---:|",
        ]
    )

    for split, rows in (("train", train_h100), ("validation", val_h100)):
        events = sum(int(row["events"]) for row in rows)
        weighted_mean = (
            sum(float(row["mean_cross_markout"]) * int(row["events"]) for row in rows) / events
            if events else float("nan")
        )
        weighted_pos = (
            sum(float(row["positive_rate"]) * int(row["events"]) for row in rows) / events
            if events else float("nan")
        )
        lines.append(f"| {split} | {events} | {weighted_mean:.3f} | {weighted_pos:.3f} |")

    lines.extend(
        [
            "",
            "Generated files:",
            "",
            "- `uv_family_premium_signal_strategy_summary.csv`",
            "- `uv_family_premium_signal_entry_markouts.csv`",
            "- `uv_family_premium_signal_z_distribution.csv`",
            "- `uv_family_premium_signal_metadata.json`",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Research test for the UV family-premium signal.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to research/round5/cache/uv_family_premium_signal.",
    )
    parser.add_argument("--heartbeat", type=int, default=1, help="Print progress every N phases.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = find_repo_root()
    out_dir = args.out_dir or root / "research" / "round5" / "cache" / "uv_family_premium_signal"
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    def beat(message: str) -> None:
        print(f"[heartbeat] {message} | elapsed={time.time() - start:.1f}s", flush=True)

    beat("loading UV rows")
    rows = load_uv_rows(root, days=(*TRAIN_DAYS, *VALIDATION_DAYS))
    beat(f"loaded {len(rows):,} product rows")

    centers, scales = train_premium_stats(rows)
    annotate_z(rows, centers, scales)
    beat("computed train-only z scores")

    add_forward_mids(rows, HORIZONS)
    beat("added forward mids")

    all_strategy_rows: list[dict] = []
    all_entry_rows: list[dict] = []
    all_z_rows: list[dict] = []
    for params in PARAMS:
        beat(f"testing {params.name}")
        all_strategy_rows.extend(stateful_strategy_summary(rows, params))
        all_entry_rows.extend(entry_markout_summary(rows, params))
        all_z_rows.extend(z_distribution(rows, params))

    write_csv(out_dir / "uv_family_premium_signal_strategy_summary.csv", all_strategy_rows)
    write_csv(out_dir / "uv_family_premium_signal_entry_markouts.csv", all_entry_rows)
    write_csv(out_dir / "uv_family_premium_signal_z_distribution.csv", all_z_rows)
    metadata = {
        "train_days": TRAIN_DAYS,
        "validation_days": VALIDATION_DAYS,
        "horizons": HORIZONS,
        "centers": centers,
        "scales": scales,
        "params": [params.__dict__ for params in PARAMS],
    }
    (out_dir / "uv_family_premium_signal_metadata.json").write_text(json.dumps(metadata, indent=2))
    write_report(
        out_dir / "uv_family_premium_signal_report.md",
        centers=centers,
        scales=scales,
        strategy_rows=all_strategy_rows,
        entry_rows=all_entry_rows,
    )

    beat(f"wrote outputs to {out_dir}")
    print("\nStateful summary:")
    for row in all_strategy_rows:
        print(
            f"{row['params']} day={row['day']} split={row['split']} "
            f"pnl={float(row['total_equity']):.1f} fills={row['fills']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
