#!/usr/bin/env python3
"""
Sweep PEP recycle aggressiveness under full and reduced market access.

This reuses the Round 2 synthetic market-access generator, but evaluates many
PEP parameter variants against the same generated books. The "full" view is a
100% latent book. The "reduced" view defaults to 75% of that latent book.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtester.backtester import (  # noqa: E402
    PreparedBacktestDataset,
    load_trader_class,
    prepare_backtest_dataset,
    run_backtest_single_dataset,
)
from research.round2.market_access_synth import (  # noqa: E402
    DayPair,
    available_days,
    generate_seed_dataset,
    parse_day_pairs_arg,
    prices_path,
    trades_path,
)


PEP_PRODUCT = "INTARIAN_PEPPER_ROOT"
ASH_PRODUCT = "ASH_COATED_OSMIUM"
DEFAULT_OUT_ROOT = ROOT / "outputs" / "pep_recycle_access_sweep"


@dataclass(frozen=True)
class Variant:
    name: str
    overrides: dict[str, float | int]


DEFAULT_VARIANTS = (
    Variant("baseline", {}),
    Variant("conservative_edge6_5", {"PEP_RECYCLE_SELL_EDGE": 6.5}),
    Variant("lower_edge5_5", {"PEP_RECYCLE_SELL_EDGE": 5.5}),
    Variant("lower_edge5_0", {"PEP_RECYCLE_SELL_EDGE": 5.0}),
    Variant("core60_cap20_edge6_0", {"PEP_MIN_CORE": 60, "PEP_RECYCLE_CAP": 20}),
    Variant("core50_cap30_edge6_0", {"PEP_MIN_CORE": 50, "PEP_RECYCLE_CAP": 30}),
    Variant("core40_cap40_edge6_0", {"PEP_MIN_CORE": 40, "PEP_RECYCLE_CAP": 40}),
    Variant(
        "core60_cap20_edge5_5",
        {"PEP_MIN_CORE": 60, "PEP_RECYCLE_CAP": 20, "PEP_RECYCLE_SELL_EDGE": 5.5},
    ),
    Variant(
        "core50_cap30_edge5_5",
        {"PEP_MIN_CORE": 50, "PEP_RECYCLE_CAP": 30, "PEP_RECYCLE_SELL_EDGE": 5.5},
    ),
)


def parse_variant(text: str) -> Variant:
    name, *parts = [part.strip() for part in text.split(",") if part.strip()]
    if not name:
        raise ValueError("Variant must start with a name")
    overrides: dict[str, float | int] = {}
    for part in parts:
        key, raw_value = part.split("=", 1)
        value = float(raw_value)
        overrides[key] = int(value) if value.is_integer() else value
    return Variant(name=name, overrides=overrides)


def default_day_pairs(data_root: Path, aux_round: int, main_round: int) -> list[DayPair]:
    pairs: list[DayPair] = []
    aux_days = set(available_days(data_root, aux_round))
    main_days = set(available_days(data_root, main_round))
    for day in sorted(aux_days & main_days):
        pairs.append(DayPair(day, day))
    return pairs


def require_same_day_pairs(pairs: Iterable[DayPair]) -> None:
    mismatched = [pair for pair in pairs if pair.aux_day != pair.main_day]
    if mismatched:
        text = ", ".join(f"{pair.aux_day}:{pair.main_day}" for pair in mismatched)
        raise ValueError(
            "PEP recycle access sweeps default to same-day synthesis only. "
            f"Remove mismatched day pair(s): {text}. "
            "Pass --allow-mismatched-days only for an explicit stress test."
        )


def require_pair_files(data_root: Path, aux_round: int, main_round: int, pairs: Iterable[DayPair]) -> None:
    missing = []
    for pair in pairs:
        for path in (
            prices_path(data_root, aux_round, pair.aux_day),
            trades_path(data_root, aux_round, pair.aux_day),
            prices_path(data_root, main_round, pair.main_day),
            trades_path(data_root, main_round, pair.main_day),
        ):
            if not path.exists():
                missing.append(path)
    if missing:
        text = "\n  ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing required data files:\n  {text}")


def make_variant_class(base_class, variant: Variant):
    attrs = dict(variant.overrides)
    attrs["__module__"] = base_class.__module__
    return type(f"Trader_{variant.name}", (base_class,), attrs)


def prepare_day_datasets(
    data_root: Path,
    round_id: int,
    days: Iterable[int],
) -> dict[int, PreparedBacktestDataset]:
    return {
        int(day): prepare_backtest_dataset(
            prices_path(data_root, round_id, int(day)),
            trades_path(data_root, round_id, int(day)),
            use_cache=False,
        )
        for day in days
    }


def max_recycled_after_full(equity_df: pd.DataFrame) -> int | None:
    col = f"position_{PEP_PRODUCT}"
    if col not in equity_df:
        return None
    if "timestamp" in equity_df:
        pre_exit = equity_df[pd.to_numeric(equity_df["timestamp"], errors="coerce") < 998_000]
    else:
        pre_exit = equity_df
    positions = pd.to_numeric(pre_exit[col], errors="coerce")
    reached = positions >= 80
    if not bool(reached.any()):
        return None
    start_label = reached[reached].index[0]
    after_full = positions.loc[start_label:]
    if after_full.empty:
        return None
    return int(max(0, 80 - int(after_full.min())))


def fill_stats(fills_df: pd.DataFrame, product: str) -> dict[str, int]:
    if fills_df.empty or "symbol" not in fills_df:
        return {
            f"{product}_fill_count": 0,
            f"{product}_buy_qty": 0,
            f"{product}_sell_qty": 0,
        }
    subset = fills_df[fills_df["symbol"] == product]
    if subset.empty:
        return {
            f"{product}_fill_count": 0,
            f"{product}_buy_qty": 0,
            f"{product}_sell_qty": 0,
        }
    qty = pd.to_numeric(subset["quantity"], errors="coerce").fillna(0).astype(int)
    buy_qty = int(qty[subset["side"] == "BUY"].sum())
    sell_qty = int(qty[subset["side"] == "SELL"].sum())
    return {
        f"{product}_fill_count": int(len(subset)),
        f"{product}_buy_qty": buy_qty,
        f"{product}_sell_qty": sell_qty,
    }


def backtest_variant_root(
    *,
    data_root: Path,
    base_class,
    round_id: int,
    days: Iterable[int],
    view: str,
    seed: int,
    variant: Variant,
    prepared_datasets: dict[int, PreparedBacktestDataset] | None = None,
) -> tuple[dict, list[dict]]:
    trader_class = make_variant_class(base_class, variant)
    day_rows = []
    total_equity = 0.0
    pep_equity = 0.0
    ash_equity = 0.0
    max_recycled_values = []
    pep_fills = pep_buy_qty = pep_sell_qty = 0

    for day in days:
        prepared_dataset = prepared_datasets.get(int(day)) if prepared_datasets is not None else None
        summary, equity_df, fills_df = run_backtest_single_dataset(
            prices_path=prices_path(data_root, round_id, day),
            trades_path=trades_path(data_root, round_id, day),
            TraderClass=trader_class,
            round_no=round_id,
            prepared_dataset=prepared_dataset,
        )
        final_row = equity_df.iloc[-1] if len(equity_df) else {}
        day_total = float(summary["final_total_equity"])
        day_pep = float(final_row.get(f"equity_{PEP_PRODUCT}", 0.0))
        day_ash = float(final_row.get(f"equity_{ASH_PRODUCT}", 0.0))
        day_max_recycled = max_recycled_after_full(equity_df)
        stats = fill_stats(fills_df, PEP_PRODUCT)

        total_equity += day_total
        pep_equity += day_pep
        ash_equity += day_ash
        if day_max_recycled is not None:
            max_recycled_values.append(day_max_recycled)
        pep_fills += stats[f"{PEP_PRODUCT}_fill_count"]
        pep_buy_qty += stats[f"{PEP_PRODUCT}_buy_qty"]
        pep_sell_qty += stats[f"{PEP_PRODUCT}_sell_qty"]

        day_rows.append(
            {
                "seed": seed,
                "view": view,
                "variant": variant.name,
                "day": int(day),
                "total_equity": day_total,
                "pep_equity": day_pep,
                "ash_equity": day_ash,
                "num_fills": int(summary["num_fills"]),
                "pep_fill_count": stats[f"{PEP_PRODUCT}_fill_count"],
                "pep_buy_qty": stats[f"{PEP_PRODUCT}_buy_qty"],
                "pep_sell_qty": stats[f"{PEP_PRODUCT}_sell_qty"],
                "pep_max_recycled_after_full": day_max_recycled,
                "final_positions": json.dumps(summary["final_positions"], sort_keys=True),
            }
        )

    result_row = {
        "seed": seed,
        "view": view,
        "variant": variant.name,
        "total_equity": total_equity,
        "pep_equity": pep_equity,
        "ash_equity": ash_equity,
        "pep_fill_count": pep_fills,
        "pep_buy_qty": pep_buy_qty,
        "pep_sell_qty": pep_sell_qty,
        "pep_max_recycled_after_full": max(max_recycled_values) if max_recycled_values else math.nan,
        "overrides": json.dumps(variant.overrides, sort_keys=True),
    }
    return result_row, day_rows


def run_reduced_seed(payload: dict) -> dict:
    seed = int(payload["seed"])
    pairs = [DayPair(int(aux_day), int(main_day)) for aux_day, main_day in payload["pairs"]]
    variants = [Variant(str(name), dict(overrides)) for name, overrides in payload["variants"]]
    main_days = [pair.main_day for pair in pairs]
    keep_generated = bool(payload["keep_generated"])

    if keep_generated:
        seed_root = Path(payload["generated_base"]) / f"seed_{seed:04d}"
        if seed_root.exists():
            shutil.rmtree(seed_root)
        seed_root.mkdir(parents=True, exist_ok=True)
        temp_ctx = None
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix=f"pep_access_seed_{seed:04d}_")
        seed_root = Path(temp_ctx.name) / f"seed_{seed:04d}"

    try:
        _, reduced_root, stats_rows = generate_seed_dataset(
            seed_root=seed_root,
            seed=seed,
            data_root=Path(payload["data_root"]),
            aux_round=int(payload["aux_round"]),
            main_round=int(payload["main_round"]),
            pairs=pairs,
            combine_mode=str(payload["combine_mode"]),
            observed_fraction=float(payload["observed_fraction"]),
            reduced_fraction=float(payload["reduced_fraction"]),
            align_aux_prices=str(payload["align_aux_prices"]),
            trades_source=str(payload["trades_source"]),
            views=("reduced",),
        )

        base_class = load_trader_class(Path(payload["bot"]))
        prepared_datasets = prepare_day_datasets(reduced_root, int(payload["main_round"]), main_days)
        result_rows = []
        day_rows = []
        for variant in variants:
            row, rows = backtest_variant_root(
                data_root=reduced_root,
                base_class=base_class,
                round_id=int(payload["main_round"]),
                days=main_days,
                view="reduced",
                seed=seed,
                variant=variant,
                prepared_datasets=prepared_datasets,
            )
            result_rows.append(row)
            day_rows.extend(rows)

        return {
            "result_rows": result_rows,
            "day_rows": day_rows,
            "synth_stats": stats_rows,
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def summarize_results(rows: list[dict], baseline_name: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    metric_cols = [
        "total_equity",
        "pep_equity",
        "ash_equity",
        "pep_fill_count",
        "pep_buy_qty",
        "pep_sell_qty",
        "pep_max_recycled_after_full",
    ]
    baseline = df[df["variant"] == baseline_name][["view", "seed", "total_equity", "pep_equity"]]
    baseline = baseline.rename(
        columns={
            "total_equity": "baseline_total_equity",
            "pep_equity": "baseline_pep_equity",
        }
    )
    paired = df.merge(baseline, on=["view", "seed"], how="left")
    paired["delta_vs_baseline"] = paired["total_equity"] - paired["baseline_total_equity"]
    paired["pep_delta_vs_baseline"] = paired["pep_equity"] - paired["baseline_pep_equity"]

    summary_rows = []
    for (view, variant), group in paired.groupby(["view", "variant"], sort=True):
        row = {
            "view": view,
            "variant": variant,
            "n": int(len(group)),
            "overrides": group["overrides"].iloc[0],
        }
        for col in metric_cols:
            values = pd.to_numeric(group[col], errors="coerce")
            row[f"{col}_mean"] = float(values.mean())
            row[f"{col}_median"] = float(values.median())
        deltas = pd.to_numeric(group["delta_vs_baseline"], errors="coerce")
        pep_deltas = pd.to_numeric(group["pep_delta_vs_baseline"], errors="coerce")
        row["delta_vs_baseline_mean"] = float(deltas.mean())
        row["delta_vs_baseline_median"] = float(deltas.median())
        row["delta_vs_baseline_p10"] = float(deltas.quantile(0.10))
        row["delta_vs_baseline_p90"] = float(deltas.quantile(0.90))
        row["win_rate_vs_baseline"] = float((deltas > 0).mean())
        row["pep_delta_vs_baseline_mean"] = float(pep_deltas.mean())
        row["pep_delta_vs_baseline_median"] = float(pep_deltas.median())
        summary_rows.append(row)

    return pd.DataFrame(summary_rows).sort_values(["view", "delta_vs_baseline_mean"], ascending=[True, False])


def summarize_access_values(result_df: pd.DataFrame, baseline_name: str) -> pd.DataFrame:
    full = result_df[result_df["view"] == "full"][
        ["variant", "total_equity", "pep_equity", "overrides"]
    ].rename(
        columns={
            "total_equity": "full_total_equity",
            "pep_equity": "full_pep_equity",
            "overrides": "full_overrides",
        }
    )
    reduced = result_df[result_df["view"] == "reduced"].merge(full, on="variant", how="left")
    if reduced.empty:
        return pd.DataFrame()

    reduced["access_value"] = reduced["full_total_equity"] - reduced["total_equity"]
    reduced["pep_access_value"] = reduced["full_pep_equity"] - reduced["pep_equity"]

    baseline = reduced[reduced["variant"] == baseline_name][["seed", "access_value"]].rename(
        columns={"access_value": "baseline_access_value"}
    )
    reduced = reduced.merge(baseline, on="seed", how="left")
    reduced["access_improvement_vs_baseline"] = (
        reduced["access_value"] - reduced["baseline_access_value"]
    )

    rows = []
    for variant, group in reduced.groupby("variant", sort=True):
        access = pd.to_numeric(group["access_value"], errors="coerce")
        improvement = pd.to_numeric(group["access_improvement_vs_baseline"], errors="coerce")
        row = {
            "variant": variant,
            "n": int(len(group)),
            "overrides": group["overrides"].iloc[0],
            "full_total_equity": float(group["full_total_equity"].iloc[0]),
            "reduced_total_equity_mean": float(group["total_equity"].mean()),
            "access_value_mean": float(access.mean()),
            "access_value_median": float(access.median()),
            "access_value_p10": float(access.quantile(0.10)),
            "access_value_p25": float(access.quantile(0.25)),
            "access_value_p75": float(access.quantile(0.75)),
            "access_value_p90": float(access.quantile(0.90)),
            "access_value_min": float(access.min()),
            "access_value_max": float(access.max()),
            "access_improvement_mean": float(improvement.mean()),
            "access_improvement_median": float(improvement.median()),
            # A bid at p10 is a roughly 90%-coverage break-even cap for this
            # synthetic distribution. Use lower fractions when you want a
            # margin of safety or only need to clear a plausible competitor median.
            "break_even_bid_p10": int(access.quantile(0.10)),
            "break_even_bid_median": int(access.median()),
            "suggested_bid_40pct_p10": int(0.40 * access.quantile(0.10)),
            "suggested_bid_50pct_p10": int(0.50 * access.quantile(0.10)),
            "suggested_bid_60pct_p10": int(0.60 * access.quantile(0.10)),
        }
        rows.append(row)

    return pd.DataFrame(rows).sort_values("access_value_mean", ascending=False).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep PEP recycle variants under 100% and reduced access.")
    parser.add_argument("--bot", type=Path, default=ROOT / "rounds" / "round_2" / "bot_r2_v1.py")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "rounds")
    parser.add_argument("--aux-round", type=int, default=1)
    parser.add_argument("--main-round", type=int, default=2)
    parser.add_argument("--day-pairs", default="", help="Comma-separated AUX:MAIN pairs. Default uses same-day overlap only.")
    parser.add_argument("--seeds", type=int, default=64)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--combine-mode", choices=["max", "mean", "scaled_sum", "balanced"], default="balanced")
    parser.add_argument("--observed-fraction", type=float, default=0.8)
    parser.add_argument("--reduced-fraction", type=float, default=0.75)
    parser.add_argument("--align-aux-prices", choices=["none", "auto", "always"], default="auto")
    parser.add_argument("--trades-source", choices=["main", "aux"], default="main")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--keep-generated", action="store_true")
    parser.add_argument(
        "--allow-mismatched-days",
        action="store_true",
        help="Allow AUX_DAY:MAIN_DAY pairs where the day numbers differ. Use only for stress tests.",
    )
    parser.add_argument(
        "--variant",
        action="append",
        help=(
            "Custom variant as name,CONST=value,CONST=value. "
            "If omitted, uses the built-in recycle-aggressiveness grid."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seeds <= 0:
        raise ValueError("--seeds must be positive")
    if not (0 < args.reduced_fraction <= 1):
        raise ValueError("--reduced-fraction must be in (0, 1]")
    if not (0 < args.observed_fraction <= 1):
        raise ValueError("--observed-fraction must be in (0, 1]")

    pairs = parse_day_pairs_arg(args.day_pairs) if args.day_pairs.strip() else default_day_pairs(
        args.data_root,
        args.aux_round,
        args.main_round,
    )
    if not pairs:
        raise ValueError("No day pairs found")
    if not args.allow_mismatched_days:
        require_same_day_pairs(pairs)
    require_pair_files(args.data_root, args.aux_round, args.main_round, pairs)

    variants = [parse_variant(text) for text in args.variant] if args.variant else list(DEFAULT_VARIANTS)
    if not any(variant.name == "baseline" for variant in variants):
        raise ValueError("Variant set must include a 'baseline' row for paired deltas")

    output_root = args.out
    if output_root is None:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_root = DEFAULT_OUT_ROOT / stamp
    output_root.mkdir(parents=True, exist_ok=True)

    config = {
        "bot": str(args.bot),
        "data_root": str(args.data_root),
        "aux_round": args.aux_round,
        "main_round": args.main_round,
        "day_pairs": [f"{pair.aux_day}:{pair.main_day}" for pair in pairs],
        "seeds": args.seeds,
        "seed_start": args.seed_start,
        "jobs": args.jobs,
        "combine_mode": args.combine_mode,
        "observed_fraction": args.observed_fraction,
        "reduced_fraction": args.reduced_fraction,
        "align_aux_prices": args.align_aux_prices,
        "trades_source": args.trades_source,
        "variants": [{"name": variant.name, "overrides": variant.overrides} for variant in variants],
        "keep_generated": args.keep_generated,
        "allow_mismatched_days": args.allow_mismatched_days,
    }
    (output_root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    main_days = [pair.main_day for pair in pairs]
    if args.keep_generated:
        generated_base = output_root / "generated"
        generated_base.mkdir(parents=True, exist_ok=True)
        full_seed_root = generated_base / "full_cache"
        temp_ctx = None
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="pep_recycle_access_sweep_")
        generated_base = Path(temp_ctx.name)
        full_seed_root = generated_base / "full_cache"

    result_rows = []
    day_rows = []
    synth_stats = []
    jobs = args.jobs if args.jobs > 0 else min(os.cpu_count() or 1, args.seeds)
    jobs = max(1, min(jobs, args.seeds))

    try:
        print("PEP recycle access sweep")
        print(f"  bot              = {args.bot}")
        print(f"  pairs            = {[f'{p.aux_day}:{p.main_day}' for p in pairs]}")
        print(f"  full view        = 100% latent book")
        print(f"  reduced view     = {100 * args.reduced_fraction:.1f}% latent book")
        print(f"  seeds            = {args.seed_start}..{args.seed_start + args.seeds - 1}")
        print(f"  variants         = {[variant.name for variant in variants]}")
        print(f"  jobs             = {jobs}")
        print(f"  output           = {output_root}", flush=True)

        full_root, _, full_stats = generate_seed_dataset(
            seed_root=full_seed_root,
            seed=args.seed_start,
            data_root=args.data_root,
            aux_round=args.aux_round,
            main_round=args.main_round,
            pairs=pairs,
            combine_mode=args.combine_mode,
            observed_fraction=args.observed_fraction,
            reduced_fraction=args.reduced_fraction,
            align_aux_prices=args.align_aux_prices,
            trades_source=args.trades_source,
            views=("full",),
        )
        synth_stats.extend(full_stats)
        full_base_class = load_trader_class(args.bot)
        full_datasets = prepare_day_datasets(full_root, args.main_round, main_days)

        print("  evaluating full-view variants...", flush=True)
        for variant in variants:
            row, rows = backtest_variant_root(
                data_root=full_root,
                base_class=full_base_class,
                round_id=args.main_round,
                days=main_days,
                view="full",
                seed=args.seed_start,
                variant=variant,
                prepared_datasets=full_datasets,
            )
            result_rows.append(row)
            day_rows.extend(rows)
            print(f"    full {variant.name}: total={row['total_equity']:.1f} pep={row['pep_equity']:.1f}", flush=True)

        base_payload = {
            "bot": str(args.bot),
            "data_root": str(args.data_root),
            "aux_round": args.aux_round,
            "main_round": args.main_round,
            "pairs": [(pair.aux_day, pair.main_day) for pair in pairs],
            "combine_mode": args.combine_mode,
            "observed_fraction": args.observed_fraction,
            "reduced_fraction": args.reduced_fraction,
            "align_aux_prices": args.align_aux_prices,
            "trades_source": args.trades_source,
            "keep_generated": args.keep_generated,
            "generated_base": str(generated_base),
            "variants": [(variant.name, variant.overrides) for variant in variants],
        }
        seeds = list(range(args.seed_start, args.seed_start + args.seeds))

        def consume(idx: int, result: dict) -> None:
            result_rows.extend(result["result_rows"])
            day_rows.extend(result["day_rows"])
            synth_stats.extend(result["synth_stats"])
            seed = result["result_rows"][0]["seed"] if result["result_rows"] else "?"
            baseline = next(row for row in result["result_rows"] if row["variant"] == "baseline")
            print(f"  {idx:>4}/{args.seeds}: seed={seed} reduced_baseline={baseline['total_equity']:.1f}", flush=True)

        if jobs == 1:
            for idx, seed in enumerate(seeds, start=1):
                consume(idx, run_reduced_seed({**base_payload, "seed": seed}))
        else:
            try:
                with ProcessPoolExecutor(max_workers=jobs) as executor:
                    futures = {
                        executor.submit(run_reduced_seed, {**base_payload, "seed": seed}): seed
                        for seed in seeds
                    }
                    done = 0
                    for future in as_completed(futures):
                        done += 1
                        consume(done, future.result())
            except PermissionError as exc:
                print(f"  parallel workers unavailable ({exc}); falling back to serial.", flush=True)
                for idx, seed in enumerate(seeds, start=1):
                    consume(idx, run_reduced_seed({**base_payload, "seed": seed}))

        result_df = pd.DataFrame(result_rows).sort_values(["view", "seed", "variant"]).reset_index(drop=True)
        day_df = pd.DataFrame(day_rows).sort_values(["view", "seed", "variant", "day"]).reset_index(drop=True)
        synth_df = pd.DataFrame(synth_stats)
        if not synth_df.empty:
            synth_df = synth_df.sort_values(["seed", "view", "main_day"]).reset_index(drop=True)
        summary_df = summarize_results(result_rows, "baseline")
        access_df = summarize_access_values(result_df, "baseline")

        result_df.to_csv(output_root / "variant_results.csv", index=False)
        day_df.to_csv(output_root / "day_results.csv", index=False)
        synth_df.to_csv(output_root / "synthesis_stats.csv", index=False)
        summary_df.to_csv(output_root / "variant_view_summary.csv", index=False)
        access_df.to_csv(output_root / "access_value_bid_summary.csv", index=False)

        print("\nSummary by view, sorted by mean delta vs baseline:")
        cols = [
            "view",
            "variant",
            "n",
            "total_equity_mean",
            "pep_equity_mean",
            "delta_vs_baseline_mean",
            "pep_delta_vs_baseline_mean",
            "win_rate_vs_baseline",
            "pep_max_recycled_after_full_mean",
        ]
        print(summary_df[cols].to_string(index=False))
        if not access_df.empty:
            print("\nAccess value / bid summary:")
            access_cols = [
                "variant",
                "n",
                "access_value_mean",
                "access_value_p10",
                "access_value_median",
                "access_improvement_mean",
                "suggested_bid_40pct_p10",
                "suggested_bid_50pct_p10",
                "suggested_bid_60pct_p10",
            ]
            print(access_df[access_cols].to_string(index=False))
        print(f"\nWrote: {output_root}")
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    main()
