#!/usr/bin/env python3
"""
Synthetic full-book / reduced-book Monte Carlo for Round 2 market access.

The script combines same-day partial books from two rounds into a latent
full-book proxy, randomly thins that latent book to an 80% no-access view, and
backtests a bot on both views. The output distribution estimates the value of
winning the Market Access Fee auction.

Run from the repository root:
    python3 research/round2/market_access_synth.py --bot rounds/round_2/bot_v0.py --seeds 20

For a three-day experiment with the known weak pair R1 day -2 -> R2 day 1:
    python3 research/round2/market_access_synth.py --bot rounds/round_2/bot_v0.py \
        --day-pairs=-1:-1,0:0,-2:1 --seeds 20

When a custom pair maps different day numbers, aux prices are shifted to the
main day's mid-price path by default. This keeps the aux book as a liquidity
shape instead of mixing two unrelated price regimes.
"""

from __future__ import annotations

import argparse
import os
import json
import math
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtester.backtester import load_trader_class, run_backtest_single_dataset  # noqa: E402


PRICE_LEVELS = (1, 2, 3)
BOOK_SIDES = ("bid", "ask")
PRICE_COLS = [f"{side}_price_{level}" for side in BOOK_SIDES for level in PRICE_LEVELS]
VOLUME_COLS = [f"{side}_volume_{level}" for side in BOOK_SIDES for level in PRICE_LEVELS]
PRICE_COLUMNS = [
    "day",
    "timestamp",
    "product",
    "bid_price_1",
    "bid_volume_1",
    "bid_price_2",
    "bid_volume_2",
    "bid_price_3",
    "bid_volume_3",
    "ask_price_1",
    "ask_volume_1",
    "ask_price_2",
    "ask_volume_2",
    "ask_price_3",
    "ask_volume_3",
    "mid_price",
    "profit_and_loss",
]


@dataclass(frozen=True)
class DayPair:
    aux_day: int
    main_day: int


def parse_day_pair(text: str) -> DayPair:
    if ":" not in text:
        day = int(text)
        return DayPair(aux_day=day, main_day=day)
    left, right = text.split(":", 1)
    return DayPair(aux_day=int(left), main_day=int(right))


def parse_day_pairs_arg(text: str) -> List[DayPair]:
    if not text.strip():
        return []
    return [parse_day_pair(item.strip()) for item in text.split(",") if item.strip()]


def round_dir(data_root: Path, round_id: int) -> Path:
    return data_root / f"ROUND_{round_id}"


def prices_path(data_root: Path, round_id: int, day: int) -> Path:
    return round_dir(data_root, round_id) / f"prices_round_{round_id}_day_{day}.csv"


def trades_path(data_root: Path, round_id: int, day: int) -> Path:
    return round_dir(data_root, round_id) / f"trades_round_{round_id}_day_{day}.csv"


def available_days(data_root: Path, round_id: int) -> List[int]:
    days = []
    for path in round_dir(data_root, round_id).glob(f"prices_round_{round_id}_day_*.csv"):
        days.append(int(path.stem.split("_day_")[-1]))
    return sorted(days)


def default_day_pairs(data_root: Path, aux_round: int, main_round: int) -> List[DayPair]:
    aux_days = set(available_days(data_root, aux_round))
    main_days = set(available_days(data_root, main_round))
    return [DayPair(day, day) for day in sorted(aux_days & main_days)]


def read_prices(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    missing = [col for col in PRICE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing price columns: {missing}")
    return df[PRICE_COLUMNS].copy()


def read_trades(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";")


def clean_int(value) -> int | None:
    if pd.isna(value):
        return None
    return int(value)


def is_present(value) -> bool:
    return value is not None and value == value


def row_to_book(row: pd.Series, side: str) -> Dict[int, int]:
    book: Dict[int, int] = {}
    for level in PRICE_LEVELS:
        price = clean_int(row.get(f"{side}_price_{level}"))
        volume = clean_int(row.get(f"{side}_volume_{level}"))
        if price is None or volume is None or volume <= 0:
            continue
        book[price] = book.get(price, 0) + int(volume)
    return book


def combine_volume(v_aux: int, v_main: int, mode: str, observed_fraction: float) -> int:
    if mode == "max":
        return max(v_aux, v_main)
    if mode == "mean":
        return int(round((v_aux + v_main) / 2.0))
    if mode == "scaled_sum":
        return int(round((v_aux + v_main) / (2.0 * observed_fraction)))
    if mode == "balanced":
        estimate = int(round((v_aux + v_main) / (2.0 * observed_fraction)))
        return max(v_aux, v_main, estimate)
    raise ValueError(f"Unknown combine mode: {mode}")


def combine_books(
    aux_book: Dict[int, int],
    main_book: Dict[int, int],
    *,
    mode: str,
    observed_fraction: float,
) -> Dict[int, int]:
    prices = sorted(set(aux_book) | set(main_book))
    out: Dict[int, int] = {}
    for price in prices:
        volume = combine_volume(
            aux_book.get(price, 0),
            main_book.get(price, 0),
            mode,
            observed_fraction,
        )
        if volume > 0:
            out[int(price)] = int(volume)
    return out


def thin_book(book: Dict[int, int], fraction: float, rng: np.random.Generator) -> Dict[int, int]:
    if fraction >= 1.0:
        return dict(book)
    out: Dict[int, int] = {}
    for price, volume in book.items():
        kept = int(rng.binomial(int(volume), fraction))
        if kept > 0:
            out[int(price)] = kept
    return out


def finite_number(value) -> bool:
    try:
        return math.isfinite(float(value))
    except Exception:
        return False


def price_offset(rec, align: bool) -> int:
    if not align:
        return 0
    main_mid = getattr(rec, "mid_price_main")
    aux_mid = getattr(rec, "mid_price_aux")
    if not (finite_number(main_mid) and finite_number(aux_mid)):
        return 0
    return int(round(float(main_mid) - float(aux_mid)))


def build_prefixed_book(rec, side: str, suffix: str, offset: int = 0) -> Dict[int, int]:
    book: Dict[int, int] = {}
    for level in PRICE_LEVELS:
        price = getattr(rec, f"{side}_price_{level}_{suffix}")
        volume = getattr(rec, f"{side}_volume_{level}_{suffix}")
        if not (is_present(price) and is_present(volume)):
            continue
        volume = int(volume)
        if volume <= 0:
            continue
        price = int(price) + offset
        book[price] = book.get(price, 0) + volume
    return book


def repair_crossed_book(bids: Dict[int, int], asks: Dict[int, int]) -> int:
    repairs = 0
    while bids and asks and max(bids) >= min(asks):
        best_bid = max(bids)
        best_ask = min(asks)
        bid_vol = bids[best_bid]
        ask_vol = asks[best_ask]
        if bid_vol <= ask_vol:
            bids.pop(best_bid)
        else:
            asks.pop(best_ask)
        repairs += 1
    return repairs


def write_levels(row: dict, side: str, book: Dict[int, int]) -> None:
    reverse = side == "bid"
    levels = sorted(book.items(), key=lambda item: item[0], reverse=reverse)[:3]
    for idx, (price, volume) in enumerate(levels, start=1):
        row[f"{side}_price_{idx}"] = int(price)
        row[f"{side}_volume_{idx}"] = int(volume)
    for idx in range(len(levels) + 1, 4):
        row[f"{side}_price_{idx}"] = np.nan
        row[f"{side}_volume_{idx}"] = np.nan


def compute_mid(bids: Dict[int, int], asks: Dict[int, int]) -> float:
    best_bid = max(bids) if bids else None
    best_ask = min(asks) if asks else None
    if best_bid is not None and best_ask is not None:
        return 0.5 * (best_bid + best_ask)
    if best_bid is not None:
        return float(best_bid)
    if best_ask is not None:
        return float(best_ask)
    return math.nan


def synthesize_price_day(
    aux_prices: pd.DataFrame,
    main_prices: pd.DataFrame,
    *,
    aux_day: int,
    main_day: int,
    keep_fraction: float,
    rng: np.random.Generator,
    combine_mode: str,
    observed_fraction: float,
    align_aux_prices: str,
) -> Tuple[pd.DataFrame, dict]:
    aux = aux_prices.drop(columns=["day"], errors="ignore").copy()
    main = main_prices.drop(columns=["day"], errors="ignore").copy()
    merged = main.merge(
        aux,
        on=["timestamp", "product"],
        how="left",
        suffixes=("_main", "_aux"),
        validate="one_to_one",
    )

    rows = []
    stats = {
        "aux_day": aux_day,
        "main_day": main_day,
        "rows": int(len(merged)),
        "cross_repairs": 0,
        "latent_bid_volume": 0,
        "latent_ask_volume": 0,
        "kept_bid_volume": 0,
        "kept_ask_volume": 0,
        "aux_price_offset_abs_sum": 0,
        "aux_price_offset_rows": 0,
    }

    should_align_aux = align_aux_prices == "always" or (
        align_aux_prices == "auto" and aux_day != main_day
    )

    for rec in merged.itertuples(index=False):
        out = {
            "day": main_day,
            "timestamp": int(rec.timestamp),
            "product": rec.product,
            "profit_and_loss": 0.0,
        }
        offset = price_offset(rec, should_align_aux)
        if offset:
            stats["aux_price_offset_abs_sum"] += abs(offset)
            stats["aux_price_offset_rows"] += 1

        side_books = {}
        for side in BOOK_SIDES:
            latent = combine_books(
                build_prefixed_book(rec, side, "aux", offset=offset),
                build_prefixed_book(rec, side, "main"),
                mode=combine_mode,
                observed_fraction=observed_fraction,
            )
            kept = thin_book(latent, keep_fraction, rng)
            side_books[side] = kept

            stats[f"latent_{side}_volume"] += int(sum(latent.values()))
            stats[f"kept_{side}_volume"] += int(sum(kept.values()))

        stats["cross_repairs"] += repair_crossed_book(side_books["bid"], side_books["ask"])

        write_levels(out, "bid", side_books["bid"])
        write_levels(out, "ask", side_books["ask"])
        out["mid_price"] = compute_mid(side_books["bid"], side_books["ask"])
        rows.append(out)

    result = pd.DataFrame(rows, columns=PRICE_COLUMNS)
    return result, stats


def write_price_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep=";", index=False, na_rep="")


def write_trade_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep=";", index=False)


def generate_seed_dataset(
    *,
    seed_root: Path,
    seed: int,
    data_root: Path,
    aux_round: int,
    main_round: int,
    pairs: List[DayPair],
    combine_mode: str,
    observed_fraction: float,
    reduced_fraction: float,
    align_aux_prices: str,
    trades_source: str,
    views: Tuple[str, ...] = ("full", "reduced"),
) -> Tuple[Path, Path, List[dict]]:
    rng = np.random.default_rng(seed)
    full_root = seed_root / "full"
    reduced_root = seed_root / "reduced"
    stats_rows: List[dict] = []
    view_set = set(views)

    for pair in pairs:
        aux_price_path = prices_path(data_root, aux_round, pair.aux_day)
        main_price_path = prices_path(data_root, main_round, pair.main_day)
        aux_trade_path = trades_path(data_root, aux_round, pair.aux_day)
        main_trade_path = trades_path(data_root, main_round, pair.main_day)

        if not aux_price_path.exists():
            raise FileNotFoundError(aux_price_path)
        if not main_price_path.exists():
            raise FileNotFoundError(main_price_path)
        if not main_trade_path.exists():
            raise FileNotFoundError(main_trade_path)

        aux_prices = read_prices(aux_price_path)
        main_prices = read_prices(main_price_path)

        synthesized = []
        if "full" in view_set:
            full_prices, full_stats = synthesize_price_day(
                aux_prices,
                main_prices,
                aux_day=pair.aux_day,
                main_day=pair.main_day,
                keep_fraction=1.0,
                rng=rng,
                combine_mode=combine_mode,
                observed_fraction=observed_fraction,
                align_aux_prices=align_aux_prices,
            )
            synthesized.append(("full", full_root, full_prices, full_stats))

        if "reduced" in view_set:
            reduced_prices, reduced_stats = synthesize_price_day(
                aux_prices,
                main_prices,
                aux_day=pair.aux_day,
                main_day=pair.main_day,
                keep_fraction=reduced_fraction,
                rng=rng,
                combine_mode=combine_mode,
                observed_fraction=observed_fraction,
                align_aux_prices=align_aux_prices,
            )
            synthesized.append(("reduced", reduced_root, reduced_prices, reduced_stats))

        for view, root, prices_df, stats in synthesized:
            round_path = round_dir(root, main_round)
            write_price_csv(
                prices_df,
                round_path / f"prices_round_{main_round}_day_{pair.main_day}.csv",
            )
            stats_rows.append({"seed": seed, "view": view, **stats})

        if trades_source == "main":
            trades = read_trades(main_trade_path)
        elif trades_source == "aux":
            if not aux_trade_path.exists():
                raise FileNotFoundError(aux_trade_path)
            trades = read_trades(aux_trade_path).copy()
            if "timestamp" in trades.columns:
                trades["timestamp"] = trades["timestamp"].astype(int)
        else:
            raise ValueError(f"Unsupported trades source: {trades_source}")

        roots = []
        if "full" in view_set:
            roots.append(full_root)
        if "reduced" in view_set:
            roots.append(reduced_root)

        for root in roots:
            write_trade_csv(
                trades,
                round_dir(root, main_round) / f"trades_round_{main_round}_day_{pair.main_day}.csv",
            )

    return full_root, reduced_root, stats_rows


def backtest_root(
    *,
    data_root: Path,
    bot_path: Path,
    TraderClass,
    round_id: int,
    days: Iterable[int],
    view: str,
    seed: int,
) -> Tuple[List[dict], float]:
    day_rows = []
    total = 0.0
    for day in days:
        summary, _, _ = run_backtest_single_dataset(
            prices_path=prices_path(data_root, round_id, day),
            trades_path=trades_path(data_root, round_id, day),
            TraderClass=TraderClass,
            round_no=round_id,
            use_dataset_cache=False,
            collect_equity=False,
            collect_fills=False,
        )
        equity = float(summary["final_total_equity"])
        total += equity
        day_rows.append(
            {
                "seed": seed,
                "view": view,
                "day": int(day),
                "final_total_equity": equity,
                "num_fills": int(summary["num_fills"]),
                "final_positions": json.dumps(summary["final_positions"], sort_keys=True),
            }
        )
    return day_rows, total


def summarize_access_values(seed_df: pd.DataFrame) -> dict:
    access = seed_df["access_value"]
    return {
        "num_seeds": int(len(seed_df)),
        "mean": float(access.mean()),
        "std": float(access.std(ddof=1)) if len(access) > 1 else 0.0,
        "min": float(access.min()),
        "p10": float(access.quantile(0.10)),
        "p25": float(access.quantile(0.25)),
        "median": float(access.median()),
        "p75": float(access.quantile(0.75)),
        "p90": float(access.quantile(0.90)),
        "max": float(access.max()),
        "negative_rate": float((access < 0).mean()),
    }


def run_seed_experiment(payload: dict) -> dict:
    seed = int(payload["seed"])
    bot_path = Path(payload["bot"])
    data_root = Path(payload["data_root"])
    generated_base = payload.get("generated_base")
    keep_generated = bool(payload["keep_generated"])
    pairs = [DayPair(int(aux_day), int(main_day)) for aux_day, main_day in payload["pairs"]]
    main_days = [pair.main_day for pair in pairs]

    if keep_generated:
        seed_root = Path(generated_base) / f"seed_{seed:04d}"
        if seed_root.exists():
            shutil.rmtree(seed_root)
        seed_root.mkdir(parents=True, exist_ok=True)
        temp_ctx = None
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix=f"market_access_seed_{seed:04d}_")
        seed_root = Path(temp_ctx.name) / f"seed_{seed:04d}"

    try:
        cached_full_total = payload.get("cached_full_total")
        cached_full_day_rows = payload.get("cached_full_day_rows") or []
        cached_full_stats = payload.get("cached_full_stats") or []
        views = ("reduced",) if cached_full_total is not None else ("full", "reduced")

        full_root, reduced_root, stats_rows = generate_seed_dataset(
            seed_root=seed_root,
            seed=seed,
            data_root=data_root,
            aux_round=int(payload["aux_round"]),
            main_round=int(payload["main_round"]),
            pairs=pairs,
            combine_mode=str(payload["combine_mode"]),
            observed_fraction=float(payload["observed_fraction"]),
            reduced_fraction=float(payload["reduced_fraction"]),
            align_aux_prices=str(payload["align_aux_prices"]),
            trades_source=str(payload["trades_source"]),
            views=views,
        )

        trader_class = load_trader_class(bot_path)
        if cached_full_total is None:
            full_day_rows, full_total = backtest_root(
                data_root=full_root,
                bot_path=bot_path,
                TraderClass=trader_class,
                round_id=int(payload["main_round"]),
                days=main_days,
                view="full",
                seed=seed,
            )
        else:
            full_total = float(cached_full_total)
            full_day_rows = [{**row, "seed": seed} for row in cached_full_day_rows]
            stats_rows.extend({**row, "seed": seed} for row in cached_full_stats)

        reduced_day_rows, reduced_total = backtest_root(
            data_root=reduced_root,
            bot_path=bot_path,
            TraderClass=trader_class,
            round_id=int(payload["main_round"]),
            days=main_days,
            view="reduced",
            seed=seed,
        )

        if not keep_generated:
            shutil.rmtree(seed_root, ignore_errors=True)

        return {
            "seed_row": {
                "seed": seed,
                "full_total_equity": full_total,
                "reduced_total_equity": reduced_total,
                "access_value": full_total - reduced_total,
            },
            "day_rows": full_day_rows + reduced_day_rows,
            "synth_stats": stats_rows,
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def parse_args():
    parser = argparse.ArgumentParser(description="Synthetic Round 2 market-access Monte Carlo.")
    parser.add_argument("--bot", required=True, type=Path, help="Bot file to backtest.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "rounds")
    parser.add_argument("--aux-round", type=int, default=1, help="Round used as the second partial sample.")
    parser.add_argument("--main-round", type=int, default=2, help="Round used for output day ids and trade tape.")
    parser.add_argument(
        "--day-pairs",
        default="",
        help=(
            "Comma-separated pairs as AUX_DAY:MAIN_DAY, for example "
            "--day-pairs=-1:-1,0:0,-2:1. If omitted, same-day overlap is used."
        ),
    )
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="Parallel worker processes. Default 0 uses min(cpu_count, seeds). Use 1 for serial.",
    )
    parser.add_argument(
        "--combine-mode",
        choices=["max", "mean", "scaled_sum", "balanced"],
        default="balanced",
        help="How to estimate latent full-book volume from two partial samples.",
    )
    parser.add_argument(
        "--observed-fraction",
        type=float,
        default=0.8,
        help="Assumed fraction visible in each source sample. Used by scaled/balanced modes.",
    )
    parser.add_argument(
        "--reduced-fraction",
        type=float,
        default=0.8,
        help="Fraction of latent full-book volume visible in the no-access synthetic view.",
    )
    parser.add_argument(
        "--align-aux-prices",
        choices=["none", "auto", "always"],
        default="auto",
        help=(
            "Shift aux-round price levels to the main-round mid path. "
            "'auto' only aligns pairs where AUX_DAY != MAIN_DAY."
        ),
    )
    parser.add_argument(
        "--trades-source",
        choices=["main", "aux"],
        default="main",
        help="Trade tape to use for both full and reduced views. Default keeps Round 2 tape.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for summary CSVs. Defaults to outputs/market_access_synth/<timestamp>.",
    )
    parser.add_argument(
        "--keep-generated",
        action="store_true",
        help="Keep generated synthetic CSVs under the output directory.",
    )
    parser.add_argument(
        "--no-cache-full",
        action="store_true",
        help="Backtest the deterministic full-access view separately for every seed.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not (0 < args.observed_fraction <= 1):
        raise ValueError("--observed-fraction must be in (0, 1].")
    if not (0 < args.reduced_fraction <= 1):
        raise ValueError("--reduced-fraction must be in (0, 1].")
    if args.seeds <= 0:
        raise ValueError("--seeds must be positive.")

    parsed_pairs = parse_day_pairs_arg(args.day_pairs)
    pairs = parsed_pairs if parsed_pairs else default_day_pairs(args.data_root, args.aux_round, args.main_round)
    if not pairs:
        raise ValueError("No day pairs found. Pass --day-pairs explicitly.")

    output_root = args.out
    if output_root is None:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_root = ROOT / "outputs" / "market_access_synth" / stamp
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
        "keep_generated": args.keep_generated,
        "cache_full": not args.no_cache_full,
    }
    (output_root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    day_rows: List[dict] = []
    seed_rows: List[dict] = []
    synth_stats: List[dict] = []
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    jobs = args.jobs if args.jobs > 0 else min(os.cpu_count() or 1, args.seeds)
    jobs = max(1, min(jobs, args.seeds))

    if args.keep_generated:
        generated_base = output_root / "generated"
        generated_base.mkdir(parents=True, exist_ok=True)
    else:
        generated_base = None

    cached_full_total = None
    cached_full_day_rows = []
    cached_full_stats = []
    if not args.no_cache_full:
        if args.keep_generated:
            cache_ctx = None
            cache_root = generated_base / "full_cache"
        else:
            cache_ctx = tempfile.TemporaryDirectory(prefix="market_access_full_cache_")
            cache_root = Path(cache_ctx.name) / "full_cache"
        try:
            full_root, _, full_stats = generate_seed_dataset(
                seed_root=cache_root,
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
            trader_class = load_trader_class(args.bot)
            cached_full_day_rows, cached_full_total = backtest_root(
                data_root=full_root,
                bot_path=args.bot,
                TraderClass=trader_class,
                round_id=args.main_round,
                days=[pair.main_day for pair in pairs],
                view="full",
                seed=args.seed_start,
            )
            cached_full_day_rows = [
                {key: value for key, value in row.items() if key != "seed"}
                for row in cached_full_day_rows
            ]
            cached_full_stats = [
                {key: value for key, value in row.items() if key != "seed"}
                for row in full_stats
            ]
        finally:
            if cache_ctx is not None:
                cache_ctx.cleanup()

    print("Synthetic market-access Monte Carlo")
    print(f"  bot            = {args.bot}")
    print(f"  pairs          = {[f'{p.aux_day}:{p.main_day}' for p in pairs]}")
    print(f"  seeds          = {args.seed_start}..{args.seed_start + args.seeds - 1}")
    print(f"  combine_mode   = {args.combine_mode}")
    print(f"  jobs           = {jobs}")
    print(f"  cache_full     = {not args.no_cache_full}")
    print(f"  output         = {output_root}", flush=True)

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
        "generated_base": str(generated_base) if generated_base is not None else None,
        "cached_full_total": cached_full_total,
        "cached_full_day_rows": cached_full_day_rows,
        "cached_full_stats": cached_full_stats,
    }

    def consume_result(idx: int, result: dict) -> None:
        seed_row = result["seed_row"]
        seed_rows.append(seed_row)
        day_rows.extend(result["day_rows"])
        synth_stats.extend(result["synth_stats"])
        print(
            f"  {idx:>4}/{args.seeds}: seed={seed_row['seed']} "
            f"full={seed_row['full_total_equity']:.1f} "
            f"reduced={seed_row['reduced_total_equity']:.1f} "
            f"access={seed_row['access_value']:.1f}",
            flush=True,
        )

    if jobs == 1:
        for idx, seed in enumerate(seeds, start=1):
            consume_result(idx, run_seed_experiment({**base_payload, "seed": seed}))
    else:
        try:
            with ProcessPoolExecutor(max_workers=jobs) as executor:
                futures = {
                    executor.submit(run_seed_experiment, {**base_payload, "seed": seed}): seed
                    for seed in seeds
                }
                done = 0
                for future in as_completed(futures):
                    done += 1
                    consume_result(done, future.result())
        except PermissionError as exc:
            print(f"  parallel workers unavailable ({exc}); falling back to serial.", flush=True)
            for idx, seed in enumerate(seeds, start=1):
                consume_result(idx, run_seed_experiment({**base_payload, "seed": seed}))

    seed_df = pd.DataFrame(seed_rows)
    day_df = pd.DataFrame(day_rows)
    synth_df = pd.DataFrame(synth_stats)
    seed_df = seed_df.sort_values("seed").reset_index(drop=True)
    day_df = day_df.sort_values(["seed", "view", "day"]).reset_index(drop=True)
    synth_df = synth_df.sort_values(["seed", "view", "main_day"]).reset_index(drop=True)
    summary = summarize_access_values(seed_df)

    seed_df.to_csv(output_root / "seed_summary.csv", index=False)
    day_df.to_csv(output_root / "day_summary.csv", index=False)
    synth_df.to_csv(output_root / "synthesis_stats.csv", index=False)
    (output_root / "access_value_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nAccess value summary:")
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"  {key:13s}: {value:.2f}")
        else:
            print(f"  {key:13s}: {value}")
    print(f"\nWrote: {output_root}")


if __name__ == "__main__":
    main()
