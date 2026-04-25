#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
HYDR_PRODUCT = "HYDROGEL_PACK"
DEFAULT_DATA_ROOT = ROOT / "data" / "rounds" / "ROUND_3"
DEFAULT_OUT = ROOT / "outputs" / "hydro_small_signal_insider_pnl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest upper-bound HYDR small bid/ask insider-signal strategies."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--thresholds", type=int, nargs="+", default=[5, 7, 9, 12])
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 5, 10, 25, 50, 100])
    parser.add_argument("--quantity", type=int, default=200)
    return parser.parse_args()


def load_hydro_prices(data_root: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(data_root.glob("prices_round_3_day_*.csv")):
        df = pd.read_csv(path, sep=";")
        df = df[df["product"] == HYDR_PRODUCT].copy()
        if df.empty:
            continue
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No HYDR price rows found under {data_root}")

    prices = pd.concat(frames, ignore_index=True)
    prices = prices.sort_values(["day", "timestamp"]).reset_index(drop=True)
    for col in ["bid_price_1", "ask_price_1", "bid_volume_1", "ask_volume_1", "mid_price"]:
        prices[col] = pd.to_numeric(prices[col], errors="coerce")
    prices = prices.dropna(subset=["bid_price_1", "ask_price_1", "bid_volume_1", "ask_volume_1", "mid_price"])
    return prices


def signal_direction(row: pd.Series, threshold: int) -> int:
    small_bid = float(row["bid_volume_1"]) <= threshold
    small_ask = float(row["ask_volume_1"]) <= threshold
    if small_ask and not small_bid:
        return 1
    if small_bid and not small_ask:
        return -1
    return 0


def buy_price(row: pd.Series, mode: str) -> float:
    return float(row["mid_price"] if mode == "mid" else row["ask_price_1"])


def sell_price(row: pd.Series, mode: str) -> float:
    return float(row["mid_price"] if mode == "mid" else row["bid_price_1"])


def simulate_fixed_horizon(
    day_df: pd.DataFrame,
    *,
    threshold: int,
    horizon: int,
    quantity: int,
    mode: str,
) -> dict:
    pnl = 0.0
    entries = 0
    wins = 0
    i = 0
    day_df = day_df.reset_index(drop=True)

    while i + horizon < len(day_df):
        direction = signal_direction(day_df.iloc[i], threshold)
        if direction == 0:
            i += 1
            continue

        entry = day_df.iloc[i]
        exit_row = day_df.iloc[i + horizon]
        if direction > 0:
            trade_pnl = quantity * (sell_price(exit_row, mode) - buy_price(entry, mode))
        else:
            trade_pnl = quantity * (sell_price(entry, mode) - buy_price(exit_row, mode))

        pnl += trade_pnl
        entries += 1
        wins += int(trade_pnl > 0)
        i += horizon + 1

    return {
        "pnl": pnl,
        "entries": entries,
        "win_rate": wins / entries if entries else math.nan,
    }


def simulate_hold_until_opposite(
    day_df: pd.DataFrame,
    *,
    threshold: int,
    quantity: int,
    mode: str,
) -> dict:
    cash = 0.0
    position = 0
    target = 0
    trades = 0
    signal_count = 0
    day_df = day_df.reset_index(drop=True)

    for _, row in day_df.iterrows():
        direction = signal_direction(row, threshold)
        if direction == 0:
            continue

        signal_count += 1
        target = direction * quantity
        diff = target - position
        if diff > 0:
            cash -= diff * buy_price(row, mode)
            position += diff
            trades += 1
        elif diff < 0:
            cash += (-diff) * sell_price(row, mode)
            position += diff
            trades += 1

    if position != 0:
        final_row = day_df.iloc[-1]
        if position > 0:
            cash += position * sell_price(final_row, mode)
        else:
            cash -= (-position) * buy_price(final_row, mode)
        trades += 1

    return {
        "pnl": cash,
        "trades": trades,
        "signals": signal_count,
        "final_target": target,
    }


def main() -> None:
    args = parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    prices = load_hydro_prices(args.data_root)
    fixed_rows = []
    stateful_rows = []

    for threshold in sorted(set(args.thresholds)):
        for mode in ["mid", "bbo"]:
            for horizon in sorted(set(args.horizons)):
                total = 0.0
                entries = 0
                weighted_wins = 0.0
                row = {
                    "threshold": int(threshold),
                    "mode": mode,
                    "horizon": int(horizon),
                    "quantity": int(args.quantity),
                }
                for day, day_df in prices.groupby("day", sort=True):
                    result = simulate_fixed_horizon(
                        day_df,
                        threshold=threshold,
                        horizon=horizon,
                        quantity=int(args.quantity),
                        mode=mode,
                    )
                    row[f"day_{int(day)}_pnl"] = result["pnl"]
                    row[f"day_{int(day)}_entries"] = result["entries"]
                    total += result["pnl"]
                    entries += result["entries"]
                    if result["entries"]:
                        weighted_wins += result["win_rate"] * result["entries"]
                row["total_pnl"] = total
                row["entries"] = entries
                row["win_rate"] = weighted_wins / entries if entries else math.nan
                fixed_rows.append(row)

            row = {
                "threshold": int(threshold),
                "mode": mode,
                "quantity": int(args.quantity),
            }
            total = 0.0
            trades = 0
            signals = 0
            for day, day_df in prices.groupby("day", sort=True):
                result = simulate_hold_until_opposite(
                    day_df,
                    threshold=threshold,
                    quantity=int(args.quantity),
                    mode=mode,
                )
                row[f"day_{int(day)}_pnl"] = result["pnl"]
                row[f"day_{int(day)}_trades"] = result["trades"]
                total += result["pnl"]
                trades += result["trades"]
                signals += result["signals"]
            row["total_pnl"] = total
            row["trades"] = trades
            row["signals"] = signals
            stateful_rows.append(row)

    fixed = pd.DataFrame(fixed_rows).sort_values("total_pnl", ascending=False).reset_index(drop=True)
    stateful = pd.DataFrame(stateful_rows).sort_values("total_pnl", ascending=False).reset_index(drop=True)

    fixed.to_csv(out / "fixed_horizon_summary.csv", index=False)
    stateful.to_csv(out / "hold_until_opposite_summary.csv", index=False)

    print("HYDR small bid/ask insider-style PnL")
    print(f"  quantity = {args.quantity}")
    print(f"  output   = {out}")
    print()
    print("Fixed-horizon, non-overlapping trades: top 12")
    cols = [
        "threshold",
        "mode",
        "horizon",
        "entries",
        "win_rate",
        "day_0_pnl",
        "day_1_pnl",
        "day_2_pnl",
        "total_pnl",
    ]
    print(fixed[cols].head(12).to_string(index=False))
    print()
    print("Hold until opposite signal: all variants")
    cols = [
        "threshold",
        "mode",
        "signals",
        "trades",
        "day_0_pnl",
        "day_1_pnl",
        "day_2_pnl",
        "total_pnl",
    ]
    print(stateful[cols].to_string(index=False))
    print()
    print(f"Wrote: {out / 'fixed_horizon_summary.csv'}")
    print(f"Wrote: {out / 'hold_until_opposite_summary.csv'}")


if __name__ == "__main__":
    main()
