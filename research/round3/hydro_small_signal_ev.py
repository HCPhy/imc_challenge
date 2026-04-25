#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
HYDR_PRODUCT = "HYDROGEL_PACK"
DEFAULT_DATA_ROOT = ROOT / "data" / "rounds" / "ROUND_3"
DEFAULT_OUT = ROOT / "outputs" / "hydro_small_signal_ev"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate EV of HYDR small bid/ask directional recycle signals."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threshold", type=int, default=9)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 5, 10, 25, 50, 100])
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


def build_event_rows(prices: pd.DataFrame, threshold: int, horizons: list[int]) -> pd.DataFrame:
    rows = []
    grouped = prices.groupby("day", sort=True)

    for day, day_df in grouped:
        day_df = day_df.sort_values("timestamp").reset_index(drop=True)
        small_bid = day_df["bid_volume_1"] <= threshold
        small_ask = day_df["ask_volume_1"] <= threshold

        event_mask = small_bid ^ small_ask
        if not event_mask.any():
            continue

        for idx in day_df.index[event_mask]:
            direction = 1 if small_ask.iloc[idx] else -1
            signal = "small_ask_buy" if direction > 0 else "small_bid_sell"
            entry_mid = float(day_df.at[idx, "mid_price"])
            entry_ask = float(day_df.at[idx, "ask_price_1"])
            entry_bid = float(day_df.at[idx, "bid_price_1"])

            for horizon in horizons:
                exit_idx = idx + horizon
                if exit_idx >= len(day_df):
                    continue

                exit_mid = float(day_df.at[exit_idx, "mid_price"])
                exit_bid = float(day_df.at[exit_idx, "bid_price_1"])
                exit_ask = float(day_df.at[exit_idx, "ask_price_1"])

                if direction > 0:
                    mid_ev = exit_mid - entry_mid
                    bbo_roundtrip_ev = exit_bid - entry_ask
                else:
                    mid_ev = entry_mid - exit_mid
                    bbo_roundtrip_ev = entry_bid - exit_ask

                rows.append(
                    {
                        "day": int(day),
                        "timestamp": int(day_df.at[idx, "timestamp"]),
                        "signal": signal,
                        "direction": int(direction),
                        "horizon": int(horizon),
                        "mid_ev": mid_ev,
                        "bbo_roundtrip_ev": bbo_roundtrip_ev,
                        "entry_mid": entry_mid,
                        "entry_bid": entry_bid,
                        "entry_ask": entry_ask,
                        "exit_mid": exit_mid,
                        "exit_bid": exit_bid,
                        "exit_ask": exit_ask,
                    }
                )

    return pd.DataFrame(rows)


def summarize(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["signal", "horizon"]
    for group_key, group in events.groupby(group_cols, sort=True):
        signal, horizon = group_key
        for metric in ["mid_ev", "bbo_roundtrip_ev"]:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            n = int(values.count())
            mean = float(values.mean()) if n else math.nan
            std = float(values.std(ddof=1)) if n > 1 else math.nan
            stderr = std / math.sqrt(n) if n > 1 else math.nan
            rows.append(
                {
                    "signal": signal,
                    "horizon": int(horizon),
                    "metric": metric,
                    "n": n,
                    "mean": mean,
                    "median": float(values.median()) if n else math.nan,
                    "win_rate": float((values > 0).mean()) if n else math.nan,
                    "std": std,
                    "stderr": stderr,
                    "t_stat": mean / stderr if stderr and stderr > 0 else math.nan,
                    "sum_ev": float(values.sum()) if n else math.nan,
                }
            )

    for horizon, group in events.groupby("horizon", sort=True):
        for metric in ["mid_ev", "bbo_roundtrip_ev"]:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            n = int(values.count())
            mean = float(values.mean()) if n else math.nan
            std = float(values.std(ddof=1)) if n > 1 else math.nan
            stderr = std / math.sqrt(n) if n > 1 else math.nan
            rows.append(
                {
                    "signal": "combined_directional",
                    "horizon": int(horizon),
                    "metric": metric,
                    "n": n,
                    "mean": mean,
                    "median": float(values.median()) if n else math.nan,
                    "win_rate": float((values > 0).mean()) if n else math.nan,
                    "std": std,
                    "stderr": stderr,
                    "t_stat": mean / stderr if stderr and stderr > 0 else math.nan,
                    "sum_ev": float(values.sum()) if n else math.nan,
                }
            )

    return pd.DataFrame(rows).sort_values(["metric", "signal", "horizon"]).reset_index(drop=True)


def summarize_by_day(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (day, signal, horizon), group in events.groupby(["day", "signal", "horizon"], sort=True):
        for metric in ["mid_ev", "bbo_roundtrip_ev"]:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            rows.append(
                {
                    "day": int(day),
                    "signal": signal,
                    "horizon": int(horizon),
                    "metric": metric,
                    "n": int(values.count()),
                    "mean": float(values.mean()) if not values.empty else math.nan,
                    "sum_ev": float(values.sum()) if not values.empty else math.nan,
                    "win_rate": float((values > 0).mean()) if not values.empty else math.nan,
                }
            )
    return pd.DataFrame(rows).sort_values(["metric", "signal", "horizon", "day"]).reset_index(drop=True)


def main() -> None:
    args = parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    prices = load_hydro_prices(args.data_root)
    events = build_event_rows(prices, threshold=int(args.threshold), horizons=sorted(set(args.horizons)))
    if events.empty:
        raise RuntimeError("No small bid/ask events found.")

    summary = summarize(events)
    day_summary = summarize_by_day(events)

    events.to_csv(out / "events.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    day_summary.to_csv(out / "day_summary.csv", index=False)

    print("HYDR small bid/ask signal EV")
    print(f"  threshold = {args.threshold}")
    print(f"  events    = {events[['day', 'timestamp', 'signal']].drop_duplicates().shape[0]}")
    print(f"  output    = {out}")
    print()

    display_cols = ["signal", "horizon", "n", "mean", "median", "win_rate", "t_stat", "sum_ev"]
    for metric in ["mid_ev", "bbo_roundtrip_ev"]:
        print(f"{metric}:")
        table = summary[(summary["signal"] == "combined_directional") & (summary["metric"] == metric)]
        print(table[display_cols].to_string(index=False))
        print()

    print(f"Wrote: {out / 'events.csv'}")
    print(f"Wrote: {out / 'summary.csv'}")
    print(f"Wrote: {out / 'day_summary.csv'}")


if __name__ == "__main__":
    main()
