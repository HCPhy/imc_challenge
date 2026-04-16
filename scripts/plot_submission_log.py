"""
Plot an IMC submission log — same style as the local backtester
───────────────────────────────────────────────────────────────
Reads the .json + .log files produced by the IMC platform, converts
them to the same DataFrame shapes used by backtester/plot_trades.py,
and produces identical plots:

  • Per-product: price curve + bid/ask + BUY/SELL fill markers
  • Per-product: fill-price-vs-mid offset histogram + stats box
  • Equity curve: total + per-product (from activitiesLog PnL)

Usage:
    python scripts/plot_submission_log.py 11271
    python scripts/plot_submission_log.py 11271 --product EMERALDS
    python scripts/plot_submission_log.py 11271 --no-show --save outputs/logs/
    python scripts/plot_submission_log.py 11271 --print-logs
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("MacOSX")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtester.plot_trades import (
    add_plot_mid_price,
    plot_product,
    plot_equity_curve,
    plot_trade_mid_distribution,
)

LOGS_ROOT = ROOT / "data" / "logs"


# ── locate log dir ─────────────────────────────────────────────────────────────

def find_log_dir(log_id: str) -> Path:
    """
    Search for log_id under data/logs/.
    Accepts both flat layout (data/logs/<id>/) and nested (data/logs/round_N/<id>/).
    """
    # flat: data/logs/<id>/
    flat = LOGS_ROOT / log_id
    if flat.is_dir():
        return flat
    # nested: data/logs/round_*/<id>/
    candidates = sorted(LOGS_ROOT.glob(f"*/{log_id}"))
    if candidates:
        if len(candidates) > 1:
            print(f"[warn] multiple matches for '{log_id}': {candidates}. Using first.")
        return candidates[0]
    raise FileNotFoundError(
        f"Log ID '{log_id}' not found under {LOGS_ROOT}.\n"
        f"Expected data/logs/{log_id}/ or data/logs/round_N/{log_id}/"
    )


# ── parse raw log files ────────────────────────────────────────────────────────

def _parse_csv(text: str, sep: str = ";") -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text), sep=sep)
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() == df[col].notna().sum():
            df[col] = converted
    return df


def load_raw(log_dir: Path) -> dict:
    """Return raw parsed dicts from .json and .log files."""
    json_files = list(log_dir.glob("*.json"))
    log_files  = list(log_dir.glob("*.log"))

    raw: dict = {
        "activities_text": None,
        "graph_text":      None,
        "trade_history":   [],
        "bot_logs":        [],
        "profit":          None,
        "positions":       [],
    }

    if json_files:
        with open(json_files[0]) as f:
            j = json.load(f)
        raw["profit"]          = j.get("profit")
        raw["positions"]       = j.get("positions", [])
        raw["activities_text"] = j.get("activitiesLog") or None
        raw["graph_text"]      = j.get("graphLog")      or None

    if log_files:
        with open(log_files[0]) as f:
            l = json.load(f)
        if raw["activities_text"] is None:
            raw["activities_text"] = l.get("activitiesLog") or None
        raw["trade_history"] = l.get("tradeHistory", [])
        raw["bot_logs"]      = l.get("logs", [])

    return raw


# ── convert to backtester-compatible DataFrames ───────────────────────────────

def build_prices_df(activities_text: str) -> pd.DataFrame:
    """
    activitiesLog → prices DataFrame with plot_mid_price column.
    Fake path passed to add_plot_mid_price only for logging messages.
    """
    df = _parse_csv(activities_text)
    df = df.sort_values(["product", "day", "timestamp"]).reset_index(drop=True)
    df = add_plot_mid_price(df, Path("activitiesLog"))
    return df


def build_fills_df(trade_history: list[dict], activities_df: pd.DataFrame) -> pd.DataFrame:
    """
    tradeHistory → fills DataFrame matching backtester fills.csv schema:
    timestamp, symbol, side, fill_price, quantity  (+day)

    Day assignment: for each trade, look up the matching (symbol, timestamp)
    row in activitiesLog to recover the day.  Trades with ambiguous timestamps
    (same symbol+ts on multiple days) are assigned to the earliest day.
    """
    if not trade_history:
        return pd.DataFrame(columns=["timestamp", "symbol", "side", "fill_price", "quantity", "day"])

    trades = pd.DataFrame(trade_history)
    trades.columns = [c.strip() for c in trades.columns]
    for col in trades.columns:
        converted = pd.to_numeric(trades[col], errors="coerce")
        if converted.notna().sum() == trades[col].notna().sum():
            trades[col] = converted

    # keep only our fills
    our_mask = (trades["buyer"] == "SUBMISSION") | (trades["seller"] == "SUBMISSION")
    trades = trades[our_mask].copy()
    if trades.empty:
        return pd.DataFrame(columns=["timestamp", "symbol", "side", "fill_price", "quantity", "day"])

    trades["side"] = np.where(trades["buyer"] == "SUBMISSION", "BUY", "SELL")
    trades = trades.rename(columns={"price": "fill_price", "symbol": "symbol"})

    # attach day via left-join with activitiesLog
    # use earliest matching day if multiple
    day_map = (
        activities_df[["product", "timestamp", "day"]]
        .rename(columns={"product": "symbol"})
        .sort_values("day")
        .drop_duplicates(subset=["symbol", "timestamp"], keep="first")
    )
    trades = trades.merge(day_map, on=["symbol", "timestamp"], how="left")

    return trades[["timestamp", "symbol", "side", "fill_price", "quantity", "day"]].copy()


def build_equity_df(activities_df: pd.DataFrame, graph_text: str | None) -> pd.DataFrame:
    """
    Build equity_curve DataFrame matching backtester equity_curve.csv schema:
    timestamp, total_equity, equity_PRODUCT1, equity_PRODUCT2, …

    total_equity comes from graphLog (if available) else sum of per-product PnL.
    Per-product equity comes from activitiesLog profit_and_loss.
    Timestamps are made globally unique by offsetting each day.
    """
    if "profit_and_loss" not in activities_df.columns:
        return pd.DataFrame()

    days = sorted(activities_df["day"].unique())
    MAX_TS = int(activities_df["timestamp"].max()) + 1

    # pivot: one row per global_ts, one column per product
    frames = []
    for day_i, day in enumerate(days):
        day_df = activities_df[activities_df["day"] == day]
        pivot = (
            day_df.pivot_table(
                index="timestamp",
                columns="product",
                values="profit_and_loss",
                aggfunc="last",
            )
            .sort_index()
            .ffill()
        )
        pivot.index = pivot.index + day_i * MAX_TS   # make globally unique
        frames.append(pivot)

    eq = pd.concat(frames).reset_index().rename(columns={"timestamp": "timestamp"})
    eq.columns.name = None
    products = [c for c in eq.columns if c != "timestamp"]
    for p in products:
        eq = eq.rename(columns={p: f"equity_{p}"})

    if graph_text:
        graph = _parse_csv(graph_text)
        # graphLog timestamps are also per-day; offset the same way
        graph_frames = []
        if "day" in activities_df.columns:
            for day_i, day in enumerate(days):
                # graphLog has no day column — split by ts range
                day_acts = activities_df[activities_df["day"] == day]
                ts_min = day_acts["timestamp"].min()
                ts_max = day_acts["timestamp"].max()
                g_slice = graph[(graph["timestamp"] >= ts_min) &
                                (graph["timestamp"] <= ts_max)].copy()
                g_slice["timestamp"] = g_slice["timestamp"] + day_i * MAX_TS
                graph_frames.append(g_slice)
            graph_combined = pd.concat(graph_frames).rename(columns={"value": "total_equity"})
        else:
            graph_combined = graph.rename(columns={"value": "total_equity"})
        eq = eq.merge(graph_combined[["timestamp", "total_equity"]],
                      on="timestamp", how="left")
    else:
        equity_cols = [c for c in eq.columns if c.startswith("equity_")]
        eq["total_equity"] = eq[equity_cols].sum(axis=1)

    return eq.sort_values("timestamp").reset_index(drop=True)


# ── per-day split helpers ─────────────────────────────────────────────────────

def split_by_day(prices_df: pd.DataFrame,
                 fills_df: pd.DataFrame,
                 equity_df: pd.DataFrame) -> list[dict]:
    """
    Return a list of dicts — one per day — each containing
    the sliced prices_df, fills_df, equity_df for that day.
    equity_df uses offset timestamps; prices/fills use raw timestamps.
    """
    days = sorted(prices_df["day"].unique()) if "day" in prices_df.columns else [None]
    MAX_TS = int(prices_df["timestamp"].max()) + 1
    result = []

    for day_i, day in enumerate(days):
        if day is None:
            p = prices_df.copy()
            f = fills_df.copy()
            e = equity_df.copy()
        else:
            p = prices_df[prices_df["day"] == day].copy()
            f = fills_df[fills_df["day"] == day].copy() if (
                "day" in fills_df.columns and not fills_df.empty
            ) else fills_df.copy()
            # equity_df uses offset timestamps
            ts_lo = day_i * MAX_TS
            ts_hi = (day_i + 1) * MAX_TS
            e = equity_df[
                (equity_df["timestamp"] >= ts_lo) & (equity_df["timestamp"] < ts_hi)
            ].copy() if not equity_df.empty else pd.DataFrame()
            # un-offset so the equity plot x-axis matches prices
            if not e.empty:
                e["timestamp"] = e["timestamp"] - ts_lo

        result.append({"day": day, "prices": p, "fills": f, "equity": e})

    return result


# ── main plot driver ───────────────────────────────────────────────────────────

def plot_log(log_id: str,
             products: list[str] | None = None,
             show: bool = True,
             save_dir: Path | None = None,
             annotate_qty: bool = False,
             show_bid_ask: bool = True) -> None:

    log_dir = find_log_dir(log_id)
    print(f"Loading {log_dir} …")
    raw = load_raw(log_dir)

    if raw["activities_text"] is None:
        print("Error: no activitiesLog found.", file=sys.stderr)
        return

    prices_df = build_prices_df(raw["activities_text"])
    fills_df  = build_fills_df(raw["trade_history"], prices_df)
    equity_df = build_equity_df(prices_df, raw["graph_text"])

    all_products = sorted(prices_df["product"].unique())
    selected = [p for p in products if p in all_products] if products else all_products
    if not selected:
        print(f"No matching products. Available: {all_products}")
        return

    days = sorted(prices_df["day"].unique()) if "day" in prices_df.columns else [None]
    print(f"  products : {all_products}")
    print(f"  days     : {days}")
    print(f"  fills    : {len(fills_df)}")
    if raw["profit"] is not None:
        print(f"  profit   : {raw['profit']:,.4f}")

    day_slices = split_by_day(prices_df, fills_df, equity_df)

    for ds in day_slices:
        day   = ds["day"]
        p_df  = ds["prices"]
        f_df  = ds["fills"]
        e_df  = ds["equity"]

        day_label = f"day_{day}" if day is not None else "all"
        out_dir = (Path(save_dir) / log_id / day_label) if save_dir else None

        for product in selected:
            plot_product(
                prices_df=p_df,
                fills_df=f_df,
                product=product,
                out_dir=out_dir or Path(f"/tmp/imc_log_{log_id}_{day_label}"),
                show_bid_ask=show_bid_ask,
                annotate_qty=annotate_qty,
                show_plot=show,
            )
            plot_trade_mid_distribution(
                prices_df=p_df,
                fills_df=f_df,
                product=product,
                out_dir=out_dir or Path(f"/tmp/imc_log_{log_id}_{day_label}"),
                show_plot=show,
            )

        if not e_df.empty:
            plot_equity_curve(
                equity_df=e_df,
                products=selected,
                out_dir=out_dir or Path(f"/tmp/imc_log_{log_id}_{day_label}"),
                show_plot=show,
            )

    if show:
        plt.show()


# ── bot log printer ────────────────────────────────────────────────────────────

def print_bot_logs(raw: dict, max_entries: int = 50) -> None:
    logs = raw.get("bot_logs", [])
    printed = 0
    for entry in logs:
        sl = (entry.get("sandboxLog") or "").strip()
        ll = (entry.get("lambdaLog")  or "").strip()
        if sl or ll:
            ts = entry.get("timestamp", "?")
            if sl:
                print(f"[t={ts}] {sl}")
            if ll:
                print(f"[t={ts}] LAMBDA: {ll}")
            printed += 1
            if printed >= max_entries:
                remaining = sum(
                    1 for e in logs
                    if (e.get("sandboxLog") or "").strip() or (e.get("lambdaLog") or "").strip()
                ) - printed
                if remaining > 0:
                    print(f"  … {remaining} more entries (use --all-logs to see all)")
                break
    if printed == 0:
        print("(no bot log output)")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot an IMC submission log (same style as local backtester)"
    )
    parser.add_argument("log_id", help="Submission log ID (directory name under data/logs/round_*/)")
    parser.add_argument("--product", nargs="*", default=None,
                        help="Product(s) to plot (default: all)")
    parser.add_argument("--no-show", action="store_true",
                        help="Don't open interactive window")
    parser.add_argument("--no-bid-ask", action="store_true",
                        help="Hide best bid/ask overlay")
    parser.add_argument("--annotate-qty", action="store_true",
                        help="Show fill quantities next to markers")
    parser.add_argument("--save", metavar="DIR", default=None,
                        help="Save PNGs under DIR/<log_id>/day_N/")
    parser.add_argument("--print-logs", action="store_true",
                        help="Print bot sandboxLog / lambdaLog output")
    parser.add_argument("--all-logs", action="store_true",
                        help="Print all bot log entries (no truncation)")
    args = parser.parse_args()

    if args.print_logs or args.all_logs:
        log_dir = find_log_dir(args.log_id)
        raw = load_raw(log_dir)
        print("── Bot logs ──")
        print_bot_logs(raw, max_entries=999_999 if args.all_logs else 50)
        print()

    plot_log(
        log_id=args.log_id,
        products=args.product,
        show=not args.no_show,
        save_dir=Path(args.save) if args.save else None,
        annotate_qty=args.annotate_qty,
        show_bid_ask=not args.no_bid_ask,
    )


if __name__ == "__main__":
    main()
