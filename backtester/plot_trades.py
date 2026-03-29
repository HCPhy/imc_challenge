#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd


def detect_csv_separator(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline()
    return ";" if first_line.count(";") >= first_line.count(",") else ","


def read_csv_auto(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=detect_csv_separator(path))


def load_prices(prices_path: Path) -> pd.DataFrame:
    df = read_csv_auto(prices_path).copy()

    # normalize expected schema from IMC price csv
    # expected columns include:
    # timestamp, product, bid_price_1, ask_price_1, mid_price, ...
    if "product" not in df.columns:
        raise ValueError(f"'product' column not found in {prices_path}")

    if "timestamp" not in df.columns:
        raise ValueError(f"'timestamp' column not found in {prices_path}")

    return df.sort_values(["product", "timestamp"]).reset_index(drop=True)


def load_fills(fills_path: Path) -> pd.DataFrame:
    df = read_csv_auto(fills_path).copy()

    expected = {"timestamp", "symbol", "side", "fill_price", "quantity"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"fills.csv is missing columns: {sorted(missing)}")

    return df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def plot_product(
    prices_df: pd.DataFrame,
    fills_df: pd.DataFrame,
    product: str,
    out_dir: Path,
    show_bid_ask: bool = True,
    annotate_qty: bool = False,
    show_plot: bool = False,
):
    px = prices_df[prices_df["product"] == product].copy()
    fl = fills_df[fills_df["symbol"] == product].copy()

    if px.empty:
        print(f"[skip] no price data for {product}")
        return

    fig, ax = plt.subplots(figsize=(13, 6))

    # price curve
    if "mid_price" in px.columns:
        ax.plot(px["timestamp"], px["mid_price"], label="mid_price", linewidth=1.6)
    else:
        # fallback: reconstruct from best bid/ask if possible
        if "bid_price_1" in px.columns and "ask_price_1" in px.columns:
            mid = 0.5 * (px["bid_price_1"] + px["ask_price_1"])
            ax.plot(px["timestamp"], mid, label="mid_price(reconstructed)", linewidth=1.6)

    # optional best bid / ask overlay
    if show_bid_ask and "bid_price_1" in px.columns and "ask_price_1" in px.columns:
        ax.plot(px["timestamp"], px["bid_price_1"], linestyle="--", alpha=0.6, label="bid_1")
        ax.plot(px["timestamp"], px["ask_price_1"], linestyle="--", alpha=0.6, label="ask_1")

    # fills
    buys = fl[fl["side"] == "BUY"]
    sells = fl[fl["side"] == "SELL"]

    if not buys.empty:
        ax.scatter(
            buys["timestamp"],
            buys["fill_price"],
            marker="^",
            s=70,
            label="BUY fills",
            zorder=5,
        )

    if not sells.empty:
        ax.scatter(
            sells["timestamp"],
            sells["fill_price"],
            marker="v",
            s=70,
            label="SELL fills",
            zorder=5,
        )

    # optional quantity annotations
    if annotate_qty:
        for _, row in buys.iterrows():
            ax.annotate(
                f"+{int(row['quantity'])}",
                (row["timestamp"], row["fill_price"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
            )
        for _, row in sells.iterrows():
            ax.annotate(
                f"-{int(row['quantity'])}",
                (row["timestamp"], row["fill_price"]),
                textcoords="offset points",
                xytext=(0, -12),
                ha="center",
                fontsize=8,
            )

    ax.set_title(f"{product}: price curve with executed trades")
    ax.set_xlabel("timestamp")
    ax.set_ylabel("price")
    ax.legend()
    ax.grid(True, alpha=0.25)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{product}_trades_on_price.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    if not show_plot:
        plt.close(fig)

    print(f"[saved] {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot fills on top of the historical price curve")
    parser.add_argument("--prices", required=True, help="Path to prices_round_*.csv")
    parser.add_argument("--fills", required=True, help="Path to fills.csv from your backtester")
    parser.add_argument("--out", default="plots", help="Output folder for png files")
    parser.add_argument("--product", default="", help="Optional single product to plot")
    parser.add_argument("--no-bid-ask", action="store_true", help="Hide best bid/ask overlay")
    parser.add_argument("--annotate-qty", action="store_true", help="Show fill quantities next to markers")
    parser.add_argument("--show", action="store_true", help="Display the plots in an interactive window")
    args = parser.parse_args()

    prices_df = load_prices(Path(args.prices))
    fills_df = load_fills(Path(args.fills))
    out_dir = Path(args.out)

    if args.product:
        products = [args.product]
    else:
        products = sorted(prices_df["product"].dropna().unique().tolist())

    for product in products:
        plot_product(
            prices_df=prices_df,
            fills_df=fills_df,
            product=product,
            out_dir=out_dir,
            show_bid_ask=not args.no_bid_ask,
            annotate_qty=args.annotate_qty,
            show_plot=args.show,
        )

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()