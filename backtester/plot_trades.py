#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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

    df = df.sort_values(["product", "timestamp"]).reset_index(drop=True)
    return add_plot_mid_price(df, prices_path)


def add_plot_mid_price(df: pd.DataFrame, prices_path: Path) -> pd.DataFrame:
    df = df.copy()

    for col in ("bid_price_1", "ask_price_1", "mid_price"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    raw_mid = df["mid_price"] if "mid_price" in df.columns else pd.Series(pd.NA, index=df.index)
    zero_mid_count = int(raw_mid.eq(0).sum()) if "mid_price" in df.columns else 0

    if {"bid_price_1", "ask_price_1"}.issubset(df.columns):
        two_sided = df["bid_price_1"].notna() & df["ask_price_1"].notna()
        df["_plot_mid_base"] = ((df["bid_price_1"] + df["ask_price_1"]) / 2).where(two_sided)
    elif "mid_price" in df.columns:
        df["_plot_mid_base"] = raw_mid.where(raw_mid > 0)
    else:
        df["_plot_mid_base"] = pd.NA

    group_cols = ["product"]
    if "day" in df.columns:
        group_cols.append("day")

    df["plot_mid_price"] = df.groupby(group_cols, sort=False)["_plot_mid_base"].transform(
        lambda s: s.ffill().bfill()
    )

    if "mid_price" in df.columns:
        df["plot_mid_price"] = df["plot_mid_price"].fillna(raw_mid.where(raw_mid > 0))

    df = df.drop(columns=["_plot_mid_base"])

    if zero_mid_count:
        print(f"[cleaned] ignored {zero_mid_count} zero mid_price rows in {prices_path}")

    return df


def load_fills(fills_path: Path) -> pd.DataFrame:
    df = read_csv_auto(fills_path).copy()

    expected = {"timestamp", "symbol", "side", "fill_price", "quantity"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"fills.csv is missing columns: {sorted(missing)}")

    return df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def load_equity(equity_path: Path) -> pd.DataFrame:
    df = read_csv_auto(equity_path).copy()
    if "timestamp" not in df.columns:
        raise ValueError(f"'timestamp' column not found in {equity_path}")

    for col in df.columns:
        if col != "timestamp":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.sort_values("timestamp").reset_index(drop=True)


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
    if "plot_mid_price" in px.columns:
        ax.plot(px["timestamp"], px["plot_mid_price"], label="clean_mid", linewidth=1.6)
    elif "mid_price" in px.columns:
        ax.plot(px["timestamp"], px["mid_price"].where(px["mid_price"] > 0), label="mid_price", linewidth=1.6)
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


def plot_equity_curve(
    equity_df: pd.DataFrame,
    products: list[str],
    out_dir: Path,
    show_plot: bool = False,
):
    if equity_df.empty:
        print("[skip] no equity data")
        return

    fig, ax = plt.subplots(figsize=(13, 5))

    if "total_equity" in equity_df.columns:
        ax.plot(
            equity_df["timestamp"],
            equity_df["total_equity"],
            label="total_equity",
            linewidth=2.0,
            color="black",
        )

    for product in products:
        col = f"equity_{product}"
        if col not in equity_df.columns:
            continue
        if equity_df[col].notna().sum() == 0:
            continue
        ax.plot(equity_df["timestamp"], equity_df[col], label=col, linewidth=1.2, alpha=0.8)

    ax.axhline(0, color="gray", linewidth=0.8, alpha=0.7)
    ax.set_title("Equity curve")
    ax.set_xlabel("timestamp")
    ax.set_ylabel("mark-to-market equity")
    ax.legend()
    ax.grid(True, alpha=0.25)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "equity_curve.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    if not show_plot:
        plt.close(fig)

    print(f"[saved] {out_path}")


def plot_position_curve(
    equity_df: pd.DataFrame,
    products: list[str],
    out_dir: Path,
    show_plot: bool = False,
):
    if equity_df.empty:
        print("[skip] no equity data for position chart")
        return

    pos_cols = [f"position_{p}" for p in products if f"position_{p}" in equity_df.columns]
    if not pos_cols:
        print("[skip] no position columns in equity_curve.csv")
        return

    fig, ax = plt.subplots(figsize=(13, 4))

    for col in pos_cols:
        label = col.replace("position_", "")
        ax.plot(equity_df["timestamp"], equity_df[col], label=label, linewidth=1.2)

    ax.axhline(0, color="gray", linewidth=0.8, alpha=0.7)
    ax.set_title("Position over time")
    ax.set_xlabel("timestamp")
    ax.set_ylabel("position (units)")
    ax.legend()
    ax.grid(True, alpha=0.25)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "position_curve.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    if not show_plot:
        plt.close(fig)

    print(f"[saved] {out_path}")


def fills_with_mid(prices_df: pd.DataFrame, fills_df: pd.DataFrame, product: str) -> pd.DataFrame:
    px = prices_df.loc[
        prices_df["product"].eq(product),
        ["timestamp", "product", "plot_mid_price"],
    ].copy()
    fl = fills_df.loc[fills_df["symbol"].eq(product)].copy()

    if px.empty or fl.empty:
        return pd.DataFrame()

    fl["fill_price"] = pd.to_numeric(fl["fill_price"], errors="coerce")
    fl["quantity"] = pd.to_numeric(fl["quantity"], errors="coerce").fillna(0)

    merged = fl.merge(
        px.rename(columns={"product": "symbol"}),
        on=["timestamp", "symbol"],
        how="left",
        validate="many_to_one",
    )
    merged = merged.dropna(subset=["fill_price", "plot_mid_price"]).copy()
    merged["mid_offset"] = merged["fill_price"] - merged["plot_mid_price"]
    merged["signed_edge"] = np.where(
        merged["side"].eq("BUY"),
        merged["plot_mid_price"] - merged["fill_price"],
        merged["fill_price"] - merged["plot_mid_price"],
    )
    return merged


def offset_bins(offsets: pd.Series) -> np.ndarray:
    lo = float(offsets.min())
    hi = float(offsets.max())
    if not math.isfinite(lo) or not math.isfinite(hi):
        return np.array([-0.5, 0.5])
    if lo == hi:
        lo -= 1
        hi += 1
    return np.arange(math.floor(lo) - 0.5, math.ceil(hi) + 1.5, 1.0)


def plot_trade_mid_distribution(
    prices_df: pd.DataFrame,
    fills_df: pd.DataFrame,
    product: str,
    out_dir: Path,
    show_plot: bool = False,
):
    merged = fills_with_mid(prices_df, fills_df, product)
    if merged.empty:
        print(f"[skip] no fills with clean mid for {product}")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    bins = offset_bins(merged["mid_offset"])

    for side, color in [("BUY", "tab:green"), ("SELL", "tab:red")]:
        side_rows = merged[merged["side"].eq(side)]
        if side_rows.empty:
            continue
        ax.hist(
            side_rows["mid_offset"],
            bins=bins,
            weights=side_rows["quantity"],
            alpha=0.55,
            label=f"{side} volume",
            color=color,
            edgecolor="white",
        )

    ax.axvline(0, color="black", linewidth=1.0, alpha=0.8)
    ax.set_title(f"{product}: fill price minus clean mid")
    ax.set_xlabel("fill_price - clean_mid")
    ax.set_ylabel("filled volume")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)

    filled_volume = float(merged["quantity"].sum())
    avg_offset = float(np.average(merged["mid_offset"], weights=merged["quantity"]))
    avg_edge = float(np.average(merged["signed_edge"], weights=merged["quantity"]))
    stats = f"fills={len(merged)}\nvolume={filled_volume:.0f}\navg offset={avg_offset:.2f}\navg edge={avg_edge:.2f}"
    ax.text(
        0.98,
        0.95,
        stats,
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85, "edgecolor": "lightgray"},
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{product}_fill_offset_distribution.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    if not show_plot:
        plt.close(fig)

    print(f"[saved] {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot fills on top of the historical price curve")
    parser.add_argument("--prices", required=True, help="Path to prices_round_*.csv")
    parser.add_argument("--fills", required=True, help="Path to fills.csv from your backtester")
    parser.add_argument("--equity", default="", help="Optional equity_curve.csv from your backtester")
    parser.add_argument("--out", default="plots", help="Output folder for png files")
    parser.add_argument("--product", default="", help="Optional single product to plot")
    parser.add_argument("--no-bid-ask", action="store_true", help="Hide best bid/ask overlay")
    parser.add_argument("--annotate-qty", action="store_true", help="Show fill quantities next to markers")
    parser.add_argument("--show", action="store_true", help="Display the plots in an interactive window")
    args = parser.parse_args()

    prices_df = load_prices(Path(args.prices))
    fills_df = load_fills(Path(args.fills))
    equity_df = load_equity(Path(args.equity)) if args.equity else None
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
        plot_trade_mid_distribution(
            prices_df=prices_df,
            fills_df=fills_df,
            product=product,
            out_dir=out_dir,
            show_plot=args.show,
        )

    if equity_df is not None:
        plot_equity_curve(
            equity_df=equity_df,
            products=products,
            out_dir=out_dir,
            show_plot=args.show,
        )
        plot_position_curve(
            equity_df=equity_df,
            products=products,
            out_dir=out_dir,
            show_plot=args.show,
        )

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
