#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OXYGEN_PRODUCTS = [
    "OXYGEN_SHAKE_MORNING_BREATH",
    "OXYGEN_SHAKE_EVENING_BREATH",
    "OXYGEN_SHAKE_MINT",
    "OXYGEN_SHAKE_CHOCOLATE",
    "OXYGEN_SHAKE_GARLIC",
]

SHORT_NAMES = {
    "OXYGEN_SHAKE_MORNING_BREATH": "MORNING",
    "OXYGEN_SHAKE_EVENING_BREATH": "EVENING",
    "OXYGEN_SHAKE_MINT": "MINT",
    "OXYGEN_SHAKE_CHOCOLATE": "CHOC",
    "OXYGEN_SHAKE_GARLIC": "GARLIC",
}

VOLUME_FEATURES = [
    "spread",
    "relative_spread_bp",
    "top_total_volume",
    "book_total_volume",
    "top_imbalance",
    "book_imbalance",
    "trade_qty",
]


def find_repo_root(start: Path | str | None = None) -> Path:
    start = Path(start or Path.cwd()).resolve()
    for path in (start, *start.parents):
        if (path / "data" / "rounds" / "ROUND_5").exists():
            return path
    raise FileNotFoundError("Could not find data/rounds/ROUND_5 from the current working directory.")


def round5_files(root: Path, stem: str) -> list[Path]:
    data_dir = root / "data" / "rounds" / "ROUND_5"
    files = sorted(
        data_dir.glob(f"{stem}_round_5_day_*.csv"),
        key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
    )
    if not files:
        raise FileNotFoundError(f"No {stem} files found in {data_dir}")
    return files


def load_oxygen_quotes(root: Path | None = None) -> pd.DataFrame:
    root = find_repo_root(root)
    usecols = [
        "day",
        "timestamp",
        "product",
        "bid_price_1",
        "ask_price_1",
        "bid_volume_1",
        "ask_volume_1",
        "bid_volume_2",
        "ask_volume_2",
        "bid_volume_3",
        "ask_volume_3",
        "mid_price",
    ]
    frames = [pd.read_csv(path, sep=";", usecols=usecols) for path in round5_files(root, "prices")]
    quotes = pd.concat(frames, ignore_index=True)
    quotes = quotes[quotes["product"].isin(OXYGEN_PRODUCTS)].copy()

    numeric_columns = [col for col in quotes.columns if col != "product"]
    for col in numeric_columns:
        quotes[col] = pd.to_numeric(quotes[col], errors="coerce")
    quotes["day"] = quotes["day"].astype(int)
    quotes["timestamp"] = quotes["timestamp"].astype(int)

    visible_volume_cols = [
        "bid_volume_1",
        "ask_volume_1",
        "bid_volume_2",
        "ask_volume_2",
        "bid_volume_3",
        "ask_volume_3",
    ]
    quotes[visible_volume_cols] = quotes[visible_volume_cols].fillna(0.0)
    quotes["spread"] = quotes["ask_price_1"] - quotes["bid_price_1"]
    quotes["relative_spread_bp"] = 10_000.0 * quotes["spread"] / quotes["mid_price"]
    quotes["top_bid_volume"] = quotes["bid_volume_1"]
    quotes["top_ask_volume"] = quotes["ask_volume_1"]
    quotes["top_total_volume"] = quotes["bid_volume_1"] + quotes["ask_volume_1"]
    quotes["book_bid_volume"] = quotes[["bid_volume_1", "bid_volume_2", "bid_volume_3"]].sum(axis=1)
    quotes["book_ask_volume"] = quotes[["ask_volume_1", "ask_volume_2", "ask_volume_3"]].sum(axis=1)
    quotes["book_total_volume"] = quotes["book_bid_volume"] + quotes["book_ask_volume"]
    quotes["top_imbalance"] = (
        (quotes["top_bid_volume"] - quotes["top_ask_volume"]) / quotes["top_total_volume"].replace(0, np.nan)
    )
    quotes["book_imbalance"] = (
        (quotes["book_bid_volume"] - quotes["book_ask_volume"]) / quotes["book_total_volume"].replace(0, np.nan)
    )
    return quotes.sort_values(["day", "product", "timestamp"]).reset_index(drop=True)


def load_oxygen_trades(root: Path | None = None) -> pd.DataFrame:
    root = find_repo_root(root)
    frames = []
    for path in round5_files(root, "trades"):
        day = int(path.stem.rsplit("_", 1)[-1])
        trades = pd.read_csv(path, sep=";")
        trades = trades[trades["symbol"].isin(OXYGEN_PRODUCTS)].copy()
        trades["day"] = day
        frames.append(trades)
    if not frames:
        return pd.DataFrame(columns=["day", "timestamp", "product", "trade_qty", "trade_count", "trade_vwap"])

    trades = pd.concat(frames, ignore_index=True)
    trades["timestamp"] = pd.to_numeric(trades["timestamp"], errors="raise").astype(int)
    trades["quantity"] = pd.to_numeric(trades["quantity"], errors="coerce")
    trades["price"] = pd.to_numeric(trades["price"], errors="coerce")
    grouped = (
        trades.groupby(["day", "timestamp", "symbol"], as_index=False)
        .agg(
            trade_qty=("quantity", "sum"),
            trade_count=("quantity", "size"),
            trade_vwap=("price", lambda series: np.average(series, weights=trades.loc[series.index, "quantity"])),
        )
        .rename(columns={"symbol": "product"})
    )
    return grouped.sort_values(["day", "product", "timestamp"]).reset_index(drop=True)


def build_volume_return_frame(root: Path | None = None, horizons: tuple[int, ...] = (1, 5, 10, 50, 100, 500, 1000)) -> pd.DataFrame:
    quotes = load_oxygen_quotes(root)
    trades = load_oxygen_trades(root)
    frame = quotes.merge(trades, on=["day", "timestamp", "product"], how="left")
    frame["trade_qty"] = frame["trade_qty"].fillna(0.0)
    frame["trade_count"] = frame["trade_count"].fillna(0.0)

    grouped = frame.groupby(["day", "product"], sort=False)
    for horizon in horizons:
        future_mid = grouped["mid_price"].shift(-horizon)
        past_mid = grouped["mid_price"].shift(horizon)
        frame[f"fwd_return_{horizon}"] = future_mid / frame["mid_price"] - 1.0
        frame[f"fwd_abs_return_{horizon}"] = frame[f"fwd_return_{horizon}"].abs()
        frame[f"past_return_{horizon}"] = frame["mid_price"] / past_mid - 1.0
        frame[f"past_abs_return_{horizon}"] = frame[f"past_return_{horizon}"].abs()
    return frame


def common_volume_diagnostics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in ["top_total_volume", "book_total_volume", "top_imbalance", "book_imbalance", "trade_qty"]:
        pivot = frame.pivot_table(index=["day", "timestamp"], columns="product", values=feature, aggfunc="first")
        rows.append(
            {
                "feature": feature,
                "same_across_products_at_timestamp": bool((pivot.nunique(axis=1, dropna=False) <= 1).all()),
                "mean_cross_product_std": float(pivot.std(axis=1).fillna(0.0).mean()),
                "max_cross_product_std": float(pivot.std(axis=1).fillna(0.0).max()),
            }
        )
    return pd.DataFrame(rows)


def correlation_table(
    frame: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 5, 10, 50, 100, 500, 1000),
    features: list[str] | None = None,
) -> pd.DataFrame:
    features = features or VOLUME_FEATURES
    rows = []
    groups = [("ALL", frame), *[(SHORT_NAMES[product], group) for product, group in frame.groupby("product", sort=True)]]
    for product_label, group in groups:
        for horizon in horizons:
            for feature in features:
                needed = [
                    feature,
                    f"fwd_return_{horizon}",
                    f"fwd_abs_return_{horizon}",
                    f"past_return_{horizon}",
                    f"past_abs_return_{horizon}",
                ]
                valid = group[needed].replace([np.inf, -np.inf], np.nan).dropna()
                rows.append(
                    {
                        "product": product_label,
                        "horizon": int(horizon),
                        "feature": feature,
                        "n": int(len(valid)),
                        "corr_fwd_return": float(valid[feature].corr(valid[f"fwd_return_{horizon}"])) if len(valid) else np.nan,
                        "corr_fwd_abs_return": float(valid[feature].corr(valid[f"fwd_abs_return_{horizon}"])) if len(valid) else np.nan,
                        "corr_past_return": float(valid[feature].corr(valid[f"past_return_{horizon}"])) if len(valid) else np.nan,
                        "corr_past_abs_return": float(valid[feature].corr(valid[f"past_abs_return_{horizon}"])) if len(valid) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def imbalance_bin_table(frame: pd.DataFrame, horizon: int = 1, bins: int = 10) -> pd.DataFrame:
    valid = frame[["top_imbalance", f"fwd_return_{horizon}", f"fwd_abs_return_{horizon}"]].dropna().copy()
    valid["bin"] = pd.qcut(valid["top_imbalance"], q=bins, duplicates="drop")
    grouped = valid.groupby("bin", observed=True)
    out = grouped.agg(
        n=("top_imbalance", "size"),
        mean_imbalance=("top_imbalance", "mean"),
        mean_fwd_return_bp=(f"fwd_return_{horizon}", lambda series: 10_000.0 * series.mean()),
        mean_abs_fwd_return_bp=(f"fwd_abs_return_{horizon}", lambda series: 10_000.0 * series.mean()),
        positive_return_rate=(f"fwd_return_{horizon}", lambda series: float((series > 0).mean())),
    ).reset_index(drop=True)
    out.insert(0, "horizon", int(horizon))
    return out


def imbalance_sign_table(
    frame: pd.DataFrame,
    *,
    feature: str = "top_imbalance",
    horizons: tuple[int, ...] = (1, 5, 10, 50, 100),
) -> pd.DataFrame:
    rows = []
    for horizon in horizons:
        valid = frame[[feature, f"fwd_return_{horizon}", f"fwd_abs_return_{horizon}"]].dropna().copy()
        valid["side"] = np.where(valid[feature] > 0.0, "positive", np.where(valid[feature] < 0.0, "negative", "zero"))
        for side, group in valid.groupby("side", sort=False):
            rows.append(
                {
                    "feature": feature,
                    "horizon": int(horizon),
                    "side": side,
                    "n": int(len(group)),
                    "mean_feature": float(group[feature].mean()),
                    "mean_fwd_return_bp": float(10_000.0 * group[f"fwd_return_{horizon}"].mean()),
                    "mean_abs_fwd_return_bp": float(10_000.0 * group[f"fwd_abs_return_{horizon}"].mean()),
                    "positive_return_rate": float((group[f"fwd_return_{horizon}"] > 0.0).mean()),
                }
            )
    side_order = {"negative": 0, "zero": 1, "positive": 2}
    out = pd.DataFrame(rows)
    out["side_order"] = out["side"].map(side_order)
    return out.sort_values(["feature", "horizon", "side_order"]).drop(columns=["side_order"]).reset_index(drop=True)


def plot_correlation_summary(corr: pd.DataFrame, output_path: Path | None = None) -> plt.Figure:
    all_corr = corr[corr["product"].eq("ALL")].copy()
    features = VOLUME_FEATURES
    horizons = sorted(all_corr["horizon"].unique())
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, constrained_layout=True)
    for feature in features:
        sub = all_corr[all_corr["feature"].eq(feature)].sort_values("horizon")
        axes[0].plot(sub["horizon"], sub["corr_fwd_return"], marker="o", lw=1.0, label=feature)
        axes[1].plot(sub["horizon"], sub["corr_fwd_abs_return"], marker="o", lw=1.0, label=feature)
    axes[0].axhline(0, color="#111827", lw=0.8)
    axes[1].axhline(0, color="#111827", lw=0.8)
    axes[0].set_title("Oxygen volume feature correlation with future signed returns")
    axes[1].set_title("Oxygen volume feature correlation with future absolute returns")
    axes[1].set_xlabel("forward horizon in ticks")
    axes[0].set_ylabel("Pearson corr")
    axes[1].set_ylabel("Pearson corr")
    axes[0].set_xscale("log")
    axes[0].set_xticks(horizons)
    axes[0].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[0].legend(ncols=3, fontsize=8)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)
    return fig


def plot_imbalance_signs(sign_table: pd.DataFrame, output_path: Path | None = None) -> plt.Figure:
    top = sign_table[sign_table["feature"].eq("top_imbalance")].copy()
    horizons = sorted(top["horizon"].unique())
    side_order = ["negative", "zero", "positive"]
    colors = {"negative": "#dc2626", "zero": "#64748b", "positive": "#16a34a"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    width = 0.24
    x = np.arange(len(horizons))
    for offset_idx, side in enumerate(side_order):
        sub = top[top["side"].eq(side)].set_index("horizon").reindex(horizons)
        offset = (offset_idx - 1) * width
        axes[0].bar(x + offset, sub["mean_fwd_return_bp"], width=width, color=colors[side], label=side)
        axes[1].bar(x + offset, sub["positive_return_rate"], width=width, color=colors[side], label=side)

    axes[0].axhline(0, color="#111827", lw=0.8)
    axes[1].axhline(0.5, color="#111827", lw=0.8)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([str(horizon) for horizon in horizons])
        ax.set_xlabel("forward horizon in ticks")
        ax.legend(fontsize=8)
    axes[0].set_title("Future return by top imbalance sign")
    axes[1].set_title("Positive return rate by top imbalance sign")
    axes[0].set_ylabel("mean future return, bp")
    axes[1].set_ylabel("positive return rate")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)
    return fig


def plot_imbalance_bins(bin_table: pd.DataFrame, output_path: Path | None = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)
    x = np.arange(len(bin_table))
    axes[0].bar(x, bin_table["mean_fwd_return_bp"], color="#2563eb", alpha=0.85)
    axes[1].bar(x, bin_table["positive_return_rate"], color="#0f766e", alpha=0.85)
    axes[0].axhline(0, color="#111827", lw=0.8)
    axes[1].axhline(0.5, color="#111827", lw=0.8)
    labels = [f"{value:.2f}" for value in bin_table["mean_imbalance"]]
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_xlabel("mean top imbalance in bin")
    axes[0].set_title(f"Mean future return by top imbalance bin, h={int(bin_table['horizon'].iloc[0])}")
    axes[1].set_title(f"Positive future return rate by top imbalance bin, h={int(bin_table['horizon'].iloc[0])}")
    axes[0].set_ylabel("mean future return, bp")
    axes[1].set_ylabel("positive return rate")
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)
    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check Oxygen book/trade volume relationship to returns.")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = find_repo_root()
    output_dir = args.output_dir or root / "research" / "round5" / "cache" / "oxygen_volume_return"
    output_dir.mkdir(parents=True, exist_ok=True)

    horizons = (1, 5, 10, 50, 100, 500, 1000)
    frame = build_volume_return_frame(root, horizons=horizons)
    diagnostics = common_volume_diagnostics(frame)
    corr = correlation_table(frame, horizons=horizons)
    sign_table = pd.concat(
        [
            imbalance_sign_table(frame, feature="top_imbalance"),
            imbalance_sign_table(frame, feature="book_imbalance"),
        ],
        ignore_index=True,
    )
    bins_h1 = imbalance_bin_table(frame, horizon=1, bins=10)
    bins_h10 = imbalance_bin_table(frame, horizon=10, bins=10)

    diagnostics.to_csv(output_dir / "common_volume_diagnostics.csv", index=False)
    corr.to_csv(output_dir / "volume_return_correlations.csv", index=False)
    sign_table.to_csv(output_dir / "imbalance_sign_forward_returns.csv", index=False)
    bins_h1.to_csv(output_dir / "top_imbalance_bins_h1.csv", index=False)
    bins_h10.to_csv(output_dir / "top_imbalance_bins_h10.csv", index=False)
    plot_correlation_summary(corr, output_dir / "volume_return_correlations.png")
    plot_imbalance_signs(sign_table, output_dir / "top_imbalance_sign_forward_returns.png")
    plot_imbalance_bins(bins_h1, output_dir / "top_imbalance_bins_h1.png")
    plot_imbalance_bins(bins_h10, output_dir / "top_imbalance_bins_h10.png")

    print(f"wrote: {output_dir / 'common_volume_diagnostics.csv'}")
    print(f"wrote: {output_dir / 'volume_return_correlations.csv'}")
    print(f"wrote: {output_dir / 'imbalance_sign_forward_returns.csv'}")
    print(f"wrote: {output_dir / 'volume_return_correlations.png'}")
    print(f"wrote: {output_dir / 'top_imbalance_sign_forward_returns.png'}")
    print(f"wrote: {output_dir / 'top_imbalance_bins_h1.png'}")
    print()
    print("Common-volume diagnostics:")
    print(diagnostics.to_string(index=False))
    print()
    print("ALL-products correlations:")
    display_cols = ["horizon", "feature", "corr_fwd_return", "corr_fwd_abs_return", "corr_past_return", "corr_past_abs_return"]
    print(corr[corr["product"].eq("ALL")][display_cols].round(6).to_string(index=False))
    print()
    print("Top-imbalance sign event table:")
    print(sign_table[sign_table["feature"].eq("top_imbalance")].round(6).to_string(index=False))
    print()
    print("Strongest product-level absolute correlations:")
    product_corr = corr[~corr["product"].eq("ALL")].copy()
    product_corr["max_abs"] = product_corr[
        ["corr_fwd_return", "corr_fwd_abs_return", "corr_past_return", "corr_past_abs_return"]
    ].abs().max(axis=1)
    print(product_corr.sort_values("max_abs", ascending=False).head(15).round(6).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
