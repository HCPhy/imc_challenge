#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

import numpy as np
import pandas as pd


MICROCHIP_PRODUCTS = [
    "MICROCHIP_CIRCLE",
    "MICROCHIP_OVAL",
    "MICROCHIP_SQUARE",
    "MICROCHIP_RECTANGLE",
    "MICROCHIP_TRIANGLE",
]

SHORT_NAMES = {
    "MICROCHIP_CIRCLE": "CIRCLE",
    "MICROCHIP_OVAL": "OVAL",
    "MICROCHIP_SQUARE": "SQUARE",
    "MICROCHIP_RECTANGLE": "RECTANGLE",
    "MICROCHIP_TRIANGLE": "TRIANGLE",
}

BID_PRICE_COLS = ["bid_price_1", "bid_price_2", "bid_price_3"]
ASK_PRICE_COLS = ["ask_price_1", "ask_price_2", "ask_price_3"]
BID_VOLUME_COLS = ["bid_volume_1", "bid_volume_2", "bid_volume_3"]
ASK_VOLUME_COLS = ["ask_volume_1", "ask_volume_2", "ask_volume_3"]
DEFAULT_HORIZONS = (1, 5, 10, 50, 100)


def _require_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is required for plotting. Install this repo's requirements before using plot helpers."
        ) from exc
    return plt


@dataclass
class MicrochipAnalysis:
    frame: pd.DataFrame
    pricing_summary: pd.DataFrame
    next_step_summary: pd.DataFrame
    next_step_by_day: pd.DataFrame
    next_step_distribution_h1: pd.DataFrame
    level_corr: pd.DataFrame
    return_corr: pd.DataFrame
    output_paths: dict[str, Path] = field(default_factory=dict)


def find_repo_root(start: Path | str | None = None) -> Path:
    start_path = Path(start or Path.cwd()).resolve()
    for path in (start_path, *start_path.parents):
        if (path / "data" / "rounds" / "ROUND_5").exists():
            return path
    raise FileNotFoundError("Could not find data/rounds/ROUND_5 from the current working directory.")


def round5_files(root: Path | str | None, stem: str) -> list[Path]:
    root = find_repo_root(root)
    data_dir = root / "data" / "rounds" / "ROUND_5"
    files = sorted(
        data_dir.glob(f"{stem}_round_5_day_*.csv"),
        key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
    )
    if not files:
        raise FileNotFoundError(f"No {stem} files found in {data_dir}")
    return files


def _coerce_numeric(frame: pd.DataFrame, skip: Iterable[str] = ("product",)) -> pd.DataFrame:
    out = frame.copy()
    skip_set = set(skip)
    for col in out.columns:
        if col not in skip_set:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def load_microchip_quotes(
    root: Path | str | None = None,
    products: list[str] | None = None,
) -> pd.DataFrame:
    root = find_repo_root(root)
    products = products or MICROCHIP_PRODUCTS
    usecols = [
        "day",
        "timestamp",
        "product",
        *BID_PRICE_COLS,
        *BID_VOLUME_COLS,
        *ASK_PRICE_COLS,
        *ASK_VOLUME_COLS,
        "mid_price",
    ]
    frames = [pd.read_csv(path, sep=";", usecols=usecols) for path in round5_files(root, "prices")]
    quotes = pd.concat(frames, ignore_index=True)
    quotes = quotes[quotes["product"].isin(products)].copy()
    if quotes.empty:
        raise ValueError(f"No Microchip quote rows found for products={products}")

    quotes = _coerce_numeric(quotes)
    quotes["day"] = quotes["day"].astype(int)
    quotes["timestamp"] = quotes["timestamp"].astype(int)
    quotes[BID_VOLUME_COLS + ASK_VOLUME_COLS] = quotes[BID_VOLUME_COLS + ASK_VOLUME_COLS].fillna(0.0)

    quotes["best_bid"] = quotes["bid_price_1"]
    quotes["best_ask"] = quotes["ask_price_1"]
    quotes["mid_from_bbo"] = 0.5 * (quotes["best_bid"] + quotes["best_ask"])
    quotes["clean_mid"] = quotes["mid_from_bbo"].combine_first(quotes["mid_price"])
    quotes["spread"] = quotes["best_ask"] - quotes["best_bid"]
    quotes["half_spread"] = 0.5 * quotes["spread"]
    quotes["relative_spread_bp"] = 10_000.0 * quotes["spread"] / quotes["clean_mid"].replace(0, np.nan)

    quotes["top_bid_volume"] = quotes["bid_volume_1"]
    quotes["top_ask_volume"] = quotes["ask_volume_1"]
    quotes["top_total_volume"] = quotes["top_bid_volume"] + quotes["top_ask_volume"]
    quotes["book_bid_volume"] = quotes[BID_VOLUME_COLS].sum(axis=1)
    quotes["book_ask_volume"] = quotes[ASK_VOLUME_COLS].sum(axis=1)
    quotes["book_total_volume"] = quotes["book_bid_volume"] + quotes["book_ask_volume"]
    quotes["top_imbalance"] = (
        (quotes["top_bid_volume"] - quotes["top_ask_volume"])
        / quotes["top_total_volume"].replace(0, np.nan)
    )
    quotes["book_imbalance"] = (
        (quotes["book_bid_volume"] - quotes["book_ask_volume"])
        / quotes["book_total_volume"].replace(0, np.nan)
    )

    first_day = int(quotes["day"].min())
    quotes["plot_time"] = (quotes["day"] - first_day) * 1_000_000 + quotes["timestamp"]
    return quotes.sort_values(["day", "product", "timestamp"]).reset_index(drop=True)


def load_microchip_trades(
    root: Path | str | None = None,
    products: list[str] | None = None,
) -> pd.DataFrame:
    root = find_repo_root(root)
    products = products or MICROCHIP_PRODUCTS
    frames = []
    for path in round5_files(root, "trades"):
        day = int(path.stem.rsplit("_", 1)[-1])
        trades = pd.read_csv(path, sep=";")
        trades = trades[trades["symbol"].isin(products)].copy()
        if trades.empty:
            continue
        trades["day"] = day
        frames.append(trades)

    if not frames:
        return pd.DataFrame(
            columns=["day", "timestamp", "product", "trade_qty", "trade_count", "trade_vwap"]
        )

    trades = pd.concat(frames, ignore_index=True)
    trades["timestamp"] = pd.to_numeric(trades["timestamp"], errors="raise").astype(int)
    trades["quantity"] = pd.to_numeric(trades["quantity"], errors="coerce")
    trades["price"] = pd.to_numeric(trades["price"], errors="coerce")
    trades["notional"] = trades["price"] * trades["quantity"]

    grouped = (
        trades.groupby(["day", "timestamp", "symbol"], as_index=False)
        .agg(
            trade_qty=("quantity", "sum"),
            trade_count=("quantity", "size"),
            trade_notional=("notional", "sum"),
        )
        .rename(columns={"symbol": "product"})
    )
    grouped["trade_vwap"] = grouped["trade_notional"] / grouped["trade_qty"].replace(0, np.nan)
    return grouped.drop(columns=["trade_notional"]).sort_values(["day", "product", "timestamp"]).reset_index(drop=True)


def merge_trade_features(quotes: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    frame = quotes.merge(trades, on=["day", "timestamp", "product"], how="left")
    frame["trade_qty"] = frame["trade_qty"].fillna(0.0)
    frame["trade_count"] = frame["trade_count"].fillna(0.0)
    return frame.sort_values(["day", "product", "timestamp"]).reset_index(drop=True)


def add_next_step_features(
    frame: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    mid_col: str = "clean_mid",
) -> pd.DataFrame:
    out = frame.sort_values(["day", "product", "timestamp"]).copy()
    grouped = out.groupby(["day", "product"], sort=False)

    for horizon in horizons:
        future_mid = grouped[mid_col].shift(-horizon)
        out[f"fwd_mid_{horizon}"] = future_mid
        out[f"fwd_mid_change_{horizon}"] = future_mid - out[mid_col]
        out[f"fwd_mid_return_{horizon}"] = future_mid / out[mid_col] - 1.0
        out[f"fwd_mid_change_bp_{horizon}"] = 10_000.0 * out[f"fwd_mid_return_{horizon}"]
        out[f"fwd_abs_mid_change_{horizon}"] = out[f"fwd_mid_change_{horizon}"].abs()

    if 1 in horizons:
        out["next_mid"] = out["fwd_mid_1"]
        out["next_mid_change"] = out["fwd_mid_change_1"]
        out["next_mid_return"] = out["fwd_mid_return_1"]
        out["next_mid_change_bp"] = out["fwd_mid_change_bp_1"]
        out["next_bid_change"] = grouped["best_bid"].shift(-1) - out["best_bid"]
        out["next_ask_change"] = grouped["best_ask"].shift(-1) - out["best_ask"]
        out["next_spread_change"] = grouped["spread"].shift(-1) - out["spread"]
        out["next_mid_move"] = np.select(
            [out["next_mid_change"] > 0, out["next_mid_change"] < 0],
            ["up", "down"],
            default="flat",
        )

    return out.reset_index(drop=True)


def pricing_dynamics_summary(frame: pd.DataFrame) -> pd.DataFrame:
    summary = (
        frame.groupby(["product", "day"])
        .agg(
            rows=("timestamp", "size"),
            mid_start=("clean_mid", "first"),
            mid_end=("clean_mid", "last"),
            mid_min=("clean_mid", "min"),
            mid_mean=("clean_mid", "mean"),
            mid_max=("clean_mid", "max"),
            mid_std=("clean_mid", "std"),
            best_bid_mean=("best_bid", "mean"),
            best_ask_mean=("best_ask", "mean"),
            spread_min=("spread", "min"),
            spread_mean=("spread", "mean"),
            spread_median=("spread", "median"),
            spread_max=("spread", "max"),
            relative_spread_bp_mean=("relative_spread_bp", "mean"),
            top_bid_volume_mean=("top_bid_volume", "mean"),
            top_ask_volume_mean=("top_ask_volume", "mean"),
            book_bid_volume_mean=("book_bid_volume", "mean"),
            book_ask_volume_mean=("book_ask_volume", "mean"),
            top_imbalance_mean=("top_imbalance", "mean"),
            top_imbalance_std=("top_imbalance", "std"),
            trade_qty_sum=("trade_qty", "sum"),
            trade_count_sum=("trade_count", "sum"),
        )
        .reset_index()
    )
    summary["mid_change"] = summary["mid_end"] - summary["mid_start"]
    summary["mid_return_bp"] = 10_000.0 * (summary["mid_end"] / summary["mid_start"] - 1.0)
    return summary.sort_values(["product", "day"]).reset_index(drop=True)


def next_step_drift_summary(
    frame: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    group_cols: tuple[str, ...] = ("product",),
) -> pd.DataFrame:
    rows = []
    for horizon in horizons:
        cols = [*group_cols, f"fwd_mid_change_{horizon}", f"fwd_mid_change_bp_{horizon}"]
        valid = frame[cols].replace([np.inf, -np.inf], np.nan).dropna()
        for key, group in valid.groupby(list(group_cols), sort=True):
            if not isinstance(key, tuple):
                key = (key,)
            change = group[f"fwd_mid_change_{horizon}"]
            change_bp = group[f"fwd_mid_change_bp_{horizon}"]
            std = float(change.std(ddof=1))
            n = int(len(group))
            row = {col: value for col, value in zip(group_cols, key)}
            row.update(
                {
                    "horizon": int(horizon),
                    "n": n,
                    "mean_change": float(change.mean()),
                    "median_change": float(change.median()),
                    "std_change": std,
                    "mean_change_bp": float(change_bp.mean()),
                    "median_change_bp": float(change_bp.median()),
                    "mean_abs_change": float(change.abs().mean()),
                    "prob_up": float((change > 0.0).mean()),
                    "prob_down": float((change < 0.0).mean()),
                    "prob_flat": float((change == 0.0).mean()),
                    "t_stat_mean_change": float(change.mean() / (std / np.sqrt(n))) if n > 1 and std > 0 else np.nan,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows).sort_values([*group_cols, "horizon"]).reset_index(drop=True)


def next_step_distribution_table(
    frame: pd.DataFrame,
    *,
    horizon: int = 1,
    round_to: int = 4,
) -> pd.DataFrame:
    change_col = f"fwd_mid_change_{horizon}"
    valid = frame[["product", change_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    valid["change_bucket"] = valid[change_col].round(round_to)
    counts = (
        valid.groupby(["product", "change_bucket"], as_index=False)
        .agg(n=("change_bucket", "size"))
        .sort_values(["product", "change_bucket"])
        .reset_index(drop=True)
    )
    totals = counts.groupby("product")["n"].transform("sum")
    counts["probability"] = counts["n"] / totals
    counts["horizon"] = int(horizon)
    return counts[["product", "horizon", "change_bucket", "n", "probability"]]


def build_metric_matrix(
    frame: pd.DataFrame,
    *,
    metric: str = "clean_mid",
    products: list[str] | None = None,
) -> pd.DataFrame:
    products = products or MICROCHIP_PRODUCTS
    matrix = frame.pivot(index=["day", "timestamp"], columns="product", values=metric)
    return matrix.reindex(columns=products).sort_index()


def transform_metric_matrix(matrix: pd.DataFrame, transform: str = "levels") -> pd.DataFrame:
    if transform == "levels":
        features = matrix
    elif transform == "returns":
        features = matrix.groupby(level="day").pct_change(fill_method=None)
    elif transform == "log_returns":
        features = np.log(matrix).groupby(level="day").diff()
    elif transform == "diffs":
        features = matrix.groupby(level="day").diff()
    else:
        raise ValueError("transform must be one of: levels, returns, log_returns, diffs")
    return features.replace([np.inf, -np.inf], np.nan).dropna(how="all")


def correlation_matrix(
    frame: pd.DataFrame,
    *,
    transform: str = "levels",
    metric: str = "clean_mid",
    min_periods: int = 100,
    products: list[str] | None = None,
) -> pd.DataFrame:
    products = products or MICROCHIP_PRODUCTS
    matrix = build_metric_matrix(frame, metric=metric, products=products)
    features = transform_metric_matrix(matrix, transform=transform)
    return features.corr(min_periods=min_periods).reindex(index=products, columns=products)


def day_correlation_matrices(
    frame: pd.DataFrame,
    *,
    transform: str = "returns",
    metric: str = "clean_mid",
    min_periods: int = 100,
    products: list[str] | None = None,
) -> dict[int, pd.DataFrame]:
    return {
        int(day): correlation_matrix(
            day_frame,
            transform=transform,
            metric=metric,
            min_periods=min_periods,
            products=products,
        )
        for day, day_frame in frame.groupby("day", sort=True)
    }


def pair_correlation_table(corr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    products = list(corr.columns)
    for i, product_a in enumerate(products):
        for product_b in products[i + 1 :]:
            corr_value = corr.loc[product_a, product_b]
            rows.append(
                {
                    "product_a": product_a,
                    "product_b": product_b,
                    "correlation": corr_value,
                    "abs_correlation": abs(corr_value) if pd.notna(corr_value) else np.nan,
                }
            )
    return pd.DataFrame(rows).sort_values("abs_correlation", ascending=False).reset_index(drop=True)


def write_analysis_outputs(analysis: MicrochipAnalysis, cache_dir: Path) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "frame": cache_dir / "microchips_frame.csv.gz",
        "pricing_summary": cache_dir / "microchips_pricing_summary.csv",
        "next_step_summary": cache_dir / "microchips_next_step_summary.csv",
        "next_step_by_day": cache_dir / "microchips_next_step_by_day.csv",
        "next_step_distribution_h1": cache_dir / "microchips_next_step_distribution_h1.csv",
        "level_corr": cache_dir / "microchips_level_corr.csv",
        "return_corr": cache_dir / "microchips_return_corr.csv",
        "metadata": cache_dir / "microchips_metadata.json",
    }

    analysis.frame.to_csv(outputs["frame"], index=False)
    analysis.pricing_summary.to_csv(outputs["pricing_summary"], index=False)
    analysis.next_step_summary.to_csv(outputs["next_step_summary"], index=False)
    analysis.next_step_by_day.to_csv(outputs["next_step_by_day"], index=False)
    analysis.next_step_distribution_h1.to_csv(outputs["next_step_distribution_h1"], index=False)
    analysis.level_corr.to_csv(outputs["level_corr"])
    analysis.return_corr.to_csv(outputs["return_corr"])

    metadata = {
        "products": MICROCHIP_PRODUCTS,
        "rows": int(len(analysis.frame)),
        "days": [int(day) for day in sorted(analysis.frame["day"].unique())],
        "outputs": {key: str(path) for key, path in outputs.items() if key != "metadata"},
    }
    outputs["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    analysis.output_paths = outputs
    return outputs


def run_analysis(
    root: Path | str | None = None,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    write_cache: bool = False,
    cache_dir: Path | str | None = None,
) -> MicrochipAnalysis:
    root = find_repo_root(root)
    quotes = load_microchip_quotes(root)
    trades = load_microchip_trades(root)
    frame = merge_trade_features(quotes, trades)
    frame = add_next_step_features(frame, horizons=horizons)

    analysis = MicrochipAnalysis(
        frame=frame,
        pricing_summary=pricing_dynamics_summary(frame),
        next_step_summary=next_step_drift_summary(frame, horizons=horizons, group_cols=("product",)),
        next_step_by_day=next_step_drift_summary(frame, horizons=horizons, group_cols=("product", "day")),
        next_step_distribution_h1=next_step_distribution_table(frame, horizon=1),
        level_corr=correlation_matrix(frame, transform="levels"),
        return_corr=correlation_matrix(frame, transform="returns"),
    )

    if write_cache:
        out_dir = Path(cache_dir) if cache_dir is not None else root / "research" / "round5" / "cache" / "microchips"
        write_analysis_outputs(analysis, out_dir)

    return analysis


def _select_plot_data(frame: pd.DataFrame, day: int | None = None, stride: int = 1) -> tuple[pd.DataFrame, str]:
    data = frame.copy()
    x_col = "plot_time"
    if day is not None:
        data = data[data["day"] == int(day)].copy()
        x_col = "timestamp"
    if stride > 1:
        keep = data.groupby(["day", "product"]).cumcount().mod(stride).eq(0)
        data = data[keep].reset_index(drop=True)
    if data.empty:
        raise ValueError(f"No Microchip rows available for day={day!r}.")
    return data, x_col


def _add_day_markers(ax, data: pd.DataFrame, x_col: str) -> None:
    if x_col != "plot_time":
        return
    for day, x_value in data.groupby("day")[x_col].min().sort_index().items():
        ax.axvline(x_value, color="0.25", lw=0.7, alpha=0.45)
        ax.text(
            x_value,
            0.98,
            f"day {int(day)}",
            transform=ax.get_xaxis_transform(),
            ha="left",
            va="top",
            fontsize=8,
            color="0.25",
        )


def plot_pricing_dynamics(
    frame: pd.DataFrame,
    *,
    products: list[str] | None = None,
    day: int | None = 4,
    stride: int = 1,
):
    plt = _require_pyplot()
    products = products or MICROCHIP_PRODUCTS
    data, x_col = _select_plot_data(frame, day=day, stride=stride)
    fig, axes = plt.subplots(len(products), 1, figsize=(18, 2.7 * len(products)), sharex=True, constrained_layout=True)
    if len(products) == 1:
        axes = [axes]

    for idx, (ax, product) in enumerate(zip(axes, products)):
        product_data = data[data["product"] == product].sort_values(x_col)
        x = product_data[x_col].to_numpy()
        ax.fill_between(
            x,
            product_data["best_bid"].to_numpy(),
            product_data["best_ask"].to_numpy(),
            color="#b8bec9",
            alpha=0.22,
            linewidth=0,
            label="bid-ask band" if idx == 0 else None,
        )
        ax.plot(x, product_data["best_bid"], color="#1f77b4", lw=0.75, alpha=0.85, label="best bid" if idx == 0 else None)
        ax.plot(x, product_data["best_ask"], color="#d62728", lw=0.75, alpha=0.85, label="best ask" if idx == 0 else None)
        ax.plot(x, product_data["clean_mid"], color="#111111", lw=1.0, alpha=0.9, label="mid" if idx == 0 else None)
        _add_day_markers(ax, product_data, x_col)
        ax.set_title(product, loc="left", fontsize=10)
        ax.set_ylabel("price")
        ax.margins(x=0)

    title_day = "days 2-4" if day is None else f"day {int(day)}"
    fig.suptitle(f"Microchip top-of-book pricing dynamics ({title_day})", fontsize=14)
    axes[0].legend(loc="upper right", ncols=4, fontsize=8)
    axes[-1].set_xlabel("timestamp" if day is not None else "continuous timestamp")
    return fig, axes


def plot_volume_and_spread(
    frame: pd.DataFrame,
    *,
    products: list[str] | None = None,
    day: int | None = 4,
    stride: int = 1,
    show_book_depth: bool = True,
):
    plt = _require_pyplot()
    products = products or MICROCHIP_PRODUCTS
    data, x_col = _select_plot_data(frame, day=day, stride=stride)
    fig, axes = plt.subplots(len(products), 1, figsize=(18, 2.7 * len(products)), sharex=True, constrained_layout=True)
    if len(products) == 1:
        axes = [axes]

    spread_handles, spread_labels = [], []
    for idx, (ax, product) in enumerate(zip(axes, products)):
        product_data = data[data["product"] == product].sort_values(x_col)
        x = product_data[x_col].to_numpy()
        spread_ax = ax.twinx()
        ax.plot(x, product_data["top_bid_volume"], color="#1f77b4", lw=0.8, alpha=0.85, label="top bid vol" if idx == 0 else None)
        ax.plot(x, product_data["top_ask_volume"], color="#d62728", lw=0.8, alpha=0.85, label="top ask vol" if idx == 0 else None)
        if show_book_depth:
            ax.plot(x, product_data["book_bid_volume"], color="#1f77b4", lw=0.7, alpha=0.35, ls=":", label="book bid depth" if idx == 0 else None)
            ax.plot(x, product_data["book_ask_volume"], color="#d62728", lw=0.7, alpha=0.35, ls=":", label="book ask depth" if idx == 0 else None)
        if product_data["trade_qty"].gt(0).any():
            trades = product_data[product_data["trade_qty"] > 0]
            ax.scatter(
                trades[x_col].to_numpy(),
                trades["trade_qty"].to_numpy(),
                color="#2ca02c",
                s=10,
                alpha=0.55,
                label="trade qty" if idx == 0 else None,
                zorder=4,
            )

        spread_ax.plot(x, product_data["spread"], color="#111111", lw=0.9, alpha=0.7, label="spread" if idx == 0 else None)
        if idx == 0:
            spread_handles, spread_labels = spread_ax.get_legend_handles_labels()
        spread_ax.set_ylabel("spread", color="#111111")
        spread_ax.tick_params(axis="y", labelcolor="#111111")
        _add_day_markers(ax, product_data, x_col)
        ax.set_title(product, loc="left", fontsize=10)
        ax.set_ylabel("volume")
        ax.margins(x=0)

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles + spread_handles, labels + spread_labels, loc="upper right", ncols=6, fontsize=8)
    title_day = "days 2-4" if day is None else f"day {int(day)}"
    fig.suptitle(f"Microchip volume, trade prints, and spread ({title_day})", fontsize=14)
    axes[-1].set_xlabel("timestamp" if day is not None else "continuous timestamp")
    return fig, axes


def plot_next_step_distribution(
    frame: pd.DataFrame,
    *,
    horizon: int = 1,
    products: list[str] | None = None,
    bins: int = 61,
    clip_quantile: float = 0.995,
):
    plt = _require_pyplot()
    products = products or MICROCHIP_PRODUCTS
    change_col = f"fwd_mid_change_{horizon}"
    valid = frame[["product", change_col]].replace([np.inf, -np.inf], np.nan).dropna()
    clip = float(valid[change_col].abs().quantile(clip_quantile)) if not valid.empty else 1.0
    if not np.isfinite(clip) or clip <= 0:
        clip = 1.0
    bin_edges = np.linspace(-clip, clip, bins)

    fig, axes = plt.subplots(len(products), 1, figsize=(12, 2.45 * len(products)), sharex=True, constrained_layout=True)
    if len(products) == 1:
        axes = [axes]

    for ax, product in zip(axes, products):
        values = valid.loc[valid["product"].eq(product), change_col].clip(-clip, clip)
        mean_value = values.mean()
        ax.hist(values, bins=bin_edges, color="#4c78a8", alpha=0.75)
        ax.axvline(0.0, color="#111111", lw=1.0, alpha=0.8)
        if pd.notna(mean_value):
            ax.axvline(mean_value, color="#d62728", lw=1.2, alpha=0.9, label=f"mean {mean_value:.4g}")
            ax.legend(loc="upper right", fontsize=8)
        ax.set_title(product, loc="left", fontsize=10)
        ax.set_ylabel("count")

    fig.suptitle(f"Microchip next-step mid change distribution, horizon={horizon}", fontsize=14)
    axes[-1].set_xlabel(f"future mid - current mid ({horizon} tick horizon)")
    return fig, axes


def plot_mean_drift_by_horizon(
    summary: pd.DataFrame,
    *,
    products: list[str] | None = None,
):
    plt = _require_pyplot()
    products = products or MICROCHIP_PRODUCTS
    wide = summary.pivot(index="product", columns="horizon", values="mean_change").reindex(products)
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    for product, row in wide.iterrows():
        ax.plot(row.index, row.values, marker="o", lw=1.2, label=SHORT_NAMES.get(product, product))
    ax.axhline(0.0, color="0.2", lw=0.8)
    ax.set_title("Microchip mean forward mid change by horizon")
    ax.set_xlabel("horizon in ticks")
    ax.set_ylabel("mean future mid - current mid")
    ax.legend(ncols=3, fontsize=8)
    return fig, ax


def plot_correlation_heatmap(
    corr: pd.DataFrame,
    *,
    title: str,
    ax=None,
    annotate: bool = True,
):
    plt = _require_pyplot()
    labels = [SHORT_NAMES.get(product, product) for product in corr.columns]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    image = ax.imshow(corr.to_numpy(dtype=float), cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    if annotate:
        for row in range(corr.shape[0]):
            for col in range(corr.shape[1]):
                value = corr.iloc[row, col]
                text_color = "white" if pd.notna(value) and abs(value) > 0.55 else "black"
                ax.text(col, row, f"{value:.2f}" if pd.notna(value) else "", ha="center", va="center", color=text_color, fontsize=9)
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="correlation")
    return ax


def plot_correlation_matrices(level_corr: pd.DataFrame, return_corr: pd.DataFrame):
    plt = _require_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    plot_correlation_heatmap(level_corr, title="Level correlation", ax=axes[0])
    plot_correlation_heatmap(return_corr, title="Return correlation", ax=axes[1])
    fig.suptitle("Microchip correlation matrices", fontsize=14)
    return fig, axes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute Microchip Round 5 pricing, drift, and correlation diagnostics.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for CSV outputs.")
    parser.add_argument("--no-cache", action="store_true", help="Do not write CSV outputs.")
    parser.add_argument(
        "--horizons",
        default="1,5,10,50,100",
        help="Comma-separated forward horizons to summarize, in ticks.",
    )
    parser.add_argument("--plot", action="store_true", help="Also write core diagnostic PNGs into the cache directory.")
    return parser.parse_args()


def _parse_horizons(raw: str) -> tuple[int, ...]:
    horizons = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not horizons:
        raise ValueError("At least one horizon is required.")
    return horizons


def main() -> int:
    args = parse_args()
    root = find_repo_root()
    horizons = _parse_horizons(args.horizons)
    cache_dir = args.cache_dir or root / "research" / "round5" / "cache" / "microchips"
    analysis = run_analysis(root, horizons=horizons, write_cache=not args.no_cache, cache_dir=cache_dir)

    print(f"rows: {len(analysis.frame):,}")
    print(f"days: {sorted(analysis.frame['day'].unique().tolist())}")
    print("\nPricing summary:")
    print(analysis.pricing_summary.round(4).to_string(index=False))
    print("\nNext-step drift, horizon=1:")
    h1 = analysis.next_step_summary[analysis.next_step_summary["horizon"].eq(1)]
    print(h1[["product", "n", "mean_change", "mean_change_bp", "prob_up", "prob_down", "prob_flat", "t_stat_mean_change"]].to_string(index=False))
    print("\nLevel correlations:")
    print(analysis.level_corr.round(3).to_string())
    print("\nReturn correlations:")
    print(analysis.return_corr.round(3).to_string())

    if not args.no_cache:
        print(f"\nwrote cache: {cache_dir}")

    if args.plot:
        os.environ.setdefault("MPLBACKEND", "Agg")
        plt = _require_pyplot()
        cache_dir.mkdir(parents=True, exist_ok=True)
        figures = [
            (plot_pricing_dynamics(analysis.frame, day=4)[0], cache_dir / "microchips_pricing_day4.png"),
            (plot_volume_and_spread(analysis.frame, day=4)[0], cache_dir / "microchips_volume_spread_day4.png"),
            (plot_next_step_distribution(analysis.frame, horizon=1)[0], cache_dir / "microchips_next_step_h1.png"),
            (plot_mean_drift_by_horizon(analysis.next_step_summary)[0], cache_dir / "microchips_drift_by_horizon.png"),
            (plot_correlation_matrices(analysis.level_corr, analysis.return_corr)[0], cache_dir / "microchips_correlations.png"),
        ]
        for fig, path in figures:
            fig.savefig(path, dpi=160)
            plt.close(fig)
            print(f"wrote plot: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
