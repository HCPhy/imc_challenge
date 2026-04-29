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


UV_VISOR_PRODUCTS = [
    "UV_VISOR_YELLOW",
    "UV_VISOR_AMBER",
    "UV_VISOR_ORANGE",
    "UV_VISOR_RED",
    "UV_VISOR_MAGENTA",
]

SHORT_NAMES = {
    "UV_VISOR_YELLOW": "YELLOW",
    "UV_VISOR_AMBER": "AMBER",
    "UV_VISOR_ORANGE": "ORANGE",
    "UV_VISOR_RED": "RED",
    "UV_VISOR_MAGENTA": "MAGENTA",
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
class UVVisorAnalysis:
    frame: pd.DataFrame
    pricing_summary: pd.DataFrame
    next_step_summary: pd.DataFrame
    next_step_by_day: pd.DataFrame
    imbalance_drift_h1: pd.DataFrame
    spread_drift_h1: pd.DataFrame
    thin_spread_summary: pd.DataFrame
    thin_spread_events: pd.DataFrame
    thin_spread_markout: pd.DataFrame
    spread_level_correlation: pd.DataFrame
    spread_level_bins: pd.DataFrame
    cleaned_spread_level_bins: pd.DataFrame
    spread_model_fit: pd.DataFrame
    spread_residual_bins: pd.DataFrame
    spread_residual_quote_summary: pd.DataFrame
    distribution_summary: pd.DataFrame
    regime_alignment: pd.DataFrame
    price_regime_summary: pd.DataFrame
    regime_reversion: pd.DataFrame
    regime_transition: pd.DataFrame
    level_corr: pd.DataFrame
    return_corr: pd.DataFrame
    pca: dict[str, pd.DataFrame]
    pc_reversion: pd.DataFrame
    pc1_reversion_bins_h1: pd.DataFrame
    pc1_mean_reversion_targets: pd.DataFrame
    pc1_mean_reversion_markout: pd.DataFrame
    output_paths: dict[str, Path] = field(default_factory=dict)


def find_repo_root(start: Path | str | None = None) -> Path:
    start_path = Path(start or Path.cwd()).resolve()
    for path in (start_path, *start_path.parents):
        if (path / "data" / "rounds" / "ROUND_5").exists():
            return path
    raise FileNotFoundError("Could not find data/rounds/ROUND_5 from the current working directory.")


def round5_files(root: Path | None, stem: str) -> list[Path]:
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


def load_uv_quotes(root: Path | str | None = None, products: list[str] | None = None) -> pd.DataFrame:
    root = find_repo_root(root)
    products = products or UV_VISOR_PRODUCTS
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
    quotes["relative_spread"] = quotes["spread"] / quotes["clean_mid"].replace(0, np.nan)
    quotes["relative_spread_bp"] = 10_000.0 * quotes["relative_spread"]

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


def load_uv_trades(root: Path | str | None = None, products: list[str] | None = None) -> pd.DataFrame:
    root = find_repo_root(root)
    products = products or UV_VISOR_PRODUCTS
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


def conditional_next_step_summary(
    frame: pd.DataFrame,
    *,
    feature: str,
    horizon: int = 1,
    bins: int = 10,
    by_product: bool = False,
) -> pd.DataFrame:
    change_col = f"fwd_mid_change_{horizon}"
    bp_col = f"fwd_mid_change_bp_{horizon}"
    group_cols = ["product"] if by_product else []
    needed = [*group_cols, feature, change_col, bp_col]
    valid = frame[needed].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if valid.empty:
        return pd.DataFrame()

    out_rows = []
    groups = valid.groupby(group_cols, sort=True) if group_cols else [("ALL", valid)]
    for key, group in groups:
        if len(group) < bins:
            continue
        binned = group.copy()
        binned["bin"] = pd.qcut(binned[feature], q=bins, duplicates="drop")
        for bin_id, (interval, bin_group) in enumerate(binned.groupby("bin", observed=True), start=1):
            change = bin_group[change_col]
            row = {
                "group": key if group_cols else "ALL",
                "feature": feature,
                "horizon": int(horizon),
                "bin_id": int(bin_id),
                "bin": str(interval),
                "n": int(len(bin_group)),
                "feature_min": float(bin_group[feature].min()),
                "feature_mean": float(bin_group[feature].mean()),
                "feature_max": float(bin_group[feature].max()),
                "mean_change": float(change.mean()),
                "mean_change_bp": float(bin_group[bp_col].mean()),
                "median_change": float(change.median()),
                "prob_up": float((change > 0.0).mean()),
                "prob_down": float((change < 0.0).mean()),
            }
            out_rows.append(row)
    return pd.DataFrame(out_rows).sort_values(["group", "bin_id"]).reset_index(drop=True)


def add_thin_spread_features(
    frame: pd.DataFrame,
    *,
    thin_quantile: float = 0.01,
    ewm_span: int = 300,
    ewm_min_periods: int = 20,
) -> pd.DataFrame:
    out = frame.sort_values(["product", "day", "timestamp"]).copy()
    grouped = out.groupby(["product", "day"], sort=False)
    out["thin_spread_cutoff"] = grouped["spread"].transform(lambda series: series.quantile(thin_quantile))
    out["thin_spread"] = out["spread"] <= out["thin_spread_cutoff"]
    out["ewm_mid_ref"] = grouped["clean_mid"].transform(
        lambda series: series.shift(1).ewm(span=ewm_span, adjust=False, min_periods=ewm_min_periods).mean()
    )
    out["cheap_ask_edge"] = out["ewm_mid_ref"] - out["best_ask"]
    out["rich_bid_edge"] = out["best_bid"] - out["ewm_mid_ref"]
    out["thin_signal"] = np.select(
        [
            out["thin_spread"] & out["cheap_ask_edge"].gt(0) & out["cheap_ask_edge"].ge(out["rich_bid_edge"]),
            out["thin_spread"] & out["rich_bid_edge"].gt(0) & out["rich_bid_edge"].gt(out["cheap_ask_edge"]),
            out["thin_spread"],
        ],
        ["cheap_ask", "rich_bid", "thin_only"],
        default="normal",
    )
    return out.sort_values(["day", "product", "timestamp"]).reset_index(drop=True)


def thin_spread_event_table(
    frame: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    annotated = frame if "thin_spread" in frame.columns else add_thin_spread_features(frame)
    cols = [
        "day",
        "timestamp",
        "plot_time",
        "product",
        "thin_signal",
        "spread",
        "thin_spread_cutoff",
        "best_bid",
        "best_ask",
        "clean_mid",
        "ewm_mid_ref",
        "cheap_ask_edge",
        "rich_bid_edge",
        "top_bid_volume",
        "top_ask_volume",
        "trade_qty",
    ]
    out = annotated.loc[annotated["thin_spread"], cols].copy()
    for horizon in horizons:
        out[f"passive_buy_markout_{horizon}"] = annotated.loc[out.index, f"fwd_mid_{horizon}"] - out["best_bid"]
        out[f"cross_buy_markout_{horizon}"] = annotated.loc[out.index, f"fwd_mid_{horizon}"] - out["best_ask"]
        out[f"passive_sell_markout_{horizon}"] = out["best_ask"] - annotated.loc[out.index, f"fwd_mid_{horizon}"]
        out[f"cross_sell_markout_{horizon}"] = out["best_bid"] - annotated.loc[out.index, f"fwd_mid_{horizon}"]
    return out.sort_values(["day", "timestamp", "product"]).reset_index(drop=True)


def thin_spread_summary(
    frame: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    annotated = frame if "thin_spread" in frame.columns else add_thin_spread_features(frame)
    event_table = thin_spread_event_table(annotated, horizons=horizons)
    base = (
        annotated.groupby(["product", "day"])
        .agg(
            rows=("timestamp", "size"),
            thin_cutoff=("thin_spread_cutoff", "first"),
            thin_rows=("thin_spread", "sum"),
            spread_min=("spread", "min"),
            spread_median=("spread", "median"),
            spread_mean=("spread", "mean"),
            spread_max=("spread", "max"),
        )
        .reset_index()
    )
    signal_counts = (
        annotated[annotated["thin_spread"]]
        .pivot_table(index=["product", "day"], columns="thin_signal", values="timestamp", aggfunc="size", fill_value=0)
        .reset_index()
    )
    summary = base.merge(signal_counts, on=["product", "day"], how="left").fillna(0)
    summary["thin_rate"] = summary["thin_rows"] / summary["rows"]

    h1 = (
        event_table.groupby(["product", "day"])
        .agg(
            passive_buy_markout_h1=("passive_buy_markout_1", "mean"),
            cross_buy_markout_h1=("cross_buy_markout_1", "mean"),
            passive_sell_markout_h1=("passive_sell_markout_1", "mean"),
            cross_sell_markout_h1=("cross_sell_markout_1", "mean"),
        )
        .reset_index()
    )
    summary = summary.merge(h1, on=["product", "day"], how="left")
    return summary.sort_values(["product", "day"]).reset_index(drop=True)


def thin_spread_markout_summary(
    event_table: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    rows = []
    groups = [("ALL", event_table), *[(signal, group) for signal, group in event_table.groupby("thin_signal", sort=True)]]
    for signal, group in groups:
        for horizon in horizons:
            for side in ("passive_buy", "cross_buy", "passive_sell", "cross_sell"):
                col = f"{side}_markout_{horizon}"
                valid = group[col].replace([np.inf, -np.inf], np.nan).dropna()
                rows.append(
                    {
                        "thin_signal": signal,
                        "horizon": int(horizon),
                        "side": side,
                        "n": int(len(valid)),
                        "mean_markout": float(valid.mean()) if len(valid) else np.nan,
                        "median_markout": float(valid.median()) if len(valid) else np.nan,
                        "sum_markout": float(valid.sum()) if len(valid) else np.nan,
                        "positive_rate": float((valid > 0).mean()) if len(valid) else np.nan,
                    }
                )
    return pd.DataFrame(rows).sort_values(["thin_signal", "horizon", "side"]).reset_index(drop=True)


def spread_level_correlation_table(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    grouped = out.groupby(["product", "day"], sort=False)
    out["mid_day_z"] = grouped["clean_mid"].transform(lambda series: (series - series.mean()) / series.std(ddof=1))
    out["log_mid_day_z"] = grouped["clean_mid"].transform(
        lambda series: (np.log(series) - np.log(series).mean()) / np.log(series).std(ddof=1)
    )

    rows = []
    for (product, day), group in out.groupby(["product", "day"], sort=True):
        valid = group[["spread", "relative_spread_bp", "clean_mid", "mid_day_z", "log_mid_day_z"]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        x = valid["mid_day_z"].to_numpy(dtype=float)
        y = valid["spread"].to_numpy(dtype=float)
        denom = float(np.sum((x - x.mean()) ** 2)) if len(valid) > 1 else np.nan
        slope = float(np.sum((x - x.mean()) * (y - y.mean())) / denom) if np.isfinite(denom) and denom > 0 else np.nan
        rows.append(
            {
                "product": product,
                "day": int(day),
                "n": int(len(valid)),
                "corr_spread_mid": float(valid["spread"].corr(valid["clean_mid"])),
                "corr_spread_mid_day_z": float(valid["spread"].corr(valid["mid_day_z"])),
                "corr_rel_spread_mid_day_z": float(valid["relative_spread_bp"].corr(valid["mid_day_z"])),
                "spread_per_1_mid_z_slope": slope,
                "mid_z_min": float(valid["mid_day_z"].min()),
                "mid_z_max": float(valid["mid_day_z"].max()),
            }
        )
    return pd.DataFrame(rows).sort_values(["product", "day"]).reset_index(drop=True)


def spread_level_bin_table(
    frame: pd.DataFrame,
    *,
    bins: int = 10,
) -> pd.DataFrame:
    out = frame.copy()
    grouped = out.groupby(["product", "day"], sort=False)
    out["mid_day_z"] = grouped["clean_mid"].transform(lambda series: (series - series.mean()) / series.std(ddof=1))
    if "thin_spread" not in out.columns:
        out = add_thin_spread_features(out)

    rows = []
    for (product, day), group in out.groupby(["product", "day"], sort=True):
        valid = group[["mid_day_z", "spread", "relative_spread_bp", "thin_spread", "fwd_mid_change_1"]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna(subset=["mid_day_z", "spread"])
        if len(valid) < bins:
            continue
        valid = valid.copy()
        valid["mid_z_bin"] = pd.qcut(valid["mid_day_z"], q=bins, duplicates="drop")
        for bin_id, (interval, bin_group) in enumerate(valid.groupby("mid_z_bin", observed=True), start=1):
            rows.append(
                {
                    "product": product,
                    "day": int(day),
                    "bin_id": int(bin_id),
                    "bin": str(interval),
                    "n": int(len(bin_group)),
                    "mid_day_z_mean": float(bin_group["mid_day_z"].mean()),
                    "spread_mean": float(bin_group["spread"].mean()),
                    "spread_median": float(bin_group["spread"].median()),
                    "relative_spread_bp_mean": float(bin_group["relative_spread_bp"].mean()),
                    "thin_rate": float(bin_group["thin_spread"].mean()),
                    "mean_next_mid_change": float(bin_group["fwd_mid_change_1"].mean()),
                }
            )
    return pd.DataFrame(rows).sort_values(["product", "day", "bin_id"]).reset_index(drop=True)


def cleaned_spread_level_bin_table(
    frame: pd.DataFrame,
    *,
    bins: int = 10,
) -> pd.DataFrame:
    out = frame.copy()
    grouped = out.groupby(["product", "day"], sort=False)
    out["mid_day_z"] = grouped["clean_mid"].transform(lambda series: (series - series.mean()) / series.std(ddof=1))
    if "predicted_log_spread" in out.columns:
        out["predicted_spread"] = np.exp(out["predicted_log_spread"])
    else:
        out["predicted_spread"] = np.nan
    if "spread_fit_sample" not in out.columns:
        out["spread_fit_sample"] = True
    if "spread_fit_mispriced_bid_ask" not in out.columns:
        out["spread_fit_mispriced_bid_ask"] = False

    rows = []
    for (product, day), group in out.groupby(["product", "day"], sort=True):
        needed = [
            "clean_mid",
            "mid_day_z",
            "spread",
            "relative_spread_bp",
            "log_spread",
            "predicted_spread",
            "predicted_log_spread",
            "spread_residual",
            "spread_residual_z",
            "spread_fit_sample",
            "spread_fit_mispriced_bid_ask",
        ]
        valid = group[needed].replace([np.inf, -np.inf], np.nan).dropna(subset=["clean_mid", "spread"])
        if len(valid) < bins:
            continue
        valid = valid.copy()
        valid["price_level_bin"] = pd.qcut(valid["clean_mid"], q=bins, duplicates="drop")
        for bin_id, (interval, bin_group) in enumerate(valid.groupby("price_level_bin", observed=True), start=1):
            clean_group = bin_group[bin_group["spread_fit_sample"].eq(True)].copy()
            row = {
                "product": product,
                "day": int(day),
                "bin_id": int(bin_id),
                "price_bin": str(interval),
                "n_total": int(len(bin_group)),
                "n_clean": int(len(clean_group)),
                "excluded_mispriced_rows": int(bin_group["spread_fit_mispriced_bid_ask"].sum()),
                "excluded_mispriced_rate": float(bin_group["spread_fit_mispriced_bid_ask"].mean()),
                "mid_min": float(bin_group["clean_mid"].min()),
                "mid_mean": float(bin_group["clean_mid"].mean()),
                "mid_max": float(bin_group["clean_mid"].max()),
                "mid_day_z_mean": float(bin_group["mid_day_z"].mean()),
                "raw_spread_mean": float(bin_group["spread"].mean()),
                "raw_spread_median": float(bin_group["spread"].median()),
            }
            if clean_group.empty:
                row.update(
                    {
                        "clean_spread_mean": np.nan,
                        "clean_spread_median": np.nan,
                        "clean_spread_std": np.nan,
                        "clean_relative_spread_bp_mean": np.nan,
                        "clean_log_spread_mean": np.nan,
                        "predicted_spread_mean": np.nan,
                        "predicted_spread_median": np.nan,
                        "predicted_log_spread_mean": np.nan,
                        "spread_residual_mean": np.nan,
                        "spread_residual_z_mean": np.nan,
                    }
                )
            else:
                row.update(
                    {
                        "clean_spread_mean": float(clean_group["spread"].mean()),
                        "clean_spread_median": float(clean_group["spread"].median()),
                        "clean_spread_std": float(clean_group["spread"].std(ddof=1)),
                        "clean_relative_spread_bp_mean": float(clean_group["relative_spread_bp"].mean()),
                        "clean_log_spread_mean": float(clean_group["log_spread"].mean()),
                        "predicted_spread_mean": float(clean_group["predicted_spread"].mean()),
                        "predicted_spread_median": float(clean_group["predicted_spread"].median()),
                        "predicted_log_spread_mean": float(clean_group["predicted_log_spread"].mean()),
                        "spread_residual_mean": float(clean_group["spread_residual"].mean()),
                        "spread_residual_z_mean": float(clean_group["spread_residual_z"].mean()),
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["product", "day", "bin_id"]).reset_index(drop=True)


def add_log_spread_model_features(
    frame: pd.DataFrame,
    *,
    group_cols: tuple[str, ...] = ("product", "day"),
    exclude_mispriced_quotes: bool = True,
    mispriced_spread_max: int = 9,
    mispriced_edge_min: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = frame.sort_values(["product", "day", "timestamp"]).copy()
    out["log_mid"] = np.log(out["clean_mid"].where(out["clean_mid"].gt(0)))
    out["log_spread"] = np.log(out["spread"].where(out["spread"].gt(0)))
    has_edge_cols = {"cheap_ask_edge", "rich_bid_edge", "ewm_mid_ref"}.issubset(out.columns)
    if has_edge_cols:
        out["spread_fit_bot_edge_bid_ask"] = (
            out["ewm_mid_ref"].notna()
            & out["spread"].le(int(mispriced_spread_max))
            & (
                out["cheap_ask_edge"].gt(float(mispriced_edge_min))
                | out["rich_bid_edge"].gt(float(mispriced_edge_min))
            )
        )
    else:
        out["spread_fit_bot_edge_bid_ask"] = False

    if exclude_mispriced_quotes and "thin_signal" in out.columns:
        out["spread_fit_mispriced_bid_ask"] = out["thin_signal"].isin(["cheap_ask", "rich_bid"])
    elif exclude_mispriced_quotes:
        out["spread_fit_mispriced_bid_ask"] = out["spread_fit_bot_edge_bid_ask"]
    else:
        out["spread_fit_mispriced_bid_ask"] = False
    out["spread_fit_sample"] = ~out["spread_fit_mispriced_bid_ask"].fillna(False)
    out["predicted_log_spread"] = np.nan
    out["raw_predicted_log_spread"] = np.nan
    out["spread_residual"] = np.nan
    out["spread_residual_z"] = np.nan

    def fit_line(valid: pd.DataFrame) -> dict[str, float]:
        if len(valid) < 2 or float(valid["log_mid"].var(ddof=1)) <= 0:
            return {
                "intercept": np.nan,
                "slope": np.nan,
                "r_squared": np.nan,
                "corr_log_mid_log_spread": np.nan,
                "residual_std": np.nan,
            }
        x = valid["log_mid"].to_numpy(dtype=float)
        y = valid["log_spread"].to_numpy(dtype=float)
        x_mean = float(x.mean())
        y_mean = float(y.mean())
        denom = float(np.sum((x - x_mean) ** 2))
        slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
        intercept = y_mean - slope * x_mean
        fitted = intercept + slope * x
        residual = y - fitted
        ss_total = float(np.sum((y - y_mean) ** 2))
        ss_residual = float(np.sum(residual**2))
        return {
            "intercept": intercept,
            "slope": slope,
            "r_squared": 1.0 - ss_residual / ss_total if ss_total > 0 else np.nan,
            "corr_log_mid_log_spread": float(pd.Series(x).corr(pd.Series(y))) if len(valid) > 1 else np.nan,
            "residual_std": float(pd.Series(residual).std(ddof=1)),
        }

    rows = []
    for key, group in out.groupby(list(group_cols), sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        valid = group[["log_mid", "log_spread", "spread_fit_sample", "spread_fit_mispriced_bid_ask"]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna(subset=["log_mid", "log_spread"])
        fit_valid = valid[valid["spread_fit_sample"].eq(True)]
        raw_fit = fit_line(valid)
        clean_fit = fit_line(fit_valid)
        row = {col: value for col, value in zip(group_cols, key)}
        row["n"] = int(len(fit_valid))
        row["n_total"] = int(len(valid))
        row["n_fit"] = int(len(fit_valid))
        row["excluded_mispriced_rows"] = int(valid["spread_fit_mispriced_bid_ask"].sum())
        row["excluded_mispriced_rate"] = (
            float(valid["spread_fit_mispriced_bid_ask"].mean()) if len(valid) else np.nan
        )
        if not np.isfinite(clean_fit["intercept"]):
            row.update(
                {
                    "intercept": np.nan,
                    "slope": np.nan,
                    "r_squared": np.nan,
                    "corr_log_mid_log_spread": np.nan,
                    "residual_std": np.nan,
                    "raw_intercept": raw_fit["intercept"],
                    "raw_slope": raw_fit["slope"],
                    "raw_r_squared": raw_fit["r_squared"],
                    "raw_residual_std": raw_fit["residual_std"],
                    "log_mid_min": np.nan,
                    "log_mid_max": np.nan,
                }
            )
            rows.append(row)
            continue

        group_log_mid = out.loc[group.index, "log_mid"]
        predicted = clean_fit["intercept"] + clean_fit["slope"] * group_log_mid
        raw_predicted = raw_fit["intercept"] + raw_fit["slope"] * group_log_mid
        residual = out.loc[group.index, "log_spread"] - predicted
        fit_residual = residual.loc[fit_valid.index]
        residual_std = float(fit_residual.replace([np.inf, -np.inf], np.nan).std(ddof=1))

        out.loc[group.index, "predicted_log_spread"] = predicted
        out.loc[group.index, "raw_predicted_log_spread"] = raw_predicted
        out.loc[group.index, "spread_residual"] = residual
        if np.isfinite(residual_std) and residual_std > 0:
            out.loc[group.index, "spread_residual_z"] = residual / residual_std

        row.update(
            {
                "intercept": clean_fit["intercept"],
                "slope": clean_fit["slope"],
                "r_squared": clean_fit["r_squared"],
                "corr_log_mid_log_spread": clean_fit["corr_log_mid_log_spread"],
                "residual_std": residual_std,
                "raw_intercept": raw_fit["intercept"],
                "raw_slope": raw_fit["slope"],
                "raw_r_squared": raw_fit["r_squared"],
                "raw_residual_std": raw_fit["residual_std"],
                "log_mid_min": float(fit_valid["log_mid"].min()),
                "log_mid_max": float(fit_valid["log_mid"].max()),
            }
        )
        rows.append(row)

    fit = pd.DataFrame(rows).sort_values(list(group_cols)).reset_index(drop=True)
    return out.sort_values(["day", "product", "timestamp"]).reset_index(drop=True), fit


def spread_residual_bin_table(
    frame: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    bins: int = 10,
) -> pd.DataFrame:
    rows = []
    scopes = [("ALL", frame)]
    scopes.extend((product, group) for product, group in frame.groupby("product", sort=True))

    for scope, group in scopes:
        valid_base = group.replace([np.inf, -np.inf], np.nan).dropna(subset=["spread_residual_z"])
        if len(valid_base) < bins:
            continue
        valid_base = valid_base.copy()
        valid_base["spread_residual_bin"] = pd.qcut(valid_base["spread_residual_z"], q=bins, labels=False, duplicates="drop")
        valid_base["spread_residual_bin"] = valid_base["spread_residual_bin"].astype(float) + 1.0
        for horizon in horizons:
            change_col = f"fwd_mid_change_{horizon}"
            abs_col = f"fwd_abs_mid_change_{horizon}"
            fwd_mid_col = f"fwd_mid_{horizon}"
            needed = [
                "spread_residual_bin",
                "spread_residual_z",
                "spread",
                "relative_spread_bp",
                "half_spread",
                "best_bid",
                "best_ask",
                fwd_mid_col,
                change_col,
                abs_col,
            ]
            if f"price_regime_change_{horizon}" in valid_base:
                needed.append(f"price_regime_change_{horizon}")
            valid = valid_base[needed].replace([np.inf, -np.inf], np.nan).dropna(subset=["spread_residual_bin", fwd_mid_col, abs_col])
            for bin_id, bin_group in valid.groupby("spread_residual_bin", sort=True):
                passive_buy = bin_group[fwd_mid_col] - bin_group["best_bid"]
                passive_sell = bin_group["best_ask"] - bin_group[fwd_mid_col]
                worst_side = bin_group["half_spread"] - bin_group[abs_col]
                transition_col = f"price_regime_change_{horizon}"
                rows.append(
                    {
                        "group": scope,
                        "horizon": int(horizon),
                        "bin_id": int(bin_id),
                        "n": int(len(bin_group)),
                        "mean_spread_residual_z": float(bin_group["spread_residual_z"].mean()),
                        "mean_spread": float(bin_group["spread"].mean()),
                        "mean_relative_spread_bp": float(bin_group["relative_spread_bp"].mean()),
                        "mean_abs_mid_change": float(bin_group[abs_col].mean()),
                        "mean_passive_buy_markout": float(passive_buy.mean()),
                        "mean_passive_sell_markout": float(passive_sell.mean()),
                        "mean_worst_side_markout": float(worst_side.mean()),
                        "worst_side_positive_rate": float(worst_side.gt(0).mean()),
                        "regime_transition_rate": float(bin_group[transition_col].mean())
                        if transition_col in bin_group
                        else np.nan,
                    }
                )
    return pd.DataFrame(rows).sort_values(["group", "horizon", "bin_id"]).reset_index(drop=True)


def spread_residual_quote_summary(
    frame: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    residual_quantile: float = 0.75,
    imbalance_quantile: float = 0.50,
) -> pd.DataFrame:
    annotated = frame.sort_values(["product", "day", "timestamp"]).copy()
    grouped = annotated.groupby(["product", "day"], sort=False)
    annotated["spread_residual_high"] = annotated["spread_residual_z"] >= grouped["spread_residual_z"].transform(
        lambda series: series.quantile(float(residual_quantile))
    )
    annotated["abs_top_imbalance"] = annotated["top_imbalance"].abs()
    annotated["prev_abs_mid_change"] = grouped["clean_mid"].diff().abs()
    annotated["recent_abs_mid_change_ewm"] = grouped["prev_abs_mid_change"].transform(
        lambda series: series.shift(1).ewm(span=50, adjust=False, min_periods=10).mean()
    )
    annotated["low_recent_vol_proxy"] = annotated["recent_abs_mid_change_ewm"] <= grouped[
        "recent_abs_mid_change_ewm"
    ].transform(
        lambda series: series.quantile(float(imbalance_quantile))
    )
    annotated["low_adverse_selection_proxy"] = annotated["low_recent_vol_proxy"].fillna(False)
    if "near_regime_edge" in annotated:
        annotated["inventory_risk_proxy_ok"] = ~annotated["near_regime_edge"].fillna(True)
    else:
        annotated["inventory_risk_proxy_ok"] = True

    rows = []
    groups = [("ALL", 0, annotated)]
    groups.extend((product, int(day), group) for (product, day), group in annotated.groupby(["product", "day"], sort=True))

    for product, day, group in groups:
        for horizon in horizons:
            fwd_mid_col = f"fwd_mid_{horizon}"
            abs_col = f"fwd_abs_mid_change_{horizon}"
            transition_col = f"price_regime_change_{horizon}"
            base_needed = [
                "spread_residual_z",
                "spread",
                "relative_spread_bp",
                "half_spread",
                "best_bid",
                "best_ask",
                "mid_regime_residual",
                "recent_abs_mid_change_ewm",
                "spread_residual_high",
                "low_adverse_selection_proxy",
                "inventory_risk_proxy_ok",
                fwd_mid_col,
                abs_col,
            ]
            if transition_col in group:
                base_needed.append(transition_col)
            base = group[base_needed].replace([np.inf, -np.inf], np.nan).dropna(subset=["spread_residual_z", fwd_mid_col, abs_col])
            if base.empty:
                continue

            scope_masks = {
                "all_rows": pd.Series(True, index=base.index),
                "high_residual": base["spread_residual_high"].eq(True),
                "high_residual_low_adv": base["spread_residual_high"].eq(True) & base["low_adverse_selection_proxy"].eq(True),
                "high_residual_low_adv_inventory_ok": (
                    base["spread_residual_high"].eq(True)
                    & base["low_adverse_selection_proxy"].eq(True)
                    & base["inventory_risk_proxy_ok"].eq(True)
                ),
            }
            if transition_col in base:
                scope_masks["high_residual_low_adv_inventory_ok_same_regime_ex_post"] = (
                    scope_masks["high_residual_low_adv_inventory_ok"] & base[transition_col].eq(False)
                )

            for scope, mask in scope_masks.items():
                selected = base.loc[mask].copy()
                if len(selected) < 20:
                    continue
                passive_buy = selected[fwd_mid_col] - selected["best_bid"]
                passive_sell = selected["best_ask"] - selected[fwd_mid_col]
                worst_side = selected["half_spread"] - selected[abs_col]
                mr_side = np.select(
                    [selected["mid_regime_residual"].lt(0.0), selected["mid_regime_residual"].gt(0.0)],
                    [1.0, -1.0],
                    default=np.nan,
                )
                regime_mr_markout = pd.Series(
                    np.where(mr_side > 0, passive_buy, np.where(mr_side < 0, passive_sell, np.nan)),
                    index=selected.index,
                )
                rows.append(
                    {
                        "product": product,
                        "day": int(day),
                        "horizon": int(horizon),
                        "scope": scope,
                        "n": int(len(selected)),
                        "rate_in_group": float(len(selected) / len(base)),
                        "mean_spread_residual_z": float(selected["spread_residual_z"].mean()),
                        "mean_spread": float(selected["spread"].mean()),
                        "mean_relative_spread_bp": float(selected["relative_spread_bp"].mean()),
                        "mean_recent_abs_mid_change_ewm": float(selected["recent_abs_mid_change_ewm"].mean()),
                        "mean_abs_mid_change": float(selected[abs_col].mean()),
                        "low_adverse_selection_proxy_rate": float(selected["low_adverse_selection_proxy"].mean()),
                        "inventory_risk_proxy_ok_rate": float(selected["inventory_risk_proxy_ok"].mean()),
                        "regime_transition_rate": float(selected[transition_col].mean()) if transition_col in selected else np.nan,
                        "mean_passive_buy_markout": float(passive_buy.mean()),
                        "mean_passive_sell_markout": float(passive_sell.mean()),
                        "mean_worst_side_markout": float(worst_side.mean()),
                        "worst_side_positive_rate": float(worst_side.gt(0).mean()),
                        "mean_regime_mr_side_markout": float(regime_mr_markout.mean()),
                        "regime_mr_side_positive_rate": float(regime_mr_markout.gt(0).mean()),
                    }
                )
    return pd.DataFrame(rows).sort_values(["product", "day", "horizon", "scope"]).reset_index(drop=True)


def _qcut_codes(series: pd.Series, bins: int) -> pd.Series:
    clean = series.replace([np.inf, -np.inf], np.nan)
    if clean.dropna().nunique() < 2:
        return pd.Series(np.nan, index=series.index, dtype=float)
    try:
        codes = pd.qcut(clean, q=int(bins), labels=False, duplicates="drop")
    except ValueError:
        return pd.Series(np.nan, index=series.index, dtype=float)
    return pd.Series(codes, index=series.index, dtype=float) + 1.0


def add_price_spread_regime_features(
    frame: pd.DataFrame,
    *,
    bins: int = 10,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    edge_fraction: float = 0.15,
) -> pd.DataFrame:
    out = frame.sort_values(["product", "day", "timestamp"]).copy()
    grouped = out.groupby(["product", "day"], sort=False)

    out["price_regime"] = grouped["clean_mid"].transform(lambda series: _qcut_codes(series, bins))
    out["spread_regime"] = grouped["spread"].transform(lambda series: _qcut_codes(series, bins))
    out["price_regime"] = pd.to_numeric(out["price_regime"], errors="coerce")
    out["spread_regime"] = pd.to_numeric(out["spread_regime"], errors="coerce")
    grouped = out.groupby(["product", "day"], sort=False)
    out["price_regime_count"] = grouped["price_regime"].transform("max")
    out["spread_regime_count"] = grouped["spread_regime"].transform("max")

    regime_grouped = out.groupby(["product", "day", "price_regime"], sort=False, dropna=False)
    out["price_regime_mid_min"] = regime_grouped["clean_mid"].transform("min")
    out["price_regime_mid_mean"] = regime_grouped["clean_mid"].transform("mean")
    out["price_regime_mid_median"] = regime_grouped["clean_mid"].transform("median")
    out["price_regime_mid_max"] = regime_grouped["clean_mid"].transform("max")
    out["price_regime_mid_std"] = regime_grouped["clean_mid"].transform("std")
    out["mid_regime_residual"] = out["clean_mid"] - out["price_regime_mid_mean"]
    out["mid_regime_residual_z"] = out["mid_regime_residual"] / out["price_regime_mid_std"].replace(0, np.nan)

    width = (out["price_regime_mid_max"] - out["price_regime_mid_min"]).replace(0, np.nan)
    out["mid_regime_position"] = ((out["clean_mid"] - out["price_regime_mid_min"]) / width).clip(0.0, 1.0)
    out["mid_regime_position"] = out["mid_regime_position"].fillna(0.5)
    out["near_regime_edge"] = (
        out["mid_regime_position"].le(float(edge_fraction))
        | out["mid_regime_position"].ge(1.0 - float(edge_fraction))
    )

    price_count = out["price_regime_count"].replace(0, np.nan)
    spread_count = out["spread_regime_count"].replace(0, np.nan)
    out["price_regime_pct"] = (out["price_regime"] - 0.5) / price_count
    out["spread_regime_pct"] = (out["spread_regime"] - 0.5) / spread_count
    out["spread_price_regime_gap"] = out["spread_regime_pct"] - out["price_regime_pct"]

    for horizon in horizons:
        future_regime = grouped["price_regime"].shift(-int(horizon))
        out[f"fwd_price_regime_{horizon}"] = future_regime
        valid = out["price_regime"].notna() & future_regime.notna()
        current = out["price_regime"].astype(float)
        future = future_regime.astype(float)
        out[f"price_regime_change_{horizon}"] = np.where(valid, future.ne(current), np.nan)
        move = pd.Series("missing", index=out.index, dtype=object)
        move.loc[valid & future.eq(current)] = "same"
        move.loc[valid & future.gt(current)] = "up"
        move.loc[valid & future.lt(current)] = "down"
        out[f"price_regime_move_{horizon}"] = move

    return out.sort_values(["day", "product", "timestamp"]).reset_index(drop=True)


def price_spread_distribution_summary(frame: pd.DataFrame) -> pd.DataFrame:
    quantiles = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
    rows = []
    for (product, day), group in frame.groupby(["product", "day"], sort=True):
        row = {
            "product": product,
            "day": int(day),
            "n": int(len(group)),
            "mid_mean": float(group["clean_mid"].mean()),
            "mid_std": float(group["clean_mid"].std(ddof=1)),
            "spread_mean": float(group["spread"].mean()),
            "spread_std": float(group["spread"].std(ddof=1)),
        }
        for quantile in quantiles:
            label = f"q{int(quantile * 100):02d}"
            row[f"mid_{label}"] = float(group["clean_mid"].quantile(quantile))
            row[f"spread_{label}"] = float(group["spread"].quantile(quantile))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["product", "day"]).reset_index(drop=True)


def regime_alignment_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (product, day), group in frame.groupby(["product", "day"], sort=True):
        valid = group[
            [
                "price_regime",
                "spread_regime",
                "price_regime_pct",
                "spread_regime_pct",
                "spread_price_regime_gap",
                "price_regime_count",
                "spread_regime_count",
            ]
        ].replace([np.inf, -np.inf], np.nan).dropna()
        if valid.empty:
            continue
        gap = valid["spread_price_regime_gap"].astype(float)
        same_count = valid["price_regime_count"].eq(valid["spread_regime_count"])
        price_rank = valid["price_regime"].rank(method="average")
        spread_rank = valid["spread_regime"].rank(method="average")
        price_norm_decile = np.ceil(valid["price_regime_pct"].clip(0.0, 1.0) * 10.0).clip(1, 10)
        spread_norm_decile = np.ceil(valid["spread_regime_pct"].clip(0.0, 1.0) * 10.0).clip(1, 10)
        rows.append(
            {
                "product": product,
                "day": int(day),
                "n": int(len(valid)),
                "price_regime_count": int(valid["price_regime_count"].max()),
                "spread_regime_count": int(valid["spread_regime_count"].max()),
                "spearman_price_spread_regime": float(price_rank.corr(spread_rank)),
                "exact_regime_match_rate": float(
                    valid.loc[same_count, "price_regime"].eq(valid.loc[same_count, "spread_regime"]).mean()
                )
                if same_count.any()
                else np.nan,
                "normalized_decile_match_rate": float(price_norm_decile.eq(spread_norm_decile).mean()),
                "normalized_within_1_bin_rate": float(gap.abs().le(1.0 / max(1.0, float(valid["price_regime_count"].max()))).mean()),
                "mean_abs_normalized_gap": float(gap.abs().mean()),
                "spread_regime_above_price_rate": float(gap.gt(0.05).mean()),
                "spread_regime_below_price_rate": float(gap.lt(-0.05).mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["product", "day"]).reset_index(drop=True)


def _mode_value(series: pd.Series) -> float:
    mode = series.dropna().mode()
    return float(mode.iloc[0]) if not mode.empty else np.nan


def price_regime_summary_table(
    frame: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    rows = []
    for (product, day, regime), group in frame.dropna(subset=["price_regime"]).groupby(["product", "day", "price_regime"], sort=True):
        row = {
            "product": product,
            "day": int(day),
            "price_regime": int(regime),
            "n": int(len(group)),
            "mid_min": float(group["clean_mid"].min()),
            "mid_mean": float(group["clean_mid"].mean()),
            "mid_max": float(group["clean_mid"].max()),
            "spread_mean": float(group["spread"].mean()),
            "spread_median": float(group["spread"].median()),
            "spread_regime_mode": _mode_value(group["spread_regime"]),
            "thin_rate": float(group["thin_spread"].mean()) if "thin_spread" in group else np.nan,
            "near_edge_rate": float(group["near_regime_edge"].mean()),
        }
        for horizon in horizons:
            change_col = f"fwd_mid_change_{horizon}"
            transition_col = f"price_regime_change_{horizon}"
            valid = group[[change_col, transition_col]].replace([np.inf, -np.inf], np.nan).dropna(subset=[change_col])
            row[f"mean_change_h{horizon}"] = float(valid[change_col].mean()) if len(valid) else np.nan
            row[f"mean_abs_change_h{horizon}"] = float(valid[change_col].abs().mean()) if len(valid) else np.nan
            row[f"transition_rate_h{horizon}"] = float(valid[transition_col].mean()) if len(valid) and transition_col in valid else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["product", "day", "price_regime"]).reset_index(drop=True)


def _slope_stats(x: pd.Series, y: pd.Series) -> tuple[float, float, float]:
    x_arr = x.to_numpy(dtype=float)
    y_arr = y.to_numpy(dtype=float)
    n = len(x_arr)
    x_var = float(np.var(x_arr, ddof=1)) if n > 1 else np.nan
    if not np.isfinite(x_var) or x_var <= 0:
        return np.nan, np.nan, np.nan
    slope = float(np.cov(x_arr, y_arr, ddof=1)[0, 1] / x_var)
    residual = y_arr - slope * x_arr
    denom = float(np.sum((x_arr - x_arr.mean()) ** 2))
    slope_se = (
        float(np.sqrt(np.sum(residual**2) / max(1, n - 2) / denom))
        if n > 2 and denom > 0
        else np.nan
    )
    t_stat = float(slope / slope_se) if np.isfinite(slope_se) and slope_se > 0 else np.nan
    corr = float(pd.Series(x_arr).corr(pd.Series(y_arr))) if n > 1 else np.nan
    return slope, t_stat, corr


def regime_reversion_summary(
    frame: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    rows = []
    scopes = (
        ("all_rows", lambda data, horizon: pd.Series(True, index=data.index)),
        ("same_regime", lambda data, horizon: data[f"price_regime_change_{horizon}"].eq(False)),
        ("transition", lambda data, horizon: data[f"price_regime_change_{horizon}"].eq(True)),
        ("same_regime_interior", lambda data, horizon: data[f"price_regime_change_{horizon}"].eq(False) & data["near_regime_edge"].eq(False)),
        ("near_edge", lambda data, horizon: data["near_regime_edge"].eq(True)),
    )
    for (product, day), group in frame.groupby(["product", "day"], sort=True):
        for horizon in horizons:
            change_col = f"fwd_mid_change_{horizon}"
            needed = ["mid_regime_residual", change_col, f"price_regime_change_{horizon}", "near_regime_edge"]
            base = group[needed].replace([np.inf, -np.inf], np.nan).dropna(subset=["mid_regime_residual", change_col]).copy()
            if base.empty:
                continue
            for scope, selector in scopes:
                selected = base.loc[selector(base, horizon)].copy()
                if len(selected) < 20:
                    continue
                x = selected["mid_regime_residual"]
                y = selected[change_col]
                slope, t_stat, corr = _slope_stats(x, y)
                target_side = np.select([x.lt(0.0), x.gt(0.0)], [1.0, -1.0], default=0.0)
                unit_markout = pd.Series(target_side, index=selected.index) * y
                rows.append(
                    {
                        "product": product,
                        "day": int(day),
                        "horizon": int(horizon),
                        "scope": scope,
                        "n": int(len(selected)),
                        "mean_abs_residual": float(x.abs().mean()),
                        "delta_on_regime_residual_slope": slope,
                        "delta_on_regime_residual_t": t_stat,
                        "corr_residual_delta": corr,
                        "unit_mean_reversion_markout": float(unit_markout.mean()),
                        "unit_reversion_positive_rate": float(unit_markout.gt(0).mean()),
                    }
                )
    return pd.DataFrame(rows).sort_values(["product", "day", "horizon", "scope"]).reset_index(drop=True)


def regime_transition_summary(
    frame: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    rows = []
    for (product, day), group in frame.groupby(["product", "day"], sort=True):
        for horizon in horizons:
            change_col = f"fwd_mid_change_{horizon}"
            move_col = f"price_regime_move_{horizon}"
            valid = group[[move_col, change_col, "spread", "near_regime_edge", "mid_regime_residual"]].replace(
                [np.inf, -np.inf], np.nan
            ).dropna(subset=[change_col])
            valid = valid[valid[move_col].isin(["same", "up", "down"])]
            if valid.empty:
                continue
            total = len(valid)
            for move, move_group in valid.groupby(move_col, sort=True):
                x = move_group["mid_regime_residual"]
                y = move_group[change_col]
                target_side = np.select([x.lt(0.0), x.gt(0.0)], [1.0, -1.0], default=0.0)
                rows.append(
                    {
                        "product": product,
                        "day": int(day),
                        "horizon": int(horizon),
                        "regime_move": str(move),
                        "n": int(len(move_group)),
                        "rate": float(len(move_group) / total),
                        "mean_spread": float(move_group["spread"].mean()),
                        "near_edge_rate": float(move_group["near_regime_edge"].mean()),
                        "mean_change": float(y.mean()),
                        "mean_abs_change": float(y.abs().mean()),
                        "unit_mean_reversion_markout": float((pd.Series(target_side, index=move_group.index) * y).mean()),
                    }
                )
    return pd.DataFrame(rows).sort_values(["product", "day", "horizon", "regime_move"]).reset_index(drop=True)


def build_metric_matrix(
    frame: pd.DataFrame,
    *,
    metric: str = "clean_mid",
    products: list[str] | None = None,
) -> pd.DataFrame:
    products = products or UV_VISOR_PRODUCTS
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
    elif transform == "day_demean":
        features = matrix - matrix.groupby(level="day").transform("mean")
    elif transform == "day_zscore":
        grouped = matrix.groupby(level="day")
        std = grouped.transform("std").replace(0, np.nan)
        features = (matrix - grouped.transform("mean")) / std
    else:
        raise ValueError("transform must be one of: levels, returns, log_returns, diffs, day_demean, day_zscore")
    return features.replace([np.inf, -np.inf], np.nan).dropna(how="all")


def correlation_matrix(
    frame: pd.DataFrame,
    *,
    transform: str = "levels",
    metric: str = "clean_mid",
    min_periods: int = 100,
    products: list[str] | None = None,
) -> pd.DataFrame:
    products = products or UV_VISOR_PRODUCTS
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


def build_pca_feature_matrix(
    frame: pd.DataFrame,
    *,
    transform: str = "day_zscore",
    metric: str = "clean_mid",
    log_metric: bool = True,
    products: list[str] | None = None,
) -> pd.DataFrame:
    matrix = build_metric_matrix(frame, metric=metric, products=products)
    if log_metric:
        matrix = np.log(matrix)
    return transform_metric_matrix(matrix, transform=transform)


def standardized_pca(
    features: pd.DataFrame,
    *,
    standardize: bool = True,
    n_components: int | None = None,
) -> dict[str, pd.DataFrame]:
    clean = features.replace([np.inf, -np.inf], np.nan).dropna(how="any").copy()
    if clean.empty:
        raise ValueError("No complete rows available for PCA.")

    centered = clean - clean.mean()
    if standardize:
        scale = clean.std(ddof=1).replace(0, np.nan)
        prepared = centered / scale
    else:
        scale = pd.Series(1.0, index=clean.columns)
        prepared = centered

    prepared = prepared.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(prepared) < 2 or prepared.shape[1] < 2:
        raise ValueError("Not enough non-degenerate rows/columns available for PCA.")

    x = prepared.to_numpy(dtype=float)
    u, singular_values, vt = np.linalg.svd(x, full_matrices=False)
    max_components = min(vt.shape[0], n_components or vt.shape[0])

    for component_idx in range(max_components):
        pivot = int(np.argmax(np.abs(vt[component_idx])))
        if vt[component_idx, pivot] < 0:
            vt[component_idx] *= -1
            u[:, component_idx] *= -1

    all_components = [f"PC{i + 1}" for i in range(vt.shape[0])]
    components = all_components[:max_components]
    explained_variance = (singular_values**2) / max(1, len(prepared) - 1)
    total_variance = explained_variance.sum()
    explained_ratio = explained_variance / total_variance if total_variance > 0 else np.full_like(explained_variance, np.nan)

    explained = pd.DataFrame(
        {
            "component": all_components,
            "explained_variance": explained_variance,
            "explained_ratio": explained_ratio,
            "cumulative_ratio": np.cumsum(explained_ratio),
            "singular_value": singular_values,
            "n_observations": len(prepared),
            "standardized": bool(standardize),
        }
    ).iloc[:max_components].reset_index(drop=True)
    loadings = pd.DataFrame(vt[:max_components].T, index=prepared.columns, columns=components)
    scores = pd.DataFrame(
        u[:, :max_components] * singular_values[:max_components],
        index=prepared.index,
        columns=components,
    )
    preparation = pd.DataFrame(
        {
            "mean": clean.mean(),
            "scale": scale,
            "standardized": bool(standardize),
        }
    )
    return {
        "features": prepared,
        "explained_variance": explained,
        "loadings": loadings,
        "scores": scores,
        "preparation": preparation,
    }


def build_uv_pca(
    frame: pd.DataFrame,
    *,
    transform: str = "day_zscore",
    metric: str = "clean_mid",
    log_metric: bool = True,
    standardize: bool = True,
    n_components: int | None = None,
    products: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    features = build_pca_feature_matrix(
        frame,
        transform=transform,
        metric=metric,
        log_metric=log_metric,
        products=products,
    )
    pca = standardized_pca(features, standardize=standardize, n_components=n_components)
    pca["explained_variance"]["transform"] = transform
    pca["explained_variance"]["metric"] = metric
    pca["explained_variance"]["log_metric"] = bool(log_metric)
    return pca


def _half_life_from_phi(phi: float) -> float:
    if not np.isfinite(phi):
        return np.nan
    if phi <= 0:
        return 0.0
    if phi >= 1:
        return np.inf
    return float(-np.log(2.0) / np.log(phi))


def pc_reversion_summary(
    scores: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    max_components: int = 3,
) -> pd.DataFrame:
    rows = []
    components = list(scores.columns[:max_components])
    for component in components:
        component_scores = scores[component].replace([np.inf, -np.inf], np.nan).dropna()
        ar1_values = component_scores.groupby(level="day").apply(lambda series: series.autocorr(lag=1))
        ar10_values = component_scores.groupby(level="day").apply(lambda series: series.autocorr(lag=10))
        for horizon in horizons:
            grouped = scores[component].groupby(level="day")
            future = grouped.shift(-horizon)
            valid = pd.DataFrame({"score": scores[component], "future": future}).dropna()
            valid["delta"] = valid["future"] - valid["score"]
            x = valid["score"].to_numpy(dtype=float)
            y = valid["delta"].to_numpy(dtype=float)
            n = len(valid)
            x_var = float(np.var(x, ddof=1)) if n > 1 else np.nan
            slope = float(np.cov(x, y, ddof=1)[0, 1] / x_var) if n > 1 and x_var > 0 else np.nan
            corr = float(valid["score"].corr(valid["delta"])) if n > 1 else np.nan
            residual = y - slope * x if np.isfinite(slope) else np.full_like(y, np.nan)
            slope_se = (
                float(np.sqrt(np.sum(residual**2) / max(1, n - 2) / np.sum((x - x.mean()) ** 2)))
                if n > 2 and np.isfinite(slope) and np.sum((x - x.mean()) ** 2) > 0
                else np.nan
            )
            rows.append(
                {
                    "component": component,
                    "horizon": int(horizon),
                    "n": int(n),
                    "score_std": float(component_scores.std(ddof=1)),
                    "mean_day_ar1": float(ar1_values.mean()),
                    "mean_day_ar10": float(ar10_values.mean()),
                    "half_life_from_ar1": _half_life_from_phi(float(ar1_values.mean())),
                    "delta_on_score_slope": slope,
                    "delta_on_score_t": float(slope / slope_se) if np.isfinite(slope_se) and slope_se > 0 else np.nan,
                    "corr_score_delta": corr,
                    "mean_delta": float(valid["delta"].mean()) if n else np.nan,
                }
            )
    return pd.DataFrame(rows).sort_values(["component", "horizon"]).reset_index(drop=True)


def pc_score_reversion_bins(
    scores: pd.DataFrame,
    *,
    component: str = "PC1",
    horizon: int = 1,
    bins: int = 10,
) -> pd.DataFrame:
    grouped = scores[component].groupby(level="day")
    valid = pd.DataFrame(
        {
            "score": scores[component],
            "future": grouped.shift(-horizon),
        }
    ).dropna()
    valid["score_z"] = valid["score"] / valid["score"].std(ddof=1)
    valid["delta"] = valid["future"] - valid["score"]
    valid["bin"] = pd.qcut(valid["score_z"], q=bins, duplicates="drop")

    rows = []
    for bin_id, (interval, group) in enumerate(valid.groupby("bin", observed=True), start=1):
        rows.append(
            {
                "component": component,
                "horizon": int(horizon),
                "bin_id": int(bin_id),
                "bin": str(interval),
                "n": int(len(group)),
                "score_z_mean": float(group["score_z"].mean()),
                "score_z_min": float(group["score_z"].min()),
                "score_z_max": float(group["score_z"].max()),
                "mean_next_delta": float(group["delta"].mean()),
                "median_next_delta": float(group["delta"].median()),
                "prob_reverts_toward_zero": float(((group["score"] * group["delta"]) < 0.0).mean()),
            }
        )
    return pd.DataFrame(rows).reset_index(drop=True)


def pc_mean_reversion_targets(
    frame: pd.DataFrame,
    pca: dict[str, pd.DataFrame],
    *,
    component: str = "PC1",
    entry_z: float = 1.0,
    target_scale: float = 3.0,
    position_limit: int = 10,
) -> pd.DataFrame:
    scores = pca["scores"][component].copy()
    loadings = pca["loadings"][component].reindex(UV_VISOR_PRODUCTS)
    score_z = scores / scores.std(ddof=1)

    base = (
        frame.set_index(["day", "timestamp"])
        [["plot_time", "product", "clean_mid", "fwd_mid_change_1"]]
        .loc[scores.index]
        .reset_index()
    )
    base["pc_component"] = component
    base["pc_score"] = base.set_index(["day", "timestamp"]).index.map(scores.to_dict())
    base["pc_score_z"] = base.set_index(["day", "timestamp"]).index.map(score_z.to_dict())
    base["pc_active"] = base["pc_score_z"].abs() >= float(entry_z)
    base["pc_loading"] = base["product"].map(loadings.to_dict())
    base["raw_target"] = -float(target_scale) * base["pc_score_z"].where(base["pc_active"], 0.0) * base["pc_loading"]
    base["target_position"] = base["raw_target"].round().clip(-int(position_limit), int(position_limit)).astype(int)

    exposure = (
        base.assign(loading_position=lambda data: data["target_position"] * data["pc_loading"])
        .groupby(["day", "timestamp"])["loading_position"]
        .sum()
        .rename("target_pc_exposure")
    )
    base["target_pc_exposure"] = base.set_index(["day", "timestamp"]).index.map(exposure.to_dict())
    return base.sort_values(["day", "timestamp", "product"]).reset_index(drop=True)


def pc_mean_reversion_markout(targets: pd.DataFrame) -> pd.DataFrame:
    valid = targets.dropna(subset=["fwd_mid_change_1"]).copy()
    valid["next_markout_pnl"] = valid["target_position"] * valid["fwd_mid_change_1"]
    by_tick = (
        valid.groupby(["day", "timestamp"], as_index=False)
        .agg(
            plot_time=("plot_time", "first"),
            pc_score_z=("pc_score_z", "first"),
            pc_active=("pc_active", "first"),
            target_pc_exposure=("target_pc_exposure", "first"),
            gross_abs_position=("target_position", lambda series: float(series.abs().sum())),
            next_markout_pnl=("next_markout_pnl", "sum"),
        )
        .sort_values(["day", "timestamp"])
        .reset_index(drop=True)
    )
    by_tick["cumulative_markout_pnl"] = by_tick.groupby("day")["next_markout_pnl"].cumsum()
    return by_tick


def write_analysis_outputs(analysis: UVVisorAnalysis, cache_dir: Path) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "frame": cache_dir / "uv_visors_frame.csv.gz",
        "pricing_summary": cache_dir / "uv_visors_pricing_summary.csv",
        "next_step_summary": cache_dir / "uv_visors_next_step_summary.csv",
        "next_step_by_day": cache_dir / "uv_visors_next_step_by_day.csv",
        "imbalance_drift_h1": cache_dir / "uv_visors_imbalance_drift_h1.csv",
        "spread_drift_h1": cache_dir / "uv_visors_spread_drift_h1.csv",
        "thin_spread_summary": cache_dir / "uv_visors_thin_spread_summary.csv",
        "thin_spread_events": cache_dir / "uv_visors_thin_spread_events.csv",
        "thin_spread_markout": cache_dir / "uv_visors_thin_spread_markout.csv",
        "spread_level_correlation": cache_dir / "uv_visors_spread_level_correlation.csv",
        "spread_level_bins": cache_dir / "uv_visors_spread_level_bins.csv",
        "cleaned_spread_level_bins": cache_dir / "uv_visors_cleaned_spread_level_bins.csv",
        "spread_model_fit": cache_dir / "uv_visors_log_spread_model_fit.csv",
        "spread_residual_bins": cache_dir / "uv_visors_spread_residual_bins.csv",
        "spread_residual_quote_summary": cache_dir / "uv_visors_spread_residual_quote_summary.csv",
        "distribution_summary": cache_dir / "uv_visors_price_spread_distribution_summary.csv",
        "regime_alignment": cache_dir / "uv_visors_price_spread_regime_alignment.csv",
        "price_regime_summary": cache_dir / "uv_visors_price_regime_summary.csv",
        "regime_reversion": cache_dir / "uv_visors_regime_reversion_summary.csv",
        "regime_transition": cache_dir / "uv_visors_regime_transition_summary.csv",
        "level_corr": cache_dir / "uv_visors_level_corr.csv",
        "return_corr": cache_dir / "uv_visors_return_corr.csv",
        "pca_explained": cache_dir / "uv_visors_pca_day_zscore_log_levels_explained.csv",
        "pca_loadings": cache_dir / "uv_visors_pca_day_zscore_log_levels_loadings.csv",
        "pca_scores": cache_dir / "uv_visors_pca_day_zscore_log_levels_scores.csv.gz",
        "pc_reversion": cache_dir / "uv_visors_pc_reversion_summary.csv",
        "pc1_reversion_bins_h1": cache_dir / "uv_visors_pc1_reversion_bins_h1.csv",
        "pc1_mean_reversion_targets": cache_dir / "uv_visors_pc1_mean_reversion_targets.csv.gz",
        "pc1_mean_reversion_markout": cache_dir / "uv_visors_pc1_mean_reversion_markout.csv",
        "metadata": cache_dir / "uv_visors_metadata.json",
    }

    analysis.frame.to_csv(outputs["frame"], index=False)
    analysis.pricing_summary.to_csv(outputs["pricing_summary"], index=False)
    analysis.next_step_summary.to_csv(outputs["next_step_summary"], index=False)
    analysis.next_step_by_day.to_csv(outputs["next_step_by_day"], index=False)
    analysis.imbalance_drift_h1.to_csv(outputs["imbalance_drift_h1"], index=False)
    analysis.spread_drift_h1.to_csv(outputs["spread_drift_h1"], index=False)
    analysis.thin_spread_summary.to_csv(outputs["thin_spread_summary"], index=False)
    analysis.thin_spread_events.to_csv(outputs["thin_spread_events"], index=False)
    analysis.thin_spread_markout.to_csv(outputs["thin_spread_markout"], index=False)
    analysis.spread_level_correlation.to_csv(outputs["spread_level_correlation"], index=False)
    analysis.spread_level_bins.to_csv(outputs["spread_level_bins"], index=False)
    analysis.cleaned_spread_level_bins.to_csv(outputs["cleaned_spread_level_bins"], index=False)
    analysis.spread_model_fit.to_csv(outputs["spread_model_fit"], index=False)
    analysis.spread_residual_bins.to_csv(outputs["spread_residual_bins"], index=False)
    analysis.spread_residual_quote_summary.to_csv(outputs["spread_residual_quote_summary"], index=False)
    analysis.distribution_summary.to_csv(outputs["distribution_summary"], index=False)
    analysis.regime_alignment.to_csv(outputs["regime_alignment"], index=False)
    analysis.price_regime_summary.to_csv(outputs["price_regime_summary"], index=False)
    analysis.regime_reversion.to_csv(outputs["regime_reversion"], index=False)
    analysis.regime_transition.to_csv(outputs["regime_transition"], index=False)
    analysis.level_corr.to_csv(outputs["level_corr"])
    analysis.return_corr.to_csv(outputs["return_corr"])
    analysis.pca["explained_variance"].to_csv(outputs["pca_explained"], index=False)
    analysis.pca["loadings"].to_csv(outputs["pca_loadings"])
    analysis.pca["scores"].to_csv(outputs["pca_scores"])
    analysis.pc_reversion.to_csv(outputs["pc_reversion"], index=False)
    analysis.pc1_reversion_bins_h1.to_csv(outputs["pc1_reversion_bins_h1"], index=False)
    analysis.pc1_mean_reversion_targets.to_csv(outputs["pc1_mean_reversion_targets"], index=False)
    analysis.pc1_mean_reversion_markout.to_csv(outputs["pc1_mean_reversion_markout"], index=False)

    metadata = {
        "products": UV_VISOR_PRODUCTS,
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
) -> UVVisorAnalysis:
    root = find_repo_root(root)
    quotes = load_uv_quotes(root)
    trades = load_uv_trades(root)
    frame = merge_trade_features(quotes, trades)
    frame = add_next_step_features(frame, horizons=horizons)
    frame = add_thin_spread_features(frame)
    frame, spread_model_fit = add_log_spread_model_features(frame)
    frame = add_price_spread_regime_features(frame, horizons=horizons)
    pca = build_uv_pca(frame, transform="day_zscore", metric="clean_mid", log_metric=True)
    pc1_targets = pc_mean_reversion_targets(frame, pca, component="PC1", entry_z=1.0, target_scale=3.0)
    thin_events = thin_spread_event_table(frame, horizons=horizons)

    analysis = UVVisorAnalysis(
        frame=frame,
        pricing_summary=pricing_dynamics_summary(frame),
        next_step_summary=next_step_drift_summary(frame, horizons=horizons, group_cols=("product",)),
        next_step_by_day=next_step_drift_summary(frame, horizons=horizons, group_cols=("product", "day")),
        imbalance_drift_h1=conditional_next_step_summary(frame, feature="top_imbalance", horizon=1, bins=10),
        spread_drift_h1=conditional_next_step_summary(frame, feature="spread", horizon=1, bins=10),
        thin_spread_summary=thin_spread_summary(frame, horizons=horizons),
        thin_spread_events=thin_events,
        thin_spread_markout=thin_spread_markout_summary(thin_events, horizons=horizons),
        spread_level_correlation=spread_level_correlation_table(frame),
        spread_level_bins=spread_level_bin_table(frame),
        cleaned_spread_level_bins=cleaned_spread_level_bin_table(frame),
        spread_model_fit=spread_model_fit,
        spread_residual_bins=spread_residual_bin_table(frame, horizons=horizons),
        spread_residual_quote_summary=spread_residual_quote_summary(frame, horizons=horizons),
        distribution_summary=price_spread_distribution_summary(frame),
        regime_alignment=regime_alignment_table(frame),
        price_regime_summary=price_regime_summary_table(frame, horizons=horizons),
        regime_reversion=regime_reversion_summary(frame, horizons=horizons),
        regime_transition=regime_transition_summary(frame, horizons=horizons),
        level_corr=correlation_matrix(frame, transform="levels"),
        return_corr=correlation_matrix(frame, transform="returns"),
        pca=pca,
        pc_reversion=pc_reversion_summary(pca["scores"], horizons=horizons),
        pc1_reversion_bins_h1=pc_score_reversion_bins(pca["scores"], component="PC1", horizon=1, bins=10),
        pc1_mean_reversion_targets=pc1_targets,
        pc1_mean_reversion_markout=pc_mean_reversion_markout(pc1_targets),
    )

    if write_cache:
        out_dir = Path(cache_dir) if cache_dir is not None else root / "research" / "round5" / "cache" / "uv_visors"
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
        raise ValueError(f"No UV Visor rows available for day={day!r}.")
    return data, x_col


def _add_day_markers(ax: plt.Axes, data: pd.DataFrame, x_col: str) -> None:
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
) -> tuple[plt.Figure, list[plt.Axes]]:
    plt = _require_pyplot()
    products = products or UV_VISOR_PRODUCTS
    data, x_col = _select_plot_data(frame, day=day, stride=stride)
    fig, axes = plt.subplots(len(products), 1, figsize=(18, 2.7 * len(products)), sharex=True, constrained_layout=True)
    if len(products) == 1:
        axes = [axes]

    for idx, (ax, product) in enumerate(zip(axes, products)):
        product_data = data[data["product"] == product].sort_values(x_col)
        ax.fill_between(
            product_data[x_col],
            product_data["best_bid"],
            product_data["best_ask"],
            color="#b8bec9",
            alpha=0.22,
            linewidth=0,
            label="bid-ask band" if idx == 0 else None,
        )
        ax.plot(product_data[x_col], product_data["best_bid"], color="#1f77b4", lw=0.75, alpha=0.85, label="best bid" if idx == 0 else None)
        ax.plot(product_data[x_col], product_data["best_ask"], color="#d62728", lw=0.75, alpha=0.85, label="best ask" if idx == 0 else None)
        ax.plot(product_data[x_col], product_data["clean_mid"], color="#111111", lw=1.0, alpha=0.9, label="mid" if idx == 0 else None)
        _add_day_markers(ax, product_data, x_col)
        ax.set_title(product, loc="left", fontsize=10)
        ax.set_ylabel("price")
        ax.margins(x=0)

    title_day = "days 2-4" if day is None else f"day {int(day)}"
    fig.suptitle(f"UV Visor top-of-book pricing dynamics ({title_day})", fontsize=14)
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
) -> tuple[plt.Figure, list[plt.Axes]]:
    plt = _require_pyplot()
    products = products or UV_VISOR_PRODUCTS
    data, x_col = _select_plot_data(frame, day=day, stride=stride)
    fig, axes = plt.subplots(len(products), 1, figsize=(18, 2.7 * len(products)), sharex=True, constrained_layout=True)
    if len(products) == 1:
        axes = [axes]

    spread_handles, spread_labels = [], []
    for idx, (ax, product) in enumerate(zip(axes, products)):
        product_data = data[data["product"] == product].sort_values(x_col)
        spread_ax = ax.twinx()
        ax.plot(product_data[x_col], product_data["top_bid_volume"], color="#1f77b4", lw=0.8, alpha=0.85, label="top bid vol" if idx == 0 else None)
        ax.plot(product_data[x_col], product_data["top_ask_volume"], color="#d62728", lw=0.8, alpha=0.85, label="top ask vol" if idx == 0 else None)
        if show_book_depth:
            ax.plot(product_data[x_col], product_data["book_bid_volume"], color="#1f77b4", lw=0.7, alpha=0.35, ls=":", label="book bid depth" if idx == 0 else None)
            ax.plot(product_data[x_col], product_data["book_ask_volume"], color="#d62728", lw=0.7, alpha=0.35, ls=":", label="book ask depth" if idx == 0 else None)
        if product_data["trade_qty"].gt(0).any():
            trades = product_data[product_data["trade_qty"] > 0]
            ax.scatter(trades[x_col], trades["trade_qty"], color="#2ca02c", s=10, alpha=0.55, label="trade qty" if idx == 0 else None, zorder=4)

        spread_ax.plot(product_data[x_col], product_data["spread"], color="#111111", lw=0.9, alpha=0.7, label="spread" if idx == 0 else None)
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
    fig.suptitle(f"UV Visor volume, trade prints, and spread ({title_day})", fontsize=14)
    axes[-1].set_xlabel("timestamp" if day is not None else "continuous timestamp")
    return fig, axes


def plot_thin_spread_events(
    frame: pd.DataFrame,
    *,
    products: list[str] | None = None,
    day: int | None = 4,
    stride: int = 1,
) -> tuple[plt.Figure, list[plt.Axes]]:
    plt = _require_pyplot()
    products = products or UV_VISOR_PRODUCTS
    data, x_col = _select_plot_data(frame, day=day, stride=stride)
    fig, axes = plt.subplots(len(products), 1, figsize=(18, 2.8 * len(products)), sharex=True, constrained_layout=True)
    if len(products) == 1:
        axes = [axes]

    for idx, (ax, product) in enumerate(zip(axes, products)):
        product_data = data[data["product"].eq(product)].sort_values(x_col)
        cheap = product_data[product_data["thin_signal"].eq("cheap_ask")]
        rich = product_data[product_data["thin_signal"].eq("rich_bid")]
        thin_only = product_data[product_data["thin_signal"].eq("thin_only")]

        ax.fill_between(product_data[x_col], product_data["best_bid"], product_data["best_ask"], color="#b8bec9", alpha=0.15, linewidth=0)
        ax.plot(product_data[x_col], product_data["clean_mid"], color="#111111", lw=0.85, alpha=0.75, label="mid" if idx == 0 else None)
        if "ewm_mid_ref" in product_data:
            ax.plot(product_data[x_col], product_data["ewm_mid_ref"], color="#4c78a8", lw=0.75, alpha=0.8, label="EWM ref" if idx == 0 else None)
        if not cheap.empty:
            ax.scatter(cheap[x_col], cheap["best_ask"], s=24, marker="v", color="#2ca02c", alpha=0.85, linewidths=0, label="thin cheap ask" if idx == 0 else None, zorder=5)
        if not rich.empty:
            ax.scatter(rich[x_col], rich["best_bid"], s=24, marker="^", color="#d62728", alpha=0.75, linewidths=0, label="thin rich bid" if idx == 0 else None, zorder=5)
        if not thin_only.empty:
            ax.scatter(thin_only[x_col], thin_only["clean_mid"], s=14, marker="o", color="#f58518", alpha=0.65, linewidths=0, label="thin only" if idx == 0 else None, zorder=4)
        _add_day_markers(ax, product_data, x_col)
        ax.set_title(product, loc="left", fontsize=10)
        ax.set_ylabel("price")
        ax.margins(x=0)

    title_day = "days 2-4" if day is None else f"day {int(day)}"
    fig.suptitle(f"UV Visor thin-spread events vs EWM reference ({title_day})", fontsize=14)
    axes[0].legend(loc="upper right", ncols=4, fontsize=8)
    axes[-1].set_xlabel("timestamp" if day is not None else "continuous timestamp")
    return fig, axes


def plot_thin_spread_markout(
    markout: pd.DataFrame,
    *,
    horizon: int = 1,
) -> tuple[plt.Figure, plt.Axes]:
    plt = _require_pyplot()
    data = markout[markout["horizon"].eq(int(horizon))].copy()
    data = data[data["side"].isin(["passive_buy", "cross_buy", "passive_sell", "cross_sell"])]
    pivot = data.pivot(index="thin_signal", columns="side", values="mean_markout").sort_index()
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    pivot.plot(kind="bar", ax=ax, color=["#4c78a8", "#9ecae9", "#f58518", "#ffbf79"])
    ax.axhline(0.0, color="0.2", lw=0.8)
    ax.set_title(f"Thin-spread mean markout after {horizon} tick(s)")
    ax.set_xlabel("thin-spread label")
    ax.set_ylabel("future mid minus execution price")
    ax.legend(title="")
    return fig, ax


def plot_spread_level_bins(
    bins: pd.DataFrame,
    *,
    day: int | None = 4,
) -> tuple[plt.Figure, plt.Axes]:
    plt = _require_pyplot()
    data = bins.copy()
    if day is not None:
        data = data[data["day"].eq(int(day))]
    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    for product, group in data.groupby("product", sort=True):
        group = group.sort_values("mid_day_z_mean")
        ax.plot(
            group["mid_day_z_mean"],
            group["spread_mean"],
            marker="o",
            lw=1.2,
            label=SHORT_NAMES.get(product, product),
        )
    title_day = "all days" if day is None else f"day {int(day)}"
    ax.set_title(f"Spread vs within-day mid-price z-score ({title_day})")
    ax.set_xlabel("mean mid z-score bin")
    ax.set_ylabel("mean quoted spread")
    ax.legend(ncols=3, fontsize=8)
    return fig, ax


def plot_cleaned_spread_level_bin_means(
    bins: pd.DataFrame,
    *,
    products: list[str] | None = None,
    day: int | None = 4,
) -> tuple[plt.Figure, list[plt.Axes]]:
    plt = _require_pyplot()
    products = products or UV_VISOR_PRODUCTS
    data = bins.copy()
    if day is not None:
        data = data[data["day"].eq(int(day))]
    if data.empty:
        raise ValueError(f"No cleaned spread bin rows available for day={day!r}.")

    fig, axes = plt.subplots(len(products), 1, figsize=(13, 2.65 * len(products)), constrained_layout=True)
    if len(products) == 1:
        axes = [axes]

    for idx, (ax, product) in enumerate(zip(axes, products)):
        group = data[data["product"].eq(product)].sort_values("bin_id")
        ax.plot(group["mid_mean"], group["clean_spread_mean"], marker="o", lw=1.3, color="#4c78a8", label="clean observed" if idx == 0 else None)
        ax.plot(group["mid_mean"], group["predicted_spread_mean"], marker="s", lw=1.1, ls="--", color="#d62728", label="clean-model predicted" if idx == 0 else None)
        if "raw_spread_mean" in group:
            ax.plot(group["mid_mean"], group["raw_spread_mean"], lw=0.9, ls=":", color="0.35", label="raw observed" if idx == 0 else None)
        ax.set_title(SHORT_NAMES.get(product, product), loc="left", fontsize=10)
        ax.set_ylabel("spread")
        ax.margins(x=0.02)

    title_day = "all days" if day is None else f"day {int(day)}"
    fig.suptitle(f"Cleaned spread by price level ({title_day})", fontsize=14)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="upper left", ncols=3, fontsize=8)
    axes[-1].set_xlabel("mean mid price in price-level bin")
    return fig, axes


def plot_cleaned_spread_distribution_by_price_bin(
    frame: pd.DataFrame,
    *,
    products: list[str] | None = None,
    day: int | None = 4,
    bins: int = 10,
) -> tuple[plt.Figure, list[plt.Axes]]:
    plt = _require_pyplot()
    products = products or UV_VISOR_PRODUCTS
    data = frame.copy()
    if day is not None:
        data = data[data["day"].eq(int(day))]
    if data.empty:
        raise ValueError(f"No UV Visor rows available for day={day!r}.")

    fig, axes = plt.subplots(len(products), 1, figsize=(14, 2.85 * len(products)), sharex=True, constrained_layout=True)
    if len(products) == 1:
        axes = [axes]

    for idx, (ax, product) in enumerate(zip(axes, products)):
        product_data = data[data["product"].eq(product)].copy()
        if "spread_fit_sample" in product_data:
            product_data = product_data[product_data["spread_fit_sample"].eq(True)].copy()
        product_data = product_data[["clean_mid", "spread", "predicted_log_spread"]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(product_data) < bins:
            continue

        product_data["price_bin_id"] = pd.qcut(product_data["clean_mid"], q=int(bins), labels=False, duplicates="drop")
        product_data["price_bin_id"] = product_data["price_bin_id"].astype(int) + 1
        grouped = product_data.groupby("price_bin_id", sort=True)
        values = [group["spread"].to_numpy(dtype=float) for _, group in grouped]
        positions = list(range(1, len(values) + 1))
        box = ax.boxplot(
            values,
            positions=positions,
            widths=0.62,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.0},
            whiskerprops={"color": "0.35", "linewidth": 0.8},
            capprops={"color": "0.35", "linewidth": 0.8},
        )
        for patch in box["boxes"]:
            patch.set_facecolor("#9ecae9")
            patch.set_alpha(0.7)
            patch.set_edgecolor("#4c78a8")

        predicted = grouped["predicted_log_spread"].apply(lambda series: float(np.exp(series).mean()))
        observed_mean = grouped["spread"].mean()
        ax.plot(positions, observed_mean.to_numpy(dtype=float), color="#4c78a8", lw=1.1, marker="o", label="clean mean" if idx == 0 else None)
        ax.plot(positions, predicted.to_numpy(dtype=float), color="#d62728", lw=1.1, marker="s", ls="--", label="predicted mean" if idx == 0 else None)
        ax.set_title(SHORT_NAMES.get(product, product), loc="left", fontsize=10)
        ax.set_ylabel("clean spread")
        ax.set_xticks(positions)
        ax.set_xticklabels([str(position) for position in positions])

    title_day = "all days" if day is None else f"day {int(day)}"
    fig.suptitle(f"Cleaned spread distribution within price-level bins ({title_day})", fontsize=14)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="upper left", ncols=2, fontsize=8)
    axes[-1].set_xlabel("price-level bin, low to high")
    return fig, axes


def plot_relative_spread(
    frame: pd.DataFrame,
    *,
    products: list[str] | None = None,
    day: int | None = 4,
    stride: int = 1,
) -> tuple[plt.Figure, list[plt.Axes]]:
    plt = _require_pyplot()
    products = products or UV_VISOR_PRODUCTS
    data, x_col = _select_plot_data(frame, day=day, stride=stride)
    fig, axes = plt.subplots(len(products), 1, figsize=(16, 2.45 * len(products)), sharex=True, constrained_layout=True)
    if len(products) == 1:
        axes = [axes]

    for ax, product in zip(axes, products):
        product_data = data[data["product"].eq(product)].sort_values(x_col)
        ax.plot(product_data[x_col], product_data["relative_spread_bp"], color="#4c78a8", lw=0.8, alpha=0.85)
        ax.axhline(product_data["relative_spread_bp"].median(), color="#f58518", lw=0.9, alpha=0.8, label="median")
        _add_day_markers(ax, product_data, x_col)
        ax.set_title(product, loc="left", fontsize=10)
        ax.set_ylabel("rel spread bp")
        ax.margins(x=0)

    title_day = "days 2-4" if day is None else f"day {int(day)}"
    fig.suptitle(f"UV Visor relative bid-ask spread ({title_day})", fontsize=14)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("timestamp" if day is not None else "continuous timestamp")
    return fig, axes


def plot_log_spread_fit_overlay(
    frame: pd.DataFrame,
    *,
    products: list[str] | None = None,
    day: int | None = 4,
    stride: int = 1,
) -> tuple[plt.Figure, np.ndarray]:
    plt = _require_pyplot()
    products = products or UV_VISOR_PRODUCTS
    data, x_col = _select_plot_data(frame, day=day, stride=stride)
    fig, axes = plt.subplots(len(products), 2, figsize=(16, 3.0 * len(products)), constrained_layout=True)
    if len(products) == 1:
        axes = np.array([axes])

    for row_idx, product in enumerate(products):
        product_data = data[data["product"].eq(product)].sort_values(x_col).copy()
        fit_data = product_data[
            [
                "log_mid",
                "log_spread",
                "predicted_log_spread",
                "raw_predicted_log_spread",
                "spread_fit_mispriced_bid_ask",
                x_col,
            ]
        ].replace(
            [np.inf, -np.inf], np.nan
        ).dropna(subset=["log_mid", "log_spread", "predicted_log_spread"])
        scatter_ax = axes[row_idx, 0]
        overlay_ax = axes[row_idx, 1]
        clean_points = fit_data[~fit_data["spread_fit_mispriced_bid_ask"].astype(bool)]
        excluded_points = fit_data[fit_data["spread_fit_mispriced_bid_ask"].astype(bool)]
        scatter_ax.scatter(clean_points["log_mid"], clean_points["log_spread"], s=8, alpha=0.25, color="#4c78a8", linewidths=0, label="fit sample")
        if not excluded_points.empty:
            scatter_ax.scatter(
                excluded_points["log_mid"],
                excluded_points["log_spread"],
                s=10,
                alpha=0.55,
                color="#f58518",
                linewidths=0,
                label="excluded edge quotes",
            )
        line_data = fit_data.sort_values("log_mid")
        if "raw_predicted_log_spread" in line_data:
            scatter_ax.plot(line_data["log_mid"], line_data["raw_predicted_log_spread"], color="0.35", lw=1.0, ls="--", alpha=0.8, label="raw fit")
        scatter_ax.plot(line_data["log_mid"], line_data["predicted_log_spread"], color="#d62728", lw=1.4, label="clean fit")
        scatter_ax.set_title(f"{SHORT_NAMES.get(product, product)} log spread fit")
        scatter_ax.set_xlabel("log(mid)")
        scatter_ax.set_ylabel("log(spread)")
        scatter_ax.legend(loc="best", fontsize=8)

        overlay_ax.plot(fit_data[x_col], fit_data["log_spread"], color="#4c78a8", lw=0.75, alpha=0.75, label="actual")
        if "raw_predicted_log_spread" in fit_data:
            overlay_ax.plot(fit_data[x_col], fit_data["raw_predicted_log_spread"], color="0.35", lw=0.8, ls="--", alpha=0.75, label="raw predicted")
        overlay_ax.plot(fit_data[x_col], fit_data["predicted_log_spread"], color="#d62728", lw=0.85, alpha=0.9, label="clean predicted")
        overlay_ax.set_title(f"{SHORT_NAMES.get(product, product)} actual vs predicted")
        overlay_ax.set_xlabel("timestamp" if day is not None else "continuous timestamp")
        overlay_ax.set_ylabel("log(spread)")
        overlay_ax.legend(loc="best", fontsize=8)
        overlay_ax.margins(x=0)

    title_day = "all days" if day is None else f"day {int(day)}"
    fig.suptitle(f"log(spread) clean fit after excluding edge quotes ({title_day})", fontsize=14)
    return fig, axes


def plot_spread_residual_quote_bins(
    bins: pd.DataFrame,
    *,
    horizon: int = 1,
    group: str = "ALL",
) -> tuple[plt.Figure, plt.Axes]:
    plt = _require_pyplot()
    data = bins[bins["horizon"].eq(int(horizon)) & bins["group"].eq(str(group))].sort_values("bin_id")
    if data.empty:
        raise ValueError("No spread residual bin rows available for the requested horizon/group.")

    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    ax.axhline(0.0, color="0.2", lw=0.8)
    ax.plot(data["mean_spread_residual_z"], data["mean_worst_side_markout"], marker="o", lw=1.3, color="#4c78a8", label="worst-side markout")
    ax.plot(data["mean_spread_residual_z"], data["mean_passive_buy_markout"], marker="s", lw=1.0, color="#2ca02c", alpha=0.85, label="passive buy")
    ax.plot(data["mean_spread_residual_z"], data["mean_passive_sell_markout"], marker="^", lw=1.0, color="#f58518", alpha=0.85, label="passive sell")
    ax.set_title(f"Quote markout by spread-residual bin, horizon={horizon}, group={group}")
    ax.set_xlabel("mean spread residual z in bin")
    ax.set_ylabel("future mid markout")
    ax.legend(loc="best")
    return fig, ax


def plot_price_spread_distributions(
    frame: pd.DataFrame,
    *,
    products: list[str] | None = None,
    day: int | None = 4,
    price_bins: int = 40,
) -> tuple[plt.Figure, np.ndarray]:
    plt = _require_pyplot()
    products = products or UV_VISOR_PRODUCTS
    data = frame.copy()
    if day is not None:
        data = data[data["day"].eq(int(day))].copy()
    if data.empty:
        raise ValueError(f"No UV Visor rows available for day={day!r}.")

    fig, axes = plt.subplots(len(products), 2, figsize=(15, 2.8 * len(products)), constrained_layout=True)
    if len(products) == 1:
        axes = np.array([axes])

    for row_idx, product in enumerate(products):
        product_data = data[data["product"].eq(product)].copy()
        price_ax = axes[row_idx, 0]
        spread_ax = axes[row_idx, 1]
        price_ax.hist(product_data["clean_mid"], bins=int(price_bins), color="#4c78a8", alpha=0.78, density=True)
        boundaries = (
            product_data.groupby("price_regime", dropna=True)["clean_mid"]
            .agg(["min", "max"])
            .sort_index()
        )
        for value in sorted(set(boundaries["min"].dropna().tolist() + boundaries["max"].dropna().tolist())):
            price_ax.axvline(value, color="0.25", lw=0.5, alpha=0.22)
        price_ax.set_title(f"{SHORT_NAMES.get(product, product)} price")
        price_ax.set_ylabel("density")

        spread_counts = product_data["spread"].value_counts().sort_index()
        spread_ax.bar(spread_counts.index.astype(float), spread_counts.values / max(1, len(product_data)), width=0.85, color="#f58518", alpha=0.78)
        spread_boundaries = (
            product_data.groupby("spread_regime", dropna=True)["spread"]
            .agg(["min", "max"])
            .sort_index()
        )
        for value in sorted(set(spread_boundaries["min"].dropna().tolist() + spread_boundaries["max"].dropna().tolist())):
            spread_ax.axvline(value, color="0.25", lw=0.5, alpha=0.22)
        spread_ax.set_title(f"{SHORT_NAMES.get(product, product)} bid-ask spread")
        spread_ax.set_ylabel("share")

    title_day = "all days" if day is None else f"day {int(day)}"
    fig.suptitle(f"UV Visor price and bid-ask spread distributions ({title_day})", fontsize=14)
    axes[-1, 0].set_xlabel("mid price")
    axes[-1, 1].set_xlabel("quoted spread")
    return fig, axes


def plot_regime_alignment_heatmap(
    frame: pd.DataFrame,
    *,
    products: list[str] | None = None,
    day: int | None = 4,
    normalize_rows: bool = True,
) -> tuple[plt.Figure, list[plt.Axes]]:
    plt = _require_pyplot()
    products = products or UV_VISOR_PRODUCTS
    data = frame.copy()
    if day is not None:
        data = data[data["day"].eq(int(day))].copy()
    if data.empty:
        raise ValueError(f"No UV Visor rows available for day={day!r}.")

    fig, axes = plt.subplots(1, len(products), figsize=(3.4 * len(products), 3.4), constrained_layout=True)
    if len(products) == 1:
        axes = [axes]

    images = []
    for ax, product in zip(axes, products):
        product_data = data[data["product"].eq(product)].dropna(subset=["price_regime", "spread_regime"])
        matrix = pd.crosstab(product_data["price_regime"].astype(int), product_data["spread_regime"].astype(int))
        matrix = matrix.reindex(index=range(1, int(product_data["price_regime_count"].max()) + 1), fill_value=0)
        matrix = matrix.reindex(columns=range(1, int(product_data["spread_regime_count"].max()) + 1), fill_value=0)
        values = matrix.to_numpy(dtype=float)
        if normalize_rows:
            row_sum = values.sum(axis=1, keepdims=True)
            values = np.divide(values, row_sum, out=np.zeros_like(values), where=row_sum > 0)
        image = ax.imshow(values, origin="lower", cmap="viridis", aspect="auto")
        images.append(image)
        diag = np.arange(min(values.shape))
        ax.plot(diag, diag, color="white", lw=0.8, alpha=0.75)
        ax.set_title(SHORT_NAMES.get(product, product), fontsize=10)
        ax.set_xlabel("spread regime")
        ax.set_ylabel("price regime")
        ax.set_xticks(range(values.shape[1]))
        ax.set_xticklabels(range(1, values.shape[1] + 1), fontsize=7)
        ax.set_yticks(range(values.shape[0]))
        ax.set_yticklabels(range(1, values.shape[0] + 1), fontsize=7)

    title_day = "all days" if day is None else f"day {int(day)}"
    unit = "row share" if normalize_rows else "count"
    fig.suptitle(f"Price-regime vs spread-regime alignment ({title_day}, {unit})", fontsize=14)
    fig.colorbar(images[-1], ax=axes, fraction=0.03, pad=0.02, label=unit)
    return fig, axes


def plot_regime_reversion_summary(
    reversion: pd.DataFrame,
    *,
    horizon: int = 1,
    scope: str = "same_regime_interior",
) -> tuple[plt.Figure, plt.Axes]:
    plt = _require_pyplot()
    data = reversion[
        reversion["horizon"].eq(int(horizon))
        & reversion["scope"].eq(str(scope))
    ].copy()
    if data.empty:
        raise ValueError("No regime-reversion rows available for the requested horizon/scope.")
    data["label"] = data["product"].map(lambda product: SHORT_NAMES.get(product, product)) + " d" + data["day"].astype(str)
    data = data.sort_values(["product", "day"])
    colors = np.where(data["unit_mean_reversion_markout"].ge(0), "#4c78a8", "#d62728")

    fig, ax = plt.subplots(figsize=(13, 5), constrained_layout=True)
    ax.bar(data["label"], data["unit_mean_reversion_markout"], color=colors, alpha=0.82)
    ax.axhline(0.0, color="0.2", lw=0.8)
    ax.set_title(f"Within-regime mean-reversion markout, horizon={horizon}, scope={scope}")
    ax.set_xlabel("product/day")
    ax.set_ylabel("unit directional markout")
    ax.tick_params(axis="x", rotation=55)
    return fig, ax


def plot_next_step_distribution(
    frame: pd.DataFrame,
    *,
    horizon: int = 1,
    products: list[str] | None = None,
    bins: int = 51,
    clip_quantile: float = 0.995,
) -> tuple[plt.Figure, list[plt.Axes]]:
    plt = _require_pyplot()
    products = products or UV_VISOR_PRODUCTS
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
        ax.axvline(mean_value, color="#d62728", lw=1.2, alpha=0.9, label=f"mean {mean_value:.4g}")
        ax.set_title(product, loc="left", fontsize=10)
        ax.set_ylabel("count")
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(f"UV Visor next-step mid change distribution, horizon={horizon}", fontsize=14)
    axes[-1].set_xlabel(f"future mid - current mid ({horizon} tick horizon)")
    return fig, axes


def plot_conditional_next_step(
    table: pd.DataFrame,
    *,
    title: str,
) -> tuple[plt.Figure, plt.Axes]:
    plt = _require_pyplot()
    if table.empty:
        raise ValueError("Cannot plot an empty conditional next-step table.")
    data = table[table["group"].eq("ALL")].sort_values("bin_id")
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    ax.axhline(0.0, color="#111111", lw=0.8, alpha=0.7)
    ax.plot(data["bin_id"], data["mean_change"], marker="o", lw=1.4, color="#4c78a8", label="mean next change")
    ax2 = ax.twinx()
    ax2.plot(data["bin_id"], data["prob_up"], marker="s", lw=1.1, color="#f58518", label="prob up")
    ax.set_title(title)
    ax.set_xlabel("feature quantile bin")
    ax.set_ylabel("mean next mid change")
    ax2.set_ylabel("probability next move is up")
    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, loc="best")
    return fig, ax


def plot_correlation_heatmap(
    corr: pd.DataFrame,
    *,
    title: str,
    ax: plt.Axes | None = None,
    annotate: bool = True,
) -> plt.Axes:
    plt = _require_pyplot()
    labels = [SHORT_NAMES.get(product, product) for product in corr.columns]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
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


def plot_correlation_matrices(
    level_corr: pd.DataFrame,
    return_corr: pd.DataFrame,
) -> tuple[plt.Figure, np.ndarray]:
    plt = _require_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    plot_correlation_heatmap(level_corr, title="Level correlation", ax=axes[0])
    plot_correlation_heatmap(return_corr, title="Return correlation", ax=axes[1])
    fig.suptitle("UV Visor correlation matrices", fontsize=14)
    return fig, axes


def plot_pca_explained_and_loadings(
    pca: dict[str, pd.DataFrame],
    *,
    components: tuple[str, ...] = ("PC1", "PC2", "PC3"),
) -> tuple[plt.Figure, np.ndarray]:
    plt = _require_pyplot()
    explained = pca["explained_variance"].copy()
    loadings = pca["loadings"].copy()
    available = [component for component in components if component in loadings.columns]
    labels = [SHORT_NAMES.get(product, product) for product in loadings.index]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    axes[0].bar(explained["component"], explained["explained_ratio"], color="#4c78a8")
    axes[0].set_title("Explained variance")
    axes[0].set_ylabel("ratio")
    axes[0].set_ylim(0, max(0.05, float(explained["explained_ratio"].max()) * 1.15))

    x = np.arange(len(labels))
    width = 0.8 / max(1, len(available))
    for idx, component in enumerate(available):
        offset = (idx - (len(available) - 1) / 2) * width
        axes[1].bar(x + offset, loadings[component], width=width, label=component)
    axes[1].axhline(0.0, color="0.2", lw=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=45, ha="right")
    axes[1].set_title("PCA loadings")
    axes[1].legend()
    fig.suptitle("UV Visor PCA on within-day z-scored log mid levels", fontsize=14)
    return fig, axes


def plot_pc_scores(
    scores: pd.DataFrame,
    *,
    component: str = "PC1",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    plt = _require_pyplot()
    data = scores[[component]].reset_index().rename(columns={component: "score"})
    first_day = int(data["day"].min())
    data["plot_time"] = (data["day"] - first_day) * 1_000_000 + data["timestamp"]
    if ax is None:
        _, ax = plt.subplots(figsize=(13, 4), constrained_layout=True)
    ax.plot(data["plot_time"], data["score"], lw=0.9, color="#4c78a8")
    ax.axhline(0.0, color="0.2", lw=0.8)
    for day, x_value in data.groupby("day")["plot_time"].min().items():
        ax.axvline(x_value, color="0.25", lw=0.7, alpha=0.45)
        ax.text(x_value, 0.98, f"day {int(day)}", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8)
    ax.set_title(f"{component} score path")
    ax.set_xlabel("continuous timestamp")
    ax.set_ylabel("score")
    ax.margins(x=0)
    return ax


def plot_pc_reversion_bins(
    bins: pd.DataFrame,
    *,
    title: str = "PC1 next-score mean reversion by score decile",
) -> tuple[plt.Figure, plt.Axes]:
    plt = _require_pyplot()
    data = bins.sort_values("bin_id")
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    ax.axhline(0.0, color="0.2", lw=0.8)
    ax.plot(data["score_z_mean"], data["mean_next_delta"], marker="o", lw=1.3, color="#4c78a8", label="mean next score delta")
    ax2 = ax.twinx()
    ax2.plot(data["score_z_mean"], data["prob_reverts_toward_zero"], marker="s", lw=1.1, color="#f58518", label="prob reverts")
    ax.set_title(title)
    ax.set_xlabel("mean score z in decile")
    ax.set_ylabel("mean next score delta")
    ax2.set_ylabel("probability next delta points toward zero")
    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, loc="best")
    return fig, ax


def plot_pc_mean_reversion_markout(markout: pd.DataFrame) -> tuple[plt.Figure, np.ndarray]:
    plt = _require_pyplot()
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, constrained_layout=True)
    data = markout.sort_values(["day", "timestamp"]).copy()
    for day, group in data.groupby("day", sort=True):
        axes[0].plot(group["plot_time"], group["pc_score_z"], lw=0.9, label=f"day {int(day)}")
        axes[1].plot(group["plot_time"], group["target_pc_exposure"], lw=0.9)
        axes[2].plot(group["plot_time"], group["cumulative_markout_pnl"], lw=0.9)
    axes[0].axhline(0.0, color="0.2", lw=0.8)
    axes[1].axhline(0.0, color="0.2", lw=0.8)
    axes[2].axhline(0.0, color="0.2", lw=0.8)
    axes[0].set_title("PC1 z-score")
    axes[1].set_title("Target inventory exposure to PC1")
    axes[2].set_title("One-tick markout of diagnostic PC1 mean-reversion target")
    axes[2].set_xlabel("continuous timestamp")
    axes[0].set_ylabel("score z")
    axes[1].set_ylabel("position dot loading")
    axes[2].set_ylabel("cumulative markout")
    axes[0].legend(ncols=3, fontsize=8)
    for ax in axes:
        ax.margins(x=0)
    return fig, axes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute UV Visor Round 5 pricing, drift, and correlation diagnostics.")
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
    cache_dir = args.cache_dir or root / "research" / "round5" / "cache" / "uv_visors"
    analysis = run_analysis(root, horizons=horizons, write_cache=not args.no_cache, cache_dir=cache_dir)

    print(f"rows: {len(analysis.frame):,}")
    print(f"days: {sorted(analysis.frame['day'].unique().tolist())}")
    print("\nNext-step drift, horizon=1:")
    h1 = analysis.next_step_summary[analysis.next_step_summary["horizon"].eq(1)]
    print(h1[["product", "n", "mean_change", "mean_change_bp", "prob_up", "prob_down", "t_stat_mean_change"]].to_string(index=False))
    print("\nLevel correlations:")
    print(analysis.level_corr.round(3).to_string())
    print("\nReturn correlations:")
    print(analysis.return_corr.round(3).to_string())
    print("\nThin-spread summary:")
    thin_cols = [
        "product",
        "day",
        "thin_cutoff",
        "thin_rows",
        "thin_rate",
        "cheap_ask",
        "rich_bid",
        "thin_only",
        "passive_buy_markout_h1",
        "cross_buy_markout_h1",
    ]
    available_thin_cols = [col for col in thin_cols if col in analysis.thin_spread_summary.columns]
    print(analysis.thin_spread_summary[available_thin_cols].round(4).to_string(index=False))
    print("\nSpread vs price-level correlation:")
    print(analysis.spread_level_correlation.round(4).to_string(index=False))
    print("\nlog(spread) ~ a + b log(mid) fit:")
    print(
        analysis.spread_model_fit[
            [
                "product",
                "day",
                "n_fit",
                "excluded_mispriced_rows",
                "excluded_mispriced_rate",
                "slope",
                "r_squared",
                "raw_r_squared",
                "residual_std",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("\nSpread-residual quote gate summary, horizon=1:")
    gate_h1 = analysis.spread_residual_quote_summary[
        analysis.spread_residual_quote_summary["horizon"].eq(1)
        & analysis.spread_residual_quote_summary["product"].eq("ALL")
    ]
    print(
        gate_h1[
            [
                "scope",
                "n",
                "rate_in_group",
                "mean_spread_residual_z",
                "mean_relative_spread_bp",
                "mean_recent_abs_mid_change_ewm",
                "mean_abs_mid_change",
                "regime_transition_rate",
                "mean_worst_side_markout",
                "worst_side_positive_rate",
                "mean_regime_mr_side_markout",
                "regime_mr_side_positive_rate",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("\nPrice-level bins with cleaned spread, day=4:")
    clean_bin_cols = [
        "product",
        "day",
        "bin_id",
        "n_total",
        "n_clean",
        "excluded_mispriced_rate",
        "mid_mean",
        "clean_spread_mean",
        "predicted_spread_mean",
        "spread_residual_z_mean",
    ]
    clean_bins_day4 = analysis.cleaned_spread_level_bins[analysis.cleaned_spread_level_bins["day"].eq(4)]
    print(clean_bins_day4[clean_bin_cols].round(4).to_string(index=False))
    print("\nPrice/spread regime alignment:")
    print(
        analysis.regime_alignment[
            [
                "product",
                "day",
                "spearman_price_spread_regime",
                "exact_regime_match_rate",
                "normalized_decile_match_rate",
                "normalized_within_1_bin_rate",
                "mean_abs_normalized_gap",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("\nWithin-regime mean reversion, horizon=1, interior same-regime rows:")
    regime_h1 = analysis.regime_reversion[
        analysis.regime_reversion["horizon"].eq(1)
        & analysis.regime_reversion["scope"].eq("same_regime_interior")
    ]
    print(
        regime_h1[
            [
                "product",
                "day",
                "n",
                "delta_on_regime_residual_slope",
                "unit_mean_reversion_markout",
                "unit_reversion_positive_rate",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("\nPCA explained variance:")
    print(analysis.pca["explained_variance"].round(4).to_string(index=False))
    print("\nPC mean-reversion summary:")
    print(analysis.pc_reversion.round(4).to_string(index=False))
    markout_by_day = (
        analysis.pc1_mean_reversion_markout.groupby("day", as_index=False)
        .agg(
            active_rate=("pc_active", "mean"),
            mean_gross_abs_position=("gross_abs_position", "mean"),
            total_next_markout_pnl=("next_markout_pnl", "sum"),
        )
    )
    print("\nPC1 diagnostic mean-reversion target markout by day:")
    print(markout_by_day.round(3).to_string(index=False))

    if not args.no_cache:
        print(f"\nwrote cache: {cache_dir}")

    if args.plot:
        os.environ.setdefault("MPLBACKEND", "Agg")
        plt = _require_pyplot()
        cache_dir.mkdir(parents=True, exist_ok=True)
        figures = [
            (plot_pricing_dynamics(analysis.frame, day=4)[0], cache_dir / "uv_visors_pricing_day4.png"),
            (plot_volume_and_spread(analysis.frame, day=4)[0], cache_dir / "uv_visors_volume_spread_day4.png"),
            (plot_thin_spread_events(analysis.frame, day=4)[0], cache_dir / "uv_visors_thin_spread_events_day4.png"),
            (plot_thin_spread_markout(analysis.thin_spread_markout, horizon=1)[0], cache_dir / "uv_visors_thin_spread_markout_h1.png"),
            (plot_spread_level_bins(analysis.spread_level_bins, day=4)[0], cache_dir / "uv_visors_spread_vs_mid_z_day4.png"),
            (plot_relative_spread(analysis.frame, day=4)[0], cache_dir / "uv_visors_relative_spread_day4.png"),
            (plot_log_spread_fit_overlay(analysis.frame, day=4)[0], cache_dir / "uv_visors_log_spread_fit_day4.png"),
            (plot_spread_residual_quote_bins(analysis.spread_residual_bins, horizon=1)[0], cache_dir / "uv_visors_spread_residual_quote_bins_h1.png"),
            (plot_cleaned_spread_level_bin_means(analysis.cleaned_spread_level_bins, day=4)[0], cache_dir / "uv_visors_cleaned_spread_level_bin_means_day4.png"),
            (plot_cleaned_spread_distribution_by_price_bin(analysis.frame, day=4)[0], cache_dir / "uv_visors_cleaned_spread_distribution_by_price_bin_day4.png"),
            (plot_price_spread_distributions(analysis.frame, day=4)[0], cache_dir / "uv_visors_price_spread_distributions_day4.png"),
            (plot_regime_alignment_heatmap(analysis.frame, day=4)[0], cache_dir / "uv_visors_price_spread_regime_alignment_day4.png"),
            (plot_regime_reversion_summary(analysis.regime_reversion, horizon=1)[0], cache_dir / "uv_visors_regime_reversion_h1.png"),
            (plot_next_step_distribution(analysis.frame, horizon=1)[0], cache_dir / "uv_visors_next_step_h1.png"),
            (plot_correlation_matrices(analysis.level_corr, analysis.return_corr)[0], cache_dir / "uv_visors_correlations.png"),
            (plot_pca_explained_and_loadings(analysis.pca)[0], cache_dir / "uv_visors_pca_explained_loadings.png"),
            (plot_pc_reversion_bins(analysis.pc1_reversion_bins_h1)[0], cache_dir / "uv_visors_pc1_reversion_bins_h1.png"),
            (plot_pc_mean_reversion_markout(analysis.pc1_mean_reversion_markout)[0], cache_dir / "uv_visors_pc1_mean_reversion_markout.png"),
        ]
        for fig, path in figures:
            fig.savefig(path, dpi=160)
            plt.close(fig)
            print(f"wrote plot: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
