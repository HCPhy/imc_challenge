#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib

if __name__ == "__main__" and "--show" in sys.argv and "MPLBACKEND" not in os.environ:
    matplotlib.use("MacOSX")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SNACKPACK_PRODUCTS = [
    "SNACKPACK_CHOCOLATE",
    "SNACKPACK_VANILLA",
    "SNACKPACK_PISTACHIO",
    "SNACKPACK_STRAWBERRY",
    "SNACKPACK_RASPBERRY",
]
DEFAULT_EWM_SPAN = 100


def find_repo_root(start: Path | None = None) -> Path:
    start = (start or Path.cwd()).resolve()
    for path in (start, *start.parents):
        if (path / "data" / "rounds" / "ROUND_5").exists():
            return path
    raise FileNotFoundError("Could not find data/rounds/ROUND_5 from the current working directory.")


def round5_price_files(root: Path) -> list[Path]:
    data_dir = root / "data" / "rounds" / "ROUND_5"
    files = sorted(
        data_dir.glob("prices_round_5_day_*.csv"),
        key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
    )
    if not files:
        raise FileNotFoundError(f"No Round 5 price files found in {data_dir}")
    return files


def load_snackpack_quotes(root: Path) -> pd.DataFrame:
    usecols = [
        "day",
        "timestamp",
        "product",
        "bid_price_1",
        "ask_price_1",
        "mid_price",
    ]
    frames = [pd.read_csv(path, sep=";", usecols=usecols) for path in round5_price_files(root)]
    quotes = pd.concat(frames, ignore_index=True)
    quotes = quotes[quotes["product"].isin(SNACKPACK_PRODUCTS)].copy()
    for col in ("day", "timestamp", "bid_price_1", "ask_price_1", "mid_price"):
        quotes[col] = pd.to_numeric(quotes[col], errors="coerce")
    quotes = quotes.dropna(subset=["day", "timestamp", "bid_price_1", "ask_price_1", "mid_price"])
    quotes["day"] = quotes["day"].astype(int)
    quotes["timestamp"] = quotes["timestamp"].astype(int)
    quotes["spread"] = quotes["ask_price_1"] - quotes["bid_price_1"]
    return quotes.sort_values(["day", "timestamp", "product"]).reset_index(drop=True)


def infer_tight_spread_cutoff(spreads: pd.Series) -> float:
    values = np.array(sorted(spreads.dropna().unique()), dtype=float)
    if values.size == 0:
        return np.nan
    if values.size == 1:
        return float(values[0])

    median = float(np.median(spreads.dropna()))
    gaps = np.diff(values)
    lower_edge_is_below_median = values[:-1] < median
    candidate_idxs = np.flatnonzero((gaps > 1.0) & lower_edge_is_below_median)
    if candidate_idxs.size:
        idx = int(candidate_idxs[np.argmax(gaps[candidate_idxs])])
        return float(values[idx])

    return float(spreads.quantile(0.05))


def annotate_tight_spreads(quotes: pd.DataFrame, fixed_max_spread: float | None = None) -> pd.DataFrame:
    annotated = quotes.copy()
    annotated["tight_cutoff"] = np.nan
    annotated["tight_spread"] = False

    for (product, day), idx in annotated.groupby(["product", "day"]).groups.items():
        spreads = annotated.loc[idx, "spread"]
        cutoff = float(fixed_max_spread) if fixed_max_spread is not None else infer_tight_spread_cutoff(spreads)
        annotated.loc[idx, "tight_cutoff"] = cutoff
        annotated.loc[idx, "tight_spread"] = annotated.loc[idx, "spread"] <= cutoff

    min_day = int(annotated["day"].min())
    annotated["plot_time"] = (annotated["day"] - min_day) * 1_000_000 + annotated["timestamp"]
    return annotated


def summarize_tight_spreads(annotated: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (product, day), group in annotated.groupby(["product", "day"], sort=True):
        tight = group[group["tight_spread"]]
        counts = group["spread"].value_counts().sort_index()
        tight_counts = tight["spread"].value_counts().sort_index()
        rows.append(
            {
                "product": product,
                "day": int(day),
                "count": int(len(group)),
                "spread_min": float(group["spread"].min()),
                "spread_median": float(group["spread"].median()),
                "spread_mean": float(group["spread"].mean()),
                "spread_max": float(group["spread"].max()),
                "tight_cutoff": float(group["tight_cutoff"].iloc[0]),
                "tight_count": int(len(tight)),
                "tight_fraction": float(len(tight) / len(group)) if len(group) else 0.0,
                "tight_spread_min": float(tight["spread"].min()) if len(tight) else np.nan,
                "tight_spread_max": float(tight["spread"].max()) if len(tight) else np.nan,
                "first_tight_timestamp": int(tight["timestamp"].min()) if len(tight) else -1,
                "last_tight_timestamp": int(tight["timestamp"].max()) if len(tight) else -1,
                "spread_counts": " ".join(f"{int(k)}:{int(v)}" for k, v in counts.items()),
                "tight_spread_counts": " ".join(f"{int(k)}:{int(v)}" for k, v in tight_counts.items()),
            }
        )
    return pd.DataFrame(rows)


def summarize_tight_timestamps(annotated: pd.DataFrame) -> pd.DataFrame:
    tight = annotated[annotated["tight_spread"]].copy()
    if tight.empty:
        return pd.DataFrame(
            columns=[
                "day",
                "timestamp",
                "product_count",
                "spread_min",
                "spread_max",
                "products",
            ]
        )

    return (
        tight.groupby(["day", "timestamp"], sort=True)
        .agg(
            product_count=("product", "nunique"),
            spread_min=("spread", "min"),
            spread_max=("spread", "max"),
            products=("product", lambda values: " ".join(sorted(values))),
        )
        .reset_index()
    )


def add_ewm_reference(
    annotated: pd.DataFrame,
    *,
    span: int = DEFAULT_EWM_SPAN,
    min_periods: int | None = None,
) -> pd.DataFrame:
    min_periods = int(min_periods or max(10, span // 5))
    out = annotated.sort_values(["product", "day", "timestamp"]).copy()
    out["ewm_span"] = int(span)
    out["ewm_min_periods"] = int(min_periods)
    out["ewm_mid_ref"] = out.groupby(["product", "day"], sort=False)["mid_price"].transform(
        lambda values: values.shift(1).ewm(span=span, adjust=False, min_periods=min_periods).mean()
    )
    out["bid_vs_ewm"] = out["bid_price_1"] - out["ewm_mid_ref"]
    out["ask_vs_ewm"] = out["ask_price_1"] - out["ewm_mid_ref"]
    out["mid_vs_ewm"] = out["mid_price"] - out["ewm_mid_ref"]
    out["half_spread"] = 0.5 * out["spread"]
    out["cheap_ask_vs_ewm"] = out["ask_vs_ewm"] < 0
    out["expensive_bid_vs_ewm"] = out["bid_vs_ewm"] > 0
    out["outside_ewm_ref"] = out["cheap_ask_vs_ewm"] | out["expensive_bid_vs_ewm"]
    out["ewm_side"] = np.select(
        [out["cheap_ask_vs_ewm"], out["expensive_bid_vs_ewm"]],
        ["cheap_ask", "expensive_bid"],
        default="inside_spread",
    )
    out["ewm_reference_edge"] = np.select(
        [out["cheap_ask_vs_ewm"], out["expensive_bid_vs_ewm"]],
        [out["ewm_mid_ref"] - out["ask_price_1"], out["bid_price_1"] - out["ewm_mid_ref"]],
        default=0.0,
    )
    return out


def summarize_ewm_quote_edges(
    ewm_quotes: pd.DataFrame,
    *,
    group_cols: tuple[str, ...] = ("tight_spread",),
) -> pd.DataFrame:
    ready = ewm_quotes.dropna(subset=["ewm_mid_ref"]).copy()
    if ready.empty:
        return pd.DataFrame()

    rows = []
    for key, group in ready.groupby(list(group_cols), sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        active = group[group["outside_ewm_ref"]]
        row = {col: value for col, value in zip(group_cols, key)}
        row.update(
            {
                "count": int(len(group)),
                "median_spread": float(group["spread"].median()),
                "mean_spread": float(group["spread"].mean()),
                "median_half_spread": float(group["half_spread"].median()),
                "mean_mid_vs_ewm": float(group["mid_vs_ewm"].mean()),
                "median_mid_vs_ewm": float(group["mid_vs_ewm"].median()),
                "mean_bid_vs_ewm": float(group["bid_vs_ewm"].mean()),
                "median_bid_vs_ewm": float(group["bid_vs_ewm"].median()),
                "mean_ask_vs_ewm": float(group["ask_vs_ewm"].mean()),
                "median_ask_vs_ewm": float(group["ask_vs_ewm"].median()),
                "cheap_ask_rate": float(group["cheap_ask_vs_ewm"].mean()),
                "expensive_bid_rate": float(group["expensive_bid_vs_ewm"].mean()),
                "outside_ref_rate": float(group["outside_ewm_ref"].mean()),
                "inside_ref_rate": float(1.0 - group["outside_ewm_ref"].mean()),
                "active_reference_edge_mean": float(active["ewm_reference_edge"].mean()) if len(active) else 0.0,
                "active_reference_edge_median": float(active["ewm_reference_edge"].median()) if len(active) else 0.0,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_ewm_signal_forward_edges(
    ewm_quotes: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = (1, 5, 10, 50, 100),
) -> pd.DataFrame:
    rows = []
    quotes = ewm_quotes.sort_values(["product", "day", "timestamp"]).copy()
    for horizon in horizons:
        fwd_mid = quotes.groupby(["product", "day"], sort=False)["mid_price"].shift(-int(horizon))
        forward_edge = np.select(
            [quotes["cheap_ask_vs_ewm"], quotes["expensive_bid_vs_ewm"]],
            [fwd_mid - quotes["ask_price_1"], quotes["bid_price_1"] - fwd_mid],
            default=np.nan,
        )
        work = quotes.assign(forward_edge=forward_edge).dropna(subset=["ewm_mid_ref", "forward_edge"])
        work = work[work["outside_ewm_ref"]]
        for tight, group in work.groupby("tight_spread", sort=True):
            rows.append(
                {
                    "horizon_ticks": int(horizon),
                    "tight_spread": bool(tight),
                    "count": int(len(group)),
                    "cheap_ask_share": float((group["ewm_side"] == "cheap_ask").mean()),
                    "mean_forward_edge": float(group["forward_edge"].mean()),
                    "median_forward_edge": float(group["forward_edge"].median()),
                    "positive_edge_rate": float((group["forward_edge"] > 0).mean()),
                }
            )
    return pd.DataFrame(rows)


def plot_ewm_side_rates(
    ewm_quotes: pd.DataFrame,
    *,
    output_path: Path,
    products: list[str],
    show_plot: bool = False,
) -> None:
    ready = ewm_quotes[ewm_quotes["product"].isin(products)].dropna(subset=["ewm_mid_ref"]).copy()
    if ready.empty:
        raise ValueError("No rows have an EWM reference; lower --ewm-min-periods or check the input data.")

    overall = summarize_ewm_quote_edges(ready, group_cols=("tight_spread",)).set_index("tight_spread")
    tight_summary = summarize_ewm_quote_edges(
        ready[ready["tight_spread"]],
        group_cols=("product", "day"),
    )
    tight_summary["label"] = tight_summary["product"].str.replace("SNACKPACK_", "", regex=False) + " d" + tight_summary[
        "day"
    ].astype(str)

    fig, axes = plt.subplots(2, 1, figsize=(18, 9), constrained_layout=True)

    labels = ["normal", "tight"]
    x = np.arange(len(labels))
    normal = overall.loc[False] if False in overall.index else None
    tight = overall.loc[True] if True in overall.index else None
    cheap_rates = [
        float(normal["cheap_ask_rate"]) if normal is not None else 0.0,
        float(tight["cheap_ask_rate"]) if tight is not None else 0.0,
    ]
    bid_rates = [
        float(normal["expensive_bid_rate"]) if normal is not None else 0.0,
        float(tight["expensive_bid_rate"]) if tight is not None else 0.0,
    ]
    inside_rates = [
        float(normal["inside_ref_rate"]) if normal is not None else 0.0,
        float(tight["inside_ref_rate"]) if tight is not None else 0.0,
    ]

    axes[0].bar(x, cheap_rates, label="ask below EWM", color="#2ca02c", alpha=0.75)
    axes[0].bar(x, bid_rates, bottom=cheap_rates, label="bid above EWM", color="#9467bd", alpha=0.75)
    axes[0].bar(
        x,
        inside_rates,
        bottom=np.array(cheap_rates) + np.array(bid_rates),
        label="EWM inside spread",
        color="#9aa0a6",
        alpha=0.5,
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("fraction of rows")
    axes[0].set_title("Where is the trailing EWM reference relative to the best quote?")
    axes[0].legend(loc="upper right", ncols=3)

    bar_x = np.arange(len(tight_summary))
    width = 0.42
    axes[1].bar(
        bar_x - width / 2,
        tight_summary["cheap_ask_rate"],
        width=width,
        label="ask below EWM",
        color="#2ca02c",
        alpha=0.75,
    )
    axes[1].bar(
        bar_x + width / 2,
        tight_summary["expensive_bid_rate"],
        width=width,
        label="bid above EWM",
        color="#9467bd",
        alpha=0.75,
    )
    axes[1].set_ylim(0, 1)
    axes[1].set_xticks(bar_x)
    axes[1].set_xticklabels(tight_summary["label"], rotation=45, ha="right", fontsize=8)
    axes[1].set_ylabel("fraction of tight rows")
    axes[1].set_title("Tight-spread rows by product/day")
    axes[1].legend(loc="upper right", ncols=2)

    span = int(ready["ewm_span"].iloc[0])
    fig.suptitle(f"SNACKPACK tight spread vs trailing EWM reference (span={span})", fontsize=14)
    fig.savefig(output_path, dpi=180)
    if not show_plot:
        plt.close(fig)


def plot_ewm_offset_overlay(
    ewm_quotes: pd.DataFrame,
    *,
    products: list[str],
    output_path: Path,
    day: int,
    show_plot: bool = False,
) -> None:
    plot_data = ewm_quotes[
        ewm_quotes["product"].isin(products) & (ewm_quotes["day"] == int(day))
    ].dropna(subset=["ewm_mid_ref"])
    if plot_data.empty:
        raise ValueError(f"No EWM quote rows found for day {day}.")

    fig, axes = plt.subplots(
        len(products),
        1,
        figsize=(18, 2.85 * len(products)),
        sharex=True,
        constrained_layout=True,
    )
    if len(products) == 1:
        axes = [axes]

    for product_idx, (ax, product) in enumerate(zip(axes, products)):
        product_quotes = plot_data[plot_data["product"] == product].sort_values("timestamp")
        tight_quotes = product_quotes[product_quotes["tight_spread"]]
        cheap = tight_quotes[tight_quotes["cheap_ask_vs_ewm"]]
        expensive = tight_quotes[tight_quotes["expensive_bid_vs_ewm"]]
        inside = tight_quotes[~tight_quotes["outside_ewm_ref"]]

        ax.fill_between(
            product_quotes["timestamp"],
            product_quotes["bid_price_1"],
            product_quotes["ask_price_1"],
            color="#b8bec9",
            alpha=0.13,
            linewidth=0,
        )
        ax.plot(product_quotes["timestamp"], product_quotes["bid_price_1"], color="#617085", lw=0.55, alpha=0.55)
        ax.plot(product_quotes["timestamp"], product_quotes["ask_price_1"], color="#617085", lw=0.55, alpha=0.55)
        ax.plot(product_quotes["timestamp"], product_quotes["mid_price"], color="#1f77b4", lw=0.85, alpha=0.85)
        ax.plot(
            product_quotes["timestamp"],
            product_quotes["ewm_mid_ref"],
            color="black",
            lw=1.1,
            alpha=0.8,
            label="trailing EWM" if product_idx == 0 else None,
        )
        if not cheap.empty:
            ax.scatter(
                cheap["timestamp"],
                cheap["ask_price_1"],
                s=18,
                color="#2ca02c",
                alpha=0.85,
                marker="v",
                linewidths=0,
                label="tight cheap ask" if product_idx == 0 else None,
                zorder=5,
            )
        if not expensive.empty:
            ax.scatter(
                expensive["timestamp"],
                expensive["bid_price_1"],
                s=18,
                color="#9467bd",
                alpha=0.85,
                marker="^",
                linewidths=0,
                label="tight expensive bid" if product_idx == 0 else None,
                zorder=5,
            )
        if not inside.empty:
            ax.scatter(
                inside["timestamp"],
                inside["mid_price"],
                s=12,
                color="#d62728",
                alpha=0.65,
                linewidths=0,
                label="tight inside EWM" if product_idx == 0 else None,
                zorder=4,
            )

        ax.set_title(product, loc="left", fontsize=10)
        ax.set_ylabel("price")
        ax.grid(True, axis="y", color="0.9", linewidth=0.6)
        ax.margins(x=0)

    axes[0].legend(loc="upper right", ncols=4, frameon=True, fontsize=8)
    axes[-1].set_xlabel(f"day {int(day)} timestamp")
    span = int(plot_data["ewm_span"].iloc[0])
    fig.suptitle(
        f"SNACKPACK tight spread side vs trailing EWM reference | day {int(day)} | span={span}",
        fontsize=14,
    )
    fig.savefig(output_path, dpi=180)
    if not show_plot:
        plt.close(fig)


def plot_price_overlay(
    annotated: pd.DataFrame,
    *,
    products: list[str],
    output_path: Path,
    show_plot: bool = False,
    day: int | None = None,
) -> None:
    selected_day = day
    plot_data = annotated[annotated["product"].isin(products)].copy()
    if selected_day is not None:
        plot_data = plot_data[plot_data["day"] == int(selected_day)].copy()
        if plot_data.empty:
            raise ValueError(f"No SNACKPACK quote rows found for day {selected_day}.")

    x_col = "timestamp" if selected_day is not None else "plot_time"

    fig, axes = plt.subplots(
        len(products),
        1,
        figsize=(18, 2.65 * len(products)),
        sharex=True,
        constrained_layout=True,
    )
    if len(products) == 1:
        axes = [axes]

    day_starts = plot_data.groupby("day")[x_col].min().sort_index()
    day_ends = plot_data.groupby("day")[x_col].max().sort_index()

    for product_idx, (ax, product) in enumerate(zip(axes, products)):
        product_quotes = plot_data[plot_data["product"] == product].sort_values(x_col)
        tight_quotes = product_quotes[product_quotes["tight_spread"]]

        for quote_day, day_quotes in product_quotes.groupby("day", sort=True):
            ax.fill_between(
                day_quotes[x_col],
                day_quotes["bid_price_1"],
                day_quotes["ask_price_1"],
                color="#b8bec9",
                alpha=0.13,
                linewidth=0,
            )
            ax.plot(
                day_quotes[x_col],
                day_quotes["bid_price_1"],
                color="#617085",
                linewidth=0.55,
                alpha=0.55,
                label="bid" if product_idx == 0 and quote_day == product_quotes["day"].min() else None,
            )
            ax.plot(
                day_quotes[x_col],
                day_quotes["ask_price_1"],
                color="#617085",
                linewidth=0.55,
                alpha=0.55,
                label="ask" if product_idx == 0 and quote_day == product_quotes["day"].min() else None,
            )
            ax.plot(
                day_quotes[x_col],
                day_quotes["mid_price"],
                color="#1f77b4",
                linewidth=0.85,
                alpha=0.9,
                label="mid" if product_idx == 0 and quote_day == product_quotes["day"].min() else None,
            )

        if not tight_quotes.empty:
            ax.scatter(
                tight_quotes[x_col],
                tight_quotes["bid_price_1"],
                s=8,
                color="#ff9f1c",
                alpha=0.5,
                linewidths=0,
                label="tight bid/ask" if product_idx == 0 else None,
                zorder=4,
            )
            ax.scatter(
                tight_quotes[x_col],
                tight_quotes["ask_price_1"],
                s=8,
                color="#ff9f1c",
                alpha=0.5,
                linewidths=0,
                zorder=4,
            )
            ax.scatter(
                tight_quotes[x_col],
                tight_quotes["mid_price"],
                s=10,
                color="#d62728",
                alpha=0.72,
                linewidths=0,
                label="tight mid" if product_idx == 0 else None,
                zorder=5,
            )

        cutoff_text = ", ".join(
            f"d{int(day)}<={cutoff:g}"
            for day, cutoff in product_quotes.groupby("day")["tight_cutoff"].first().items()
        )
        ax.set_title(f"{product} | tight spread cutoffs: {cutoff_text}", loc="left", fontsize=10)
        ax.set_ylabel("price")
        ax.grid(True, axis="y", color="0.9", linewidth=0.6)
        ax.margins(x=0)
        if selected_day is None:
            for start in day_starts.iloc[1:]:
                ax.axvline(start, color="0.25", linewidth=0.7, alpha=0.35)

    if selected_day is None:
        for label_day, start in day_starts.items():
            center = 0.5 * (float(start) + float(day_ends.loc[label_day]))
            axes[-1].text(
                center,
                -0.24,
                f"day {int(label_day)}",
                ha="center",
                va="top",
                transform=axes[-1].get_xaxis_transform(),
                fontsize=9,
                color="0.3",
            )

    axes[0].legend(loc="upper right", ncols=5, frameon=True, fontsize=8)
    if selected_day is None:
        axes[-1].set_xlabel("concatenated round 5 timestamp")
        title_suffix = ""
    else:
        axes[-1].set_xlabel(f"day {int(selected_day)} timestamp")
        title_suffix = f" | day {int(selected_day)}"
    fig.suptitle(
        f"SNACKPACK bid / mid / ask curves with unusually tight spreads highlighted{title_suffix}",
        fontsize=14,
    )
    fig.savefig(output_path, dpi=180)
    if not show_plot:
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overlay unusually tight SNACKPACK spreads on bid/mid/ask curves.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--fixed-max-spread", type=float, default=None, help="Use a fixed tight-spread cutoff.")
    parser.add_argument("--products", nargs="*", default=SNACKPACK_PRODUCTS)
    parser.add_argument("--day", type=int, default=None, help="Limit the overlay to one Round 5 day.")
    parser.add_argument("--ewm-span", type=int, default=DEFAULT_EWM_SPAN)
    parser.add_argument("--ewm-min-periods", type=int, default=0)
    parser.add_argument("--show", action="store_true", help="Display the plot in an interactive window.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = find_repo_root()
    output_dir = args.output_dir or root / "outputs" / "round5_snackpack_tight_spreads"
    output_dir.mkdir(parents=True, exist_ok=True)

    quotes = load_snackpack_quotes(root)
    annotated = annotate_tight_spreads(quotes, fixed_max_spread=args.fixed_max_spread)
    ewm_quotes = add_ewm_reference(
        annotated,
        span=int(args.ewm_span),
        min_periods=int(args.ewm_min_periods) or None,
    )
    summary = summarize_tight_spreads(annotated)
    ewm_overall = summarize_ewm_quote_edges(ewm_quotes, group_cols=("tight_spread",))
    ewm_product_day = summarize_ewm_quote_edges(ewm_quotes, group_cols=("product", "day", "tight_spread"))
    ewm_forward = summarize_ewm_signal_forward_edges(ewm_quotes)

    annotated_path = output_dir / "snackpack_tight_spread_points.csv"
    summary_path = output_dir / "snackpack_tight_spread_summary.csv"
    timestamp_summary_path = output_dir / "snackpack_tight_spread_timestamps.csv"
    ewm_tight_points_path = output_dir / "snackpack_tight_spread_ewm_points.csv"
    ewm_overall_path = output_dir / "snackpack_ewm_quote_edge_overall.csv"
    ewm_product_day_path = output_dir / "snackpack_ewm_quote_edge_by_product_day.csv"
    ewm_forward_path = output_dir / "snackpack_ewm_signal_forward_edges.csv"
    ewm_rates_path = output_dir / "snackpack_ewm_quote_edge_rates.png"

    annotated[annotated["tight_spread"]].to_csv(annotated_path, index=False)
    summary.to_csv(summary_path, index=False)
    summarize_tight_timestamps(annotated).to_csv(timestamp_summary_path, index=False)
    ewm_quotes[ewm_quotes["tight_spread"]].to_csv(ewm_tight_points_path, index=False)
    ewm_overall.to_csv(ewm_overall_path, index=False)
    ewm_product_day.to_csv(ewm_product_day_path, index=False)
    ewm_forward.to_csv(ewm_forward_path, index=False)
    plot_ewm_side_rates(ewm_quotes, products=args.products, output_path=ewm_rates_path)

    overlay_paths: list[Path] = []
    ewm_overlay_paths: list[Path] = []
    if args.day is not None:
        overlay_path = output_dir / f"snackpack_tight_spread_price_overlay_day_{int(args.day)}.png"
        plot_price_overlay(
            annotated,
            products=args.products,
            output_path=overlay_path,
            show_plot=args.show,
            day=args.day,
        )
        overlay_paths.append(overlay_path)
        ewm_overlay_path = output_dir / f"snackpack_tight_spread_ewm_overlay_day_{int(args.day)}.png"
        plot_ewm_offset_overlay(
            ewm_quotes,
            products=args.products,
            output_path=ewm_overlay_path,
            show_plot=args.show,
            day=args.day,
        )
        ewm_overlay_paths.append(ewm_overlay_path)
    else:
        overlay_path = output_dir / "snackpack_tight_spread_price_overlay.png"
        plot_price_overlay(
            annotated,
            products=args.products,
            output_path=overlay_path,
        )
        overlay_paths.append(overlay_path)

        if args.show:
            for show_day in sorted(int(value) for value in annotated["day"].dropna().unique()):
                day_overlay_path = output_dir / f"snackpack_tight_spread_price_overlay_day_{show_day}.png"
                plot_price_overlay(
                    annotated,
                    products=args.products,
                    output_path=day_overlay_path,
                    show_plot=True,
                    day=show_day,
                )
                overlay_paths.append(day_overlay_path)
                print(f"showing day {show_day}; close the plot window to continue")
                plt.show()
                plt.close("all")

                ewm_overlay_path = output_dir / f"snackpack_tight_spread_ewm_overlay_day_{show_day}.png"
                plot_ewm_offset_overlay(
                    ewm_quotes,
                    products=args.products,
                    output_path=ewm_overlay_path,
                    show_plot=True,
                    day=show_day,
                )
                ewm_overlay_paths.append(ewm_overlay_path)
                print(f"showing EWM side view for day {show_day}; close the plot window to continue")
                plt.show()
                plt.close("all")

    print(summary.to_string(index=False))
    print("\nEWM quote-edge overall:")
    print(ewm_overall.to_string(index=False))
    print("\nEWM signal forward-edge check:")
    print(ewm_forward.to_string(index=False))
    for overlay_path in overlay_paths:
        print(f"wrote: {overlay_path}")
    for ewm_overlay_path in ewm_overlay_paths:
        print(f"wrote: {ewm_overlay_path}")
    print(f"wrote: {ewm_rates_path}")
    print(f"wrote: {summary_path}")
    print(f"wrote: {timestamp_summary_path}")
    print(f"wrote: {annotated_path}")
    print(f"wrote: {ewm_tight_points_path}")
    print(f"wrote: {ewm_overall_path}")
    print(f"wrote: {ewm_product_day_path}")
    print(f"wrote: {ewm_forward_path}")
    if args.show and args.day is not None:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
