#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import nbformat as nbf


NOTEBOOK_PATH = Path(__file__).with_name("round5_instant_translators_analysis.ipynb")


def code_cell(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip() + "\n")


def markdown_cell(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(source.strip() + "\n")


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "pygments_lexer": "ipython3",
        },
    }

    nb["cells"] = [
        markdown_cell(
            """
# Round 5 Instant Translators

Standalone notebook for the `TRANSLATOR_*` product class. It plots top-of-book bid, ask, mid, bid/ask depth, spread, and the within-class correlation matrix across Round 5 days 2-4.
            """
        ),
        code_cell(
            """
from pathlib import Path
import os


def find_repo_root(start: Path | None = None) -> Path:
    start = (start or Path.cwd()).resolve()
    for path in (start, *start.parents):
        if (path / "data" / "rounds" / "ROUND_5").exists():
            return path
    raise FileNotFoundError("Could not find data/rounds/ROUND_5 from the current working directory.")


ROOT = find_repo_root()
CACHE_DIR = ROOT / "research" / "round5" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

plt.style.use("seaborn-v0_8-whitegrid")
pd.set_option("display.max_columns", 80)
pd.set_option("display.width", 140)

ROUND5_DIR = ROOT / "data" / "rounds" / "ROUND_5"
TRANSLATOR_PRODUCTS = [
    "TRANSLATOR_SPACE_GRAY",
    "TRANSLATOR_ASTRO_BLACK",
    "TRANSLATOR_ECLIPSE_CHARCOAL",
    "TRANSLATOR_GRAPHITE_MIST",
    "TRANSLATOR_VOID_BLUE",
]

print(f"repo root: {ROOT}")
print(f"round 5 data: {ROUND5_DIR}")
            """
        ),
        markdown_cell(
            """
## Load Instant Translator Quotes

The price CSVs are semicolon-delimited. This keeps the three visible book levels so total bid/ask depth can be plotted alongside best-level depth.
            """
        ),
        code_cell(
            """
def round5_price_files(root: Path = ROOT) -> list[Path]:
    files = sorted(
        (root / "data" / "rounds" / "ROUND_5").glob("prices_round_5_day_*.csv"),
        key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
    )
    if not files:
        raise FileNotFoundError("No prices_round_5_day_*.csv files found.")
    return files


def load_translator_quotes(root: Path = ROOT, products: list[str] = TRANSLATOR_PRODUCTS) -> pd.DataFrame:
    usecols = [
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
    ]
    frames = [pd.read_csv(path, sep=";", usecols=usecols) for path in round5_price_files(root)]
    quotes = pd.concat(frames, ignore_index=True)
    quotes = quotes[quotes["product"].isin(products)].copy()

    numeric_cols = [col for col in quotes.columns if col != "product"]
    for col in numeric_cols:
        quotes[col] = pd.to_numeric(quotes[col], errors="coerce")
    quotes["day"] = quotes["day"].astype(int)
    quotes["timestamp"] = quotes["timestamp"].astype(int)

    bid_volume_cols = ["bid_volume_1", "bid_volume_2", "bid_volume_3"]
    ask_volume_cols = ["ask_volume_1", "ask_volume_2", "ask_volume_3"]
    quotes["best_bid"] = quotes["bid_price_1"]
    quotes["best_ask"] = quotes["ask_price_1"]
    quotes["spread"] = quotes["best_ask"] - quotes["best_bid"]
    quotes["half_spread"] = 0.5 * quotes["spread"]
    quotes["total_bid_volume"] = quotes[bid_volume_cols].fillna(0).sum(axis=1)
    quotes["total_ask_volume"] = quotes[ask_volume_cols].fillna(0).sum(axis=1)
    quotes["top_bid_volume"] = quotes["bid_volume_1"]
    quotes["top_ask_volume"] = quotes["ask_volume_1"]

    first_day = int(quotes["day"].min())
    quotes["plot_time"] = (quotes["day"] - first_day) * 1_000_000 + quotes["timestamp"]
    return quotes.sort_values(["day", "timestamp", "product"]).reset_index(drop=True)


quotes = load_translator_quotes()
summary = (
    quotes.groupby(["product", "day"])
    .agg(
        rows=("timestamp", "size"),
        mid_min=("mid_price", "min"),
        mid_mean=("mid_price", "mean"),
        mid_max=("mid_price", "max"),
        spread_min=("spread", "min"),
        spread_mean=("spread", "mean"),
        spread_max=("spread", "max"),
        top_bid_volume_mean=("top_bid_volume", "mean"),
        top_ask_volume_mean=("top_ask_volume", "mean"),
        total_bid_volume_mean=("total_bid_volume", "mean"),
        total_ask_volume_mean=("total_ask_volume", "mean"),
    )
    .round(3)
)

display(summary)
quotes.head()
            """
        ),
        markdown_cell(
            """
## Pricing Curves

`SELECTED_DAY = None` plots days 2-4 as one continuous axis. Set it to `2`, `3`, or `4` to zoom into one day.
            """
        ),
        code_cell(
            """
SELECTED_DAY = 4
PRICE_SAMPLE_STRIDE = 1


def _select_plot_data(quotes: pd.DataFrame, day: int | None = None, stride: int = 1) -> tuple[pd.DataFrame, str]:
    data = quotes.copy()
    x_col = "plot_time"
    if day is not None:
        data = data[data["day"] == int(day)].copy()
        x_col = "timestamp"
    if stride > 1:
        data = data.groupby(["day", "product"], group_keys=False).apply(lambda group: group.iloc[::stride]).reset_index(drop=True)
    if data.empty:
        raise ValueError(f"No rows available for day={day!r}.")
    return data, x_col


def add_day_markers(ax, data: pd.DataFrame, x_col: str) -> None:
    if x_col != "plot_time":
        return
    day_bounds = data.groupby("day")[x_col].min().sort_index()
    for day, x in day_bounds.items():
        ax.axvline(x, color="0.25", lw=0.7, alpha=0.45)
        ax.text(x, 0.98, f"day {day}", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8, color="0.25")


def plot_price_curves(
    quotes: pd.DataFrame,
    products: list[str] = TRANSLATOR_PRODUCTS,
    day: int | None = SELECTED_DAY,
    stride: int = PRICE_SAMPLE_STRIDE,
) -> tuple[plt.Figure, list[plt.Axes]]:
    data, x_col = _select_plot_data(quotes, day=day, stride=stride)
    fig, axes = plt.subplots(len(products), 1, figsize=(18, 2.6 * len(products)), sharex=True, constrained_layout=True)
    if len(products) == 1:
        axes = [axes]

    for idx, (ax, product) in enumerate(zip(axes, products)):
        product_quotes = data[data["product"] == product].sort_values(x_col)
        ax.fill_between(
            product_quotes[x_col],
            product_quotes["best_bid"],
            product_quotes["best_ask"],
            color="#b8bec9",
            alpha=0.22,
            linewidth=0,
            label="bid-ask band" if idx == 0 else None,
        )
        ax.plot(product_quotes[x_col], product_quotes["best_bid"], color="#1f77b4", lw=0.75, alpha=0.85, label="best bid" if idx == 0 else None)
        ax.plot(product_quotes[x_col], product_quotes["best_ask"], color="#d62728", lw=0.75, alpha=0.85, label="best ask" if idx == 0 else None)
        ax.plot(product_quotes[x_col], product_quotes["mid_price"], color="#111111", lw=1.0, alpha=0.9, label="mid" if idx == 0 else None)
        add_day_markers(ax, product_quotes, x_col)
        ax.set_title(product, loc="left", fontsize=10)
        ax.set_ylabel("price")
        ax.margins(x=0)

    title_day = "days 2-4" if day is None else f"day {int(day)}"
    fig.suptitle(f"Instant Translator top-of-book pricing curves ({title_day})", fontsize=14)
    axes[0].legend(loc="upper right", ncols=4, fontsize=8)
    axes[-1].set_xlabel("timestamp" if day is not None else "continuous timestamp")
    return fig, axes


fig, axes = plot_price_curves(quotes)
plt.show()
            """
        ),
        markdown_cell(
            """
## Bid/Ask Volume And Spread

This plots top-level bid/ask volume as solid lines, optional total visible depth as dotted lines, and spread on the right axis.
            """
        ),
        code_cell(
            """
VOLUME_SAMPLE_STRIDE = 1
SHOW_TOTAL_DEPTH = True


def plot_volume_and_spread(
    quotes: pd.DataFrame,
    products: list[str] = TRANSLATOR_PRODUCTS,
    day: int | None = SELECTED_DAY,
    stride: int = VOLUME_SAMPLE_STRIDE,
    show_total_depth: bool = SHOW_TOTAL_DEPTH,
) -> tuple[plt.Figure, list[plt.Axes]]:
    data, x_col = _select_plot_data(quotes, day=day, stride=stride)
    fig, axes = plt.subplots(len(products), 1, figsize=(18, 2.55 * len(products)), sharex=True, constrained_layout=True)
    if len(products) == 1:
        axes = [axes]

    spread_handles, spread_labels = [], []
    for idx, (ax, product) in enumerate(zip(axes, products)):
        product_quotes = data[data["product"] == product].sort_values(x_col)
        spread_ax = ax.twinx()

        ax.plot(product_quotes[x_col], product_quotes["top_bid_volume"], color="#1f77b4", lw=0.8, alpha=0.85, label="top bid vol" if idx == 0 else None)
        ax.plot(product_quotes[x_col], product_quotes["top_ask_volume"], color="#d62728", lw=0.8, alpha=0.85, label="top ask vol" if idx == 0 else None)
        if show_total_depth:
            ax.plot(product_quotes[x_col], product_quotes["total_bid_volume"], color="#1f77b4", lw=0.7, alpha=0.38, ls=":", label="total bid depth" if idx == 0 else None)
            ax.plot(product_quotes[x_col], product_quotes["total_ask_volume"], color="#d62728", lw=0.7, alpha=0.38, ls=":", label="total ask depth" if idx == 0 else None)

        spread_ax.plot(product_quotes[x_col], product_quotes["spread"], color="#111111", lw=0.9, alpha=0.7, label="spread" if idx == 0 else None)
        if idx == 0:
            spread_handles, spread_labels = spread_ax.get_legend_handles_labels()
        spread_ax.set_ylabel("spread", color="#111111")
        spread_ax.tick_params(axis="y", labelcolor="#111111")
        add_day_markers(ax, product_quotes, x_col)
        ax.set_title(product, loc="left", fontsize=10)
        ax.set_ylabel("volume")
        ax.margins(x=0)

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles + spread_handles, labels + spread_labels, loc="upper right", ncols=5, fontsize=8)
    title_day = "days 2-4" if day is None else f"day {int(day)}"
    fig.suptitle(f"Instant Translator bid/ask volume and spread ({title_day})", fontsize=14)
    axes[-1].set_xlabel("timestamp" if day is not None else "continuous timestamp")
    return fig, axes


fig, axes = plot_volume_and_spread(quotes)
plt.show()
            """
        ),
        markdown_cell(
            """
## Tight Spread Quote Check Against EWM

The small-spread rows are treated as candidate anomaly quotes. The cutoff is inferred separately for each product/day by looking for the gap between the tiny spread cluster and the normal spread cluster. Then each candidate is checked against a trailing EWM mid reference:

- `cheap_ask`: best ask is below the EWM reference
- `expensive_bid`: best bid is above the EWM reference
- `inside_spread`: EWM is still inside the bid/ask band
            """
        ),
        code_cell(
            """
TIGHT_SPREAD_FIXED_CUTOFF = None  # set to an int/float to override inferred product-day cutoffs
EWM_SPAN = 100
EWM_MIN_PERIODS = 20


def infer_tight_spread_cutoff(spreads: pd.Series) -> float:
    values = np.array(sorted(spreads.dropna().unique()), dtype=float)
    if values.size == 0:
        return np.nan
    if values.size == 1:
        return float(values[0])

    median = float(np.median(spreads.dropna()))
    gaps = np.diff(values)
    candidate_idxs = np.flatnonzero((gaps > 1.0) & (values[:-1] < median))
    if candidate_idxs.size:
        idx = int(candidate_idxs[np.argmax(gaps[candidate_idxs])])
        return float(values[idx])
    return float(spreads.quantile(0.05))


def annotate_tight_spreads(quotes: pd.DataFrame, fixed_max_spread: float | None = TIGHT_SPREAD_FIXED_CUTOFF) -> pd.DataFrame:
    annotated = quotes.copy()
    annotated["tight_cutoff"] = np.nan
    annotated["tight_spread"] = False

    for (product, day), idx in annotated.groupby(["product", "day"]).groups.items():
        spreads = annotated.loc[idx, "spread"]
        cutoff = float(fixed_max_spread) if fixed_max_spread is not None else infer_tight_spread_cutoff(spreads)
        annotated.loc[idx, "tight_cutoff"] = cutoff
        annotated.loc[idx, "tight_spread"] = annotated.loc[idx, "spread"] <= cutoff

    return annotated


def add_ewm_reference(
    quotes: pd.DataFrame,
    *,
    span: int = EWM_SPAN,
    min_periods: int = EWM_MIN_PERIODS,
) -> pd.DataFrame:
    out = quotes.sort_values(["product", "day", "timestamp"]).copy()
    out["ewm_span"] = int(span)
    out["ewm_min_periods"] = int(min_periods)
    out["ewm_mid_ref"] = out.groupby(["product", "day"], sort=False)["mid_price"].transform(
        lambda values: values.shift(1).ewm(span=span, adjust=False, min_periods=min_periods).mean()
    )
    out["bid_vs_ewm"] = out["best_bid"] - out["ewm_mid_ref"]
    out["ask_vs_ewm"] = out["best_ask"] - out["ewm_mid_ref"]
    out["mid_vs_ewm"] = out["mid_price"] - out["ewm_mid_ref"]
    out["cheap_ask_vs_ewm"] = out["best_ask"] < out["ewm_mid_ref"]
    out["expensive_bid_vs_ewm"] = out["best_bid"] > out["ewm_mid_ref"]
    out["outside_ewm_ref"] = out["cheap_ask_vs_ewm"] | out["expensive_bid_vs_ewm"]
    out["ewm_side"] = np.select(
        [out["cheap_ask_vs_ewm"], out["expensive_bid_vs_ewm"]],
        ["cheap_ask", "expensive_bid"],
        default="inside_spread",
    )
    out["ewm_reference_edge"] = np.select(
        [out["cheap_ask_vs_ewm"], out["expensive_bid_vs_ewm"]],
        [out["ewm_mid_ref"] - out["best_ask"], out["best_bid"] - out["ewm_mid_ref"]],
        default=0.0,
    )
    return out.sort_values(["day", "timestamp", "product"]).reset_index(drop=True)


annotated_quotes = add_ewm_reference(annotate_tight_spreads(quotes))

tight_counts = (
    annotated_quotes.groupby(["product", "day"])
    .agg(
        rows=("timestamp", "size"),
        tight_cutoff=("tight_cutoff", "first"),
        tight_rows=("tight_spread", "sum"),
        tight_fraction=("tight_spread", "mean"),
        spread_min=("spread", "min"),
        spread_median=("spread", "median"),
        spread_max=("spread", "max"),
    )
    .assign(tight_fraction=lambda frame: frame["tight_fraction"].round(4))
)

display(tight_counts)
            """
        ),
        code_cell(
            """
def summarize_ewm_quote_edges(
    annotated: pd.DataFrame,
    *,
    group_cols: tuple[str, ...] = ("tight_spread",),
) -> pd.DataFrame:
    ready = annotated.dropna(subset=["ewm_mid_ref"]).copy()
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
                "cheap_ask_rate": float(group["cheap_ask_vs_ewm"].mean()),
                "expensive_bid_rate": float(group["expensive_bid_vs_ewm"].mean()),
                "outside_ref_rate": float(group["outside_ewm_ref"].mean()),
                "inside_ref_rate": float(1.0 - group["outside_ewm_ref"].mean()),
                "active_edge_mean": float(active["ewm_reference_edge"].mean()) if len(active) else 0.0,
                "active_edge_median": float(active["ewm_reference_edge"].median()) if len(active) else 0.0,
                "bid_vs_ewm_median": float(group["bid_vs_ewm"].median()),
                "ask_vs_ewm_median": float(group["ask_vs_ewm"].median()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


display(summarize_ewm_quote_edges(annotated_quotes).round(4))

tight_by_product_day = summarize_ewm_quote_edges(
    annotated_quotes[annotated_quotes["tight_spread"]],
    group_cols=("product", "day"),
).round(4)
display(tight_by_product_day)
            """
        ),
        code_cell(
            """
TIGHT_EWM_DAY = SELECTED_DAY


def plot_tight_ewm_overlay(
    annotated: pd.DataFrame,
    products: list[str] = TRANSLATOR_PRODUCTS,
    day: int | None = TIGHT_EWM_DAY,
) -> tuple[plt.Figure, list[plt.Axes]]:
    data = annotated.dropna(subset=["ewm_mid_ref"]).copy()
    x_col = "plot_time"
    if day is not None:
        data = data[data["day"] == int(day)].copy()
        x_col = "timestamp"
    if data.empty:
        raise ValueError(f"No EWM-ready rows available for day={day!r}.")

    fig, axes = plt.subplots(len(products), 1, figsize=(18, 2.9 * len(products)), sharex=True, constrained_layout=True)
    if len(products) == 1:
        axes = [axes]

    for idx, (ax, product) in enumerate(zip(axes, products)):
        product_quotes = data[data["product"] == product].sort_values(x_col)
        tight = product_quotes[product_quotes["tight_spread"]]
        cheap = tight[tight["cheap_ask_vs_ewm"]]
        expensive = tight[tight["expensive_bid_vs_ewm"]]
        inside = tight[~tight["outside_ewm_ref"]]

        ax.fill_between(product_quotes[x_col], product_quotes["best_bid"], product_quotes["best_ask"], color="#b8bec9", alpha=0.16, linewidth=0)
        ax.plot(product_quotes[x_col], product_quotes["mid_price"], color="#1f77b4", lw=0.75, alpha=0.7, label="mid" if idx == 0 else None)
        ax.plot(product_quotes[x_col], product_quotes["ewm_mid_ref"], color="#111111", lw=1.0, alpha=0.9, label=f"EWM({EWM_SPAN})" if idx == 0 else None)

        if not cheap.empty:
            ax.scatter(cheap[x_col], cheap["best_ask"], s=28, marker="v", color="#2ca02c", alpha=0.9, linewidths=0, label="tight cheap ask" if idx == 0 else None, zorder=5)
        if not expensive.empty:
            ax.scatter(expensive[x_col], expensive["best_bid"], s=28, marker="^", color="#9467bd", alpha=0.9, linewidths=0, label="tight expensive bid" if idx == 0 else None, zorder=5)
        if not inside.empty:
            ax.scatter(inside[x_col], inside["mid_price"], s=18, marker="o", color="#d62728", alpha=0.7, linewidths=0, label="tight inside spread" if idx == 0 else None, zorder=4)

        add_day_markers(ax, product_quotes, x_col)
        cutoff = product_quotes["tight_cutoff"].dropna().iloc[0] if product_quotes["tight_cutoff"].notna().any() else np.nan
        ax.set_title(f"{product} | tight spread <= {cutoff:g}", loc="left", fontsize=10)
        ax.set_ylabel("price")
        ax.margins(x=0)

    title_day = "days 2-4" if day is None else f"day {int(day)}"
    fig.suptitle(f"Small-spread translator quotes vs trailing EWM ({title_day})", fontsize=14)
    axes[0].legend(loc="upper right", ncols=5, fontsize=8)
    axes[-1].set_xlabel("timestamp" if day is not None else "continuous timestamp")
    return fig, axes


fig, axes = plot_tight_ewm_overlay(annotated_quotes)
plt.show()
            """
        ),
        markdown_cell(
            """
## Normal Quote Plots

These repeat the price and volume/spread plots with tight-spread candidate anomaly quotes removed, which makes the ordinary quote behavior easier to see.
            """
        ),
        code_cell(
            """
normal_quotes = annotated_quotes[~annotated_quotes["tight_spread"]].copy()

normal_quote_counts = (
    annotated_quotes.groupby(["product", "day"])
    .agg(total_rows=("timestamp", "size"), removed_tight_rows=("tight_spread", "sum"))
    .assign(normal_rows=lambda frame: frame["total_rows"] - frame["removed_tight_rows"])
)
display(normal_quote_counts)

normal_price_fig, _ = plot_price_curves(normal_quotes, day=SELECTED_DAY, stride=PRICE_SAMPLE_STRIDE)
normal_price_fig.suptitle(
    f"Instant Translator pricing curves, normal quotes only ({'days 2-4' if SELECTED_DAY is None else f'day {int(SELECTED_DAY)}'})",
    fontsize=14,
)
plt.show()

normal_volume_fig, _ = plot_volume_and_spread(normal_quotes, day=SELECTED_DAY, stride=VOLUME_SAMPLE_STRIDE)
normal_volume_fig.suptitle(
    f"Instant Translator bid/ask volume and spread, normal quotes only ({'days 2-4' if SELECTED_DAY is None else f'day {int(SELECTED_DAY)}'})",
    fontsize=14,
)
plt.show()
            """
        ),
        markdown_cell(
            """
## Correlation Matrix

The default uses within-day percent returns of `mid_price`, so day boundaries do not create artificial overnight jumps. Change `CORR_METRIC` to `"diffs"` if you want raw tick-to-tick mid changes instead.
            """
        ),
        code_cell(
            """
CORR_METRIC = "returns"  # "returns", "diffs", or "levels"
MIN_PERIODS = 100


def build_mid_matrix(quotes: pd.DataFrame, products: list[str] = TRANSLATOR_PRODUCTS) -> pd.DataFrame:
    matrix = quotes.pivot(index=["day", "timestamp"], columns="product", values="mid_price")
    return matrix.reindex(columns=products).sort_index()


def build_feature_matrix(mid_matrix: pd.DataFrame, metric: str = CORR_METRIC) -> pd.DataFrame:
    if metric == "levels":
        features = mid_matrix
    elif metric == "diffs":
        features = mid_matrix.groupby(level="day").diff()
    elif metric == "returns":
        features = mid_matrix.groupby(level="day").pct_change()
    else:
        raise ValueError("metric must be one of: levels, diffs, returns")
    return features.replace([np.inf, -np.inf], np.nan).dropna(how="all")


mid_matrix = build_mid_matrix(quotes)
features = build_feature_matrix(mid_matrix, CORR_METRIC)
translator_corr = features.corr(min_periods=MIN_PERIODS).reindex(index=TRANSLATOR_PRODUCTS, columns=TRANSLATOR_PRODUCTS)

display(translator_corr.round(4))
features.tail()
            """
        ),
        code_cell(
            """
def plot_correlation_heatmap(corr: pd.DataFrame, title: str) -> tuple[plt.Figure, plt.Axes]:
    labels = list(corr.columns)
    fig, ax = plt.subplots(figsize=(8.5, 7.2), constrained_layout=True)
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([label.replace("TRANSLATOR_", "") for label in labels], rotation=45, ha="right")
    ax.set_yticklabels([label.replace("TRANSLATOR_", "") for label in labels])

    for i in range(len(labels)):
        for j in range(len(labels)):
            value = corr.iloc[i, j]
            text_color = "white" if pd.notna(value) and abs(value) > 0.55 else "black"
            ax.text(j, i, "" if pd.isna(value) else f"{value:.2f}", ha="center", va="center", color=text_color, fontsize=10)

    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="correlation")
    return fig, ax


fig, ax = plot_correlation_heatmap(
    translator_corr,
    f"Instant Translator correlation matrix ({CORR_METRIC}, min_periods={MIN_PERIODS})",
)
plt.show()
            """
        ),
        markdown_cell(
            """
## Strongest Translator Pairs

Use this to quickly identify the tightest co-movers inside the Instant Translator class.
            """
        ),
        code_cell(
            """
def strongest_pairs(corr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    products = list(corr.columns)
    for i, product_a in enumerate(products):
        for product_b in products[i + 1 :]:
            value = corr.loc[product_a, product_b]
            if pd.isna(value):
                continue
            rows.append(
                {
                    "product_a": product_a,
                    "product_b": product_b,
                    "correlation": float(value),
                    "abs_correlation": abs(float(value)),
                }
            )
    return pd.DataFrame(rows).sort_values("abs_correlation", ascending=False).reset_index(drop=True)


display(strongest_pairs(translator_corr).round(4))
            """
        ),
        markdown_cell(
            """
## Optional: Save Figures

Run this cell when you want static PNGs in `research/round5/cache`.
            """
        ),
        code_cell(
            """
SAVE_FIGURES = False

if SAVE_FIGURES:
    price_fig, _ = plot_price_curves(quotes, day=SELECTED_DAY, stride=PRICE_SAMPLE_STRIDE)
    volume_fig, _ = plot_volume_and_spread(quotes, day=SELECTED_DAY, stride=VOLUME_SAMPLE_STRIDE)
    corr_fig, _ = plot_correlation_heatmap(
        translator_corr,
        f"Instant Translator correlation matrix ({CORR_METRIC}, min_periods={MIN_PERIODS})",
    )

    suffix = "all_days" if SELECTED_DAY is None else f"day_{int(SELECTED_DAY)}"
    price_path = CACHE_DIR / f"translator_price_curves_{suffix}.png"
    volume_path = CACHE_DIR / f"translator_volume_spread_{suffix}.png"
    corr_path = CACHE_DIR / f"translator_correlation_{CORR_METRIC}.png"
    price_fig.savefig(price_path, dpi=180)
    volume_fig.savefig(volume_path, dpi=180)
    corr_fig.savefig(corr_path, dpi=180)
    print(price_path)
    print(volume_path)
    print(corr_path)
            """
        ),
    ]

    return nb


def main() -> int:
    nb = build_notebook()
    nbf.write(nb, NOTEBOOK_PATH)
    print(f"wrote {NOTEBOOK_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
