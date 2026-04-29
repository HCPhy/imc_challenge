#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import os
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from statsmodels.tsa.stattools import adfuller
except ModuleNotFoundError:
    adfuller = None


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


def load_oxygen_mid_matrix(root: Path | None = None) -> pd.DataFrame:
    root = find_repo_root(root)
    usecols = ["day", "timestamp", "product", "mid_price"]
    frames = [pd.read_csv(path, sep=";", usecols=usecols) for path in round5_price_files(root)]
    prices = pd.concat(frames, ignore_index=True)
    prices = prices[prices["product"].isin(OXYGEN_PRODUCTS)].copy()
    prices["day"] = pd.to_numeric(prices["day"], errors="raise").astype(int)
    prices["timestamp"] = pd.to_numeric(prices["timestamp"], errors="raise").astype(int)
    prices["mid_price"] = pd.to_numeric(prices["mid_price"], errors="coerce")
    matrix = prices.pivot(index=["day", "timestamp"], columns="product", values="mid_price")
    return matrix.reindex(columns=OXYGEN_PRODUCTS).sort_index()


def feature_matrix(mid_matrix: pd.DataFrame, transform: str) -> pd.DataFrame:
    if transform == "level":
        features = mid_matrix
    elif transform == "log":
        features = np.log(mid_matrix)
    else:
        raise ValueError("transform must be 'level' or 'log'")
    return features.replace([np.inf, -np.inf], np.nan)


def select_scope(features: pd.DataFrame, scope: str) -> pd.DataFrame:
    if scope == "all":
        return features
    if scope.startswith("day_"):
        day = int(scope.split("_", 1)[1])
        return features.loc[features.index.get_level_values("day") == day]
    raise ValueError("scope must be 'all' or 'day_<n>'")


def fit_pair_spread(
    mid_matrix: pd.DataFrame,
    *,
    y_product: str,
    x_product: str,
    transform: str,
    scope: str = "all",
    include_intercept: bool = True,
) -> tuple[pd.Series, float, float]:
    scoped = select_scope(feature_matrix(mid_matrix, transform), scope)[[y_product, x_product]].dropna()
    y = scoped[y_product].to_numpy(dtype=float)
    x = scoped[x_product].to_numpy(dtype=float)
    if include_intercept:
        design = np.column_stack([np.ones(len(x)), x])
        alpha, beta = np.linalg.lstsq(design, y, rcond=None)[0]
    else:
        beta = np.linalg.lstsq(x[:, None], y, rcond=None)[0][0]
        alpha = 0.0
    spread = pd.Series(y - alpha - beta * x, index=scoped.index, name=f"{SHORT_NAMES[y_product]} ~ {SHORT_NAMES[x_product]}")
    return spread, float(alpha), float(beta)


def ar1_stats(values: np.ndarray) -> tuple[float, float]:
    lagged = values[:-1]
    current = values[1:]
    mask = np.isfinite(lagged) & np.isfinite(current)
    if mask.sum() < 10:
        return np.nan, np.nan
    design = np.column_stack([np.ones(mask.sum()), lagged[mask]])
    _, phi = np.linalg.lstsq(design, current[mask], rcond=None)[0]
    phi = float(phi)
    if 0.0 < phi < 1.0:
        half_life = float(-np.log(2.0) / np.log(phi))
    else:
        half_life = np.nan
    return phi, half_life


def zero_crossing_rate(values: np.ndarray) -> float:
    centered = values - np.nanmean(values)
    signs = np.sign(centered)
    valid = np.isfinite(signs)
    signs = signs[valid]
    signs = signs[signs != 0]
    if len(signs) < 2:
        return np.nan
    return float(np.mean(signs[1:] != signs[:-1]))


def stationarity_row(
    mid_matrix: pd.DataFrame,
    *,
    y_product: str,
    x_product: str,
    transform: str,
    scope: str,
    include_intercept: bool = True,
    adf_maxlag: int = 40,
) -> dict:
    spread, alpha, beta = fit_pair_spread(
        mid_matrix,
        y_product=y_product,
        x_product=x_product,
        transform=transform,
        scope=scope,
        include_intercept=include_intercept,
    )
    values = spread.to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < max(50, adf_maxlag + 5):
        raise ValueError(f"Not enough observations for {y_product} vs {x_product}, {transform}, {scope}")

    if adfuller is None:
        raise ModuleNotFoundError(
            "statsmodels is required to recompute ADF stationarity tests. "
            "Install statsmodels in this notebook kernel, or use the cached "
            "research/round5/cache/oxygen_pair_spreads/stationarity_summary.csv."
        )

    adf_stat, adf_pvalue, used_lag, nobs, critical_values, _ = adfuller(
        values,
        maxlag=adf_maxlag,
        regression="c",
        autolag="AIC",
    )
    phi, half_life = ar1_stats(values)
    return {
        "scope": scope,
        "transform": transform,
        "y_product": y_product,
        "x_product": x_product,
        "y": SHORT_NAMES[y_product],
        "x": SHORT_NAMES[x_product],
        "alpha": alpha,
        "beta": beta,
        "nobs": int(nobs),
        "adf_stat": float(adf_stat),
        "adf_pvalue": float(adf_pvalue),
        "adf_used_lag": int(used_lag),
        "adf_crit_1pct": float(critical_values["1%"]),
        "adf_crit_5pct": float(critical_values["5%"]),
        "adf_crit_10pct": float(critical_values["10%"]),
        "ar1_phi": float(phi),
        "half_life_ticks": float(half_life) if np.isfinite(half_life) else np.nan,
        "spread_mean": float(np.mean(values)),
        "spread_std": float(np.std(values, ddof=1)),
        "spread_min": float(np.min(values)),
        "spread_max": float(np.max(values)),
        "zero_crossing_rate": zero_crossing_rate(values),
    }


def analyze_pair_spreads(
    mid_matrix: pd.DataFrame,
    *,
    scopes: Iterable[str] | None = None,
    transforms: Iterable[str] = ("level", "log"),
    include_intercept: bool = True,
    adf_maxlag: int = 40,
) -> pd.DataFrame:
    if scopes is None:
        days = sorted(set(int(day) for day in mid_matrix.index.get_level_values("day")))
        scopes = ["all", *(f"day_{day}" for day in days)]

    rows = []
    for scope in scopes:
        for transform in transforms:
            for y_product, x_product in itertools.combinations(OXYGEN_PRODUCTS, 2):
                rows.append(
                    stationarity_row(
                        mid_matrix,
                        y_product=y_product,
                        x_product=x_product,
                        transform=transform,
                        scope=scope,
                        include_intercept=include_intercept,
                        adf_maxlag=adf_maxlag,
                    )
                )
    summary = pd.DataFrame(rows)
    return summary.sort_values(["scope", "transform", "adf_pvalue", "half_life_ticks"]).reset_index(drop=True)


def plot_spread_grid(
    mid_matrix: pd.DataFrame,
    rows: pd.DataFrame,
    *,
    output_path: Path | None = None,
    max_plots: int = 8,
    sample_step: int = 10,
) -> plt.Figure:
    selected = rows.head(max_plots).reset_index(drop=True)
    if selected.empty:
        raise ValueError("No rows to plot")

    ncols = 2
    nrows = int(np.ceil(len(selected) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.2 * nrows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, row in zip(axes, selected.to_dict("records")):
        spread, _, _ = fit_pair_spread(
            mid_matrix,
            y_product=row["y_product"],
            x_product=row["x_product"],
            transform=row["transform"],
            scope=row["scope"],
            include_intercept=True,
        )
        plot_frame = spread.iloc[:: max(1, int(sample_step))].reset_index()
        plot_frame["plot_x"] = plot_frame["day"] + plot_frame["timestamp"] / 1_000_000.0
        ax.plot(plot_frame["plot_x"], plot_frame[spread.name], lw=0.9)
        ax.axhline(spread.mean(), color="#111827", lw=0.8, alpha=0.7)
        ax.axhline(spread.mean() + spread.std(ddof=1), color="#64748b", lw=0.7, ls="--", alpha=0.7)
        ax.axhline(spread.mean() - spread.std(ddof=1), color="#64748b", lw=0.7, ls="--", alpha=0.7)
        ax.set_title(
            f"{row['scope']} {row['transform']}: {row['y']} ~ {row['x']}, "
            f"ADF p={row['adf_pvalue']:.3g}, hl={row['half_life_ticks']:.0f}"
        )
        ax.set_xlabel("day + timestamp / 1e6")
        ax.set_ylabel("OLS residual spread")

    for ax in axes[len(selected) :]:
        ax.set_axis_off()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)
    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test Oxygen Shake pair spreads for stationarity.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--adf-maxlag", type=int, default=40)
    parser.add_argument("--top-plots", type=int, default=8)
    parser.add_argument("--sample-step", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = find_repo_root()
    output_dir = args.output_dir or root / "research" / "round5" / "cache" / "oxygen_pair_spreads"
    output_dir.mkdir(parents=True, exist_ok=True)

    mid_matrix = load_oxygen_mid_matrix(root)
    summary = analyze_pair_spreads(mid_matrix, adf_maxlag=int(args.adf_maxlag))
    summary_path = output_dir / "stationarity_summary.csv"
    summary.to_csv(summary_path, index=False)

    top_all = summary[summary["scope"] == "all"].sort_values(["adf_pvalue", "half_life_ticks"])
    top_by_day = summary[summary["scope"] != "all"].sort_values(["adf_pvalue", "half_life_ticks"])
    plot_spread_grid(
        mid_matrix,
        top_all,
        output_path=output_dir / "top_all_scope_spreads.png",
        max_plots=int(args.top_plots),
        sample_step=int(args.sample_step),
    )
    plot_spread_grid(
        mid_matrix,
        top_by_day,
        output_path=output_dir / "top_by_day_spreads.png",
        max_plots=int(args.top_plots),
        sample_step=int(args.sample_step),
    )

    print(f"wrote: {summary_path}")
    print(f"wrote: {output_dir / 'top_all_scope_spreads.png'}")
    print(f"wrote: {output_dir / 'top_by_day_spreads.png'}")
    print()
    cols = ["scope", "transform", "y", "x", "beta", "adf_pvalue", "ar1_phi", "half_life_ticks", "spread_std"]
    print("Top all-scope spreads:")
    print(top_all[cols].head(10).round(6).to_string(index=False))
    print()
    print("Top per-day spreads:")
    print(top_by_day[cols].head(10).round(6).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
