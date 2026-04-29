#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CACHE_VERSION = 1

CATEGORY_PRODUCTS: Dict[str, list[str]] = {
    "Galaxy Sounds Recorders": [
        "GALAXY_SOUNDS_DARK_MATTER",
        "GALAXY_SOUNDS_BLACK_HOLES",
        "GALAXY_SOUNDS_PLANETARY_RINGS",
        "GALAXY_SOUNDS_SOLAR_WINDS",
        "GALAXY_SOUNDS_SOLAR_FLAMES",
    ],
    "Vertical Sleeping Pods": [
        "SLEEP_POD_SUEDE",
        "SLEEP_POD_LAMB_WOOL",
        "SLEEP_POD_POLYESTER",
        "SLEEP_POD_NYLON",
        "SLEEP_POD_COTTON",
    ],
    "Organic Microchips": [
        "MICROCHIP_CIRCLE",
        "MICROCHIP_OVAL",
        "MICROCHIP_SQUARE",
        "MICROCHIP_RECTANGLE",
        "MICROCHIP_TRIANGLE",
    ],
    "Purification Pebbles": [
        "PEBBLES_XS",
        "PEBBLES_S",
        "PEBBLES_M",
        "PEBBLES_L",
        "PEBBLES_XL",
    ],
    "Domestic Robots": [
        "ROBOT_VACUUMING",
        "ROBOT_MOPPING",
        "ROBOT_DISHES",
        "ROBOT_LAUNDRY",
        "ROBOT_IRONING",
    ],
    "UV-Visors": [
        "UV_VISOR_YELLOW",
        "UV_VISOR_AMBER",
        "UV_VISOR_ORANGE",
        "UV_VISOR_RED",
        "UV_VISOR_MAGENTA",
    ],
    "Instant Translators": [
        "TRANSLATOR_SPACE_GRAY",
        "TRANSLATOR_ASTRO_BLACK",
        "TRANSLATOR_ECLIPSE_CHARCOAL",
        "TRANSLATOR_GRAPHITE_MIST",
        "TRANSLATOR_VOID_BLUE",
    ],
    "Construction Panels": [
        "PANEL_1X2",
        "PANEL_2X2",
        "PANEL_1X4",
        "PANEL_2X4",
        "PANEL_4X4",
    ],
    "Liquid Breath Oxygen Shakes": [
        "OXYGEN_SHAKE_MORNING_BREATH",
        "OXYGEN_SHAKE_EVENING_BREATH",
        "OXYGEN_SHAKE_MINT",
        "OXYGEN_SHAKE_CHOCOLATE",
        "OXYGEN_SHAKE_GARLIC",
    ],
    "Protein Snack Packs": [
        "SNACKPACK_CHOCOLATE",
        "SNACKPACK_VANILLA",
        "SNACKPACK_PISTACHIO",
        "SNACKPACK_STRAWBERRY",
        "SNACKPACK_RASPBERRY",
    ],
}

PRODUCT_ORDER = [product for products in CATEGORY_PRODUCTS.values() for product in products]
PRODUCT_TO_CATEGORY = {
    product: category for category, products in CATEGORY_PRODUCTS.items() for product in products
}


@dataclass(frozen=True)
class CorrelationResult:
    correlation: pd.DataFrame
    cache_path: Path
    metadata_path: Path
    metadata: dict
    used_cache: bool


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


def file_fingerprint(paths: Iterable[Path]) -> list[dict]:
    fingerprint = []
    for path in paths:
        stat = path.stat()
        fingerprint.append(
            {
                "path": path.name,
                "size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }
        )
    return fingerprint


def load_round5_prices(root: Path, price_col: str = "mid_price") -> pd.DataFrame:
    usecols = ["day", "timestamp", "product", price_col]
    frames = [
        pd.read_csv(path, sep=";", usecols=usecols)
        for path in round5_price_files(root)
    ]
    prices = pd.concat(frames, ignore_index=True)
    prices["day"] = pd.to_numeric(prices["day"], errors="raise").astype(int)
    prices["timestamp"] = pd.to_numeric(prices["timestamp"], errors="raise").astype(int)
    prices[price_col] = pd.to_numeric(prices[price_col], errors="coerce")
    return prices.sort_values(["day", "timestamp", "product"]).reset_index(drop=True)


def build_price_matrix(prices: pd.DataFrame, price_col: str = "mid_price") -> pd.DataFrame:
    matrix = prices.pivot(index=["day", "timestamp"], columns="product", values=price_col)
    missing_products = sorted(set(PRODUCT_ORDER) - set(matrix.columns))
    extra_products = sorted(set(matrix.columns) - set(PRODUCT_ORDER))
    if missing_products or extra_products:
        raise ValueError(
            "Round 5 product mismatch. "
            f"missing_products={missing_products}; extra_products={extra_products}"
        )
    return matrix.reindex(columns=PRODUCT_ORDER).sort_index()


def build_feature_matrix(price_matrix: pd.DataFrame, metric: str = "returns") -> pd.DataFrame:
    if metric == "levels":
        features = price_matrix
    elif metric == "diffs":
        features = price_matrix.groupby(level="day").diff()
    elif metric == "returns":
        features = price_matrix.groupby(level="day").pct_change()
    elif metric == "log_returns":
        features = np.log(price_matrix).groupby(level="day").diff()
    else:
        raise ValueError("metric must be one of: levels, diffs, returns, log_returns")

    return features.replace([np.inf, -np.inf], np.nan).dropna(how="all")


def compute_correlation(
    root: Path,
    *,
    metric: str = "returns",
    price_col: str = "mid_price",
    min_periods: int = 100,
) -> pd.DataFrame:
    prices = load_round5_prices(root, price_col=price_col)
    price_matrix = build_price_matrix(prices, price_col=price_col)
    feature_matrix = build_feature_matrix(price_matrix, metric=metric)
    return feature_matrix.corr(min_periods=min_periods).reindex(index=PRODUCT_ORDER, columns=PRODUCT_ORDER)


def cache_names(metric: str, price_col: str, min_periods: int) -> tuple[str, str]:
    stem = f"round5_correlation_{metric}_{price_col}_min{min_periods}"
    return f"{stem}.csv", f"{stem}.metadata.json"


def expected_metadata(
    root: Path,
    *,
    metric: str,
    price_col: str,
    min_periods: int,
) -> dict:
    return {
        "cache_version": CACHE_VERSION,
        "metric": metric,
        "price_col": price_col,
        "min_periods": int(min_periods),
        "price_files": file_fingerprint(round5_price_files(root)),
        "product_order": PRODUCT_ORDER,
    }


def compute_or_load_correlation(
    root: Path | None = None,
    *,
    metric: str = "returns",
    price_col: str = "mid_price",
    min_periods: int = 100,
    cache_dir: Path | None = None,
    force: bool = False,
) -> CorrelationResult:
    root = find_repo_root(root)
    cache_dir = cache_dir or root / "research" / "round5" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    csv_name, metadata_name = cache_names(metric, price_col, min_periods)
    cache_path = cache_dir / csv_name
    metadata_path = cache_dir / metadata_name
    metadata = expected_metadata(
        root,
        metric=metric,
        price_col=price_col,
        min_periods=min_periods,
    )

    if not force and cache_path.exists() and metadata_path.exists():
        cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if cached_metadata == metadata:
            corr = pd.read_csv(cache_path, index_col=0)
            corr = corr.reindex(index=PRODUCT_ORDER, columns=PRODUCT_ORDER)
            return CorrelationResult(corr, cache_path, metadata_path, metadata, used_cache=True)

    corr = compute_correlation(
        root,
        metric=metric,
        price_col=price_col,
        min_periods=min_periods,
    )
    corr.to_csv(cache_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return CorrelationResult(corr, cache_path, metadata_path, metadata, used_cache=False)


def top_correlations(
    corr: pd.DataFrame,
    *,
    n: int = 25,
    min_abs_corr: float = 0.0,
    include_self: bool = False,
) -> pd.DataFrame:
    rows = []
    products = list(corr.columns)
    for i, product_a in enumerate(products):
        for j, product_b in enumerate(products):
            if not include_self and j <= i:
                continue
            value = corr.loc[product_a, product_b]
            if pd.isna(value):
                continue
            abs_corr = abs(float(value))
            if abs_corr < min_abs_corr:
                continue
            rows.append(
                {
                    "product_a": product_a,
                    "category_a": PRODUCT_TO_CATEGORY.get(product_a, ""),
                    "product_b": product_b,
                    "category_b": PRODUCT_TO_CATEGORY.get(product_b, ""),
                    "correlation": float(value),
                    "abs_correlation": abs_corr,
                    "same_category": PRODUCT_TO_CATEGORY.get(product_a) == PRODUCT_TO_CATEGORY.get(product_b),
                }
            )
    return pd.DataFrame(rows).sort_values("abs_correlation", ascending=False).head(n).reset_index(drop=True)


def category_average_correlations(corr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for category_a, products_a in CATEGORY_PRODUCTS.items():
        for category_b, products_b in CATEGORY_PRODUCTS.items():
            block = corr.loc[products_a, products_b].copy()
            if category_a == category_b:
                block = block.where(~np.eye(len(products_a), dtype=bool))
            rows.append(
                {
                    "category_a": category_a,
                    "category_b": category_b,
                    "mean_corr": float(block.stack().mean()),
                    "mean_abs_corr": float(block.abs().stack().mean()),
                }
            )
    return pd.DataFrame(rows)


def plot_correlation_heatmap(
    corr: pd.DataFrame,
    *,
    category_products: Mapping[str, list[str]] | None = None,
    title: str = "Round 5 Product Return Correlations",
    figsize: tuple[float, float] = (16, 14),
    ax=None,
):
    category_products = category_products or CATEGORY_PRODUCTS
    order = [product for products in category_products.values() for product in products]
    corr = corr.reindex(index=order, columns=order)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks(range(len(order)))
    ax.set_yticks(range(len(order)))
    ax.set_xticklabels(order, rotation=90, fontsize=6)
    ax.set_yticklabels(order, fontsize=6)

    boundaries = np.cumsum([len(products) for products in category_products.values()])
    for boundary in boundaries[:-1]:
        ax.axhline(boundary - 0.5, color="black", lw=0.8, alpha=0.55)
        ax.axvline(boundary - 0.5, color="black", lw=0.8, alpha=0.55)

    centers = []
    start = 0
    for products in category_products.values():
        centers.append(start + (len(products) - 1) / 2)
        start += len(products)
    category_labels = list(category_products.keys())

    top_ax = ax.secondary_xaxis("top")
    top_ax.set_xticks(centers)
    top_ax.set_xticklabels(category_labels, rotation=90, fontsize=8)
    top_ax.tick_params(length=0)

    left_ax = ax.secondary_yaxis("right")
    left_ax.set_yticks(centers)
    left_ax.set_yticklabels(category_labels, fontsize=8)
    left_ax.tick_params(length=0)

    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="correlation")
    return ax


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute and cache Round 5 product correlation matrices.")
    parser.add_argument("--metric", default="returns", choices=["levels", "diffs", "returns", "log_returns"])
    parser.add_argument("--price-col", default="mid_price")
    parser.add_argument("--min-periods", type=int, default=100)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="Recompute even when cache metadata matches.")
    parser.add_argument("--plot", action="store_true", help="Also write a heatmap PNG next to the cache file.")
    parser.add_argument("--top", type=int, default=25, help="Number of strongest pairs to print.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = find_repo_root()
    result = compute_or_load_correlation(
        root,
        metric=args.metric,
        price_col=args.price_col,
        min_periods=args.min_periods,
        cache_dir=args.cache_dir,
        force=args.force,
    )
    status = "loaded cache" if result.used_cache else "computed cache"
    print(f"{status}: {result.cache_path}")
    print(top_correlations(result.correlation, n=args.top).to_string(index=False))

    if args.plot:
        out_path = result.cache_path.with_suffix(".png")
        plot_correlation_heatmap(
            result.correlation,
            title=f"Round 5 {args.metric.replace('_', ' ')} correlation ({args.price_col})",
        )
        plt.tight_layout()
        plt.savefig(out_path, dpi=180)
        print(f"wrote heatmap: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
