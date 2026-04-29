#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PANEL_PRODUCTS = [
    "PANEL_1X2",
    "PANEL_2X2",
    "PANEL_1X4",
    "PANEL_2X4",
    "PANEL_4X4",
]
POSITION_LIMIT = 10
MICROSTRUCTURE_METRICS = ("bid_volume_1", "ask_volume_1", "spread")
METRIC_LABELS = {
    "mid_price": "mid price",
    "bid_volume_1": "bid vol",
    "ask_volume_1": "ask vol",
    "spread": "spread",
}
PRICE_LEVEL_CORRELATION_TRANSFORMS = {
    "raw_levels": "levels",
    "within_day_demeaned_levels": "day_demean",
    "within_day_z_levels": "day_zscore",
    "first_diffs": "diffs",
}
PRICE_LEVEL_CORRELATION_LABELS = {
    "raw_levels": "raw level",
    "within_day_demeaned_levels": "within-day demeaned level",
    "within_day_z_levels": "within-day z-scored level",
    "first_diffs": "first-difference",
}
PRICE_LEVEL_PCA_TRANSFORMS = PRICE_LEVEL_CORRELATION_TRANSFORMS.copy()
PRICE_LEVEL_PCA_LABELS = PRICE_LEVEL_CORRELATION_LABELS.copy()
SPREAD_LIQUIDITY_QUANTILES = (0.50, 0.75, 0.90, 0.95)
SPREAD_LIQUIDITY_FILTER_SPECS = (
    ("none", None, None),
    ("abs_spread_le_q50", "abs_q", 0.50),
    ("abs_spread_le_q75", "abs_q", 0.75),
    ("abs_spread_le_q90", "abs_q", 0.90),
    ("abs_spread_le_q95", "abs_q", 0.95),
    ("resid_spread_le_q50", "resid_q", 0.50),
    ("resid_spread_le_q75", "resid_q", 0.75),
    ("resid_spread_le_q90", "resid_q", 0.90),
    ("resid_spread_le_q95", "resid_q", 0.95),
    ("resid_spread_le_z0p0", "resid_z", 0.0),
    ("resid_spread_le_z0p5", "resid_z", 0.5),
    ("resid_spread_le_z1p0", "resid_z", 1.0),
    ("resid_spread_le_z1p5", "resid_z", 1.5),
    ("resid_spread_le_z2p0", "resid_z", 2.0),
    ("resid_spread_ge_q75", "resid_ge_q", 0.75),
    ("resid_spread_ge_q90", "resid_ge_q", 0.90),
)
SPREAD_LIQUIDITY_FAIL_POLICIES = ("hold", "flat")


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


def load_panel_quotes(root: Path) -> pd.DataFrame:
    usecols = [
        "day",
        "timestamp",
        "product",
        "bid_price_1",
        "bid_volume_1",
        "ask_price_1",
        "ask_volume_1",
        "mid_price",
    ]
    frames = [pd.read_csv(path, sep=";", usecols=usecols) for path in round5_price_files(root)]
    quotes = pd.concat(frames, ignore_index=True)
    quotes = quotes[quotes["product"].isin(PANEL_PRODUCTS)].copy()
    for col in ("day", "timestamp", "bid_price_1", "bid_volume_1", "ask_price_1", "ask_volume_1", "mid_price"):
        quotes[col] = pd.to_numeric(quotes[col], errors="coerce")
    quotes = quotes.dropna(subset=usecols)
    quotes["day"] = quotes["day"].astype(int)
    quotes["timestamp"] = quotes["timestamp"].astype(int)
    quotes["spread"] = quotes["ask_price_1"] - quotes["bid_price_1"]
    return quotes.sort_values(["day", "product", "timestamp"]).reset_index(drop=True)


def build_panel_metric_matrix(
    quotes: pd.DataFrame,
    metric: str,
    *,
    products: list[str] | None = None,
) -> pd.DataFrame:
    products = products or PANEL_PRODUCTS
    if metric not in quotes.columns:
        raise ValueError(f"metric {metric!r} is not available in quotes")
    matrix = quotes.pivot(index=["day", "timestamp"], columns="product", values=metric)
    return matrix.reindex(columns=products).sort_index()


def transform_panel_metric_matrix(matrix: pd.DataFrame, transform: str = "levels") -> pd.DataFrame:
    if transform == "levels":
        features = matrix
    elif transform == "day_demean":
        features = matrix - matrix.groupby(level="day").transform("mean")
    elif transform == "diffs":
        features = matrix.groupby(level="day").diff()
    elif transform == "pct_change":
        features = matrix.groupby(level="day").pct_change(fill_method=None)
    elif transform == "day_zscore":
        grouped = matrix.groupby(level="day")
        mean = grouped.transform("mean")
        std = grouped.transform("std").replace(0, np.nan)
        features = (matrix - mean) / std
    else:
        raise ValueError("transform must be one of: levels, day_demean, diffs, pct_change, day_zscore")
    return features.replace([np.inf, -np.inf], np.nan).dropna(how="all")


def build_panel_metric_correlation(
    quotes: pd.DataFrame,
    metric: str,
    *,
    transform: str = "levels",
    method: str = "pearson",
    min_periods: int = 100,
    products: list[str] | None = None,
) -> pd.DataFrame:
    products = products or PANEL_PRODUCTS
    matrix = build_panel_metric_matrix(quotes, metric, products=products)
    features = transform_panel_metric_matrix(matrix, transform=transform)
    return features.corr(method=method, min_periods=min_periods).reindex(index=products, columns=products)


def build_panel_day_metric_correlations(
    quotes: pd.DataFrame,
    metric: str,
    *,
    transform: str = "levels",
    method: str = "pearson",
    min_periods: int = 100,
    products: list[str] | None = None,
) -> dict[int, pd.DataFrame]:
    products = products or PANEL_PRODUCTS
    return {
        int(day): build_panel_metric_correlation(
            day_quotes,
            metric,
            transform=transform,
            method=method,
            min_periods=min_periods,
            products=products,
        )
        for day, day_quotes in quotes.groupby("day", sort=True)
    }


def build_panel_price_level_correlations(
    quotes: pd.DataFrame,
    *,
    transforms: dict[str, str] | None = None,
    method: str = "pearson",
    min_periods: int = 100,
    products: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    transforms = transforms or PRICE_LEVEL_CORRELATION_TRANSFORMS
    products = products or PANEL_PRODUCTS
    return {
        name: build_panel_metric_correlation(
            quotes,
            "mid_price",
            transform=transform,
            method=method,
            min_periods=min_periods,
            products=products,
        )
        for name, transform in transforms.items()
    }


def pair_correlation_table(corr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    products = list(corr.columns)
    for i, product_a in enumerate(products):
        for product_b in products[i + 1 :]:
            value = corr.loc[product_a, product_b]
            rows.append(
                {
                    "product_a": product_a,
                    "product_b": product_b,
                    "correlation": value,
                    "abs_correlation": abs(value) if pd.notna(value) else np.nan,
                }
            )
    return pd.DataFrame(rows).sort_values("abs_correlation", ascending=False).reset_index(drop=True)


def build_panel_metric_pca(
    quotes: pd.DataFrame,
    metric: str,
    *,
    transform: str = "levels",
    standardize: bool = True,
    n_components: int | None = None,
    products: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    products = products or PANEL_PRODUCTS
    matrix = build_panel_metric_matrix(quotes, metric, products=products)
    features = transform_panel_metric_matrix(matrix, transform=transform).reindex(columns=products).dropna()
    if features.empty:
        raise ValueError(f"no complete rows available for {metric!r} PCA with transform {transform!r}")

    centered = features - features.mean()
    if standardize:
        scales = features.std(ddof=1).replace(0, np.nan)
        valid_columns = scales[np.isfinite(scales)].index
        prepared = centered.loc[:, valid_columns] / scales.loc[valid_columns]
    else:
        scales = pd.Series(1.0, index=features.columns)
        valid_columns = features.columns
        prepared = centered

    prepared = prepared.replace([np.inf, -np.inf], np.nan).dropna()
    if len(prepared) < 2 or prepared.shape[1] < 2:
        raise ValueError(f"not enough variation available for {metric!r} PCA with transform {transform!r}")

    x = prepared.to_numpy(dtype=float)
    u, singular_values, vt = np.linalg.svd(x, full_matrices=False)
    max_components = min(vt.shape[0], n_components or vt.shape[0])

    for component_idx in range(max_components):
        pivot = int(np.argmax(np.abs(vt[component_idx])))
        if vt[component_idx, pivot] < 0:
            vt[component_idx] *= -1
            u[:, component_idx] *= -1

    components = [f"PC{i + 1}" for i in range(max_components)]
    explained_variance = (singular_values**2) / (len(prepared) - 1)
    total_variance = explained_variance.sum()
    explained_ratio = (
        explained_variance / total_variance
        if total_variance > 0
        else np.full_like(explained_variance, np.nan)
    )
    explained = pd.DataFrame(
        {
            "component": [f"PC{i + 1}" for i in range(len(explained_variance))],
            "explained_variance": explained_variance,
            "explained_ratio": explained_ratio,
            "cumulative_ratio": np.cumsum(explained_ratio),
            "singular_value": singular_values,
            "n_observations": len(prepared),
            "standardized": bool(standardize),
            "transform": transform,
            "metric": metric,
        }
    ).iloc[:max_components].reset_index(drop=True)

    loadings = pd.DataFrame(vt[:max_components].T, index=prepared.columns, columns=components)
    scores = pd.DataFrame(u[:, :max_components] * singular_values[:max_components], index=prepared.index, columns=components)
    preparation = pd.DataFrame(
        {
            "mean": features.loc[:, valid_columns].mean(),
            "scale": scales.loc[valid_columns],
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


def build_panel_price_level_pcas(
    quotes: pd.DataFrame,
    *,
    transforms: dict[str, str] | None = None,
    standardize: bool = True,
    n_components: int | None = None,
    products: list[str] | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    transforms = transforms or PRICE_LEVEL_PCA_TRANSFORMS
    products = products or PANEL_PRODUCTS
    return {
        name: build_panel_metric_pca(
            quotes,
            "mid_price",
            transform=transform,
            standardize=standardize,
            n_components=n_components,
            products=products,
        )
        for name, transform in transforms.items()
    }


def pca_loading_pair_table(loadings: pd.DataFrame, component: str = "PC1") -> pd.DataFrame:
    if component not in loadings.columns:
        raise ValueError(f"component {component!r} is not available in loadings")

    rows = []
    products = list(loadings.index)
    for i, product_a in enumerate(products):
        loading_a = float(loadings.loc[product_a, component])
        for product_b in products[i + 1 :]:
            loading_b = float(loadings.loc[product_b, component])
            loading_product = loading_a * loading_b
            rows.append(
                {
                    "component": component,
                    "product_a": product_a,
                    "product_b": product_b,
                    "loading_a": loading_a,
                    "loading_b": loading_b,
                    "same_direction": bool(loading_product > 0),
                    "loading_product": loading_product,
                    "abs_loading_product": abs(loading_product),
                }
            )
    return pd.DataFrame(rows).sort_values("abs_loading_product", ascending=False).reset_index(drop=True)


def build_panel_microstructure_correlations(
    quotes: pd.DataFrame,
    *,
    metrics: tuple[str, ...] = MICROSTRUCTURE_METRICS,
    transform: str = "levels",
    method: str = "pearson",
    min_periods: int = 100,
    products: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    return {
        metric: build_panel_metric_correlation(
            quotes,
            metric,
            transform=transform,
            method=method,
            min_periods=min_periods,
            products=products,
        )
        for metric in metrics
    }


def build_combined_microstructure_feature_matrix(
    quotes: pd.DataFrame,
    *,
    metrics: tuple[str, ...] = MICROSTRUCTURE_METRICS,
    transform: str = "levels",
    products: list[str] | None = None,
) -> pd.DataFrame:
    products = products or PANEL_PRODUCTS
    pieces = []
    for metric in metrics:
        matrix = build_panel_metric_matrix(quotes, metric, products=products)
        features = transform_panel_metric_matrix(matrix, transform=transform)
        label = METRIC_LABELS.get(metric, metric)
        features = features.rename(columns={product: f"{product} {label}" for product in products})
        pieces.append(features)
    return pd.concat(pieces, axis=1).dropna(how="all")


def build_combined_microstructure_correlation(
    quotes: pd.DataFrame,
    *,
    metrics: tuple[str, ...] = MICROSTRUCTURE_METRICS,
    transform: str = "levels",
    method: str = "pearson",
    min_periods: int = 100,
    products: list[str] | None = None,
) -> pd.DataFrame:
    features = build_combined_microstructure_feature_matrix(
        quotes,
        metrics=metrics,
        transform=transform,
        products=products,
    )
    return features.corr(method=method, min_periods=min_periods)


def fit_spread_implied_mid_models(quotes: pd.DataFrame, train_days: Iterable[int]) -> dict[str, tuple[float, float]]:
    models: dict[str, tuple[float, float]] = {}
    train = quotes[quotes["day"].isin(list(train_days))]
    for product, group in train.groupby("product", sort=True):
        x = np.column_stack([np.ones(len(group)), group["spread"].to_numpy(dtype=float)])
        y = group["mid_price"].to_numpy(dtype=float)
        alpha, beta = np.linalg.lstsq(x, y, rcond=None)[0]
        models[product] = (float(alpha), float(beta))
    return models


def fit_spread_liquidity_models(quotes: pd.DataFrame, train_days: Iterable[int]) -> dict[str, dict]:
    models: dict[str, dict] = {}
    train = quotes[quotes["day"].isin(list(train_days))]
    for product, group in train.groupby("product", sort=True):
        mids = group["mid_price"].to_numpy(dtype=float)
        spreads = group["spread"].to_numpy(dtype=float)
        x = np.column_stack([np.ones(len(group)), mids])
        intercept, slope = np.linalg.lstsq(x, spreads, rcond=None)[0]
        expected_spread = intercept + slope * mids
        spread_resid = spreads - expected_spread
        resid_series = pd.Series(spread_resid)
        models[product] = {
            "intercept": float(intercept),
            "slope": float(slope),
            "resid_std": float(np.std(spread_resid, ddof=1)) if len(spread_resid) > 1 else np.nan,
            "abs_quantiles": {
                quantile: float(group["spread"].quantile(quantile))
                for quantile in SPREAD_LIQUIDITY_QUANTILES
            },
            "resid_quantiles": {
                quantile: float(resid_series.quantile(quantile))
                for quantile in SPREAD_LIQUIDITY_QUANTILES
            },
        }
    return models


def spread_liquidity_filter_passes(
    *,
    spread: float,
    mid: float,
    liquidity_model: dict,
    filter_kind: str | None,
    filter_param: float | None,
) -> bool:
    if filter_kind is None:
        return True

    expected_spread = liquidity_model["intercept"] + liquidity_model["slope"] * mid
    spread_resid = spread - expected_spread
    if filter_kind == "abs_q":
        return spread <= liquidity_model["abs_quantiles"][filter_param]
    if filter_kind == "resid_q":
        return spread_resid <= liquidity_model["resid_quantiles"][filter_param]
    if filter_kind == "resid_z":
        resid_std = liquidity_model["resid_std"]
        if not np.isfinite(resid_std) or resid_std == 0:
            return True
        return spread_resid <= filter_param * resid_std
    if filter_kind == "resid_ge_q":
        return spread_resid >= liquidity_model["resid_quantiles"][filter_param]
    raise ValueError(f"unknown spread liquidity filter kind: {filter_kind}")


def simulate_product(
    group: pd.DataFrame,
    *,
    alpha: float,
    beta: float,
    entry: float,
    exit_threshold: float,
    rebalance: int,
    sizing: str,
    scale: float,
    flatten_timestamp: int,
) -> tuple[float, int, int]:
    timestamps = group["timestamp"].to_numpy(dtype=int)
    bids = group["bid_price_1"].to_numpy(dtype=float)
    asks = group["ask_price_1"].to_numpy(dtype=float)
    mids = group["mid_price"].to_numpy(dtype=float)
    spreads = group["spread"].to_numpy(dtype=float)
    signal = alpha + beta * spreads - mids

    position = 0
    cash = 0.0
    fill_count = 0
    traded_units = 0

    for idx, timestamp in enumerate(timestamps):
        if timestamp >= flatten_timestamp:
            target = 0
        elif timestamp % rebalance != 0:
            continue
        elif abs(signal[idx]) < exit_threshold:
            target = 0
        elif abs(signal[idx]) >= entry:
            if sizing == "full":
                target = POSITION_LIMIT if signal[idx] > 0 else -POSITION_LIMIT
            elif sizing == "proportional":
                target = int(np.clip(round(signal[idx] / scale), -POSITION_LIMIT, POSITION_LIMIT))
            else:
                raise ValueError("sizing must be 'full' or 'proportional'")
        else:
            target = position

        delta = target - position
        if delta > 0:
            cash -= delta * asks[idx]
            position += delta
            fill_count += 1
            traded_units += delta
        elif delta < 0:
            quantity = -delta
            cash += quantity * bids[idx]
            position -= quantity
            fill_count += 1
            traded_units += quantity

    final_equity = cash + position * mids[-1]
    return float(final_equity), int(fill_count), int(traded_units)


def simulate_product_with_spread_liquidity_filter(
    group: pd.DataFrame,
    *,
    alpha: float,
    beta: float,
    liquidity_model: dict,
    liquidity_filter_kind: str | None,
    liquidity_filter_param: float | None,
    fail_policy: str,
    entry: float,
    exit_threshold: float,
    rebalance: int,
    sizing: str,
    scale: float,
    flatten_timestamp: int,
) -> tuple[float, int, int, int, int]:
    if group.empty:
        return 0.0, 0, 0, 0, 0

    timestamps = group["timestamp"].to_numpy(dtype=int)
    bids = group["bid_price_1"].to_numpy(dtype=float)
    asks = group["ask_price_1"].to_numpy(dtype=float)
    mids = group["mid_price"].to_numpy(dtype=float)
    spreads = group["spread"].to_numpy(dtype=float)
    signal = alpha + beta * spreads - mids

    position = 0
    cash = 0.0
    fill_count = 0
    traded_units = 0
    eligible_checks = 0
    eligible_hits = 0

    for idx, timestamp in enumerate(timestamps):
        if timestamp >= flatten_timestamp:
            target = 0
        elif timestamp % rebalance != 0:
            continue
        else:
            passes_filter = spread_liquidity_filter_passes(
                spread=spreads[idx],
                mid=mids[idx],
                liquidity_model=liquidity_model,
                filter_kind=liquidity_filter_kind,
                filter_param=liquidity_filter_param,
            )
            eligible_checks += 1
            eligible_hits += int(passes_filter)

            if not passes_filter and fail_policy == "hold":
                continue
            if not passes_filter and fail_policy == "flat":
                target = 0
            elif abs(signal[idx]) < exit_threshold:
                target = 0
            elif abs(signal[idx]) >= entry:
                if sizing == "full":
                    target = POSITION_LIMIT if signal[idx] > 0 else -POSITION_LIMIT
                elif sizing == "proportional":
                    target = int(np.clip(round(signal[idx] / scale), -POSITION_LIMIT, POSITION_LIMIT))
                else:
                    raise ValueError("sizing must be 'full' or 'proportional'")
            else:
                target = position

        delta = target - position
        if delta > 0:
            cash -= delta * asks[idx]
            position += delta
            fill_count += 1
            traded_units += delta
        elif delta < 0:
            quantity = -delta
            cash += quantity * bids[idx]
            position -= quantity
            fill_count += 1
            traded_units += quantity

    final_equity = cash + position * mids[-1]
    return (
        float(final_equity),
        int(fill_count),
        int(traded_units),
        int(eligible_checks),
        int(eligible_hits),
    )


def simulate_config(
    quotes: pd.DataFrame,
    *,
    test_day: int,
    train_days: list[int],
    products: list[str],
    entry: float,
    exit_threshold: float,
    rebalance: int,
    sizing: str,
    scale: float = 200.0,
    flatten_timestamp: int = 999_500,
) -> dict:
    models = fit_spread_implied_mid_models(quotes, train_days)
    equity_by_product: dict[str, float] = {}
    total_fills = 0
    total_units = 0

    for product in products:
        group = quotes[(quotes["day"] == test_day) & (quotes["product"] == product)]
        equity, fills, units = simulate_product(
            group,
            alpha=models[product][0],
            beta=models[product][1],
            entry=entry,
            exit_threshold=exit_threshold,
            rebalance=rebalance,
            sizing=sizing,
            scale=scale,
            flatten_timestamp=flatten_timestamp,
        )
        equity_by_product[product] = equity
        total_fills += fills
        total_units += units

    row = {
        "test_day": int(test_day),
        "train_days": "".join(str(day) for day in train_days),
        "products": ",".join(products),
        "entry": float(entry),
        "exit": float(exit_threshold),
        "rebalance": int(rebalance),
        "sizing": sizing,
        "scale": float(scale),
        "equity": float(sum(equity_by_product.values())),
        "fills": int(total_fills),
        "units": int(total_units),
    }
    for product in PANEL_PRODUCTS:
        row[f"eq_{product}"] = float(equity_by_product.get(product, 0.0))
    return row


def simulate_spread_liquidity_config(
    quotes: pd.DataFrame,
    *,
    test_day: int,
    train_days: list[int],
    products: list[str],
    entry: float,
    exit_threshold: float,
    rebalance: int,
    sizing: str,
    scale: float = 200.0,
    flatten_timestamp: int = 999_500,
    liquidity_filter_name: str,
    liquidity_filter_kind: str | None,
    liquidity_filter_param: float | None,
    fail_policy: str,
    implied_mid_models: dict[str, tuple[float, float]] | None = None,
    liquidity_models: dict[str, dict] | None = None,
) -> dict:
    if fail_policy not in SPREAD_LIQUIDITY_FAIL_POLICIES:
        raise ValueError(f"fail_policy must be one of {SPREAD_LIQUIDITY_FAIL_POLICIES}")

    implied_mid_models = implied_mid_models or fit_spread_implied_mid_models(quotes, train_days)
    liquidity_models = liquidity_models or fit_spread_liquidity_models(quotes, train_days)
    equity_by_product: dict[str, float] = {}
    total_fills = 0
    total_units = 0
    total_eligible_checks = 0
    total_eligible_hits = 0

    for product in products:
        group = quotes[(quotes["day"] == test_day) & (quotes["product"] == product)]
        equity, fills, units, eligible_checks, eligible_hits = simulate_product_with_spread_liquidity_filter(
            group,
            alpha=implied_mid_models[product][0],
            beta=implied_mid_models[product][1],
            liquidity_model=liquidity_models[product],
            liquidity_filter_kind=liquidity_filter_kind,
            liquidity_filter_param=liquidity_filter_param,
            fail_policy=fail_policy,
            entry=entry,
            exit_threshold=exit_threshold,
            rebalance=rebalance,
            sizing=sizing,
            scale=scale,
            flatten_timestamp=flatten_timestamp,
        )
        equity_by_product[product] = equity
        total_fills += fills
        total_units += units
        total_eligible_checks += eligible_checks
        total_eligible_hits += eligible_hits

    row = {
        "test_day": int(test_day),
        "train_days": "".join(str(day) for day in train_days),
        "products": ",".join(products),
        "entry": float(entry),
        "exit": float(exit_threshold),
        "rebalance": int(rebalance),
        "sizing": sizing,
        "scale": float(scale),
        "liquidity_filter": liquidity_filter_name,
        "liquidity_filter_kind": liquidity_filter_kind or "",
        "liquidity_filter_param": -1.0 if liquidity_filter_param is None else float(liquidity_filter_param),
        "fail_policy": fail_policy,
        "equity": float(sum(equity_by_product.values())),
        "fills": int(total_fills),
        "units": int(total_units),
        "eligible_rate": (
            float(total_eligible_hits / total_eligible_checks)
            if total_eligible_checks
            else 1.0
        ),
    }
    for product in PANEL_PRODUCTS:
        row[f"eq_{product}"] = float(equity_by_product.get(product, 0.0))
    return row


def run_candidate_sweep(quotes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = [
        (PANEL_PRODUCTS, 200, 0, 5_000, "full"),
        (PANEL_PRODUCTS, 500, 0, 1_000, "full"),
        (PANEL_PRODUCTS, 1_000, 0, 500, "full"),
        (["PANEL_4X4", "PANEL_2X4", "PANEL_1X4", "PANEL_2X2"], 500, 0, 1_000, "full"),
        (["PANEL_4X4", "PANEL_2X4", "PANEL_1X4"], 500, 0, 1_000, "full"),
        (["PANEL_4X4", "PANEL_2X4"], 200, 0, 5_000, "full"),
    ]

    rows = []
    for test_day in (2, 3, 4):
        train_days = [day for day in (2, 3, 4) if day != test_day]
        for products, entry, exit_threshold, rebalance, sizing in candidates:
            rows.append(
                simulate_config(
                    quotes,
                    test_day=test_day,
                    train_days=train_days,
                    products=products,
                    entry=entry,
                    exit_threshold=exit_threshold,
                    rebalance=rebalance,
                    sizing=sizing,
                )
            )

    per_day = pd.DataFrame(rows)
    key_cols = ["products", "entry", "exit", "rebalance", "sizing", "scale"]
    summary = (
        per_day.groupby(key_cols, sort=False)
        .agg(
            sum_equity=("equity", "sum"),
            mean_equity=("equity", "mean"),
            min_day_equity=("equity", "min"),
            fills=("fills", "sum"),
            units=("units", "sum"),
        )
        .reset_index()
    )
    for day in (2, 3, 4):
        day_equity = per_day[per_day["test_day"] == day].set_index(key_cols)["equity"]
        summary[f"d{day}"] = summary.set_index(key_cols).index.map(day_equity).astype(float)
    return per_day, summary.sort_values("sum_equity", ascending=False).reset_index(drop=True)


def run_spread_liquidity_gate_sweep(quotes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = [
        (PANEL_PRODUCTS, 200, 0, 5_000, "full"),
        (PANEL_PRODUCTS, 500, 0, 1_000, "full"),
        (["PANEL_4X4", "PANEL_2X4", "PANEL_1X4", "PANEL_2X2"], 500, 0, 1_000, "full"),
        (["PANEL_4X4", "PANEL_2X4", "PANEL_1X4"], 500, 0, 1_000, "full"),
    ]

    rows = []
    days = sorted(quotes["day"].unique())
    for test_day in days:
        train_days = [day for day in days if day != test_day]
        implied_mid_models = fit_spread_implied_mid_models(quotes, train_days)
        liquidity_models = fit_spread_liquidity_models(quotes, train_days)
        for products, entry, exit_threshold, rebalance, sizing in candidates:
            for filter_name, filter_kind, filter_param in SPREAD_LIQUIDITY_FILTER_SPECS:
                for fail_policy in SPREAD_LIQUIDITY_FAIL_POLICIES:
                    rows.append(
                        simulate_spread_liquidity_config(
                            quotes,
                            test_day=test_day,
                            train_days=train_days,
                            products=products,
                            entry=entry,
                            exit_threshold=exit_threshold,
                            rebalance=rebalance,
                            sizing=sizing,
                            liquidity_filter_name=filter_name,
                            liquidity_filter_kind=filter_kind,
                            liquidity_filter_param=filter_param,
                            fail_policy=fail_policy,
                            implied_mid_models=implied_mid_models,
                            liquidity_models=liquidity_models,
                        )
                    )

    per_day = pd.DataFrame(rows)
    key_cols = [
        "products",
        "entry",
        "exit",
        "rebalance",
        "sizing",
        "scale",
        "liquidity_filter",
        "liquidity_filter_kind",
        "liquidity_filter_param",
        "fail_policy",
    ]
    summary = (
        per_day.groupby(key_cols, sort=False, dropna=False)
        .agg(
            sum_equity=("equity", "sum"),
            mean_equity=("equity", "mean"),
            min_day_equity=("equity", "min"),
            fills=("fills", "sum"),
            units=("units", "sum"),
            eligible_rate=("eligible_rate", "mean"),
        )
        .reset_index()
    )
    for day in days:
        day_equity = per_day[per_day["test_day"] == day].set_index(key_cols)["equity"]
        summary[f"d{day}"] = summary.set_index(key_cols).index.map(day_equity).astype(float)
    return per_day, summary.sort_values("sum_equity", ascending=False).reset_index(drop=True)


def main() -> int:
    root = find_repo_root()
    quotes = load_panel_quotes(root)
    output_dir = root / "research" / "round5" / "cache"
    output_dir.mkdir(parents=True, exist_ok=True)

    per_day, summary = run_candidate_sweep(quotes)
    per_day_path = output_dir / "panel_spread_implied_mid_signal_per_day.csv"
    summary_path = output_dir / "panel_spread_implied_mid_signal_summary.csv"
    per_day.to_csv(per_day_path, index=False)
    summary.to_csv(summary_path, index=False)

    liquidity_per_day, liquidity_summary = run_spread_liquidity_gate_sweep(quotes)
    liquidity_per_day_path = output_dir / "panel_spread_liquidity_gate_per_day.csv"
    liquidity_summary_path = output_dir / "panel_spread_liquidity_gate_summary.csv"
    liquidity_per_day.to_csv(liquidity_per_day_path, index=False)
    liquidity_summary.to_csv(liquidity_summary_path, index=False)

    microstructure_correlations = build_panel_microstructure_correlations(quotes)
    microstructure_paths = []
    for metric, corr in microstructure_correlations.items():
        metric_path = output_dir / f"panel_microstructure_corr_{metric}.csv"
        corr.to_csv(metric_path)
        microstructure_paths.append(metric_path)

    price_level_correlations = build_panel_price_level_correlations(quotes)
    price_level_paths = []
    for name, corr in price_level_correlations.items():
        price_path = output_dir / f"panel_price_level_corr_{name}.csv"
        corr.to_csv(price_path)
        price_level_paths.append(price_path)

    price_level_pcas = build_panel_price_level_pcas(quotes)
    price_pca_paths = []
    for name, pca in price_level_pcas.items():
        explained_path = output_dir / f"panel_price_level_pca_{name}_explained_variance.csv"
        loadings_path = output_dir / f"panel_price_level_pca_{name}_loadings.csv"
        pca["explained_variance"].to_csv(explained_path, index=False)
        pca["loadings"].to_csv(loadings_path)
        price_pca_paths.extend([explained_path, loadings_path])

    combined_corr = build_combined_microstructure_correlation(quotes)
    combined_corr_path = output_dir / "panel_microstructure_corr_combined.csv"
    combined_corr.to_csv(combined_corr_path)

    print("Spread-implied mid target simulation, leave-one-day-out")
    print(summary.round(2).to_string(index=False))
    print()
    print("Spread-liquidity gate sweep, top 20")
    print(liquidity_summary.head(20).round(2).to_string(index=False))
    print()
    print(f"wrote: {summary_path}")
    print(f"wrote: {per_day_path}")
    print(f"wrote: {liquidity_summary_path}")
    print(f"wrote: {liquidity_per_day_path}")
    for metric_path in microstructure_paths:
        print(f"wrote: {metric_path}")
    for price_path in price_level_paths:
        print(f"wrote: {price_path}")
    for price_pca_path in price_pca_paths:
        print(f"wrote: {price_pca_path}")
    print(f"wrote: {combined_corr_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
