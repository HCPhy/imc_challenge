#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

import numpy as np
import pandas as pd

from round5_correlations import build_feature_matrix, build_price_matrix, find_repo_root, load_round5_prices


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


def standardized_pca(features: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    clean = features.dropna(how="any").copy()
    standardized = (clean - clean.mean()) / clean.std(ddof=1)
    covariance = np.cov(standardized.to_numpy(dtype=float), rowvar=False)
    values, vectors = np.linalg.eigh(covariance)
    order = values.argsort()[::-1]
    values = values[order]
    vectors = vectors[:, order]

    for component in range(vectors.shape[1]):
        largest_loading = int(np.argmax(np.abs(vectors[:, component])))
        if vectors[largest_loading, component] < 0:
            vectors[:, component] *= -1

    component_names = [f"PC{i + 1}" for i in range(len(values))]
    explained = pd.Series(values / values.sum(), index=component_names, name="explained_variance")
    loadings = pd.DataFrame(vectors, index=clean.columns, columns=component_names)
    scores = pd.DataFrame(standardized.to_numpy(dtype=float) @ vectors, index=clean.index, columns=component_names)
    return explained, loadings, scores


def score_autocorrelation(scores: pd.DataFrame, max_components: int = 3) -> pd.DataFrame:
    rows = []
    for component in scores.columns[:max_components]:
        by_day = scores[component].groupby(level="day")
        rows.append(
            {
                "component": component,
                "score_std": float(scores[component].std(ddof=1)),
                "mean_day_ar1": float(by_day.apply(lambda series: series.autocorr(lag=1)).mean()),
                "mean_day_ar10": float(by_day.apply(lambda series: series.autocorr(lag=10)).mean()),
            }
        )
    return pd.DataFrame(rows)


def rename_products(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rename(index=SHORT_NAMES, columns=SHORT_NAMES)


def print_pca_block(label: str, features: pd.DataFrame) -> dict[str, pd.DataFrame | pd.Series]:
    explained, loadings, scores = standardized_pca(features)
    print(f"\n=== {label} ===")
    print(
        "explained: "
        + ", ".join(f"{name}={value * 100:.1f}%" for name, value in explained.items())
    )
    print(rename_products(loadings).round(3).to_string())
    print(score_autocorrelation(scores).round(3).to_string(index=False))
    return {"explained": explained, "loadings": loadings, "scores": scores}


def main() -> int:
    root = find_repo_root()
    price_matrix = build_price_matrix(load_round5_prices(root, price_col="mid_price"), price_col="mid_price")
    oxygen = price_matrix[OXYGEN_PRODUCTS]

    print("LEVEL CORRELATION BY DAY")
    for day, group in oxygen.groupby(level="day"):
        print(f"\nday {day}")
        print(rename_products(group.droplevel("day").corr()).round(2).to_string())

    print("\nLEVEL CORRELATION ALL DAYS")
    print(rename_products(oxygen.corr()).round(2).to_string())

    output_dir = root / "research" / "round5" / "cache"
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, dict[str, pd.DataFrame | pd.Series]] = {}
    outputs["levels"] = print_pca_block("GLOBAL STANDARDIZED LEVELS", oxygen)
    within_day_centered = oxygen.groupby(level="day").transform(lambda series: series - series.mean())
    outputs["within_day_centered_levels"] = print_pca_block("WITHIN-DAY CENTERED LEVELS", within_day_centered)
    outputs["diffs"] = print_pca_block("DIFFS", build_feature_matrix(oxygen, metric="diffs"))
    outputs["returns"] = print_pca_block("RETURNS", build_feature_matrix(oxygen, metric="returns"))

    explained_rows = []
    for feature_name, output in outputs.items():
        explained = output["explained"]
        assert isinstance(explained, pd.Series)
        for component, value in explained.items():
            explained_rows.append(
                {
                    "feature": feature_name,
                    "component": component,
                    "explained_variance": float(value),
                }
            )
        loadings = output["loadings"]
        assert isinstance(loadings, pd.DataFrame)
        loadings.to_csv(output_dir / f"oxygen_pca_{feature_name}_loadings.csv")

    pd.DataFrame(explained_rows).to_csv(output_dir / "oxygen_pca_explained_variance.csv", index=False)
    print(f"\nwrote: {output_dir / 'oxygen_pca_explained_variance.csv'}")
    print(f"wrote loadings: {output_dir / 'oxygen_pca_*_loadings.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
