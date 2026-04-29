#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from round5_snackpack_mispricing import compute_or_load_mispricing_test
from round5_snackpack_pairs import SNACKPACK_PRODUCTS, file_fingerprint, find_repo_root, round5_price_files


CACHE_VERSION = 1
DEFAULT_HORIZONS = (10, 50, 100, 250, 500)
DEFAULT_Z_BINS = (-math.inf, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, math.inf)
DEFAULT_THRESHOLDS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


@dataclass(frozen=True)
class ZScoreForwardReturnResult:
    binned: pd.DataFrame
    thresholds: pd.DataFrame
    cache_dir: Path
    metadata: dict
    used_cache: bool


def z_bucket_labels(bins: Sequence[float]) -> list[str]:
    labels = []
    for left, right in zip(bins[:-1], bins[1:]):
        left_s = "-inf" if left == -math.inf else f"{left:g}"
        right_s = "inf" if right == math.inf else f"{right:g}"
        labels.append(f"({left_s}, {right_s}]")
    return labels


def z_bucket_midpoints(bins: Sequence[float]) -> list[float]:
    finite = [value for value in bins if math.isfinite(value)]
    step = min(
        abs(b - a)
        for a, b in zip(finite[:-1], finite[1:])
        if math.isfinite(a) and math.isfinite(b) and b > a
    )
    mids = []
    for left, right in zip(bins[:-1], bins[1:]):
        if left == -math.inf:
            mids.append(right - 0.5 * step)
        elif right == math.inf:
            mids.append(left + 0.5 * step)
        else:
            mids.append(0.5 * (left + right))
    return mids


def cache_stem(
    *,
    horizons: Sequence[int],
    z_bins: Sequence[float],
    thresholds: Sequence[float],
    lookback: int,
    min_periods: int,
    n_factors: int,
    fit_interval: int,
) -> str:
    horizon_part = "-".join(str(int(h)) for h in horizons)
    bin_part = "-".join("ninf" if b == -math.inf else "inf" if b == math.inf else f"{b:g}" for b in z_bins)
    threshold_part = "-".join(f"{t:g}" for t in thresholds)
    return (
        f"snackpack_zscore_fwd_h{horizon_part}_bins{bin_part}_thr{threshold_part}_"
        f"lb{lookback}_min{min_periods}_f{n_factors}_fit{fit_interval}"
    ).replace(".", "p").replace("-", "m")


def expected_metadata(
    root: Path,
    *,
    horizons: Sequence[int],
    z_bins: Sequence[float],
    thresholds: Sequence[float],
    lookback: int,
    min_periods: int,
    n_factors: int,
    fit_interval: int,
) -> dict:
    return {
        "cache_version": CACHE_VERSION,
        "products": SNACKPACK_PRODUCTS,
        "horizons": [int(horizon) for horizon in horizons],
        "z_bins": [None if value == -math.inf else "inf" if value == math.inf else float(value) for value in z_bins],
        "thresholds": [float(threshold) for threshold in thresholds],
        "lookback": int(lookback),
        "min_periods": int(min_periods),
        "n_factors": int(n_factors),
        "fit_interval": int(fit_interval),
        "price_files": file_fingerprint(round5_price_files(root)),
    }


def build_forward_samples(
    overlay: pd.DataFrame,
    *,
    horizons: Sequence[int],
) -> pd.DataFrame:
    base = overlay[["day", "timestamp", "product", "mid_price", "mispricing_z"]].copy()
    base = base.sort_values(["product", "day", "timestamp"]).reset_index(drop=True)
    base["log_mid"] = np.log(base["mid_price"])

    samples = []
    grouped = base.groupby(["product", "day"], sort=False)
    for horizon in horizons:
        frame = base.copy()
        frame["horizon_steps"] = int(horizon)
        frame["future_log_return_bps"] = 10_000.0 * grouped["log_mid"].shift(-int(horizon)).sub(frame["log_mid"])
        frame["abs_z"] = frame["mispricing_z"].abs()
        frame["reversion_return_bps"] = -np.sign(frame["mispricing_z"]) * frame["future_log_return_bps"]
        frame = frame.dropna(subset=["mispricing_z", "future_log_return_bps", "reversion_return_bps"])
        samples.append(
            frame[
                [
                    "day",
                    "timestamp",
                    "product",
                    "horizon_steps",
                    "mispricing_z",
                    "abs_z",
                    "future_log_return_bps",
                    "reversion_return_bps",
                ]
            ]
        )
    return pd.concat(samples, ignore_index=True)


def aggregate_binned(samples: pd.DataFrame, *, z_bins: Sequence[float]) -> pd.DataFrame:
    labels = z_bucket_labels(z_bins)
    mids = dict(zip(labels, z_bucket_midpoints(z_bins)))
    samples = samples.copy()
    samples["z_bucket"] = pd.cut(samples["mispricing_z"], bins=z_bins, labels=labels, include_lowest=True)
    samples["mean_reversion_hit"] = samples["reversion_return_bps"] > 0

    def summarize(group_cols: list[str], product_value: str | None = None) -> pd.DataFrame:
        grouped = samples.dropna(subset=["z_bucket"]).groupby(group_cols, observed=True)
        out = grouped.agg(
            count=("future_log_return_bps", "size"),
            mean_z=("mispricing_z", "mean"),
            mean_forward_bps=("future_log_return_bps", "mean"),
            median_forward_bps=("future_log_return_bps", "median"),
            mean_reversion_bps=("reversion_return_bps", "mean"),
            hit_rate=("mean_reversion_hit", "mean"),
        ).reset_index()
        if product_value is not None:
            out.insert(1, "product", product_value)
        out["z_bucket_mid"] = out["z_bucket"].astype(str).map(mids)
        return out

    pooled = summarize(["horizon_steps", "z_bucket"], product_value="ALL")
    by_product = summarize(["horizon_steps", "product", "z_bucket"])
    return pd.concat([pooled, by_product], ignore_index=True).sort_values(
        ["product", "horizon_steps", "z_bucket_mid"]
    )


def aggregate_thresholds(samples: pd.DataFrame, *, thresholds: Sequence[float]) -> pd.DataFrame:
    rows = []
    for horizon, horizon_samples in samples.groupby("horizon_steps", sort=True):
        for product in ("ALL", *SNACKPACK_PRODUCTS):
            product_samples = horizon_samples if product == "ALL" else horizon_samples[horizon_samples["product"] == product]
            for threshold in thresholds:
                subset = product_samples[product_samples["abs_z"] >= float(threshold)]
                if subset.empty:
                    rows.append(
                        {
                            "horizon_steps": int(horizon),
                            "product": product,
                            "abs_z_threshold": float(threshold),
                            "count": 0,
                            "mean_reversion_bps": np.nan,
                            "median_reversion_bps": np.nan,
                            "hit_rate": np.nan,
                            "mean_future_return_when_z_pos_bps": np.nan,
                            "mean_future_return_when_z_neg_bps": np.nan,
                        }
                    )
                    continue

                z_pos = subset[subset["mispricing_z"] > 0]
                z_neg = subset[subset["mispricing_z"] < 0]
                rows.append(
                    {
                        "horizon_steps": int(horizon),
                        "product": product,
                        "abs_z_threshold": float(threshold),
                        "count": int(len(subset)),
                        "mean_reversion_bps": float(subset["reversion_return_bps"].mean()),
                        "median_reversion_bps": float(subset["reversion_return_bps"].median()),
                        "hit_rate": float((subset["reversion_return_bps"] > 0).mean()),
                        "mean_future_return_when_z_pos_bps": float(z_pos["future_log_return_bps"].mean()) if not z_pos.empty else np.nan,
                        "mean_future_return_when_z_neg_bps": float(z_neg["future_log_return_bps"].mean()) if not z_neg.empty else np.nan,
                    }
                )
    return pd.DataFrame(rows).sort_values(["product", "horizon_steps", "abs_z_threshold"])


def compute_zscore_forward_returns(
    root: Path,
    *,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    z_bins: Sequence[float] = DEFAULT_Z_BINS,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    lookback: int = 600,
    min_periods: int | None = None,
    n_factors: int = 1,
    fit_interval: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    min_periods = min_periods or max(50, lookback // 2)
    mispricing = compute_or_load_mispricing_test(
        root,
        lookback=lookback,
        min_periods=min_periods,
        n_factors=n_factors,
        fit_interval=fit_interval,
        # These execution parameters do not affect the overlay z-score, but they
        # keep this call aligned with the current cached benchmark test.
        entry_z=2.5,
        exit_z=0.75,
        target_scale=2.0,
        rebalance_interval=100,
        position_limit=10,
    )
    samples = build_forward_samples(mispricing.overlay, horizons=horizons)
    return aggregate_binned(samples, z_bins=z_bins), aggregate_thresholds(samples, thresholds=thresholds)


def compute_or_load_zscore_forward_returns(
    root: Path | None = None,
    *,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    z_bins: Sequence[float] = DEFAULT_Z_BINS,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    lookback: int = 600,
    min_periods: int | None = None,
    n_factors: int = 1,
    fit_interval: int = 50,
    cache_dir: Path | None = None,
    force: bool = False,
) -> ZScoreForwardReturnResult:
    root = find_repo_root(root)
    min_periods = min_periods or max(50, lookback // 2)
    cache_dir = cache_dir or root / "research" / "round5" / "snackpack" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    stem = cache_stem(
        horizons=horizons,
        z_bins=z_bins,
        thresholds=thresholds,
        lookback=lookback,
        min_periods=min_periods,
        n_factors=n_factors,
        fit_interval=fit_interval,
    )
    binned_path = cache_dir / f"{stem}_binned.csv"
    thresholds_path = cache_dir / f"{stem}_thresholds.csv"
    metadata_path = cache_dir / f"{stem}.metadata.json"
    metadata = expected_metadata(
        root,
        horizons=horizons,
        z_bins=z_bins,
        thresholds=thresholds,
        lookback=lookback,
        min_periods=min_periods,
        n_factors=n_factors,
        fit_interval=fit_interval,
    )

    if not force and binned_path.exists() and thresholds_path.exists() and metadata_path.exists():
        cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if cached_metadata == metadata:
            return ZScoreForwardReturnResult(
                binned=pd.read_csv(binned_path),
                thresholds=pd.read_csv(thresholds_path),
                cache_dir=cache_dir,
                metadata=metadata,
                used_cache=True,
            )

    binned, threshold_summary = compute_zscore_forward_returns(
        root,
        horizons=horizons,
        z_bins=z_bins,
        thresholds=thresholds,
        lookback=lookback,
        min_periods=min_periods,
        n_factors=n_factors,
        fit_interval=fit_interval,
    )
    binned.to_csv(binned_path, index=False)
    threshold_summary.to_csv(thresholds_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return ZScoreForwardReturnResult(binned, threshold_summary, cache_dir, metadata, used_cache=False)


def plot_forward_return_by_z(
    binned: pd.DataFrame,
    *,
    product: str = "ALL",
    horizons: Sequence[int] = (50, 100, 250),
    ax=None,
):
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))
    for horizon in horizons:
        df = binned[(binned["product"] == product) & (binned["horizon_steps"] == int(horizon))].sort_values("z_bucket_mid")
        ax.plot(df["z_bucket_mid"], df["mean_forward_bps"], marker="o", lw=1.2, label=f"{horizon} steps")
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.axvline(0, color="black", lw=0.8, alpha=0.35)
    ax.set_title(f"Future log return vs current mispricing z ({product})")
    ax.set_xlabel("current mispricing z bucket")
    ax.set_ylabel("mean future log return (bps)")
    ax.legend()
    return ax


def plot_reversion_by_abs_z(
    thresholds: pd.DataFrame,
    *,
    product: str = "ALL",
    horizons: Sequence[int] = (50, 100, 250),
    ax=None,
):
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))
    for horizon in horizons:
        df = thresholds[(thresholds["product"] == product) & (thresholds["horizon_steps"] == int(horizon))]
        ax.plot(df["abs_z_threshold"], df["mean_reversion_bps"], marker="o", lw=1.2, label=f"{horizon} steps")
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_title(f"Mean-reversion return vs |z| threshold ({product})")
    ax.set_xlabel("minimum |current mispricing z|")
    ax.set_ylabel("-sign(z) * future return (bps)")
    ax.legend()
    return ax


def plot_hit_rate_by_abs_z(
    thresholds: pd.DataFrame,
    *,
    product: str = "ALL",
    horizons: Sequence[int] = (50, 100, 250),
    ax=None,
):
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))
    for horizon in horizons:
        df = thresholds[(thresholds["product"] == product) & (thresholds["horizon_steps"] == int(horizon))]
        ax.plot(df["abs_z_threshold"], df["hit_rate"], marker="o", lw=1.2, label=f"{horizon} steps")
    ax.axhline(0.5, color="black", lw=0.8, alpha=0.5)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(f"Mean-reversion hit rate vs |z| threshold ({product})")
    ax.set_xlabel("minimum |current mispricing z|")
    ax.set_ylabel("hit rate")
    ax.legend()
    return ax


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure future return dependence on snack-pack mispricing z-score.")
    parser.add_argument("--horizons", default="10,50,100,250,500")
    parser.add_argument("--lookback", type=int, default=600)
    parser.add_argument("--min-periods", type=int, default=0)
    parser.add_argument("--n-factors", type=int, default=1)
    parser.add_argument("--fit-interval", type=int, default=50)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    horizons = tuple(int(value) for value in args.horizons.split(",") if value.strip())
    result = compute_or_load_zscore_forward_returns(
        horizons=horizons,
        lookback=args.lookback,
        min_periods=args.min_periods or None,
        n_factors=args.n_factors,
        fit_interval=args.fit_interval,
        force=args.force,
    )
    status = "loaded cache" if result.used_cache else "computed cache"
    print(f"{status}: {result.cache_dir}")

    print("\nBinned future returns, pooled:")
    pooled = result.binned[
        (result.binned["product"] == "ALL")
        & (result.binned["horizon_steps"].isin([h for h in horizons if h in (50, 100, 250)] or horizons[:3]))
    ]
    print(pooled.to_string(index=False))

    print("\nThreshold summary, pooled:")
    pooled_thresholds = result.thresholds[result.thresholds["product"] == "ALL"]
    print(pooled_thresholds.to_string(index=False))

    if args.plot:
        plot_forward_return_by_z(result.binned, horizons=horizons[:3])
        plt.tight_layout()
        plt.savefig(result.cache_dir / "snackpack_zscore_forward_return_by_z.png", dpi=180)
        plt.close()
        plot_reversion_by_abs_z(result.thresholds, horizons=horizons[:3])
        plt.tight_layout()
        plt.savefig(result.cache_dir / "snackpack_zscore_reversion_by_threshold.png", dpi=180)
        plt.close()
        plot_hit_rate_by_abs_z(result.thresholds, horizons=horizons[:3])
        plt.tight_layout()
        plt.savefig(result.cache_dir / "snackpack_zscore_hit_rate_by_threshold.png", dpi=180)
        plt.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
