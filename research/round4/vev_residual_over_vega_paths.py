#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vev_gamma_scalp_sim import CORE_SURFACE_PRODUCTS, DEFAULT_CACHE_PATH, load_or_build_core_rv


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = ROOT / "outputs" / "round4_option_resid_over_vega"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot price residual divided by vega for the 5k-ish VEV options."
    )
    parser.add_argument("--products", nargs="+", default=CORE_SURFACE_PRODUCTS)
    parser.add_argument("--days", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--max-points-per-day", type=int, default=1200)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def safe_mean(series: pd.Series) -> float:
    arr = np.asarray(series, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if len(arr) else np.nan


def safe_median(series: pd.Series) -> float:
    arr = np.asarray(series, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if len(arr) else np.nan


def safe_std(series: pd.Series) -> float:
    arr = np.asarray(series, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.std(arr)) if len(arr) else np.nan


def sample_by_group(df: pd.DataFrame, max_points_per_day: int | None) -> pd.DataFrame:
    if max_points_per_day is None:
        return df
    sampled = []
    for (_, _), grp in df.groupby(["product", "day"], sort=True):
        if len(grp) <= max_points_per_day:
            sampled.append(grp)
            continue
        idx = np.linspace(0, len(grp) - 1, max_points_per_day).round().astype(int)
        sampled.append(grp.iloc[np.unique(idx)])
    return pd.concat(sampled, ignore_index=True)


def main() -> None:
    args = parse_args()
    core_rv = load_or_build_core_rv(args.cache, args.rebuild_cache)

    products = [product for product in args.products if product in CORE_SURFACE_PRODUCTS]
    days = [int(day) for day in args.days]
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    df = (
        core_rv.loc[
            core_rv["product"].isin(products)
            & core_rv["day"].isin(days)
            & core_rv["loo_fit_success"]
            & np.isfinite(core_rv["vega"])
            & (np.abs(core_rv["vega"]) > 1e-12)
        ]
        .copy()
        .sort_values(["product", "day", "timestamp"])
        .reset_index(drop=True)
    )
    if "loo_iv_residual" not in df.columns:
        df["loo_iv_residual"] = df["iv"] - df["loo_surface_iv"]

    df["resid_over_vega"] = df["loo_surface_residual"] / df["vega"]
    df["resid_over_vega_volpts"] = df["loo_surface_residual"] / (df["vega"] * 0.01)
    df["approx_error"] = df["resid_over_vega"] - df["loo_iv_residual"]

    summary = (
        df.groupby("product")
        .agg(
            rows=("product", "size"),
            corr_ratio_vs_iv=("resid_over_vega", lambda s: float(s.corr(df.loc[s.index, "loo_iv_residual"])) if len(s) else np.nan),
            mean_ratio=("resid_over_vega", safe_mean),
            std_ratio=("resid_over_vega", safe_std),
            median_ratio=("resid_over_vega", safe_median),
            mean_abs_approx_error=("approx_error", lambda s: float(np.nanmean(np.abs(s))) if np.isfinite(s).any() else np.nan),
            median_volpts=("resid_over_vega_volpts", safe_median),
        )
        .sort_index()
    )
    summary_path = out_dir / "vev_resid_over_vega_summary.csv"
    summary.to_csv(summary_path)

    plot_df = sample_by_group(df, args.max_points_per_day)
    plot_df["plot_time"] = plot_df["timestamp"] + (plot_df["day"] - min(days)) * 1_100_000

    n = len(products)
    ncols = min(2, max(1, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.6 * ncols, 3.8 * nrows), sharex=False)
    axes = np.atleast_1d(axes).ravel()

    for ax, product in zip(axes, products):
        sub = plot_df.loc[plot_df["product"] == product].copy()
        if sub.empty:
            ax.set_visible(False)
            continue

        ax.plot(sub["plot_time"], sub["resid_over_vega"], linewidth=1.35, color="#1f77b4", label=r"$r_t / \nu_t$")
        ax.plot(sub["plot_time"], sub["loo_iv_residual"], linewidth=1.1, color="#ff7f0e", alpha=0.95, label="IV residual")
        ax.axhline(0.0, color="black", linewidth=0.9, alpha=0.7)
        for day in sorted(set(days))[1:]:
            boundary_x = (day - min(days)) * 1_100_000
            ax.axvline(boundary_x, color="black", linewidth=0.8, alpha=0.35, linestyle="--")

        corr = float(sub["resid_over_vega"].corr(sub["loo_iv_residual"])) if len(sub) else np.nan
        med_ratio = float(np.nanmedian(sub["resid_over_vega"])) if np.isfinite(sub["resid_over_vega"]).any() else np.nan
        ax.set_title(f"{product} | corr={corr:.3f} | median r/vega={med_ratio:.4f}")
        ax.set_ylabel("Vol decimals")
        ticks = [offset * 1_100_000 for offset in range(len(days))]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"Day {day}" for day in days])
        ax.grid(alpha=0.18)

    for ax in axes[n:]:
        ax.set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle(r"VEV 5k-ish strip: $r_t / \nu_t$ versus actual IV residual", y=1.02)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    fig_path = out_dir / "vev_resid_over_vega_paths.png"
    fig.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    meta = {
        "products": products,
        "days": days,
        "cache": str(args.cache),
        "summary_path": str(summary_path),
        "figure_path": str(fig_path),
        "rows_used": int(len(df)),
        "rows_plotted": int(len(plot_df)),
    }
    with open(out_dir / "run_meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    print("\nResidual / vega summary:")
    print(summary.round(6).to_string())
    print(f"\nWrote figure to {fig_path}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
