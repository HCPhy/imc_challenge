#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vev_gamma_scalp_sim import (
    IV_MAX_SIGMA,
    IV_MIN_SIGMA,
    NO_ARB_TOL,
    ROOT,
    TTE_DAYS_BY_DAY,
    UNDERLYING,
    load_prices,
)
from rounds.round_4.bs_option_utils import bs_call_iv_and_greeks


DEFAULT_OUT_DIR = ROOT / "outputs" / "round4_option_greeks"
DEFAULT_CACHE_PATH = ROOT / "outputs" / "round4_option_cache" / "vev_all_greeks_round4.pkl"
ALL_VEV_OPTION_PRODUCTS = [
    "VEV_4000",
    "VEV_4500",
    "VEV_5000",
    "VEV_5100",
    "VEV_5200",
    "VEV_5300",
    "VEV_5400",
    "VEV_5500",
    "VEV_6000",
    "VEV_6500",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot time evolution of the full VEV option-strip Greeks from cached round-4 option data."
    )
    parser.add_argument("--products", nargs="+", default=ALL_VEV_OPTION_PRODUCTS)
    parser.add_argument("--days", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--max-points-per-day", type=int, default=1200)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def sample_by_group(df: pd.DataFrame, max_points_per_day: int) -> pd.DataFrame:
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


def build_or_load_option_greeks(cache_path: Path, rebuild_cache: bool) -> pd.DataFrame:
    if cache_path.exists() and not rebuild_cache:
        print(f"Loading cached VEV greeks frame from {cache_path}")
        return pd.read_pickle(cache_path)

    print("Building full VEV option-greeks frame from raw round-4 prices...")
    prices = pd.concat([load_prices(day) for day in (1, 2, 3)], ignore_index=True)
    spot = (
        prices.loc[
            prices["product"] == UNDERLYING,
            ["day", "timestamp", "mid_price", "bid_price_1", "ask_price_1"],
        ]
        .rename(
            columns={
                "mid_price": "spot_mid",
                "bid_price_1": "spot_bid",
                "ask_price_1": "spot_ask",
            }
        )
    )
    options = prices.loc[prices["product"].isin(ALL_VEV_OPTION_PRODUCTS)].copy()
    options["strike"] = options["product"].str.split("_").str[-1].astype(float)
    greek_df = options.merge(spot, on=["day", "timestamp"], how="left")
    greek_df["tte_days"] = greek_df["day"].map(TTE_DAYS_BY_DAY).astype(float)
    greek_df["tte_years"] = greek_df["tte_days"] / 365.0
    greek_df["intrinsic"] = np.maximum(greek_df["spot_mid"] - greek_df["strike"], 0.0)
    greek_df["time_value"] = greek_df["mid_price"] - greek_df["intrinsic"]
    greek_df["lower_bound_violation"] = greek_df["mid_price"] < greek_df["intrinsic"] - NO_ARB_TOL
    greek_df["upper_bound_violation"] = greek_df["mid_price"] > greek_df["spot_mid"] + NO_ARB_TOL

    greek_rows = []
    for row in greek_df[["spot_mid", "strike", "tte_years", "mid_price"]].itertuples(index=False):
        greeks = bs_call_iv_and_greeks(
            spot=row.spot_mid,
            strike=row.strike,
            tte_years=row.tte_years,
            option_price=row.mid_price,
            min_sigma=IV_MIN_SIGMA,
            max_sigma=IV_MAX_SIGMA,
        )
        if greeks is None:
            greek_rows.append((np.nan,) * 9)
        else:
            greek_rows.append(
                (
                    greeks.price,
                    greeks.sigma,
                    greeks.delta,
                    greeks.gamma,
                    greeks.theta,
                    greeks.vega,
                    greeks.d1,
                    greeks.d2,
                    greeks.time_value,
                )
            )

    greek_cols = [
        "model_price",
        "iv",
        "delta",
        "gamma",
        "theta",
        "vega",
        "d1",
        "d2",
        "model_time_value",
    ]
    greek_df = pd.concat([greek_df.reset_index(drop=True), pd.DataFrame(greek_rows, columns=greek_cols)], axis=1)
    greek_df["iv_success"] = greek_df["iv"].notna()
    greek_df["model_error"] = greek_df["mid_price"] - greek_df["model_price"]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    greek_df.to_pickle(cache_path)
    print(f"Cached VEV greeks frame to {cache_path}")
    return greek_df


def main() -> None:
    args = parse_args()
    greek_source = build_or_load_option_greeks(args.cache, args.rebuild_cache)

    products = [product for product in args.products if product in ALL_VEV_OPTION_PRODUCTS]
    days = [int(day) for day in args.days]
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    greek_df = (
        greek_source.loc[
            greek_source["product"].isin(products)
            & greek_source["day"].isin(days)
            & greek_source["iv_success"]
        ]
        .copy()
        .sort_values(["product", "day", "timestamp"])
        .reset_index(drop=True)
    )
    greek_df["theta_per_day"] = greek_df["theta"] / 365.0
    greek_df["vega_per_1volpt"] = greek_df["vega"] * 0.01
    greek_df["plot_time"] = greek_df["timestamp"] + (greek_df["day"] - min(days)) * 1_100_000

    summary = (
        greek_df.groupby("product")
        .agg(
            rows=("product", "size"),
            mean_delta=("delta", safe_mean),
            std_delta=("delta", safe_std),
            mean_gamma=("gamma", safe_mean),
            std_gamma=("gamma", safe_std),
            mean_theta_per_day=("theta_per_day", safe_mean),
            std_theta_per_day=("theta_per_day", safe_std),
            mean_vega_per_1volpt=("vega_per_1volpt", safe_mean),
            std_vega_per_1volpt=("vega_per_1volpt", safe_std),
            median_delta=("delta", safe_median),
            median_gamma=("gamma", safe_median),
            median_theta_per_day=("theta_per_day", safe_median),
            median_vega_per_1volpt=("vega_per_1volpt", safe_median),
        )
        .sort_index()
    )
    summary_path = out_dir / "vev_all_option_greeks_summary.csv"
    summary.to_csv(summary_path)

    plot_df = sample_by_group(greek_df, args.max_points_per_day)
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(products), 1)))
    color_map = {product: colors[i] for i, product in enumerate(products)}

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0), sharex=False)
    metric_specs = [
        ("delta", "Delta"),
        ("gamma", "Gamma"),
        ("theta_per_day", "Theta / day"),
        ("vega_per_1volpt", "Vega per 1 vol point"),
    ]

    for ax, (metric, title) in zip(axes.ravel(), metric_specs):
        for product in products:
            sub = plot_df.loc[plot_df["product"] == product]
            if sub.empty:
                continue
            ax.plot(
                sub["plot_time"],
                sub[metric],
                linewidth=1.3,
                alpha=0.9,
                color=color_map[product],
                label=product,
            )
        for day in sorted(set(days))[1:]:
            boundary_x = (day - min(days)) * 1_100_000
            ax.axvline(boundary_x, color="black", linewidth=0.8, alpha=0.35, linestyle="--")
        ticks = [offset * 1_100_000 for offset in range(len(days))]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"Day {day}" for day in days])
        ax.set_title(title)
        ax.grid(alpha=0.18)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(products), 6), frameon=False)
    fig.suptitle("VEV option-strip Greeks over time", y=1.02)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    fig_path = out_dir / "vev_all_option_greeks_paths.png"
    fig.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    meta = {
        "products": products,
        "days": days,
        "max_points_per_day": args.max_points_per_day,
        "cache": str(args.cache),
        "summary_path": str(summary_path),
        "figure_path": str(fig_path),
        "rows_used": int(len(greek_df)),
        "rows_plotted": int(len(plot_df)),
    }
    with open(out_dir / "run_meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    print("\nGreeks summary:")
    print(summary.round(6).to_string())
    print(f"\nWrote figure to {fig_path}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
