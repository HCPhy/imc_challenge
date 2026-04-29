#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from round5_snackpack_mispricing import safe_pca_state
from round5_snackpack_pairs import (
    SNACKPACK_PRODUCTS,
    annualized_like_sharpe,
    file_fingerprint,
    find_repo_root,
    load_snackpack_prices,
    max_drawdown,
    pivot_snackpack_prices,
    round5_price_files,
)


CACHE_VERSION = 1
DEFAULT_WIDTH_MULTS = (2.0, 2.5, 3.0, 4.0)
DEFAULT_SKEW_MULTS = (0.1, 0.25, 0.5)


@dataclass(frozen=True)
class PC1BasketMMResult:
    summary: pd.DataFrame
    curves: pd.DataFrame
    basket_specs: pd.DataFrame
    cache_dir: Path
    metadata: dict
    used_cache: bool


def fmt_float(value: float) -> str:
    return f"{float(value):g}".replace(".", "p").replace("-", "m")


def cache_stem(
    *,
    width_mults: Sequence[float],
    skew_mults: Sequence[float],
    calibration_steps: int,
    component_unit_scale: int,
    position_limit: int,
) -> str:
    width_part = "-".join(fmt_float(value) for value in width_mults)
    skew_part = "-".join(fmt_float(value) for value in skew_mults)
    return (
        f"snackpack_pc1_basket_mm_width{width_part}_skew{skew_part}_"
        f"cal{calibration_steps}_scale{component_unit_scale}_limit{position_limit}"
    )


def expected_metadata(
    root: Path,
    *,
    width_mults: Sequence[float],
    skew_mults: Sequence[float],
    calibration_steps: int,
    component_unit_scale: int,
    position_limit: int,
) -> dict:
    return {
        "cache_version": CACHE_VERSION,
        "products": SNACKPACK_PRODUCTS,
        "width_mults": [float(value) for value in width_mults],
        "skew_mults": [float(value) for value in skew_mults],
        "calibration_steps": int(calibration_steps),
        "component_unit_scale": int(component_unit_scale),
        "position_limit": int(position_limit),
        "price_files": file_fingerprint(round5_price_files(root)),
    }


def synthetic_bid_ask(
    units: np.ndarray,
    bid_vec: np.ndarray,
    ask_vec: np.ndarray,
) -> tuple[float, float]:
    long_mask = units >= 0
    bid = float(np.sum(np.where(long_mask, units * bid_vec, units * ask_vec)))
    ask = float(np.sum(np.where(long_mask, units * ask_vec, units * bid_vec)))
    return bid, ask


def load_snackpack_quote_matrices(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prices = load_snackpack_prices(root)
    mids, _ = pivot_snackpack_prices(prices)
    index = ["day", "timestamp"]
    bids = prices.pivot(index=index, columns="product", values="bid_price_1").reindex(columns=SNACKPACK_PRODUCTS)
    asks = prices.pivot(index=index, columns="product", values="ask_price_1").reindex(columns=SNACKPACK_PRODUCTS)
    bids = bids.sort_index()
    asks = asks.sort_index()
    if bids.isna().any().any() or asks.isna().any().any():
        raise ValueError("Missing best bid/ask quote in snack-pack data.")
    return mids, bids, asks


def pc1_basket_units(
    log_window: pd.DataFrame,
    *,
    component_unit_scale: int,
    position_limit: int,
) -> tuple[np.ndarray, np.ndarray]:
    pca_state = safe_pca_state(log_window, n_factors=1)
    if pca_state is None:
        raise ValueError("Could not fit PC1 basket units from calibration window.")
    loadings, _, _ = pca_state
    loading = loadings[:, 0]
    if float(np.sum(loading)) < 0:
        loading = -loading

    scaled = loading / np.max(np.abs(loading)) * float(component_unit_scale)
    units = np.rint(scaled).astype(int)
    units[units == 0] = np.sign(scaled[units == 0]).astype(int)
    units = np.clip(units, -position_limit, position_limit)
    return loading.astype(float), units.astype(int)


def simulate_variant_day(
    mids_day: pd.DataFrame,
    bids_day: pd.DataFrame,
    asks_day: pd.DataFrame,
    *,
    day: int,
    loading: np.ndarray,
    basket_units: np.ndarray,
    width_mult: float,
    skew_mult: float,
    calibration_steps: int,
    position_limit: int,
) -> pd.DataFrame:
    max_lots = int(
        min(
            position_limit // max(1, abs(int(unit)))
            for unit in basket_units
        )
    )
    if max_lots <= 0:
        raise ValueError(f"Basket units exceed position limit: {basket_units.tolist()}")

    basket_mid = mids_day.to_numpy(dtype=float) @ basket_units.astype(float)
    bid_values = []
    ask_values = []
    for i in range(len(mids_day)):
        bid, ask = synthetic_bid_ask(
            basket_units.astype(float),
            bids_day.iloc[i].to_numpy(dtype=float),
            asks_day.iloc[i].to_numpy(dtype=float),
        )
        bid_values.append(bid)
        ask_values.append(ask)
    basket_bid = np.asarray(bid_values, dtype=float)
    basket_ask = np.asarray(ask_values, dtype=float)
    natural_half_spread = np.maximum(0.5 * (basket_ask - basket_bid), 1e-9)

    inventory = 0
    cash = 0.0
    prev_equity = 0.0
    rows = []
    timestamps = [idx[1] for idx in mids_day.index]
    variant = f"pc1_mm_w{fmt_float(width_mult)}_s{fmt_float(skew_mult)}"
    units_label = ",".join(str(int(unit)) for unit in basket_units)
    loading_label = ",".join(f"{value:.5f}" for value in loading)

    for i in range(int(calibration_steps), len(mids_day) - 1):
        mid = float(basket_mid[i])
        next_mid = float(basket_mid[i + 1])
        half_width = float(width_mult) * float(natural_half_spread[i])
        skew = float(skew_mult) * float(natural_half_spread[i]) * float(inventory)
        quote_bid = mid - half_width - skew
        quote_ask = mid + half_width - skew

        fill_qty = 0
        fill_price = np.nan
        if inventory < max_lots and next_mid <= quote_bid:
            fill_qty = 1
            fill_price = quote_bid
            cash -= fill_price
            inventory += 1
        elif inventory > -max_lots and next_mid >= quote_ask:
            fill_qty = -1
            fill_price = quote_ask
            cash += fill_price
            inventory -= 1

        equity = cash + inventory * next_mid
        net_pnl = equity - prev_equity
        prev_equity = equity
        rows.append(
            {
                "variant": variant,
                "day": int(day),
                "timestamp": int(timestamps[i + 1]),
                "width_mult": float(width_mult),
                "skew_mult": float(skew_mult),
                "basket_units": units_label,
                "pc1_loading": loading_label,
                "max_lots": int(max_lots),
                "basket_mid": next_mid,
                "natural_half_spread": float(natural_half_spread[i]),
                "quote_bid": quote_bid,
                "quote_ask": quote_ask,
                "fill_qty": int(fill_qty),
                "fill_price": float(fill_price) if math.isfinite(float(fill_price)) else np.nan,
                "inventory": int(inventory),
                "cash": float(cash),
                "day_equity": float(equity),
                "net_pnl": float(net_pnl),
                "liquidation": 0,
            }
        )

    final_idx = len(mids_day) - 1
    final_mid = float(basket_mid[final_idx])
    liquidation = 0
    if inventory > 0:
        cash += inventory * float(basket_bid[final_idx])
        liquidation = -inventory
        inventory = 0
    elif inventory < 0:
        cash -= (-inventory) * float(basket_ask[final_idx])
        liquidation = -inventory
        inventory = 0
    equity = cash
    net_pnl = equity - prev_equity
    rows.append(
        {
            "variant": variant,
            "day": int(day),
            "timestamp": int(timestamps[final_idx]),
            "width_mult": float(width_mult),
            "skew_mult": float(skew_mult),
            "basket_units": units_label,
            "pc1_loading": loading_label,
            "max_lots": int(max_lots),
            "basket_mid": final_mid,
            "natural_half_spread": float(natural_half_spread[final_idx]),
            "quote_bid": np.nan,
            "quote_ask": np.nan,
            "fill_qty": 0,
            "fill_price": np.nan,
            "inventory": int(inventory),
            "cash": float(cash),
            "day_equity": float(equity),
            "net_pnl": float(net_pnl),
            "liquidation": int(liquidation),
        }
    )
    return pd.DataFrame(rows)


def summarize_curve(curve: pd.DataFrame) -> dict:
    equity = curve["equity"]
    fills = curve[curve["fill_qty"] != 0]
    return {
        "variant": str(curve["variant"].iloc[0]),
        "width_mult": float(curve["width_mult"].iloc[0]),
        "skew_mult": float(curve["skew_mult"].iloc[0]),
        "basket_units": str(curve["basket_units"].iloc[0]),
        "max_lots": int(curve["max_lots"].min()),
        "final_pnl": float(equity.iloc[-1]),
        "max_drawdown": max_drawdown(equity),
        "sharpe_like": annualized_like_sharpe(curve["net_pnl"]),
        "fill_count": int(len(fills)),
        "buy_count": int((fills["fill_qty"] > 0).sum()),
        "sell_count": int((fills["fill_qty"] < 0).sum()),
        "liquidation_count": int((curve["liquidation"] != 0).sum()),
        "active_fraction": float((curve["inventory"] != 0).mean()),
        "mean_abs_inventory": float(curve["inventory"].abs().mean()),
        "max_abs_inventory": int(curve["inventory"].abs().max()),
        "mean_natural_half_spread": float(curve["natural_half_spread"].mean()),
    }


def compute_pc1_basket_mm(
    root: Path,
    *,
    width_mults: Sequence[float] = DEFAULT_WIDTH_MULTS,
    skew_mults: Sequence[float] = DEFAULT_SKEW_MULTS,
    calibration_steps: int = 600,
    component_unit_scale: int = 3,
    position_limit: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mids, bids, asks = load_snackpack_quote_matrices(root)

    all_curves = []
    basket_specs = []
    for day, mids_day in mids.groupby(level="day", sort=True):
        if len(mids_day) <= calibration_steps + 1:
            raise ValueError(f"Day {day} has too few rows for calibration_steps={calibration_steps}")
        bids_day = bids.loc[mids_day.index]
        asks_day = asks.loc[mids_day.index]
        log_window = np.log(mids_day.iloc[:calibration_steps][SNACKPACK_PRODUCTS])
        loading, basket_units = pc1_basket_units(
            log_window,
            component_unit_scale=component_unit_scale,
            position_limit=position_limit,
        )
        basket_specs.append(
            {
                "day": int(day),
                "basket_units": ",".join(str(int(unit)) for unit in basket_units),
                **{f"loading_{product}": float(value) for product, value in zip(SNACKPACK_PRODUCTS, loading)},
                **{f"unit_{product}": int(value) for product, value in zip(SNACKPACK_PRODUCTS, basket_units)},
            }
        )
        for width_mult in width_mults:
            for skew_mult in skew_mults:
                all_curves.append(
                    simulate_variant_day(
                        mids_day,
                        bids_day,
                        asks_day,
                        day=int(day),
                        loading=loading,
                        basket_units=basket_units,
                        width_mult=float(width_mult),
                        skew_mult=float(skew_mult),
                        calibration_steps=calibration_steps,
                        position_limit=position_limit,
                    )
                )

    curves = pd.concat(all_curves, ignore_index=True)
    min_day = int(curves["day"].min())
    curves["plot_time"] = (curves["day"].astype(int) - min_day) * 1_000_000 + curves["timestamp"]
    curves["equity"] = curves.groupby("variant", sort=False)["net_pnl"].cumsum()
    summary = (
        pd.DataFrame([summarize_curve(group) for _, group in curves.groupby("variant", sort=False)])
        .sort_values("final_pnl", ascending=False)
        .reset_index(drop=True)
    )
    return summary, curves, pd.DataFrame(basket_specs)


def compute_or_load_pc1_basket_mm(
    root: Path | None = None,
    *,
    width_mults: Sequence[float] = DEFAULT_WIDTH_MULTS,
    skew_mults: Sequence[float] = DEFAULT_SKEW_MULTS,
    calibration_steps: int = 600,
    component_unit_scale: int = 3,
    position_limit: int = 10,
    cache_dir: Path | None = None,
    force: bool = False,
) -> PC1BasketMMResult:
    root = find_repo_root(root)
    cache_dir = cache_dir or root / "research" / "round5" / "snackpack" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    stem = cache_stem(
        width_mults=width_mults,
        skew_mults=skew_mults,
        calibration_steps=calibration_steps,
        component_unit_scale=component_unit_scale,
        position_limit=position_limit,
    )
    summary_path = cache_dir / f"{stem}_summary.csv"
    curves_path = cache_dir / f"{stem}_curves.csv.gz"
    specs_path = cache_dir / f"{stem}_basket_specs.csv"
    metadata_path = cache_dir / f"{stem}.metadata.json"
    metadata = expected_metadata(
        root,
        width_mults=width_mults,
        skew_mults=skew_mults,
        calibration_steps=calibration_steps,
        component_unit_scale=component_unit_scale,
        position_limit=position_limit,
    )

    if not force and summary_path.exists() and curves_path.exists() and specs_path.exists() and metadata_path.exists():
        cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if cached_metadata == metadata:
            return PC1BasketMMResult(
                summary=pd.read_csv(summary_path),
                curves=pd.read_csv(curves_path),
                basket_specs=pd.read_csv(specs_path),
                cache_dir=cache_dir,
                metadata=metadata,
                used_cache=True,
            )

    summary, curves, basket_specs = compute_pc1_basket_mm(
        root,
        width_mults=width_mults,
        skew_mults=skew_mults,
        calibration_steps=calibration_steps,
        component_unit_scale=component_unit_scale,
        position_limit=position_limit,
    )
    summary.to_csv(summary_path, index=False)
    curves.to_csv(curves_path, index=False, compression="gzip")
    basket_specs.to_csv(specs_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return PC1BasketMMResult(summary, curves, basket_specs, cache_dir, metadata, used_cache=False)


def plot_pc1_mm_summary(summary: pd.DataFrame, *, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 5))
    df = summary.sort_values(["width_mult", "skew_mult"]).copy()
    labels = [f"w{row.width_mult:g}/s{row.skew_mult:g}" for row in df.itertuples()]
    ax.bar(labels, df["final_pnl"], color="#4c78a8")
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_title("PC1 basket market-making smoke test final PnL")
    ax.set_xlabel("width/skew multipliers")
    ax.set_ylabel("final PnL")
    ax.tick_params(axis="x", rotation=45)
    return ax


def plot_pc1_mm_equity(curves: pd.DataFrame, summary: pd.DataFrame, *, top_n: int = 4, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))
    top_variants = summary.sort_values("final_pnl", ascending=False)["variant"].head(top_n).tolist()
    for variant in top_variants:
        group = curves[curves["variant"] == variant].sort_values("plot_time")
        label = variant.replace("pc1_mm_", "")
        ax.plot(group["plot_time"], group["equity"], lw=1.2, label=label)
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_title(f"PC1 basket market-making equity, top {top_n}")
    ax.set_xlabel("stitched timestamp")
    ax.set_ylabel("PnL")
    ax.legend()
    return ax


def plot_pc1_mm_inventory(curves: pd.DataFrame, summary: pd.DataFrame, *, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4.5))
    best_variant = str(summary.sort_values("final_pnl", ascending=False)["variant"].iloc[0])
    group = curves[curves["variant"] == best_variant].sort_values("plot_time")
    ax.step(group["plot_time"], group["inventory"], where="post", lw=1.0)
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_title(f"PC1 basket inventory for best smoke-test variant ({best_variant})")
    ax.set_xlabel("stitched timestamp")
    ax.set_ylabel("basket lots")
    return ax


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test passive market making on the snack-pack PC1 basket.")
    parser.add_argument("--width-mults", default="2,2.5,3,4")
    parser.add_argument("--skew-mults", default="0.1,0.25,0.5")
    parser.add_argument("--calibration-steps", type=int, default=600)
    parser.add_argument("--component-unit-scale", type=int, default=3)
    parser.add_argument("--position-limit", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    width_mults = tuple(float(value) for value in args.width_mults.split(",") if value.strip())
    skew_mults = tuple(float(value) for value in args.skew_mults.split(",") if value.strip())
    result = compute_or_load_pc1_basket_mm(
        width_mults=width_mults,
        skew_mults=skew_mults,
        calibration_steps=args.calibration_steps,
        component_unit_scale=args.component_unit_scale,
        position_limit=args.position_limit,
        force=args.force,
    )
    status = "loaded cache" if result.used_cache else "computed cache"
    print(f"{status}: {result.cache_dir}")
    print("\nBasket specs:")
    print(result.basket_specs.to_string(index=False))
    print("\nSummary:")
    print(result.summary.to_string(index=False))

    if args.plot:
        plot_pc1_mm_summary(result.summary)
        plt.tight_layout()
        plt.savefig(result.cache_dir / "snackpack_pc1_basket_mm_summary.png", dpi=180)
        plt.close()
        plot_pc1_mm_equity(result.curves, result.summary)
        plt.tight_layout()
        plt.savefig(result.cache_dir / "snackpack_pc1_basket_mm_equity.png", dpi=180)
        plt.close()
        plot_pc1_mm_inventory(result.curves, result.summary)
        plt.tight_layout()
        plt.savefig(result.cache_dir / "snackpack_pc1_basket_mm_inventory.png", dpi=180)
        plt.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
