#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CACHE_VERSION = 1
SNACKPACK_PRODUCTS = [
    "SNACKPACK_CHOCOLATE",
    "SNACKPACK_VANILLA",
    "SNACKPACK_PISTACHIO",
    "SNACKPACK_STRAWBERRY",
    "SNACKPACK_RASPBERRY",
]


@dataclass(frozen=True)
class PairTestResult:
    summary: pd.DataFrame
    curves: pd.DataFrame
    cache_dir: Path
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


def load_snackpack_prices(root: Path) -> pd.DataFrame:
    usecols = [
        "day",
        "timestamp",
        "product",
        "bid_price_1",
        "ask_price_1",
        "mid_price",
    ]
    frames = [pd.read_csv(path, sep=";", usecols=usecols) for path in round5_price_files(root)]
    prices = pd.concat(frames, ignore_index=True)
    prices = prices[prices["product"].isin(SNACKPACK_PRODUCTS)].copy()
    for col in ("day", "timestamp", "bid_price_1", "ask_price_1", "mid_price"):
        prices[col] = pd.to_numeric(prices[col], errors="coerce")
    prices["day"] = prices["day"].astype(int)
    prices["timestamp"] = prices["timestamp"].astype(int)
    prices["half_spread"] = 0.5 * (prices["ask_price_1"] - prices["bid_price_1"])
    return prices.sort_values(["day", "timestamp", "product"]).reset_index(drop=True)


def pivot_snackpack_prices(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = ["day", "timestamp"]
    mids = prices.pivot(index=index, columns="product", values="mid_price").reindex(columns=SNACKPACK_PRODUCTS)
    half_spreads = (
        prices.pivot(index=index, columns="product", values="half_spread").reindex(columns=SNACKPACK_PRODUCTS)
    )
    if mids.isna().any().any():
        missing = mids.columns[mids.isna().any()].tolist()
        raise ValueError(f"Missing mid prices for snack-pack products: {missing}")
    return mids.sort_index(), half_spreads.sort_index()


def rolling_beta(y: pd.Series, x: pd.Series, lookback: int, min_periods: int) -> pd.Series:
    y_lag = y.shift(1)
    x_lag = x.shift(1)
    cov = y_lag.rolling(lookback, min_periods=min_periods).cov(x_lag)
    var = x_lag.rolling(lookback, min_periods=min_periods).var()
    beta = cov / var
    return beta.replace([np.inf, -np.inf], np.nan)


def stateful_targets(
    zscore: pd.Series,
    beta: pd.Series,
    *,
    entry_z: float,
    exit_z: float,
    units: int,
    position_limit: int,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    states = []
    targets_a = []
    targets_b = []
    state = 0

    for z_raw, beta_raw in zip(zscore, beta):
        if not (math.isfinite(z_raw) and math.isfinite(beta_raw)):
            state = 0
            targets_a.append(0)
            targets_b.append(0)
            states.append(state)
            continue

        z = float(z_raw)
        hedge = float(beta_raw)
        if state == 0:
            if z <= -entry_z:
                state = 1
            elif z >= entry_z:
                state = -1
        elif abs(z) <= exit_z:
            state = 0

        target_a = state * units
        target_b = int(round(-state * hedge * units))
        target_a = max(-position_limit, min(position_limit, int(target_a)))
        target_b = max(-position_limit, min(position_limit, int(target_b)))

        states.append(state)
        targets_a.append(target_a)
        targets_b.append(target_b)

    return (
        pd.Series(states, index=zscore.index, dtype="int64"),
        pd.Series(targets_a, index=zscore.index, dtype="int64"),
        pd.Series(targets_b, index=zscore.index, dtype="int64"),
    )


def max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = equity - running_max
    return float(drawdown.min())


def annualized_like_sharpe(pnl: pd.Series) -> float:
    std = float(pnl.std(ddof=1))
    if std == 0 or not math.isfinite(std):
        return 0.0
    return float(pnl.mean() / std * math.sqrt(len(pnl)))


def build_pair_curve_for_day(
    mids_day: pd.DataFrame,
    half_spreads_day: pd.DataFrame,
    product_a: str,
    product_b: str,
    *,
    lookback: int,
    min_periods: int,
    entry_z: float,
    exit_z: float,
    units: int,
    position_limit: int,
) -> pd.DataFrame:
    price_a = mids_day[product_a]
    price_b = mids_day[product_b]
    log_a = np.log(price_a)
    log_b = np.log(price_b)

    beta = rolling_beta(log_a, log_b, lookback=lookback, min_periods=min_periods)
    spread = log_a - beta * log_b
    spread_mean = spread.shift(1).rolling(lookback, min_periods=min_periods).mean()
    spread_std = spread.shift(1).rolling(lookback, min_periods=min_periods).std(ddof=1)
    zscore = ((spread - spread_mean) / spread_std).replace([np.inf, -np.inf], np.nan)

    state, target_a, target_b = stateful_targets(
        zscore,
        beta,
        entry_z=entry_z,
        exit_z=exit_z,
        units=units,
        position_limit=position_limit,
    )

    if len(target_a) > 0:
        target_a.iloc[-1] = 0
        target_b.iloc[-1] = 0
        state.iloc[-1] = 0

    prev_a = target_a.shift(1).fillna(0)
    prev_b = target_b.shift(1).fillna(0)
    delta_a = target_a - prev_a
    delta_b = target_b - prev_b

    gross_pnl = prev_a * price_a.diff().fillna(0) + prev_b * price_b.diff().fillna(0)
    transaction_cost = (
        delta_a.abs() * half_spreads_day[product_a].fillna(0)
        + delta_b.abs() * half_spreads_day[product_b].fillna(0)
    )
    net_pnl = gross_pnl - transaction_cost

    out = pd.DataFrame(
        {
            "day": [idx[0] for idx in mids_day.index],
            "timestamp": [idx[1] for idx in mids_day.index],
            "pair": f"{product_a}__{product_b}",
            "product_a": product_a,
            "product_b": product_b,
            "price_a": price_a.to_numpy(),
            "price_b": price_b.to_numpy(),
            "beta": beta.to_numpy(),
            "spread": spread.to_numpy(),
            "zscore": zscore.to_numpy(),
            "state": state.to_numpy(),
            "target_a": target_a.to_numpy(),
            "target_b": target_b.to_numpy(),
            "gross_pnl": gross_pnl.to_numpy(),
            "transaction_cost": transaction_cost.to_numpy(),
            "net_pnl": net_pnl.to_numpy(),
        }
    )
    out["position_change"] = (delta_a.abs() + delta_b.abs()).to_numpy()
    return out


def summarize_pair_curve(curve: pd.DataFrame) -> dict:
    equity = curve["net_pnl"].cumsum()
    gross_equity = curve["gross_pnl"].cumsum()
    total_cost = float(curve["transaction_cost"].sum())
    position_changes = int((curve["position_change"] > 0).sum())
    active_fraction = float((curve["state"] != 0).mean())
    return {
        "pair": str(curve["pair"].iloc[0]),
        "product_a": str(curve["product_a"].iloc[0]),
        "product_b": str(curve["product_b"].iloc[0]),
        "final_gross_pnl": float(gross_equity.iloc[-1]),
        "total_transaction_cost": total_cost,
        "final_net_pnl": float(equity.iloc[-1]),
        "max_drawdown": max_drawdown(equity),
        "sharpe_like": annualized_like_sharpe(curve["net_pnl"]),
        "position_changes": position_changes,
        "active_fraction": active_fraction,
        "mean_abs_zscore": float(curve["zscore"].abs().mean()),
        "median_beta": float(curve["beta"].median()),
    }


def compute_pair_tests(
    root: Path,
    *,
    lookback: int = 600,
    min_periods: int | None = None,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    units: int = 10,
    position_limit: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    min_periods = min_periods or max(50, lookback // 2)
    prices = load_snackpack_prices(root)
    mids, half_spreads = pivot_snackpack_prices(prices)

    all_curves = []
    all_summaries = []

    for product_a, product_b in itertools.combinations(SNACKPACK_PRODUCTS, 2):
        pair_curves = []
        for day, mids_day in mids.groupby(level="day"):
            half_spreads_day = half_spreads.loc[mids_day.index]
            curve = build_pair_curve_for_day(
                mids_day,
                half_spreads_day,
                product_a,
                product_b,
                lookback=lookback,
                min_periods=min_periods,
                entry_z=entry_z,
                exit_z=exit_z,
                units=units,
                position_limit=position_limit,
            )
            pair_curves.append(curve)

        pair_curve = pd.concat(pair_curves, ignore_index=True)
        pair_curve["equity"] = pair_curve["net_pnl"].cumsum()
        pair_curve["gross_equity"] = pair_curve["gross_pnl"].cumsum()
        all_summaries.append(summarize_pair_curve(pair_curve))
        all_curves.append(pair_curve)

    summary = pd.DataFrame(all_summaries).sort_values("final_net_pnl", ascending=False).reset_index(drop=True)
    curves = pd.concat(all_curves, ignore_index=True)
    min_day = int(curves["day"].min())
    curves["plot_time"] = (curves["day"].astype(int) - min_day) * 1_000_000 + curves["timestamp"].astype(int)
    return summary, curves


def cache_stem(
    *,
    lookback: int,
    min_periods: int,
    entry_z: float,
    exit_z: float,
    units: int,
    position_limit: int,
) -> str:
    return (
        f"snackpack_pairtest_lb{lookback}_min{min_periods}_"
        f"entry{entry_z:g}_exit{exit_z:g}_units{units}_limit{position_limit}"
    ).replace(".", "p")


def expected_metadata(
    root: Path,
    *,
    lookback: int,
    min_periods: int,
    entry_z: float,
    exit_z: float,
    units: int,
    position_limit: int,
) -> dict:
    return {
        "cache_version": CACHE_VERSION,
        "products": SNACKPACK_PRODUCTS,
        "lookback": int(lookback),
        "min_periods": int(min_periods),
        "entry_z": float(entry_z),
        "exit_z": float(exit_z),
        "units": int(units),
        "position_limit": int(position_limit),
        "price_files": file_fingerprint(round5_price_files(root)),
    }


def compute_or_load_pair_tests(
    root: Path | None = None,
    *,
    lookback: int = 600,
    min_periods: int | None = None,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    units: int = 10,
    position_limit: int = 10,
    cache_dir: Path | None = None,
    force: bool = False,
) -> PairTestResult:
    root = find_repo_root(root)
    min_periods = min_periods or max(50, lookback // 2)
    cache_dir = cache_dir or root / "research" / "round5" / "snackpack" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    stem = cache_stem(
        lookback=lookback,
        min_periods=min_periods,
        entry_z=entry_z,
        exit_z=exit_z,
        units=units,
        position_limit=position_limit,
    )
    summary_path = cache_dir / f"{stem}_summary.csv"
    curves_path = cache_dir / f"{stem}_curves.csv.gz"
    metadata_path = cache_dir / f"{stem}.metadata.json"
    metadata = expected_metadata(
        root,
        lookback=lookback,
        min_periods=min_periods,
        entry_z=entry_z,
        exit_z=exit_z,
        units=units,
        position_limit=position_limit,
    )

    if not force and summary_path.exists() and curves_path.exists() and metadata_path.exists():
        cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if cached_metadata == metadata:
            summary = pd.read_csv(summary_path)
            curves = pd.read_csv(curves_path)
            return PairTestResult(summary, curves, cache_dir, metadata, used_cache=True)

    summary, curves = compute_pair_tests(
        root,
        lookback=lookback,
        min_periods=min_periods,
        entry_z=entry_z,
        exit_z=exit_z,
        units=units,
        position_limit=position_limit,
    )
    summary.to_csv(summary_path, index=False)
    curves.to_csv(curves_path, index=False, compression="gzip")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return PairTestResult(summary, curves, cache_dir, metadata, used_cache=False)


def pair_score_matrix(summary: pd.DataFrame, value_col: str = "final_net_pnl") -> pd.DataFrame:
    matrix = pd.DataFrame(np.nan, index=SNACKPACK_PRODUCTS, columns=SNACKPACK_PRODUCTS)
    for row in summary.itertuples(index=False):
        matrix.loc[row.product_a, row.product_b] = getattr(row, value_col)
        matrix.loc[row.product_b, row.product_a] = getattr(row, value_col)
    return matrix


def plot_pair_score_heatmap(
    summary: pd.DataFrame,
    *,
    value_col: str = "final_net_pnl",
    title: str | None = None,
    ax=None,
):
    matrix = pair_score_matrix(summary, value_col=value_col)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    finite_values = matrix.to_numpy(dtype=float)
    max_abs = np.nanmax(np.abs(finite_values))
    if not math.isfinite(max_abs) or max_abs == 0:
        max_abs = 1.0

    image = ax.imshow(matrix, cmap="coolwarm", vmin=-max_abs, vmax=max_abs)
    ax.set_xticks(range(len(SNACKPACK_PRODUCTS)))
    ax.set_yticks(range(len(SNACKPACK_PRODUCTS)))
    ax.set_xticklabels(SNACKPACK_PRODUCTS, rotation=90, fontsize=8)
    ax.set_yticklabels(SNACKPACK_PRODUCTS, fontsize=8)
    ax.set_title(title or value_col)

    for i in range(len(SNACKPACK_PRODUCTS)):
        for j in range(len(SNACKPACK_PRODUCTS)):
            value = matrix.iloc[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=7)

    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label=value_col)
    return ax


def plot_pair_equity_curves(
    curves: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    top_n: int = 5,
    ax=None,
):
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 7))

    top_pairs = summary.head(top_n)["pair"].tolist()
    for pair in top_pairs:
        pair_curve = curves[curves["pair"] == pair]
        ax.plot(pair_curve["plot_time"], pair_curve["equity"], lw=1.2, label=pair)

    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_title(f"Top {top_n} snack-pack pair strategy equity curves")
    ax.set_xlabel("session timestamp")
    ax.set_ylabel("net PnL")
    ax.legend(fontsize=8)
    return ax


def plot_pair_detail(curves: pd.DataFrame, pair: str, *, ax=None):
    pair_curve = curves[curves["pair"] == pair].copy()
    if pair_curve.empty:
        raise ValueError(f"Unknown pair: {pair}")

    if ax is None:
        _, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True, constrained_layout=True)
    else:
        axes = ax

    axes[0].plot(pair_curve["plot_time"], pair_curve["zscore"], lw=0.8, color="#1f77b4")
    axes[0].axhline(2.0, color="#d62728", lw=0.8, ls="--", alpha=0.7)
    axes[0].axhline(-2.0, color="#2ca02c", lw=0.8, ls="--", alpha=0.7)
    axes[0].axhline(0, color="black", lw=0.6, alpha=0.5)
    axes[0].set_ylabel("z-score")
    axes[0].set_title(pair)

    axes[1].step(pair_curve["plot_time"], pair_curve["target_a"], where="post", label="target_a")
    axes[1].step(pair_curve["plot_time"], pair_curve["target_b"], where="post", label="target_b")
    axes[1].set_ylabel("position")
    axes[1].legend(fontsize=8)

    axes[2].plot(pair_curve["plot_time"], pair_curve["equity"], lw=1.0, label="net equity")
    axes[2].plot(pair_curve["plot_time"], pair_curve["gross_equity"], lw=0.8, alpha=0.7, label="gross equity")
    axes[2].axhline(0, color="black", lw=0.6, alpha=0.5)
    axes[2].set_ylabel("PnL")
    axes[2].set_xlabel("session timestamp")
    axes[2].legend(fontsize=8)
    return axes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest rolling pair trades for Round 5 protein snack packs.")
    parser.add_argument("--lookback", type=int, default=600)
    parser.add_argument("--min-periods", type=int, default=0)
    parser.add_argument("--entry-z", type=float, default=2.0)
    parser.add_argument("--exit-z", type=float, default=0.5)
    parser.add_argument("--units", type=int, default=10)
    parser.add_argument("--position-limit", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot", action="store_true", help="Write summary heatmap and top equity PNGs to cache dir.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = compute_or_load_pair_tests(
        lookback=args.lookback,
        min_periods=args.min_periods or None,
        entry_z=args.entry_z,
        exit_z=args.exit_z,
        units=args.units,
        position_limit=args.position_limit,
        force=args.force,
    )
    status = "loaded cache" if result.used_cache else "computed cache"
    print(f"{status}: {result.cache_dir}")
    print(result.summary.to_string(index=False))

    if args.plot:
        stem = cache_stem(
            lookback=args.lookback,
            min_periods=args.min_periods or max(50, args.lookback // 2),
            entry_z=args.entry_z,
            exit_z=args.exit_z,
            units=args.units,
            position_limit=args.position_limit,
        )
        heatmap_path = result.cache_dir / f"{stem}_net_pnl_heatmap.png"
        equity_path = result.cache_dir / f"{stem}_top_equity.png"

        plot_pair_score_heatmap(result.summary, title="Snack-pack pair test final net PnL")
        plt.tight_layout()
        plt.savefig(heatmap_path, dpi=180)
        plt.close()

        plot_pair_equity_curves(result.curves, result.summary, top_n=5)
        plt.tight_layout()
        plt.savefig(equity_path, dpi=180)
        plt.close()

        print(f"wrote: {heatmap_path}")
        print(f"wrote: {equity_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
