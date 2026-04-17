"""
PEP full-day anomaly plot + volume statistics
──────────────────────────────────────────────
Opens an interactive matplotlib window showing all ticks for each day,
then prints a statistics table for the anomalous ticks.

Anomalies vs the joint-regression line (mid0_day + k * t_rel):
  red  ●  cheap ask  — ask_price_1 < regressed_mid
  green ▲  rich bid   — bid_price_1 > regressed_mid

Usage:
    python research/round1/pep_anomaly_fullday.py
    python research/round1/pep_anomaly_fullday.py --days -2 0   # specific days
    python scripts/pep_anomaly_fullday.py                       # compatibility wrapper
"""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("MacOSX")          # native macOS window; change to TkAgg if preferred

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── config ────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parents[2]
ROUND_ID    = 1
PRODUCT     = "INTARIAN_PEPPER_ROOT"
DATA_DIR    = ROOT / "data" / "rounds" / f"ROUND_{ROUND_ID}"
MID_COL     = "mid_for_analysis"
K_UNIVERSAL = 0.001               # will be overridden by joint regression fit


# ── data loading ──────────────────────────────────────────────────────────────
def _day_from_path(p):
    m = re.search(r"day_(-?\d+)\.csv$", p.name)
    if not m:
        raise ValueError(p)
    return int(m.group(1))


def load_data():
    frames = []
    for path in sorted(DATA_DIR.glob(f"prices_round_{ROUND_ID}_day_*.csv"),
                       key=_day_from_path):
        df = pd.read_csv(path, sep=";")
        df["day"] = _day_from_path(path)
        frames.append(df)
    prices = pd.concat(frames, ignore_index=True)
    prices.columns = [c.strip() for c in prices.columns]
    for col in prices.columns:
        converted = pd.to_numeric(prices[col], errors="coerce")
        if converted.notna().sum() == prices[col].notna().sum():
            prices[col] = converted
    prices = prices.loc[prices["product"].eq(PRODUCT)].copy()
    prices = prices.sort_values(["day", "timestamp"]).reset_index(drop=True)

    # clean mid
    has_bid = prices["bid_price_1"].notna()
    has_ask = prices["ask_price_1"].notna()
    prices["mid_bbo"] = np.where(
        has_bid & has_ask,
        (prices["bid_price_1"] + prices["ask_price_1"]) / 2,
        np.nan,
    )
    prices[MID_COL] = (
        prices.groupby("day", sort=False)["mid_bbo"]
        .transform(lambda s: s.ffill().bfill())
    )
    prices["t_rel"] = (
        prices["timestamp"]
        - prices.groupby("day")["timestamp"].transform("min")
    )
    return prices.dropna(subset=[MID_COL]).copy()


# ── joint regression ──────────────────────────────────────────────────────────
def fit_regression(df):
    fit_days = sorted(df["day"].unique())
    day_dummy = np.column_stack([df["day"].eq(d).to_numpy(float) for d in fit_days])
    X = np.column_stack([day_dummy, df["t_rel"].to_numpy(float)])
    y = df[MID_COL].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    mid0_by_day = {d: float(b) for d, b in zip(fit_days, beta[:-1])}
    k = float(beta[-1])
    df = df.copy()
    df["regressed_mid0"] = df["day"].map(mid0_by_day)
    df["reg_fit"] = df["regressed_mid0"] + k * df["t_rel"]
    return df, k, mid0_by_day


# ── plot ──────────────────────────────────────────────────────────────────────
def plot(df, k, days):
    days = sorted(days)
    fig, axes = plt.subplots(len(days), 1,
                             figsize=(16, 5 * len(days)),
                             sharex=False)
    if len(days) == 1:
        axes = [axes]

    fig.suptitle(
        f"PEP full-day anomalies vs regressed mid  (k = {k:.4f})\n"
        "red ● cheap ask (ask1 < reg_mid)   green ▲ rich bid (bid1 > reg_mid)",
        fontsize=11,
    )

    for ax, day in zip(axes, days):
        g = df[df["day"] == day].sort_values("t_rel")

        ax.plot(g["t_rel"], g[MID_COL],
                label="mid (clean BBO)", lw=1.2, color="steelblue", zorder=2)
        ax.plot(g["t_rel"], g["reg_fit"],
                label=f"regressed mid (mid0={g['regressed_mid0'].iloc[0]:.1f} + {k:.4f}·t)",
                lw=1.6, ls="--", color="darkorange", zorder=3)
        ax.plot(g["t_rel"], g["ask_price_1"],
                label="best ask", lw=0.7, color="salmon", alpha=0.5, zorder=1)
        ax.plot(g["t_rel"], g["bid_price_1"],
                label="best bid", lw=0.7, color="cornflowerblue", alpha=0.5, zorder=1)

        # cheap asks
        ask_mask = g["ask_price_1"] < g["reg_fit"]
        cheap = g[ask_mask]
        ax.scatter(cheap["t_rel"], cheap["ask_price_1"],
                   color="red", s=50, zorder=5,
                   label=f"cheap ask ({ask_mask.sum()} ticks)")

        # rich bids
        bid_mask = g["bid_price_1"] > g["reg_fit"]
        rich = g[bid_mask]
        ax.scatter(rich["t_rel"], rich["bid_price_1"],
                   color="green", s=50, zorder=5, marker="^",
                   label=f"rich bid ({bid_mask.sum()} ticks)")

        ax.set_title(f"day {day}  —  {len(g)} ticks  |  "
                     f"cheap asks: {ask_mask.sum()}   rich bids: {bid_mask.sum()}")
        ax.set_xlabel("t_rel (timestamp from day open)")
        ax.set_ylabel("price")
        ax.legend(loc="upper left", fontsize=8, ncol=2)
        ax.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.show()


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", nargs="*", type=int, default=None,
                        help="Which days to plot (default: all)")
    args = parser.parse_args()

    print("Loading data …")
    df = load_data()
    print("Fitting joint regression …")
    df, k, mid0_by_day = fit_regression(df)
    print(f"  k = {k:.6f}   mid0 per day: {mid0_by_day}")

    days = args.days if args.days else sorted(df["day"].unique())
    print(f"Plotting days: {days}")
    plot(df, k, days)


if __name__ == "__main__":
    main()
