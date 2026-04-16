# Round 1 ASH Market Making Algorithm

## Introduction

This document summarizes the Round 1 strategy for `ASH_COATED_OSMIUM`. The core idea is an inventory-controlled passive market maker: estimate a short-term fair value from the cleaned two-sided mid price, quote on both sides of that fair value, and shift the reservation price away from the current inventory so the bot naturally reduces risk when it becomes too long or too short.

The research notebook, `research/round1_ash.ipynb`, suggests that ASH behaves close to an unbiased random walk over the observed Round 1 data. There is no strong directional signal to lean on, but the book and tape repeatedly offer fills around a stable bid/ask gap. That makes passive liquidity provision more attractive than prediction-heavy taking: the strategy tries to earn spread while using inventory controls to avoid turning spread capture into a large directional bet.

## Strategy Summary

The bot only trades `ASH_COATED_OSMIUM`. `INTARIAN_PEPPER_ROOT` is included in the declared position limits for compatibility with the round data, but the current strategy leaves it flat.

At each timestamp, the bot:

1. Reads the visible ASH order book.
2. Updates fair value only when both best bid and best ask exist.
3. Computes a reservation price:

```text
reservation = fair - inventory_skew * position
```

4. Places a passive bid below the reservation price and a passive ask above it.
5. Clips order sizes using a soft inventory cap, while preserving the hard exchange limit.

The tuned parameter set currently used by `rounds/round_1/ash_bot.py` is:

```text
hard_limit      = 80
soft_cap        = 70
order_size      = 10
quote_width     = 7.0
inventory_skew  = 0.01
fair_ewm_span   = 10
```
TODO: 
1. pressure based order size algorithm
2. look at sharp when tunning params



## Fair Value

The raw Round 1 CSV contains some bad `mid_price = 0` rows when the top book is empty. The bot avoids learning from those rows by updating fair value only from a two-sided best bid/best ask mid:

```text
two_sided_mid = (best_bid + best_ask) / 2
```

The fair value is an exponentially weighted moving average:

```text
fair_t = alpha * two_sided_mid_t + (1 - alpha) * fair_{t-1}
alpha = 2 / (fair_ewm_span + 1)
```

If the book is one-sided or empty after a fair value already exists, the bot keeps the previous fair value rather than chasing a noisy placeholder.

## Inventory Control

Inventory control happens in two layers.

The hard position limit is the true safety boundary:

```text
-80 <= position <= 80
```

The soft cap is the strategy's normal appetite:

```text
-70 <= target position <= 70
```

When the bot is long, the reservation price moves lower, making bids less aggressive and asks more likely to fill. When the bot is short, the reservation price moves higher, making asks less aggressive and bids more likely to fill. This turns inventory risk into a continuous quoting adjustment instead of a hard on/off switch.

## Quoting Rule

The bot quotes around the reservation price:

```text
bid_quote = floor(reservation - quote_width)
ask_quote = ceil(reservation + quote_width)
```

Quotes are kept passive against the visible book:

```text
bid_quote <= best_ask - 1
ask_quote >= best_bid + 1
```

This matches the research setup: the backtest assumes fills are mostly passive tape matches rather than aggressive crossing.

## Current Backtest Result

Using the local backtester and the Round 1 ASH data, the current bot produced:

```text
day -2: 14483.5
day -1: 15169.0
day  0: 14121.0
total: 43773.5
```

These results come from the local replay model, not the official exchange simulator. The useful signal is not the exact number, but the consistency across all three days and the fact that the held-out day stays positive.

## Files

```text
research/round1_ash.ipynb   ASH analysis, parameter sweep, toy backtest
rounds/round_1/ash_bot.py   submission-style strategy implementation
scripts/run_and_plot.sh     local backtest and plot wrapper
```
