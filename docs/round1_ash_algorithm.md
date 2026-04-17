# Round 1 ASH Algorithm

## Overview

`ASH_COATED_OSMIUM` (ASH) is traded by a **two-layer** strategy (v4):

> **Layer 1 — Anomaly fills (aggressive):** each tick, before quoting, check whether
> the visible book offers a fill better than the current EWM fair value.
> Buy aggressively at a cheap ask; sell aggressively at a rich bid.
>
> **Layer 2 — Passive MM:** quote on both sides of a skewed reservation price
> to capture spread and rebalance any inventory built by Layer 1.

ASH behaves close to an unbiased random walk — no directional signal worth leaning on.
The edge comes from (a) capturing the small but consistent pricing errors visible in
the order book, and (b) earning spread via passive quoting while keeping inventory flat.

---

## 1. Fair Value

The bot maintains an EWM estimate of fair value using the clean two-sided mid:

```
two_sided_mid  = (best_bid + best_ask) / 2   [only when both sides exist]
fair_t         = α × two_sided_mid_t + (1 − α) × fair_{t−1}
α              = 2 / (fair_ewm_span + 1)      [span = 10  →  α ≈ 0.182]
```

One-sided or empty books do not update the EWM — the previous value is carried forward.

---

## 2. Layer 1 — Anomaly Fills

Before placing any passive quotes the bot inspects the top-of-book:

| Condition | Action |
|---|---|
| `best_ask < fair` and `position < +anomaly_cap` | Aggressive BUY at `best_ask` |
| `best_bid > fair` and `position > −anomaly_cap` | Aggressive SELL at `best_bid` |

Fill size is capped at `min(anomaly_order_size, book_volume, anomaly_cap − |position|)`.

The anomaly layer uses `anomaly_cap = 50` rather than the hard limit (80), keeping the
bot in the bilateral trading range.  This avoids pinning at ±80 (where the bot can
only trade one-sided) and was confirmed better by the 8 064-combo sweep: 0 ticks at
the hard limit vs 365 with no cap, and +569 on the holdout day.

**Why it works:** ~1% of ticks show the best ask below or best bid above the EWM fair
value by ≈ 1–2 price units.  Each fill locks in that edge immediately.

**Note on fill prices:** anomaly buys always execute at the ask = mid + spread/2, so
`fill_price − mid > 0` always.  The actual edge is `fair − fill_price < 0`, confirmed
by data: `fill_price − fair: mean ≈ −1.54`, no fills above fair.

---

## 3. Layer 2 — Passive MM

The reservation price is shifted away from the current (post-anomaly) inventory:

```
effective_pos  = position + anomaly_buys − anomaly_sells   (same tick)
reservation    = fair − inventory_skew × effective_pos

bid_quote      = floor(reservation − quote_width)
ask_quote      = ceil(reservation  + quote_width)
```

Quotes are kept passive against the visible BBO:

```
bid_quote ≤ best_ask − 1
ask_quote ≥ best_bid + 1
```

Order sizes taper as `effective_pos` approaches the limit:

```
buy_qty  = min(mm_order_size, max(0, soft_cap − effective_pos))
sell_qty = min(mm_order_size, max(0, soft_cap + effective_pos))
```

With `soft_cap = hard_limit = 80` the MM layer has full capacity to rebalance whatever
inventory the anomaly layer accumulates.

---

## 4. Parameters

```
hard_limit         = 80
soft_cap           = 80    (= hard_limit; sweep confirmed no taper needed)
anomaly_cap        = 50    (anomaly layer position cap; keeps bot bilateral)
mm_order_size      = 13    (MM quote size; sweep-tuned)
anomaly_order_size = 10
quote_width        = 7.0
inventory_skew     = 0.01
fair_ewm_span      = 10
```

Parameters were tuned by an **8 064-combination** grid sweep on train days −2/−1 with a
held-out evaluation on day 0.  Grid axes: `soft_cap`, `mm_order_size`, `inventory_skew`,
`anomaly_order_size`, `anomaly_margin_threshold`, `anomaly_cap`.  Score function:
`mean_equity − 0.5 × std − 8 × (80 − min(80, min_equity / 1000))`.

---

## 5. Backtest Results

### v1 (MM-only, round1_bot.py)

```
day −2 :  14 502
day −1 :  15 029
day  0 :  14 103
total  :  43 634
```

### v4 (anomaly + MM, bot_v4.py — current submission)

```
train days −2/−1:  mean 17 810,  min 17 095   (8 064-combo best params)
day  0 (holdout):  +569 vs no-anomaly-cap baseline
```

Results from the local replay model.  The anomaly layer (vs MM-only) contributes
~+500/day on the 576-combo sweep; adding the `anomaly_cap=50` axis to the 8 064-combo
sweep adds a further +569 on the holdout day by eliminating hard-limit pinning.

---

## 6. Files

```
rounds/round_1/bot_v4.py           current submission (anomaly + MM, anomaly_cap=50)
rounds/round_1/bot_v3.py           v3 baseline (MM-only + PEP buy-and-hold)
research/round1/round1_ash.ipynb   analysis, anomaly detection, backtests, sweep
docs/round1_pep_algorithm.md       PEP strategy reference
scripts/run_and_plot.sh            local backtest + plot wrapper
scripts/plot_submission_log.py     plot official IMC submission logs
```
