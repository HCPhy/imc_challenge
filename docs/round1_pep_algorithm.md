# Round 1 PEP Algorithm

## Overview

`INTARIAN_PEPPER_ROOT` (PEP) is traded by a **pure buy-and-hold** strategy (v3):

> Buy the full 80-unit position at the market open, hold through the day, sell at
> the market close.

The key observation is that PEP follows a **universal linear drift** of
`k = 0.001` price units per timestamp tick across all days, giving a total daily rise of
`k × 999 900 ≈ 1 000` price units.  A joint calibration sweep (see `research/round1_pep.ipynb`)
confirmed that the optimal budget split is 100 % trend / 0 % market making: score
increases monotonically as the trend allocation rises from 0 → 80.

Sections 2–4 below document the earlier two-layer approach (v2: MM ±40 + trend 0→+40)
for reference.  The v3 implementation is described in Section 3 (trend phase schedule)
only — Sections 2 and 4 are not used in production.

---

## 1. Universal Data Collapse and Fair Value

### Universal drift

Across all three days, the quantity

```
(mid_t − mid0_day) / t_rel  →  k_universal = 0.001
```

where `mid0_day` is an unknown day-specific intercept.  This collapse was confirmed by
joint regression and visualised in `research/round1_pep.ipynb`.

### Online intercept estimation

At runtime the bot estimates `mid0_day` with an online running mean of the de-trended mid:

```
de_trended_t = mid_t − k × t
mid0_est_t   = mid0_est_{t−1} + (de_trended_t − mid0_est_{t−1}) / n_obs
```

The estimator converges to within ±1 price unit after 2–3 ticks.  From tick 4 onward
the fair value is reliable.

### Fair value

```
fair_t = mid0_est_t + k × timestamp_t
```

TODO: 
1. use fv_{t + 1} on t;
2. 


### Cross-day reset

`traderData` persists between days but the exchange timestamp resets to zero each day.
Detection:

```python
if timestamp < prev_ts:
    mid0_est = None
    n_obs = 0
```

The estimator re-warms from tick 1 of the new day.  The trend position is **not** reset:
any residual carries over and is handled by the normal entry/exit logic.

---

## 2. Layer 1 — Passive Market Making (±40 hard cap)

### Residual signal

```
r_t = mid_t − fair_t
```

AR(1) autocorrelation φ ≈ 0.085, half-life ≈ 0.3 ticks (near white noise), used only
for a light reservation skew.

### Reservation price

```
reservation = fair − inv_skew × mm_position − resid_skew × r
```

- `inv_skew × mm_position`: shifts quotes away from inventory.
- `resid_skew × r`: tilts quotes towards the collapse line when the mid deviates.

### Quoting rule

```
bid_quote = floor(reservation − quote_width)
ask_quote = ceil(reservation  + quote_width)
```

Clipped to stay passive against the visible BBO:

```
bid_quote ≤ best_ask − 1
ask_quote ≥ best_bid + 1
```

PEP's typical spread is ~13 price units.  With `quote_width = 5.0` all fills come from
tape matching (no book crossings).

### Inventory control

Order sizes taper to zero as `mm_position` approaches the hard cap:

```
buy_qty  = min(order_size, max(0, MM_CAP − mm_position))
sell_qty = min(order_size, max(0, MM_CAP + mm_position))
```

After reserving any trend orders for the tick, the remaining global position capacity is
shared with the MM layer so the combined position never exceeds ±80.

---

## 3. Layer 2 — Trend Overlay (0 → +40)

### Rationale

The mid price rises ~1 000 units per day.  Holding 40 long units over 80 % of the day
yields a gross gain of `40 × 0.001 × 0.8 × 999 900 ≈ 32 000`.  The round-trip spread
cost is `40 × 13 ≈ 520`.  Net expected gain ≈ **31 480 per day** — roughly 2.5× the
MM contribution alone.

### Phase schedule

| Phase | Timestamp range | Action |
|---|---|---|
| Entry | `0 ≤ ts ≤ 99 990` (first 10 %) | Buy aggressively at `best_ask`, up to `trend_order_size` per tick |
| Hold | `99 990 < ts < 899 910` (middle 80 %) | No trend orders |
| Exit | `ts ≥ 899 910` (last 10 %) | Sell aggressively at `best_bid`, up to `trend_order_size` per tick |

Aggressive orders cross the spread and are filled from the visible book immediately.
The position accumulates over ~4–5 ticks in each window (10 units/tick × 4 ticks = 40).

### Trend position tracking

The bot tracks `trend_position` independently from `mm_position` via `traderData`.
It is updated each tick from `own_trades` (fills from the previous tick):

```python
# Passive MM fills land at exactly bid_q (tape buys) or ask_q (tape sells).
# Aggressive trend fills land at prices strictly above bid_q (buys) or
# strictly below ask_q (sells) — the two layers never share a fill price.
for tr in own_trades:
    if tr.buyer == "SUBMISSION" and tr.price > prev_bid_q:
        trend_pos = min(trend_pos + tr.quantity, TREND_UNITS)
    elif tr.seller == "SUBMISSION" and tr.price < prev_ask_q:
        trend_pos = max(trend_pos - tr.quantity, 0)

mm_pos = state.position[PEP] - trend_pos
```

---

## 4. Tuned Parameters

```
# MM layer
PEP_MM_CAP          = 40      # hard cap (was soft_cap in v1)
PEP_ORDER_SIZE      = 10
PEP_QUOTE_WIDTH     = 5.0
PEP_INV_SKEW        = 0.05
PEP_RESID_SKEW      = 0.3
PEP_K               = 0.001

# Trend layer
PEP_TREND_UNITS     = 40
PEP_TREND_ORDER_SIZE = 10
PEP_T_ENTRY_END     = 99_990   # 10 % of 999 900
PEP_T_EXIT_START    = 899_910  # 90 % of 999 900
```

MM parameters are unchanged from `round1_bot.py` (selected by 2500-point grid sweep,
score = `min_equity + 0.25·mean − 0.5·std − 8·max_position`).

---

## 5. Backtest Results

### v1 (MM only) vs v2 (MM + trend) vs v3 (pure buy-and-hold)

A joint calibration sweep over (trend_units, MM params) showed that score increases
monotonically as `trend_units` goes from 0 → 80.  Market making on a product with a
deterministic drift contributes noise, not edge.  The optimal strategy is therefore to
skip market making entirely and simply hold the maximum long position for as long as
possible.

`bot_v3` implements this: no fair-value estimation, no quoting — just buy 80 units of
PEP in the first 10 % of the day and sell all 80 in the last 10 %.

| Day | Set | v1 total | v2 total | v3 total | v3 − v1 |
|---|---|---|---|---|---|
| −2 | train   | 21 118 | 56 607 | 85 503 | +64 385 |
| −1 | train   | 33 304 | 68 734 | 86 079 | +52 775 |
|  0 | holdout | 25 788 | 61 238 | 85 046 | +59 258 |
| **Σ** | | **80 210** | **186 579** | **256 628** | **+176 418** |

The v3 gain over v1 is ~60 k/day, consistent with the theoretical estimate of
`80 × 0.001 × 0.8 × 999 900 − 80 × 13 ≈ 62 954`.

---

## 6. Files

```
rounds/round_1/bot_v3.py          current submission (ASH MM + PEP pure buy-and-hold)
rounds/round_1/bot_v2.py          v2 bot (ASH MM + PEP MM ±40 + trend 0→+40)
rounds/round_1/round1_bot.py      v1 bot (ASH MM + PEP MM only) — baseline
research/round1_pep.ipynb         analysis, sweep, and trend overlay backtest
docs/round1_ash_algorithm.md      ASH strategy reference
scripts/run_and_plot.sh           local backtest and plot wrapper
```
