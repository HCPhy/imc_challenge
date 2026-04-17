# Round 1 PEP Algorithm

## Overview

`INTARIAN_PEPPER_ROOT` (PEP) is traded with a **drift-capturing buy-and-hold backbone**
augmented by two layers added in v5/v6:

1. **Anomaly-first entry** — buy cheaply into ask anomalies before falling back to a
   width rule.
2. **Full-long recycling** — while holding +80, sell up to 10 units into rich bid
   anomalies (ask anomalies follow a Poisson process, so the expected buyback value
   exceeds the drift cost of waiting).

The core thesis is unchanged: PEP drifts upward at `k ≈ 0.001` per timestamp tick,
yielding `k × 999 900 ≈ 1 000` price units of gross daily gain on an 80-unit position.

---

## 1. Drift Thesis

Across all training days:

```
(mid_t − mid0_day) / t  →  k = 0.001
```

`mid0_day` is estimated online with a running mean of the de-trended mid:

```
de_trended  = mid_t − k × t
mid0_est   += (de_trended − mid0_est) / n_obs
fair_t      = mid0_est + k × t
```

**Holding 80 units for the full day earns ≈ 80 000 gross.**

---

## 2. Poisson Anomaly Model

Buy and sell anomalies (timestamps where `best_ask < fair` or `best_bid > fair`) were
tested for a Poisson arrival process on training days (see `research/round1/round1_pep.ipynb`).

| Side | Source | Events/day | Mean wait (ts) | Mean edge | Wait cost (`k×wait`) | Option value |
|---|---|---|---|---|---|---|
| buy  | all    | ~591 | 3 376 | 4.865 | 3.376 | **+1.49** |
| sell | all    | ~541 | 3 628 | 4.324 | 3.628 | **+0.70** |
| buy  | book   | ~330 | 5 967 | 3.710 | 5.967 | −2.26 |
| sell | book   | ~313 | 6 251 | 2.871 | 6.251 | −3.38 |

*Wait cost = `k × mean_wait_ts`.  Option value = `mean_edge − wait_cost`.*

Arrival CV ≈ 1 and KS statistic < 0.08 confirm the exponential/Poisson assumption is
reasonable.

---

## 3. Recycling Decision

When holding the full +80 long, the strategy evaluates whether to sell a slice and
wait for the next cheap-ask anomaly to buy it back:

```
roundtrip_option_value = sell_edge + expected_buy_edge − k × expected_wait
                       = 6.0 + 4.865 − 3.376
                       = 7.49  (always positive)
```

Since this is always positive at the minimum sell edge of 6.0, recycling is always
worth executing — the check is satisfied whenever a rich bid appears at `fair + 6.0`.

---

## 4. Strategy Phases (v6)

### Phase 1 — Entry (`ts < 998 000`)

Goal: build a +80 long position.

**Step A — Anomaly buy** (every tick, while `position < 80`):
- Place a limit buy at `floor(fair) − 1` (i.e., below fair = cheap ask).
- Size: 10 units/tick during initial entry; 10 units/tick for recycled buybacks.

**Step B — Width buy** (fallback):
- During initial entry (`full_seen = False`): always place a width buy at `floor(fair + 8.0)`, size 10.
- After reaching +80 at least once (`full_seen = True`): only place the width buy
  after `buyback_timeout = 50 000` timestamps without an anomaly fill.

### Phase 2 — Recycling (`ts < 998 000`, `position > 70`)

While holding more than the +70 core:
- Place a passive sell limit at `floor(fair + 6.0) + 1`, size up to 10 units.
- Fills only when someone bids at or above that price (rich-bid anomaly).
- After a recycle sell, the strategy is below +80 and re-enters Phase 1 Step A/B to
  buy back.

### Phase 3 — Final Exit (`ts ≥ 998 000`)

Unwind the remaining long in a capped sweep:

1. **Anomaly sweep first**: sell at `floor(fair) + 1` (above fair), up to per-tick cap.
2. **Width sweep second**: sell at `ceil(fair − 7.5)`, up to remaining cap.
3. **Deadline floor**: cap = `max(6, ceil(position / remaining_ticks))` — ensures the
   position reaches zero by `ts = 999 900`.
4. **Force fill**: in the final 2 ticks, the width limit is clamped to `min(best_bid)`
   to guarantee execution.

---

## 5. Parameters

```python
PEP_HARD_LIMIT          = 80       # exchange position limit
PEP_UNITS               = 80       # target long
PEP_K                   = 0.001    # drift rate (price/timestamp)
PEP_ENTRY_ORDER_SIZE    = 10       # units/tick during initial entry
PEP_MIN_CORE            = 70       # minimum inventory kept during recycling
PEP_RECYCLE_CAP         = 10       # max units sold/bought per recycle tick
PEP_RECYCLE_SELL_EDGE   = 6.0      # min edge above fair to sell recycled units
PEP_BUYBACK_WIDTH       = 8.0      # fallback buy width after timeout
PEP_BUYBACK_TIMEOUT     = 50_000   # timestamps before width buyback fires
PEP_FINAL_SELL_START    = 998_000  # start of final unwind
PEP_FINAL_SELL_WIDTH    = 7.5      # exit width below fair
PEP_FINAL_SELL_CAP      = 6        # base per-tick exit cap
PEP_LAST_TS             = 999_900  # last timestamp
PEP_TICK_SIZE           = 100      # timestamp spacing
PEP_FINAL_FORCE_TICKS   = 2        # ticks before end to force fill at best bid
```

---

## 6. Backtest Results

Best recycling config (`source_mode=all`, `sell_edge=6.0`, `min_core=70`, `cap=10`,
`timeout=50k`, `buyback_width=8.0`, `capped_exit`):

| Metric | Value |
|---|---|
| Total equity (all days) | 241 034 |
| Holdout equity | 80 572 |
| Delta vs baseline B&H | +4 612 |
| Holdout delta vs baseline | +1 594 |
| Recycle sell events | 212 |
| Recycle buy events | 235 |
| Timeout buy volume | 0 |
| Max recycled inventory | 10 units |

All days reached +80 and exited flat.

---

## 7. Files

```
rounds/round_1/bot_v6.py           current submission
research/round1/round1_pep.ipynb   full analysis: drift, anomaly Poisson test, recycle sweep
research/round1/pep_recycle_sweep.py
docs/round1_ash_algorithm.md       ASH strategy reference
```
