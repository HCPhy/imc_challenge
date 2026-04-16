# Round 1 PEP Algorithm

## Overview

`INTARIAN_PEPPER_ROOT` (PEP) is traded by a **pure buy-and-hold** strategy (v3):

> Buy the full 80-unit position at the market open, hold through the day, sell at
> the market close.

The key observation is that PEP follows a **universal linear drift** of
`k ≈ 0.001` price units per timestamp tick across all days, giving a total daily rise of
`k × 999 900 ≈ 1 000` price units.  A joint calibration sweep (see `research/round1_pep.ipynb`)
confirmed that the optimal budget split is 100 % trend / 0 % market making: score
increases monotonically as the trend allocation rises from 0 → 80.

---

## 1. Universal Data Collapse

Across all three days:

```
(mid_t − mid0_day) / t_rel  →  k = 0.001
```

where `mid0_day` is a day-specific intercept.  Confirmed by joint regression across all
days; visualised in `research/round1_pep.ipynb`.

**Implication:** any position held from tick `t_in` to `t_out` earns:

```
gain ≈ position × k × (t_out − t_in)
```

Holding 80 units for 80 % of the day (ticks 0 → 900 000) yields:

```
80 × 0.001 × 900 000 = 72 000   gross
80 × ~13 (spread cost) = 1 040  round-trip spread
net ≈ 70 960 / day
```

---

## 2. Strategy (v3)

| Phase | Timestamp range | Action |
|---|---|---|
| Entry | `0 ≤ ts ≤ 99 990` (first 10 %) | Buy aggressively at `best_ask`, up to 10 units/tick |
| Hold  | `99 990 < ts < 999 000` (middle) | No orders |
| Exit  | `ts ≥ 999 000` (last 10 ticks)  | Sell aggressively at `best_bid`, up to 10 units/tick |

The entry window covers ~1 000 ticks (10 % of 999 900), allowing 80 units to accumulate
over ≈ 8 ticks.  The exit window covers the final 10 ticks for a symmetric unwind.

### Parameters

```
PEP_HARD_LIMIT   = 80
PEP_UNITS        = 80
PEP_ORDER_SIZE   = 10
PEP_T_ENTRY_END  = 99_990    # end of entry phase
PEP_T_EXIT_START = 999_000   # start of exit phase
```

---

## 3. Backtest Results

### v1 (MM-only) vs v2 (MM ±40 + trend 0→+40) vs v3 (pure buy-and-hold)

| Day | Set | v1 total | v2 total | v3 total | v3 − v1 |
|---|---|---|---|---|---|
| −2 | train   | 21 118 | 56 607 | 85 503 | +64 385 |
| −1 | train   | 33 304 | 68 734 | 86 079 | +52 775 |
|  0 | holdout | 25 788 | 61 238 | 85 046 | +59 258 |
| **Σ** | | **80 210** | **186 579** | **256 628** | **+176 418** |

Score increases monotonically from 0 → 80 trend units — market making on a deterministic
drift contributes noise, not edge.

---

## 4. Why Not Market-Make?

PEP's residual `r_t = mid_t − fair_t` has AR(1) autocorrelation φ ≈ 0.085 (half-life
≈ 0.3 ticks — near white noise).  The spread-capture edge is real but tiny:
MM alone earns ~25 000/day while the trend contributes ~60 000/day.  Every unit
allocated to MM instead of the trend position costs ~750 in expected PnL.

---

## 5. Files

```
rounds/round_1/bot_v4.py           current submission (ASH combined + PEP buy-and-hold)
research/round1_pep.ipynb          analysis, regression, v1/v2/v3 sweep
docs/round1_ash_algorithm.md       ASH strategy reference
scripts/run_and_plot.sh            local backtest + plot wrapper
```
