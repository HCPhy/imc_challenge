# VELV Segmented Strategy Notes

## Current Working View

The VELV / voucher system is easier to reason about if we split it into three roles instead of trying to make one Black-Scholes layer explain everything:

- `ITM` vouchers: anchor / parity / time-value instruments.
- `ATM/core` vouchers: best instruments for fitting the smile.
- `OTM` vouchers: wing-vol / relative-value instruments, usually better traded with spreads.

The underlying `VELVETFRUIT_EXTRACT` should remain the main delta hedge instrument, but it should be managed by one centralized controller rather than by separate books fighting each other.

## Bucket Roles

### 1. ITM bucket

Products:

- `VEV_4000`
- `VEV_4500`

Interpretation:

- These are deep ITM calls.
- They behave mostly like `VELV - K + small time value`.
- Their implied vol is unstable and should not be trusted as a clean smile input.

Typical diagnostics:

```text
intrinsic = max(VELV_mid - K, 0)
time_value = option_mid - intrinsic
```

What to do with them:

- Use them as an anchor / parity check.
- Market make them with inventory awareness if the time-value residual is stable enough.
- Do not let them dominate the volatility fit.

### 2. ATM/core bucket

Products:

- `VEV_5000`
- `VEV_5100`
- `VEV_5200`
- `VEV_5300`
- `VEV_5400`
- `VEV_5500`

Interpretation:

- These are the best volatility instruments in the chain.
- This is where the smile fit should come from.

What to do with them:

- Fit IV smile / fair price / delta here.
- Use them for centered residual diagnostics.
- Potentially trade small residual mean reversion here if the residuals are actually centered.

### 3. OTM bucket

Products:

- `VEV_6000`
- `VEV_6500`

Interpretation:

- These are wing / tick-floor instruments.
- Raw IV can look wild because price is tiny.
- They should be treated as wing relative-value instruments, not as trustworthy fit points by default.

What to do with them:

- Trade them off the ATM/core smile.
- Prefer verticals or butterflies over naked single-leg trades.
- Treat their residuals as wing-structure signals, not as proof the whole smile is wrong.

## What the Notebook Has Shown So Far

### 1. Pure BS fair is not centered

`market mid - BS fair` is not fluctuating cleanly around zero across the chain.  
That means the BS fair we have now is better thought of as a prior curve than as a fully calibrated fair value.

### 2. `VEV_4000` is structurally off

`K=4000` looks off in both IV space and price space.

Interpretation:

- It is likely a poor volatility instrument.
- It is better treated through intrinsic value / time value than through raw IV fitting.

### 3. ITM anchor does not fix OTM by itself

We checked whether the ITM time-value anchor explains the OTM residuals.

Result:

- It helps only a little.
- OTM residual variance barely shrinks after ITM-anchor adjustment.
- So OTM wing behavior is not just ITM drift leaking through the chain.

Practical implication:

- ITM is useful as an anchor.
- OTM still needs its own wing / spread model.

### 4. Best current theory-only fit in sweep

The best current theory-only result came from a past-only pooled PCHIP smile:

```text
model: past_pchip_bins
trade: long VEV_5100 / short VEV_6000 vertical
edge: 1.0
size: 5
hedge deadband: 12
total pnl: 6438.5
```

This says the useful structure is currently more like a learned past smile prior than a same-tick perfect option-pricing model.

## Risk Architecture

## One VELV controller

Do not let multiple books independently trade `VELVETFRUIT_EXTRACT`.

Bad pattern:

- ITM+VELV market making buys VELV.
- Option delta hedge sells VELV.
- The books churn against each other.

Better pattern:

```text
q_velv_mm_target
q_velv_hedge_target
q_velv_total_target = clip(q_velv_mm_target + q_velv_hedge_target, -200, 200)
```

Then only one execution layer moves the actual VELV position toward `q_velv_total_target`.

## First implementation: hard budget split

The simplest way to avoid self-fighting is to reserve separate VELV capacity:

- `L_mm` for ITM + VELV anchor / market making
- `L_hedge` for option delta hedge

Constraint:

```text
L_mm + L_hedge <= 200
```

Example:

```text
q_velv_mm_target    in [-L_mm, L_mm]
q_velv_hedge_target in [-L_hedge, L_hedge]
```

This is easier to backtest and reason about than a fully shared pool.

## Recommended Mental Model

Think of the full strategy as three interacting books:

### Book A: ITM + VELV anchor/MM

- Inventory-aware market making.
- Driven by parity / time-value residuals.
- Uses its own VELV budget.

### Book B: ATM/core smile calibration

- Builds the fair IV / fair price / delta map.
- Possibly trades centered residuals if they are stable enough.

### Book C: OTM wing / vega expression

- Trades wing mispricing.
- Prefer spreads over naked OTM single-leg positions.

And all of them feed into one underlying controller.

## Near-Term Research Plan

Before changing the production bot further, the clean order is:

1. In the notebook, keep testing segmented diagnostics:
   ITM time value, ATM/core fitted smile, OTM residuals.
2. Build centered residual signals:
   `raw residual - rolling residual mean`, optionally normalized by residual vol.
3. Test a segmented theory sweep:
   ITM anchor + ATM/core fit + OTM spread trades.
4. Only after the segmented research looks clean, move it into a standalone bot.

## Current Practical Guideline

For now:

- Treat `ITM` as parity / time-value instruments.
- Fit smile on `ATM/core`.
- Trade `OTM` mostly through spreads.
- Hedge delta mainly with `VELV`, but through one shared allocator with explicit budgeting.
