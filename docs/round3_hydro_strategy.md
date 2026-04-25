# Round 3 HYDRO Strategy

This note summarizes the current `HYDROGEL_PACK` strategy research and the bot version worth carrying forward.

## Product Story

`HYDROGEL_PACK` looks less like a smooth random walk and more like a two-mode product with recurring low/high price regions. Across the three historical days, the distribution is broadly bimodal and the central levels are stable enough that day 0 and day 1 can be used to define price regions, then day 2 can be kept as a holdout.

The useful alpha is price location:

- low tail: HYDRO is cheap, want long inventory
- low mode: still long, but less aggressive
- middle split: mostly flat
- high mode: short inventory
- high tail: aggressively short

The small bid/ask volume signal was interesting in the notebook diagnostics, but when tested as an inventory alpha it did not improve the strategy. It is not promoted into the final HYDRO bot.

## Final Selected Strategy

The selected final HYDRO strategy is the tuned erf inventory bot, without the rolling-z overlay and without the recycle band:

- standalone HYDRO bot: `rounds/round_3/hydro_erf_inventory_mm.py`

The earlier full-round wrappers and voucher/non-HYDRO market-making experiments are archived because they were early-stage placeholders, not developed strategies. The recycle-band variant produced higher historical backtest PnL, but we are not selecting it for submission because the later small-signal/recycle EV checks made that gain look fragile and likely overfit.

The slow inventory target is an erf-shaped version of the empirical CDF idea:

```text
erf_target = clip(round(-400 * erf((mid - 9997) / 32)), -200, 200)
```

This is smoother than the earlier linear branch curve and naturally saturates in the tails. The sign convention is:

- low mid price -> positive target inventory
- high mid price -> negative target inventory
- center around `9997` -> near flat

The rolling-z overlay was tested before the final execution retune, but it is not included in the final file. The lift was tiny compared with the added moving state:

```text
HYDRO-only tuned erf baseline:       154,804  (before final execution retune)
HYDRO-only erf + z overlay:          154,860

Full bot tuned erf baseline:         176,260.5  (archived wrapper)
Full bot erf + z overlay:            176,316.5
```

## Execution Logic

Every tick:

1. Compute BBO mid from best bid and best ask.
2. Update an EWM fair price with span `15`.
3. Convert current mid price into target inventory using the erf curve.
4. Smooth the actual execution target so inventory does not jump too violently.
5. If the touch is already attractive and current inventory is far enough from target, cross a small amount.
6. Place passive bid/ask quotes around the EWM fair price, shifted toward the target inventory.

Key parameters:

```text
HYDR_FAIR_SPAN = 15
HYDR_QUOTE_WIDTH = 7.0
HYDR_ORDER_SIZE = 10
HYDR_POSITION_LIMIT = 200
HYDR_TARGET_SKEW = 0.03
HYDR_MAX_TARGET_SHIFT = 12.0

HYDR_ERF_CENTER = 9997.0
HYDR_ERF_WIDTH = 32.0
HYDR_ERF_TARGET_SCALE = 400
HYDR_ERF_TAIL_ABS = 0.95

HYDR_TAKE_LOW_PRICE = 9948.0
HYDR_TAKE_HIGH_PRICE = 10018.0
HYDR_TAKE_SIZE = 10
HYDR_TAKE_TARGET_GAP = 20
```

The quote shift is:

```text
target_gap = current_position - target_inventory
reservation_price = fair - target_skew * target_gap
```

So if we are below target inventory, the reservation price moves up and makes buying easier. If we are above target inventory, it moves down and makes selling easier.

## What We Tested

### EWM Alone

EWM fair price was useful as a quote center, but not strong enough as a standalone directional signal. It smooths the execution surface; it is not the alpha.

### Small Bid/Ask Directional Signal

The small-volume signal was tested from the order book:

- small ask but not small bid: short-term upward hint
- small bid but not small ask: short-term downward hint

This looked visible in event plots around regime changes, but the signal was too weak and inconsistent to deserve inventory capacity.

### Branch/Ultra Regime Bot

The earlier branch/ultra bot improved on plain branch inventory by pushing harder in the tails. Its full-round backtest was strong:

```text
Full round total: 148,275.5
HYDRO total:      126,819
HYDRO day 2:       34,393
```

This confirmed the tail/extreme region was the right place to focus.

### Linear Inventory Bot

The linear inventory bot made the regime logic smoother and used the full inventory range directly. It was selected at that stage by sweeping on days 0 and 1 only, then checking day 2 as proof. It was later superseded by the CDF/erf inventory curve, but it remains an important baseline.

HYDRO-only result:

```text
Day 0: 46,953
Day 1: 41,028
Day 2: 46,869
Total: 134,850
```

Full round result with the existing voucher market-making included:

```text
Day 0: 53,484.5
Day 1: 48,488.0
Day 2: 54,334.0
Total: 156,306.5
```

### Hybrid Linear + Directional Bot

We also tested splitting inventory capacity between:

- the linear price-region alpha
- the small bid/ask directional alpha

The split parameter `p` reserved `p * 200` inventory units for the directional signal and `(1 - p) * 200` for the linear target.

Best result by `p`:

```text
p=0.00  train=87,981  proof=46,869  total=134,850
p=0.05  train=86,782  proof=45,273  total=132,055
p=0.10  train=86,024  proof=42,808  total=128,832
p=0.15  train=87,281  proof=44,335  total=131,616
p=0.20  train=84,970  proof=43,630  total=128,600
p=0.30  train=84,988  proof=43,001  total=127,989
p=0.40  train=81,777  proof=41,143  total=122,920
p=0.50  train=77,758  proof=38,085  total=115,843
```

Conclusion: the directional signal dilutes the stronger extremal price alpha. Best `p` is `0`, so the promoted bot at that stage was pure linear inventory.

### CDF And Tuned Erf Inventory

The empirical CDF plots suggested that HYDRO inventory should be a smooth monotone function of price location rather than a hard two-branch label. The CDF bot improved over the linear bot by mapping percentile directly into inventory.

We then replaced the table/empirical CDF with a parametric erf curve:

```text
target_inventory = clip(round(-scale * erf((mid - center) / width)), -200, 200)
```

Best tested curve parameters:

```text
HYDR_QUOTE_WIDTH = 7.0
HYDR_ERF_CENTER = 9997.0
HYDR_ERF_WIDTH = 32.0
HYDR_ERF_TARGET_SCALE = 400
```

After the final execution retune, the selected parameters are:

```text
HYDR_FAIR_SPAN = 15
HYDR_TARGET_SKEW = 0.03
HYDR_ERF_TAIL_ABS = 0.95
HYDR_TAKE_LOW_PRICE = 9948.0
HYDR_TAKE_HIGH_PRICE = 10018.0
HYDR_TAKE_SIZE = 10
HYDR_TAKE_TARGET_GAP = 20
```

The curve itself stayed stable; most of the improvement came from faster fair-price smoothing and more selective active tail-taking.

HYDRO-only tuned erf result:

```text
Day 0: 61,019
Day 1: 51,638
Day 2: 61,298
Total: 173,955
```

Previous HYDRO-only erf baseline before the execution retune:

```text
Day 0: 53,266
Day 1: 44,141
Day 2: 57,397
Total: 154,804
```

Previous full round tuned erf result from the archived wrapper:

```text
Day 0: 59,797.5
Day 1: 51,601.0
Day 2: 64,862.0
Total: 176,260.5
```

This is the core current HYDRO alpha and the selected final strategy.

### Erf Plus Rolling-Z Overlay

We tested adding a local rolling-z outlier overlay on top of the tuned erf target. The z-score uses the current BBO mid against the previous rolling mean/variance, then updates the rolling state after the signal is formed.

Best tested overlay:

```text
HYDR_Z_SPAN = 120
HYDR_Z_WARMUP_TICKS = 20
HYDR_Z_ENTRY = 0.75
HYDR_Z_MAX_ABS = 2.5
HYDR_Z_MIN_STD = 1.0
HYDR_Z_TARGET_PER_Z = 10.0
HYDR_Z_MAX_OVERLAY = 20
```

HYDRO-only erf + z result:

```text
Day 0: 53,327
Day 1: 44,141
Day 2: 57,392
Total: 154,860
```

Full round erf + z result from the archived wrapper:

```text
Day 0: 59,858.5
Day 1: 51,601.0
Day 2: 64,857.0
Total: 176,316.5
```

Conclusion: this was a small positive historical refinement, but the lift is only about `+56` over tuned erf. To keep the selected submission clean, the final bot uses erf only.

### Erf Plus Z Plus Recycle Band

The final high-frequency experiment was to keep the erf+z inventory target on current mid, but add a rolling-fair recycle rule. This is different from the failed smooth rolling-mid target test: rolling fair does not replace the slow inventory curve. It only decides whether the current touch is locally cheap/rich enough to cross a small amount.

Best tested recycle parameters:

```text
HYDR_RECYCLE_BAND = 8.0
HYDR_RECYCLE_SIZE = 15
HYDR_RECYCLE_TARGET_ROOM = 10
```

HYDRO-only erf + z + recycle result:

```text
Day 0: 54,664
Day 1: 44,978
Day 2: 57,056
Total: 156,698
```

Full round erf + z + recycle result:

```text
Day 0: 61,195.5
Day 1: 52,438.0
Day 2: 64,521.0
Total: 178,154.5
```

This was the best historical backtest PnL we found, but it is not selected for final submission. The recycle sweep had train-only overfit variants, and the follow-up event-study showed that small bid/ask directional information is positive on mid but negative after executable BBO entry/exit. Because the recycle improvement is a small high-frequency crossing edge, we are treating it as suspicious and archiving this bot rather than submitting it.

Archived files:

```text
rounds/round_3/archived/hydro_erf_z_recycle_mm.py
rounds/round_3/archived/bot_hydro_erf_z_recycle.py
```

### Smooth Rolling-Mid Inventory Target

We tested replacing the current-mid input to the tuned erf inventory curve with an EWM-smoothed mid, while still using live BBO for execution. The intent was to harvest more local fluctuation by making the inventory target less jittery.

This was suboptimal. Smoothing the inventory target created too much lag around mode/branch moves:

```text
HYDRO-only tuned erf baseline:          154,804  (before final execution retune)
HYDRO-only smooth rolling-mid target:   154,631

Full bot tuned erf baseline:            176,260.5  (archived wrapper)
Full bot smooth rolling-mid target:     176,087.5
```

The `span=1` control, which is effectively the current mid again, ranked best in the sweep. Conclusion: rolling mid may still be useful as an execution/recycle fair anchor, but it should not replace current mid as the input to the slow inventory curve.

## Current Conclusion

The HYDRO edge is not mainly a microstructure edge. It is a price-region / distribution edge.

The final strategy should:

- use the tuned erf price-location curve to determine inventory
- use EWM only as a quote center
- cross only when price is already attractive and we are far from target
- ignore the small bid/ask directional signal as an alpha
- avoid the recycle-band variant for final submission because its gain is likely overfit
- avoid replacing current mid with a smoothed rolling mid for the inventory curve
- avoid the rolling-z overlay in the final file because the improvement is too small to justify the extra state

For current testing, use:

```text
rounds/round_3/hydro_erf_inventory_mm.py
```

The old full-round wrapper with voucher placeholders is archived here:

```text
rounds/round_3/archived/bot_hydro_erf_inventory.py
```
