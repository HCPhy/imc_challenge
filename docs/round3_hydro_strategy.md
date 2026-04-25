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

## Final Strategy

The promoted HYDRO strategy is the linear inventory bot:

- standalone HYDRO bot: `rounds/round_3/hydro_linear_inventory_mm.py`
- full round bot using this HYDRO logic plus the existing voucher market-making: `rounds/round_3/bot_hydro_linear_inventory.py`

The strategy maps current mid price to a target inventory using a piecewise-linear curve:

| Mid price | Target inventory |
| ---: | ---: |
| 9942 | +200 |
| 9966 | +120 |
| 9994 | 0 |
| 10006 | -120 |
| 10046 | -200 |

Between these anchor points, the target inventory is linearly interpolated. Outside the tail anchors, the target is clipped to `+200` or `-200`.

## Execution Logic

Every tick:

1. Compute BBO mid from best bid and best ask.
2. Update an EWM fair price with span `30`.
3. Convert current mid price into target inventory using the linear curve.
4. If the touch is already attractive and current inventory is far enough from target, cross a small amount.
5. Place passive bid/ask quotes around the EWM fair price, shifted toward the target inventory.

Key parameters:

```text
HYDR_FAIR_SPAN = 30
HYDR_QUOTE_WIDTH = 9.0
HYDR_ORDER_SIZE = 10
HYDR_ACTIVE_LIMIT = 200
HYDR_TARGET_SKEW = 0.04
HYDR_MAX_TARGET_SHIFT = 12.0

HYDR_LINEAR_TAKE_LOW_PRICE = 9954.0
HYDR_LINEAR_TAKE_HIGH_PRICE = 10013.0
HYDR_LINEAR_TAKE_SIZE = 15
HYDR_LINEAR_TAKE_TARGET_GAP = 30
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

The linear inventory bot made the regime logic smoother and used the full inventory range directly. It was selected by sweeping on days 0 and 1 only, then checking day 2 as proof.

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

Conclusion: the directional signal dilutes the stronger extremal price alpha. Best `p` is `0`, so the promoted bot is pure linear inventory.

## Current Conclusion

The HYDRO edge is not mainly a microstructure edge. It is a price-region / distribution edge.

The final strategy should:

- use price location to determine inventory
- use EWM only as a quote center
- cross only when price is already attractive and we are far from target
- ignore the small bid/ask directional signal as an alpha

For current testing, use:

```text
rounds/round_3/hydro_linear_inventory_mm.py
```

For full round comparison with vouchers included, use:

```text
rounds/round_3/bot_hydro_linear_inventory.py
```
