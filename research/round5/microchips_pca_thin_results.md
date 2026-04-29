# Microchips PCA Thin-Spread Experiments

This note documents the Round 5 Microchips tests for PCA-based market making and thin-spread bid/ask mispricing.

Products:

- `MICROCHIP_CIRCLE`
- `MICROCHIP_OVAL`
- `MICROCHIP_SQUARE`
- `MICROCHIP_RECTANGLE`
- `MICROCHIP_TRIANGLE`

Replay split:

- Train: day 2 and day 3
- Validation: day 4

## Result Summary

The direct PCA residual mispricing variants were positive in some slices, but they were materially weaker than the existing EWM thin-spread Microchips bot. The UV-style PCA plus EWM thin-spread variants were much more competitive: they nearly matched the existing total PnL, traded much more often, and had better validation-day performance.

The final best-move selection remains the existing thin-spread rich-bid passive sell, because it has the highest total PnL. The PCA plus EWM thin-spread variants are viable robustness alternatives, especially if day 4 validation stability matters more than train total.

## Backtest Comparison

| Strategy | Day 2 | Day 3 | Train | Day 4 Validation | Total | Fills |
|---|---:|---:|---:|---:|---:|---:|
| Existing thin rich-bid sell | 7,859 | 36,208 | 44,067 | 4,128 | **48,195** | 128 |
| PCA + EWM thin sell-only | 16,791 | 18,347 | 35,138 | 12,481 | 47,619 | 1,242 |
| PCA + EWM thin both, cheap-ask edge 5 | 18,064 | 16,142 | 34,206 | **13,404** | 47,610 | 1,484 |
| PCA + EWM thin both | **18,599** | 16,287 | 34,886 | 12,499 | 47,385 | 1,492 |
| PCA residual z0.75, spread <= 8, both sides | 7,888 | 1,400 | 9,288 | 9,582 | 18,870 | 453 |
| PCA residual z1.00, spread <= 9, both sides | 9,393 | 4,624 | 14,017 | 2,794 | 16,811 | 572 |
| PCA residual z0.50, spread <= 8, both sides | 8,508 | -1,940 | 6,568 | 10,117 | 16,685 | 528 |
| PCA residual z1.00, spread <= 8, both sides | 3,662 | 3,034 | 6,696 | 3,793 | 10,489 | 379 |
| PCA residual z1.00, spread <= 8, sell-only | 610 | 13,070 | 13,680 | -4,063 | 9,617 | 52 |
| PCA residual z1.25, spread <= 8, both sides | 1,099 | 5,005 | 6,104 | 343 | 6,447 | 294 |
| PCA residual z1.00, spread <= 8, buy-only | 8,076 | -18,825 | -10,749 | -6,476 | -17,225 | 63 |

Full CSV:

`research/round5/cache/microchips_pca_thin_comparison.csv`

## Interpretation

The pure PCA residual signal is not enough by itself. It overfits directionally and is especially fragile on the buy side. The buy-only residual run lost `-17,225` total, with day 3 and day 4 both negative.

The EWM thin-spread component carries most of the edge. Adding PCA target logic around it smooths the day distribution, but does not improve the total versus the simpler rich-bid sell rule.

The existing Microchips rule is concentrated in day 3: `36,208` of `48,195` total PnL comes from that day. The PCA + EWM thin variants give up that day-3 spike but validate better on day 4, with `12,481` to `13,404` versus `4,128`.

## Current Recommendation

Keep `rounds/round_5/best_moves/Microchips.py` as the selected production move:

- Highest total PnL: `48,195`
- Very low fill count: `128`
- Simple and easy to reason about

Keep these as research alternatives:

- `rounds/round_5/archive/best_moves_experiments/MicrochipsPcaEwmThinSellOnly.py`: best total among PCA/EWM alternatives, `47,619`
- `rounds/round_5/archive/best_moves_experiments/MicrochipsPcaEwmThinBothCheap5.py`: best day 4 validation, `13,404`
- `rounds/round_5/archive/best_moves_experiments/MicrochipsPcaEwmThinBoth.py`: broadest two-sided variant, `47,385`

Avoid the direct PCA residual quote variants unless they are combined with stronger side/regime filters.
