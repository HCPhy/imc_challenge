# Round 5 Best Moves

This directory is the cleaned-up final stack from the portfolio-theory pass.

Run the combined bot:

```bash
python3 scripts/run_backtest.py --bot rounds/round_5/best_moves/AllPortfolios.py --round 5
```

Split:

- Train: day 2 and day 3
- Validation: day 4

Final selection:

| Category | Best move | Day 2 | Day 3 | Day 4 validation |
|---|---|---:|---:|---:|
| GalaxySounds | Sparse passive PC1 mean-reversion | 2434.0 | 6769.0 | 2392.0 |
| SleepPods | PCA-guarded EWM residual portfolio | 2066.0 | 23912.0 | 41865.0 |
| Microchips | Thin-spread rich-bid passive sell | 7859.0 | 36208.0 | 4128.0 |
| Pebbles | Existing strong EWM residual portfolio | 56220.0 | 72290.0 | 49838.0 |
| Robots | Slower EWM residual portfolio | 26362.0 | 770.0 | 15374.5 |
| UVVisors | Passive PCA + thin-spread bid | 13676.0 | 6197.0 | 2126.0 |
| InstantTranslators | Tight-spread EWM residual portfolio | 19494.0 | 20446.0 | 24522.0 |
| ConstructionPanels | Smaller-size PCA-guarded portfolio | 26384.0 | 8771.5 | 17910.0 |
| OxygenShakes | Larger-size EWM residual portfolio | 18778.0 | 34959.0 | 39137.0 |
| Snackpacks | PC1 basket market-maker | 26119.0 | 16950.0 | 17032.0 |

Totals:

| Split | PnL |
|---|---:|
| Day 2 | 199392.0 |
| Day 3 | 227272.5 |
| Train total | 426664.5 |
| Day 4 validation | 214324.5 |
| Total | 640989.0 |

Quant shape:

- PCA identifies the shared category factor.
- Residuals represent relative-value dislocations inside a category.
- EWM signals enter only when the trade does not worsen residual/common-factor risk.
- UV Visors use passive posting around the PCA mean-reversion target, with an extra bid when the spread compresses to 9 ticks or less and the ask is not rich to the trailing EWM reference.
- Galaxy Sounds use the same passive PC1 mean-reversion shell, but without the thin-spread bid overlay; the selected version only posts when the spread is 12 ticks or tighter.
- Microchips use passive asks when the spread is 8 ticks or less and the best bid is at least 5 ticks rich to the trailing EWM reference, then start flattening at `999500`.
- Final single-file submission bot: `rounds/round_5/submission_bot.py`.

Microchips PCA thin-spread follow-up:

- Direct PCA residual bid/ask mispricing was positive in some variants, but weak overall. The best direct residual variant made `18870.0` total.
- PCA + EWM thin-spread variants nearly matched the selected Microchips bot and were better on day 4 validation, but did not beat total PnL.
- Selected Microchips remains thin-spread rich-bid passive sell: `7859.0`, `36208.0`, `4128.0`, total `48195.0`.
- Experiment scripts are archived under `rounds/round_5/archive/best_moves_experiments/`.
- Full notes: [`research/round5/microchips_pca_thin_results.md`](../../../research/round5/microchips_pca_thin_results.md)
