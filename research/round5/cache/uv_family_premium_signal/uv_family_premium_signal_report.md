# UV Family Premium Signal Test

## Signal

For each UV visor, compute a leave-one-out family premium:

```text
family_mid_i = average(mid_j for the other four UV visors)
premium_i = mid_i - family_mid_i
z_i = (premium_i - train_center_i) / train_scale_i
```

High positive `z_i` means that visor is rich versus the family, so the strategy sells it.
High negative `z_i` means that visor is cheap versus the family, so the strategy buys it.

Centers and scales are fit on days 2 and 3 only; day 4 is holdout validation.

## Train-Fit Constants

| Product | Center | Scale |
|---|---:|---:|
| UV_VISOR_YELLOW | 1042.080600 | 642.128523 |
| UV_VISOR_AMBER | -2301.123962 | 1135.480240 |
| UV_VISOR_ORANGE | -50.484306 | 487.482306 |
| UV_VISOR_RED | 543.648944 | 388.920433 |
| UV_VISOR_MAGENTA | 765.878725 | 649.315238 |

## Stateful Strategy Check

| Params | Train PnL | Validation PnL | Total PnL | Fills |
|---|---:|---:|---:|---:|
| train23_baseline | 46680.0 | 17770.0 | 64450.0 | 18 |
| train23_tuned | 68360.0 | 26760.0 | 95120.0 | 28 |

## Cross-Markout Sanity

The entry-event test crosses at the visible BBO when `|z|` exceeds the entry threshold,
then marks the trade against future mids. Positive mean means the rich/cheap direction
was right after paying the spread.

Tuned params, horizon 100:

| Split | Events | Mean Cross Markout | Positive Rate |
|---|---:|---:|---:|
| train | 2703 | 31.662 | 0.646 |
| validation | 17313 | 6.120 | 0.525 |

Generated files:

- `uv_family_premium_signal_strategy_summary.csv`
- `uv_family_premium_signal_entry_markouts.csv`
- `uv_family_premium_signal_z_distribution.csv`
- `uv_family_premium_signal_metadata.json`
