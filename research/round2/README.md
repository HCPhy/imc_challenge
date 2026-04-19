# Round 2 Research

This folder holds Round 2 helper scripts and analysis outputs.

## Market Access Synthesis

Run a Monte Carlo estimate of the value of winning extra market access:

```bash
python3 research/round2/market_access_synth.py \
  --bot rounds/round_2/bot_v0.py \
  --seeds 20 \
  --jobs 8
```

By default, the script pairs same-day observations from `ROUND_1` and `ROUND_2`
where both exist, builds a latent full-book proxy, randomly thins it to an 80%
view, and backtests both views.

For an assumption-heavy three-day experiment that maps `ROUND_1` day `-2` to
`ROUND_2` day `1`:

```bash
python3 research/round2/market_access_synth.py \
  --bot rounds/round_2/bot_v0.py \
  --day-pairs=-1:-1,0:0,-2:1 \
  --seeds 20 \
  --jobs 8
```

The script defaults to `--align-aux-prices=auto`, so custom pairs with different
day numbers use the aux book as a liquidity-shape sample shifted onto the main
day's mid-price path. This avoids directly mixing unrelated price regimes.

For a safer three-day Round 2-only estimate, treat each provided Round 2 file as
an 80% view and synthesize full/reduced variants from that:

```bash
python3 research/round2/market_access_synth.py \
  --bot rounds/round_2/bot_v0.py \
  --aux-round 2 \
  --main-round 2 \
  --seeds 100 \
  --jobs 8
```

To run a focused one-day experiment, keep the generated books, and plot the
access-value and synthetic book price/gap distributions:

```bash
python3 research/round2/run_day_minus2_synth_plots.py
```

This defaults to `--seeds 20 --jobs 10` and maps `ROUND_1` day `-1` to
`ROUND_2` day `-1`. To test the old day-minus-2 proxy, pass
`--aux-day -2 --main-day 1`. The main outputs are `access_value_distribution.png`,
`book_price_gap_distribution.png`, and `plot_summary.json` under
`research/round2/outputs/market_access_synth/<timestamp>/`.

Open `market_access_output_analysis.ipynb` to analyze the latest output run,
plot the generated price gaps, and convert the access-value distribution into
Market Access Fee bid levels.

Open `round2_manual_invest_expand.ipynb` to solve the manual Invest & Expand
challenge. It models Research/Scale deterministically, treats Speed as a
rank-percentile game against the field, and compares robust allocation choices.
