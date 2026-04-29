# Round 5 Portfolio Theory Bots

This directory keeps the portfolio-style round 5 experiments separate from the existing category files.

Training split:

- Train: `prices_round_5_day_2.csv`, `prices_round_5_day_3.csv`
- Validation: `prices_round_5_day_4.csv`

Theory:

- Each category is treated as a five-name portfolio.
- The main tradable structure is a slow category common factor plus residual dislocations.
- For most categories the bot uses product EWM mean reversion, but orders are gated by an online PCA residual guard so inventory does not drift too far away from the category-neutral residual portfolio.
- Snackpacks use a PC1 synthetic basket market-maker, because that family showed stronger basket structure than active residual taker trades.
- Galaxy Sounds remains intentionally zero-capital. Microchips and UV Visors now use thin-spread passive orders because the actual replay showed stable incremental PnL.

Standalone validation results from the category bots:

| Category | Day 2 | Day 3 | Train | Day 4 validation |
|---|---:|---:|---:|---:|
| GalaxySounds | 0.0 | 0.0 | 0.0 | 0.0 |
| SleepPods | 2066.0 | 23912.0 | 25978.0 | 41865.0 |
| Microchips | 7859.0 | 36208.0 | 44067.0 | 4128.0 |
| Pebbles | 56220.0 | 72290.0 | 128510.0 | 49838.0 |
| Robots | 26362.0 | 770.0 | 27132.0 | 15374.5 |
| UVVisors | 13676.0 | 6197.0 | 19873.0 | 2126.0 |
| InstantTranslators | 19494.0 | 20446.0 | 39940.0 | 24522.0 |
| ConstructionPanels | 26384.0 | 8771.5 | 35155.5 | 17910.0 |
| OxygenShakes | 18778.0 | 34959.0 | 53737.0 | 39137.0 |
| Snackpacks | 26119.0 | 16950.0 | 43069.0 | 17032.0 |

`AllPortfolios.py` combines all category bots and validates at `211932.5` on day 4.
