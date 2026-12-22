# IMC Prosperity Project

This repository contains round-based trading bots, a local historical backtester, and lightweight smoke-test harnesses for catching bugs before submission.

## Global Competition Summary

This is the final local replay checkpoint after the competition ended. The PnL table uses `scripts/run_backtest.py` on the final bot for each round and sums the three released historical days for that round. These are algorithmic replay PnLs only; the local backtester does not charge the Round 2 market-access bid or model the manual challenges.

Round 2 submitted a `bid()` of `2,000`; if that bid was accepted, subtract `2,000` from the Round 2 row and from the overall total.

| Round | Final artifact | Replay days | Algorithmic replay PnL | Core method used |
| --- | --- | --- | ---: | --- |
| Round 1 | [`rounds/round_1/bot_v6.py`](rounds/round_1/bot_v6.py) | -2, -1, 0 | `294,042.5` | ASH anomaly market making plus PEP drift capture and recycling |
| Round 2 | [`rounds/round_2/bot_r2_v2.py`](rounds/round_2/bot_r2_v2.py) | -1, 0, 1 | `297,579.0` | Round 1 stack with more aggressive PEP recycle and a `2,000` market-access bid |
| Round 3 | [`rounds/round_3/hydro_velv_base_mm.py`](rounds/round_3/hydro_velv_base_mm.py) | 0, 1, 2 | `226,740.0` | HYDRO/VELV inventory market making and option-style voucher quoting |
| Round 4 | [`rounds/round_4/submission_hydro_vev_combo.py`](rounds/round_4/submission_hydro_vev_combo.py) | 1, 2, 3 | `276,606.5` | Counterparty SVD signals, residual-cap market making, and option relative value |
| Round 5 | [`rounds/round_5/submission_bot.py`](rounds/round_5/submission_bot.py) | 2, 3, 4 | `799,652.0` | 50-product portfolio stack with category-specific PCA/EWM/residual sleeves |
| **Total** |  |  | **`1,894,620.0`** | **`1,892,620.0` if the Round 2 access bid is charged** |

Representative figures generated from the same replay outputs:

![Final algorithmic backtest PnL by round](docs/figures/global_pnl_by_round.png)

![Per-day PnL used in the round totals](docs/figures/global_pnl_by_day.png)

![Stitched equity curves by round](docs/figures/global_equity_curves.png)

The figure source data is saved in [`docs/figures/global_round_backtest_summary.csv`](docs/figures/global_round_backtest_summary.csv).

## Thought Process and Methods

The main pattern across the competition was to separate structural edge from noisy microstructure. We promoted strategies only when the effect survived a holdout day or made economic sense after fill mechanics, and we cut back features that looked good only as tiny high-frequency backtest lifts.

| Round | Methods tried | Method used in final bot |
| --- | --- | --- |
| Round 1 | ASH pure market making, ASH anomaly capture, PEP buy-and-hold, PEP anomaly entry, PEP full-long recycling | ASH kept an EWM fair, crossed obvious mispricings, then quoted with inventory skew. PEP used the stable upward drift, built a full long, recycled small rich-bid slices, and flattened late. |
| Round 2 | Market-access simulations, PEP recycle-size sweeps, conservative vs aggressive recycle core, robust manual budget splits | Kept the same ASH logic, moved PEP to a larger recycle sleeve, and submitted a small `2,000` market-access bid. Manual call was `13 / 37 / 50` for Research / Scale / Speed. |
| Round 3 | HYDRO branch regimes, linear inventory targets, CDF/erf targets, small bid/ask directional signals, rolling-z overlays, recycle bands | Used price-location inventory as the real HYDRO edge. EWM stayed as an execution fair, while weak order-book signals and recycle overlays were rejected as fragile. |
| Round 4 | Mark mirror trades, SVD counterparty factors, VEV_4000 anomaly hooks, tick market making, vega-normalized option residuals | Used low-rank counterparty alpha where Mark flow was predictive, residual-cap MM to preserve alpha inventory, and normalized option relative-value on the voucher strip. |
| Round 5 | Per-category EWM residuals, PCA/common-factor guards, basket market making, lead-lag, family-premium signals, thin-spread passive variants | Combined the best independent category sleeves into one all-product submission: PCA/EWM residual traders for most families, basket MM for Snackpacks, lead-lag/premium overlays for Galaxy/UV, and pair logic for Microchips. |

Manual challenge work was tracked separately:

| Round | Manual / special mechanic | Decision |
| --- | --- | --- |
| Round 1 | Opening auctions | Bid `9,999 @ 30` on Dryland Flax and `19,999 @ 17` on Ember Mushroom for about `87,995` expected XIRECs. |
| Round 2 | Invest & Expand plus market-access bid | Submit `13%` Research, `37%` Scale, `50%` Speed; bid `2,000` for extra market access. |
| Round 4 | Aether option sheet | Buy the positive-EV option basket, short the overpriced knockout, and add a short AC hedge around the Monte Carlo optimum. |
| Round 5 | Ignith news trade | Use the 80% budget news ticket from [`docs/round5_manual.md`](docs/round5_manual.md), with an expected square-fee cost of `82,800`. |

## Directory Structure

```text
imc_challenge/
├── backtester/               # Reusable replay and smoke-testing logic
│   ├── backtester.py         # Historical replay engine
│   ├── first_ticks.py        # First-N-timestamps smoke harness
│   ├── plot_trades.py        # Visualization helper
│   └── README.md             # Backtester guide
├── scripts/                  # Human-friendly entrypoints
│   ├── run_backtest.py
│   ├── run_first_100_ticks.py
│   └── run_and_plot.sh
├── tests/                    # CI checks and committed fixtures
│   ├── fixtures/
│   ├── legacy/
│   └── smoke/
├── data/                     # Input market data and imported logs
│   ├── logs/
│   └── rounds/
│       └── ROUND_0/
├── outputs/                  # Generated backtest artifacts
│   └── backtests/
├── rounds/                   # Trading code per round
│   └── round_0/
│       ├── bot.py
│       └── example.py
├── research/                 # Notebooks and analysis
│   └── round1/               # Round 1 notebooks, sweep scripts, and generated outputs
├── schemas/                  # IMC data models
└── .github/workflows/        # GitHub Actions CI
```

## How to Set Up a New Round

1. Create a strategy folder under `rounds/`, for example `rounds/round_1/`.
2. Add the provided `prices_*.csv` and `trades_*.csv` files under `data/rounds/ROUND_1/`.
3. Add or update the official product limits in `schemas/position_limits.py`.
4. Put your bot code in `rounds/round_1/bot.py`, with a self-contained `POSITION_LIMITS` dict matching the shared schema.
5. Keep notebooks and exploratory analysis in `research/` or a round-specific research subfolder.

## Running the Backtester

### Automated Run + Plot

```bash
./scripts/run_and_plot.sh rounds/round_0/bot.py
```

This script:

1. Runs the historical backtester.
2. Writes a timestamped result folder under `outputs/backtests/`.
3. Generates buy/sell plots over the underlying price series.
4. Opens the plots on macOS when available.

### Manual Backtest

```bash
python3 scripts/run_backtest.py --bot rounds/round_0/bot.py --round 0
python3 scripts/run_backtest.py --bot rounds/round_5/bot.py --round 5
```

The backtester will automatically discover matching CSVs under `data/rounds/`.

### Output Files

Backtest runs are written to `outputs/backtests/<timestamp>_<bot_name>/`.

Useful files inside a run:

- `aggregate_summary.csv`: high-level summary across datasets
- `equity_curve.csv`: per-timestamp positions, cash, and mark-to-market equity
- `fills.csv`: executed fills
- `summary.json`: dataset-level metadata and notes

## Quick Smoke Runs

The repository includes a lightweight first-ticks runner at `scripts/run_first_100_ticks.py` and a matching GitHub Actions workflow at `.github/workflows/bot-smoke-ci.yml`.

The flow is:

1. Locally, open `scripts/run_first_100_ticks.py` and use Run Python, or call it from the terminal.
2. It picks the latest `rounds/round_X/bot.py` by default.
3. It replays only the first `N` timestamps from the first matching dataset and prints submitted orders.
4. In CI, the workflow first runs `rounds/round_0/example.py` against the committed regression fixture in `tests/fixtures/reference_example_first100.json`, then runs the same first-100-ticks check for every `rounds/round_X/bot.py`.

These smoke checks enforce the official IMC return shape:

```python
return orders, conversions, traderData
```

Run the local smoke runner with:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/run_first_100_ticks.py
python3 scripts/run_first_100_ticks.py --bot rounds/round_0/bot.py --all-datasets --report .ci/local_first_100_ticks.json
```

Run the CI-style check locally with:

```bash
python3 -m pip install -r requirements.txt
python3 tests/smoke/check_first_100_ticks.py --report .ci/first_100_ticks_report.json
```

These checks are meant to catch crashes, malformed orders, and obvious limit bugs quickly without waiting for a full backtest.

Submission bots should stay standalone. Hard-code `POSITION_LIMITS` inside each `rounds/round_X/bot.py`, and let the smoke checks compare those bot-declared limits against `schemas/position_limits.py`.

## Roadmap

### Research & Analysis

- [x] **Orderbook Imbalance:** Analyze imbalance vs. future returns.
- [ ] **Price Dynamics with Bid/Ask Gap**.
- [ ] **Inventory Dynamics:** Investigate orderbook inventory vs. resting order volume.
- [ ] **Pricing Signals:** Explore other signals like trade flow and inter-product correlations.

### Bot Development & Engineering

- [x] **Bot Prototype:** Develop initial trading algorithm (`bot.py`).
- [x] **Backtesting:** Build local testing harness and backtester.
- [x] **CI / CD:** Build out local testing harnesses and CI workflows.
- [x] **Visualization:** Implement visualizer for bot performance against historical data.
- [x] **LIMITS** added new check on the bot's position limits, CI and backtester now raise error if the limits do not match
- [ ] **Log Plot** parse and plot offical log data
- [ ] **Improve** the backtester so that it mimics the official tester's beheavior (do i really need to do this ????)

## License for individual contributions

[MIT + NO CLAUDE (MITNC-1.0)](LICENSE-HCPhy) applies only to contributions
solely owned by Hanchen Liu (HCPhy). Joint work, contributions by others,
competition materials and third-party components retain their existing terms.
