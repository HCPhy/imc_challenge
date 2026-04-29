# IMC Prosperity Project

This repository contains round-based trading bots, a local historical backtester, and lightweight smoke-test harnesses for catching bugs before submission.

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
