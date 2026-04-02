# IMC Prosperity Project

This repository contains trading bots and a backtesting framework for the IMC Prosperity challenge. The project uses an organized round-based structure, allowing you to easily manage data, bot scripts, and research analysis (Mathematica/upyter) separately for each round.

## Directory Structure

```text
imc_challenge/
├── backtester/               # The core backtester module
│   └── backtester.py         # Main execution script
│
├── data/                     # Centralized data, results, and logs
│   ├── logs/                 # Official online tester logs
│   ├── results/              # Auto-generated backtest results
│   │   └── 2026-03-21_13-20-33_bot/
│   │       ├── aggregate_summary.csv
│   │       ├── equity_curve.csv
│   │       ├── fills.csv
│   │       └── ...
│   └── rounds/               # Historical trading/pricing data
│       └── ROUND_0/
│           ├── prices_round_0_day_-1.csv
│           └── trades_round_0_day_-1.csv
│
└── rounds/                   # trading bots per round
    └── round_0/              # Example round folder
        └── bot.py            # The trading algorithms for this round
│
├── schemas/                  # Data models provided by IMC
│   └── datamodel.py          # Data classes (Order, TradingState, etc.)
│
└── research/                 # Notebooks and research analysis
    └── round0.ipynb          # EDA and return distribution analysis
```

## How to Set Up a New Round

1. **Create the Round Folder**:
   Create a new folder under `rounds/`, for example `rounds/round_1/` for your code.
2. **Add Your Data**:
   Create a directory `data/rounds/ROUND_1/` and place the provided `prices_*.csv` and `trades_*.csv` there.
3. **Add Your Bot**:
   Create or move your Python file (e.g., `bot.py`) into the `rounds/round_1/` directory.
4. **Do Your Research**:
   Any notebooks or Mathematica files used for analysis should be stored in `rounds/round_1/research/` (or a dedicated root `research/` folder) to keep the workspace clean.

## How to Run the Backtester

### The Automated Way (Run and Plot)

We provide a convenient shell script that automates running the backtester and uses `plot_trades.py` to automatically visualize your trades overlaid on asset prices.

```bash
./run_and_plot.sh rounds/round_0/bot.py
```

This script will:
1. Run the backtester and create a timestamped folder under `data/results/`.
2. Generate scatter plots of your BUY and SELL trades against the underlying market prices.
3. Automatically open these plots (on macOS) upon completion.

### Execute Manually

You can also run the backtester sequentially from the root directory (`imc_challenge/`).

Point the `--bot` flag to your bot file and pass the `--round` flag. The backtester will automatically find the CSV data located in that round's `data/` folder.

```bash
python backtester/backtester.py --bot rounds/round_0/bot.py --round 0
```

### Viewing Results

When execution finishes, the backtester will tell you where it saved the outputs.
It auto-generates a timestamped folder inside `data/results/`, such as `data/results/2026-03-21_13-58-00_bot/`.

Inside this uniquely numbered folder, you can inspect:

- **`aggregate_summary.csv`**: Gives a high-level view of how much profit was made over different days.
- **`equity_curve.csv`**: Check the exact position sizes and Mark-to-Market equity at every single timestamp.
- **`fills.csv`**: A list of all your executed trades.

## Quick Smoke Runs

The repository now includes a lightweight historical smoke runner at `run_first_100_ticks.py` and a matching GitHub Actions workflow at `.github/workflows/bot-smoke-ci.yml`.

The idea is simple:

1. Locally, you can click Run Python on `run_first_100_ticks.py`.
2. It automatically picks the latest `rounds/round_X/bot.py` by default.
3. It replays only the first 100 timestamps from the first matching dataset for that round and prints the submitted orders tick by tick.
4. In CI, the workflow runs the same style of check for every `rounds/round_X/bot.py`, across all datasets for that round, but still only for the first 100 timestamps.

Run the local version manually with:

```bash
python3 -m pip install -r requirements.txt
python3 run_first_100_ticks.py
python3 run_first_100_ticks.py --bot rounds/round_0/bot.py --all-datasets --report .ci/local_first_100_ticks.json
```

Run the CI-style check locally with:

```bash
python3 -m pip install -r requirements.txt
python3 ci/check_first_100_ticks.py --report .ci/first_100_ticks_report.json
```

These checks are meant to catch crashes, malformed orders, and obvious limit bugs quickly without waiting for a full backtest.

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
