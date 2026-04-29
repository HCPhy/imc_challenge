# Backtester Guide

This folder contains the historical replay engine for the IMC trading bots in this repo.

The main file is [`backtester.py`](./backtester.py). It does four big jobs:

1. Load a bot module and instantiate `Trader`.
2. Read historical prices and trades CSVs.
3. Replay the market one timestamp at a time by building an IMC-style `TradingState`.
4. Simulate fills, positions, cash, and mark-to-market equity.

If you want a faster debugging loop, the quick smoke runner at [`../scripts/run_first_100_ticks.py`](../scripts/run_first_100_ticks.py) reuses the same core logic but stops after the first `N` timestamps.

## Mental Model

Think of the backtester as a loop over time:

1. Read all order book rows for timestamp `t`.
2. Build `TradingState` for timestamp `t`.
3. Call `trader.run(state)`.
4. Take the returned orders and match them against the visible book and same-timestamp tape trades.
5. Update cash, position, and `own_trades`.
6. Move to the next timestamp.

At the end, it writes a summary, fills log, and equity curve.

## Files In This Folder

- [`backtester.py`](./backtester.py): Main replay engine and CLI.
- [`plot_trades.py`](./plot_trades.py): Visualization helper that overlays fills on the historical price series.

## What The Bot Must Provide

The backtester imports the user bot dynamically from the path passed to `--bot`.

The bot file must define a `Trader` class. The backtester instantiates it once per dataset and repeatedly calls:

```python
trader.run(state)
```

For official IMC compatibility, `Trader.run()` should return exactly:

- `(orders, conversions, traderData)`

That is the interface your submission should target.

This repo's local `backtester.py` is currently permissive and can normalize shorter convenience forms for local experiments, but the quick smoke runner and CI checks intentionally fail if the bot does not return the full three-value tuple.

Internally, `backtester.py` normalizes the return value into:

```python
orders_by_symbol, conversions, trader_data
```

The `orders` object should be a dictionary keyed by product symbol, where each value is a list of IMC `Order` objects.

Submission bots are treated as standalone files. Hard-code `POSITION_LIMITS` inside the bot itself and avoid importing `position_limits`; the backtester and smoke checks compare the bot-declared limits against `schemas/position_limits.py`.

If a bot exposes numeric class attributes whose names look like `*TTE*_DAYS`,
the replay engine will automatically subclass `Trader` per dataset and override
those tenor fields from the dataset trading day parsed from the CSV filename,
using exactly:

`TTE_DAYS = 8 - trading_day`

For the VEV vouchers this means:

- `day_0 -> 8d`
- `day_1 -> 7d`
- `day_2 -> 6d`
- `day_3 -> 5d`

## Input Data

The backtester expects two CSV files per dataset:

- `prices_*.csv`
- `trades_*.csv`

Dataset discovery is handled by `find_round_datasets()` in [`backtester.py`](./backtester.py).

It searches under `data/rounds/ROUND_X/` or `data/rounds/ROUND_X/data/`, pairs each `prices_*` file with the matching `trades_*` file for the same day, and returns datasets ordered by round/day.

## Per-Tick Lifecycle

The core replay loop lives in `run_backtest_single_dataset()` in [`backtester.py`](./backtester.py).

For large parameter sweeps, `prepare_backtest_dataset()` lets you parse a
prices/trades pair once and reuse it across many bot variants. The same
`run_backtest_single_dataset()` entrypoint also accepts `collect_equity=False`
and `collect_fills=False` when you only need summary metrics.

For rounds with many products, you can replay only the products your bot needs:

```bash
python3 scripts/run_backtest.py \
  --bot rounds/round_5/bot.py \
  --round 5 \
  --products SNACKPACK_CHOCOLATE,SNACKPACK_VANILLA,SNACKPACK_PISTACHIO,SNACKPACK_STRAWBERRY,SNACKPACK_RASPBERRY
```

The Round 5 snackpack sweep uses this filtered replay path automatically.

## TradingState Fields

On every timestamp, the backtester constructs a `TradingState` and passes it to:

```python
trader.run(state)
```

These fields are the main interface between the replay engine and your bot.

- `traderData`
  A string that lets the bot carry memory from one tick to the next. Your bot returns it from `run()`, and the backtester feeds it back in on the next call. Most bots store JSON here.

- `timestamp`
  The current simulated market timestamp.

- `order_depths`
  The current order book snapshot by product. Each value is an `OrderDepth` with:
  `buy_orders`: `price -> positive volume`
  `sell_orders`: `price -> negative volume`

- `own_trades`
  Your bot's fills from the previous tick. In this backtester, fills are not shown immediately within the same call to `run()`. They appear one tick later.

- `market_trades`
  Historical tape trades at the current timestamp, grouped by product.

- `position`
  Your current inventory by product. Positive means long, negative means short.

- `observations`
  Extra round-specific market data. In the current repo, this is usually an empty dictionary because the round-0 style setup does not use special observations.

### 1. Read and sort the market data

The function reads both CSVs with `read_market_csv()`. It auto-detects comma vs semicolon separators and then sorts:

- prices by `timestamp, product`
- trades by `timestamp, symbol`

### 2. Initialize state

Before the first tick, the backtester starts with:

- zero positions
- zero cash
- empty `traderData`
- empty `own_trades`

`own_trades` is important: the bot does not see fills immediately within the same call. It only sees fills from the previous timestamp on the next tick.

### 3. Build the order book snapshot

For each product row at the current timestamp:

- `build_order_depth()` reconstructs a three-level IMC `OrderDepth`
- `get_mid_from_row()` computes the mark price used for equity

One IMC quirk is preserved here: sell-side volumes in `OrderDepth.sell_orders` are stored as negative numbers.

### 4. Build the `TradingState`

The bot receives a `TradingState` with:

- `traderData`
- `timestamp`
- `order_depths`
- `own_trades`
- `market_trades`
- `position`
- `observations`

This is the exact interface your bot trades against.

### 5. Call `Trader.run()`

The backtester calls the bot once per timestamp:

```python
run_output = trader.run(state)
```

For official IMC compatibility, the expected return shape is:

```python
orders_by_symbol, conversions, traderData
```

The full backtester still normalizes shorter local convenience forms, but the quick smoke runner and CI reject them so compatibility issues are caught early.

### 6. Match the orders

For each product, the backtester sends the returned orders into `execute_orders_for_symbol()`.

That function is the fill simulator.

## Matching Rules

`execute_orders_for_symbol()` uses a simple but useful fill model.

### Position-limit precheck

Before matching, it checks whether the full set of submitted buys or sells could breach the position limit:

- all buys filled at once must still keep position `<= limit`
- all sells filled at once must still keep position `>= -limit`

If that product-level precheck fails, the backtester rejects all orders for that symbol on that tick.

### Buy orders

For a buy order:

1. Match visible asks first, at book prices.
2. If quantity remains, match against same-timestamp market trades whose trade price is less than or equal to the submitted buy price.
3. Tape fills happen at the submitted order price, not the historical trade price.

### Sell orders

For a sell order:

1. Match visible bids first, at book prices.
2. If quantity remains, match against same-timestamp market trades whose trade price is greater than or equal to the submitted sell price.
3. Tape fills happen at the submitted order price.

### What this means in practice

- Crossing the visible book fills first.
- Residual quantity can still fill on the tape.
- This is intentionally simpler than a full exchange simulator.

## Cash, Position, And Fills

After fills are simulated:

- `positions[product]` is updated
- `cash[product]` is updated
- each fill is appended to `fill_rows`

The backtester also converts fills into IMC `Trade` objects and stores them in `own_trades_next_tick`, so the bot sees them one timestamp later.

## Equity Calculation

After each timestamp, the backtester computes per-product mark-to-market equity:

```text
equity_product = cash_product + position_product * mid_price
```

Then it sums those to get `total_equity`.

These rows become `equity_curve.csv`.

## Outputs

For a single run, the backtester writes:

- `summary.json`
- `fills.csv`
- `equity_curve.csv`

For multi-dataset runs, it also writes:

- `aggregate_summary.csv`
- `grand_summary.json`

These are created by `write_single_run_output()` and `run_many()`.

## CLI Usage

The main CLI entrypoint is in `main()` inside [`backtester.py`](./backtester.py).

Common examples:

```bash
python3 scripts/run_backtest.py --bot rounds/round_0/bot.py --round 0
python3 scripts/run_backtest.py --bot rounds/round_0/bot.py --prices data/rounds/ROUND_0/prices_round_0_day_-2.csv --trades data/rounds/ROUND_0/trades_round_0_day_-2.csv
```

Useful flags:

- `--bot`: path to the bot file
- `--round`: replay one or more specific rounds
- `--prices` and `--trades`: run a single explicit dataset pair
- `--out`: output directory
- `--limits`: override position limits, for example `EMERALDS=20,TOMATOES=20`

## Simplifying Assumptions

This backtester is intentionally lightweight. Some important assumptions:

- Orders first match visible same-timestamp order book levels.
- Remaining quantity may match same-timestamp market trades.
- `own_trades` only includes fills from the previous tick.
- PnL is marked using historical mid-price.
- Conversions are parsed but not simulated.
- Later-round special mechanics are not modeled here.

Those assumptions are also written into each dataset `summary.json`.

## Relationship To The First-Ticks Smoke Runner

The quick runner in [`./first_ticks.py`](./first_ticks.py) reuses the core pieces from this file:

- `read_market_csv()`
- `build_order_depth()`
- `get_mid_from_row()`
- `normalize_run_output()`
- `execute_orders_for_symbol()`
- `find_round_datasets()`

The difference is scope:

- the full backtester replays the entire dataset and writes result files
- the smoke runner replays only the first `N` timestamps and prints order activity for fast debugging / CI

## Suggested Reading Order

If you are new to this code, read it in this order:

1. `load_trader_class()`
2. `build_order_depth()` and `get_mid_from_row()`
3. `execute_orders_for_symbol()`
4. `run_backtest_single_dataset()`
5. `run_many()` and `main()`

That path matches the real control flow and makes the rest of the project much easier to follow.
