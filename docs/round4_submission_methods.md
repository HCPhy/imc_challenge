# Round 4 Submission Methods

This note describes the methods currently used in the live round-4 submission bot:

- [submission_hydro_vev_combo.py](/Users/hanchenliu/Desktop/imc_challenge/rounds/round_4/submission_hydro_vev_combo.py)

The active stack has four sleeves:

1. `HYDROGEL_PACK`: rank-2 SVD signal + inventory-aware market making
2. `VELVETFRUIT_EXTRACT`: rank-1 SVD signal + tail-only market making
3. `VEV_4000`: rank-2 SVD signal + tick market making
4. `VEV_5200/5300/5400/5500`: vega-scaled relative-value option sleeve

## 1. Global Design

The bot mixes two kinds of edge:

- counterparty-conditioned alpha from round-4 trade identities
- relative-value / market-making edge from drift-light products and option mispricing

The high-level pattern is:

- use a directional signal sleeve when Mark flow is predictive
- reserve inventory for that sleeve so weak fills do not crowd out strong signals
- use market making or relative-value execution on the residual book

The current implementation is fully self-contained inside the submission file so it is safe to submit as a single bot.

## 2. Shared Ideas

### SVD(A) Mark signal

For products where Mark identity matters, we build a matrix

`A = Mark x (price_bin, side)`

using future markout statistics from research. After low-rank decomposition, the live bot keeps the leading reconstructed factors as per-Mark alpha tables by price bin.

At runtime, for each tape trade:

- look up the buyer alpha for that price bin
- look up the seller alpha for that price bin
- score the trade as

`score = alpha_buyer - alpha_seller`

Then aggregate over the tape at the current timestamp.

### Score-aware sizing

Signal sleeves do not trade every small edge at full size. They use:

- an entry threshold
- a `signal_per_lot` scale
- a power-law size map
- a hard max order size

This leaves room for rare stronger states instead of filling inventory with low-quality prints.

### Residual-cap inventory management

When a product has both a signal sleeve and a market-making sleeve:

- reserve a sub-budget for signal inventory
- let the market maker manage only the residual capacity

This keeps the maker from crowding out the alpha sleeve.

## 3. HYDROGEL_PACK

### Method

`HYDROGEL_PACK` is treated as a mostly driftless product with a strong Mark signal layered on top of market making.

The live sleeve uses:

- rank-2 SVD(A) signal from Mark/price-bin markouts
- score-aware sizing
- ERF-based inventory market making on the residual book

### Why this works

Research showed:

- strong low-rank trader structure
- robust short-horizon Mark predictability
- pure market making was already strong
- the signal helps best as a small additive sleeve, not as a replacement

### Live structure

- signal budget fraction: small fixed sub-book
- signal position tracked separately in `traderData`
- MM quotes around fair with inventory skew

## 4. VELVETFRUIT_EXTRACT

### Method

`VELVETFRUIT_EXTRACT` uses:

- rank-1 SVD(A) signal from Mark/price-bin markouts
- scaled signal sizing
- a tail-only MM layer

### Tail MM logic

The MM does not run as a full-time passive market maker. It activates mainly in tail states where price is far enough from fair to justify inventory capture in a drift-light base product.

### Why this works

Research suggested:

- strong counterparty structure
- signal quality improves when low-score trades are filtered
- MM still contributes in rare tail states, even after signal scaling

## 5. VEV_4000

### Method

`VEV_4000` is the final merged directional sleeve:

- rank-2 SVD(A) signal
- score-aware sizing
- residual-cap tick MM

The file-level standalone reference for this logic is:

- [vev4000_tick_mm_svd_ewm_anomaly_combined.py](/Users/hanchenliu/Desktop/imc_challenge/rounds/round_4/vev4000_tick_mm_svd_ewm_anomaly_combined.py)

### Final choice

We investigated three additions:

- pure Mark mirror
- EWM anomaly capture
- SVD signal

The best final result came from SVD + MM. The anomaly hook remains in the architecture conceptually, but in the tuned live setup its cap is zero, so it is effectively disabled.

### Runtime flow

1. Reserve signal inventory
2. Trade the SVD sleeve from tape flow
3. Let the tick MM use the residual inventory only

### MM fair

The `VEV_4000` maker fair is built from:

- intrinsic value against `VELVETFRUIT_EXTRACT`
- smoothed time value
- a small Black-Scholes drift adjustment

This is why `VEV_4000` remains partly an option-style maker, not just a pure tape follower.

## 6. VEV_5200 / 5300 / 5400 / 5500

### Method

These options are traded as a relative-value sleeve in vol space, not with raw price residual.

The core signal is

`e_t = (C_mkt - C_fair) / Vega_t`

This is used as an implied-vol residual proxy.

### Why this variable

Research found that for the `5k` strikes:

- raw price residuals are hard to compare across strikes
- dividing by vega normalizes the residual into a near-IV quantity
- this is much cleaner than using price residual directly

### Live implementation

The sleeve:

- fits fair values from the core strip
- calibrates per-strike center and scale
- converts `e_t` into a normalized `z`-score
- buys cheap or sells rich when `z` crosses tuned thresholds
- uses parcel-based position management and hold horizons

### Active strikes

Only these strikes are traded:

- `VEV_5200`
- `VEV_5300`
- `VEV_5400`
- `VEV_5500`

Other strikes were removed because they were either too sparse, too ITM/OTM-fragile, or too noisy.

## 7. Tenor Assumption

The live submission bot uses a single day-4 tenor assumption:

`ROUND4_SUBMISSION_TTE_DAYS = 4.0`

This is shared by:

- the `VEV_4000` BS drift helper
- the `VEV_5200/5300/5400/5500` option RV sleeve

This keeps the option-like parts of the bot internally consistent for live submission.

## 8. What Was Removed

The current submission intentionally excludes:

- `VEV_6000` / `VEV_6500` mirror sleeve
- `VEV_4500`
- standalone `VEV_4000` anomaly trading

Reasons:

- too sparse
- execution too thin
- or not additive once stronger sleeves were in place

## 9. Practical Summary

The final round-4 submission is built around two principles:

- use counterparty information aggressively where Mark behavior is stable
- express option edge in normalized vol/residual units rather than raw price

In plain language:

- `HYDRO` and `VELV` are mostly Mark-alpha products with maker support
- `VEV_4000` is a signal-driven ITM option/MM hybrid
- `VEV_5200-5500` are traded as normalized option relative-value opportunities

This is the current production method set behind the round-4 bot.
