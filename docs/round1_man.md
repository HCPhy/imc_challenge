## Manual trading challenge: “An Intarian Welcome”

The Intarian people are kicking off your visit to Intara with two opening auctions for ***Dryland Flax*** (`DRYLAND_FLAX`) and ***Ember Mushrooms*** (`EMBER_MUSHROOM`).

You will submit your orders last. No other bids/asks will arrive and no volumes will change after you place your order.

### **Auction rules**

You have to submit a single limit order (price, quantity). When the auction ends, the exchange selects a single clearing price that:

1. maximizes total traded volume, then
2. breaks ties by choosing the higher price.

All bids with price ≥ clearing price and asks with price ≤ clearing price execute at the clearing price. Allocation is price priority, then time priority. Since you are last to submit, you are last in line at any price level you join.

### Guaranteed buyback after the auction

You will not trade these products in continuous trading. Instead, right after the auction the Merchant Guild will buy any inventory you trade at a fixed price:

- `DRYLAND_FLAX`: 30 per unit (no fees)
- `EMBER_MUSHROOM`: 20 per unit (fee: 0.10 per unit traded)

### Submit your orders

Choose a bid price and quantity for each product to maximize your profit. Enter your orders directly in the Manual Challenge Overview window and click the “Submit” button. You can re-submit new orders until the end of the trading round. When the round ends, the last submitted orders will be executed.

DRYLAND FLAX ORDER BOOK
This order book shows a stale state of bids and asks for Dryland Flax. Use this to determine your own strategy and order input. Any Dryland Flax you acquire will be sold directly after the auction closes for 30 XIRECs per piece.


BID 
Volume Price
30k  30
5k   29
12k 28
28k 27


ASK 
Price Volume
28 40k
31 20k
32 20k
33 30k

EMBER MUSHROOM ORDER BOOK
This order book shows a stale state of bids and asks for Ember Mushroom. Use this to determine your own strategy and order input. Trading fees per volume apply: 0.05 XIRECs for buying and 0.05 XIRECs for selling. Any Ember Mushroom you acquire will be sold directly after the auction closes for 20 XIRECs per piece.


BID
Volume Price
43k 20
17k 19
6k 18
5k 17
10k 16
5k 15
10k 14
7k 13

ASK
Price Volume
12 20k
13 25k
14 35k
15 6k
16 5k
17 0
18 10k
19 12k

---

## Strategy

### Key mechanic: volume-tie manipulation + clearing price targeting

Baseline clearing (without your order):
- DRYLAND_FLAX: CP = 28, volume = 40k — you get **0** (47k existing bids exceed 40k supply; you're last in time)
- EMBER_MUSHROOM: CP = 15, volume = 86k — you get **0** (demand exactly equals supply; you're last in time)

Bid at a price above the natural CP with just enough quantity to either (a) create a volume tie at a better price, or (b) leave the CP one level lower than you'd expect by keeping volume just below the next tie threshold.

---

### DRYLAND_FLAX — bid 9,999 @ 30

| | Without my order | With 9,999 @ 30 | With 10,000 @ 30 |
|---|---|---|---|
| CP | 28 | **29** | 30 |
| My fill | 0 | 9,999 | 10,000 |
| Profit/unit | — | 30 − 29 = **1** | 0 |

**Why it works:** bidding < 10k at price 30 keeps max volume at 40k but ties CP=28 and CP=29 → tie-break picks 29. At CP=29 I have price priority (bid 30 > 29) over existing 5k@29 and get all 9,999 units from the 10k left after the existing 30k@30 fills.

At 10,000 units, vol@30 also reaches 40k → three-way tie → CP=30, profit = 0.

**Order: 9,999 units @ price 30 → profit = 9,999 XIRECs**

---

### EMBER_MUSHROOM — bid 19,999 @ 17 (any price 17–20 works equally)

| Strategy | Qty @ Price | CP | Fill | Profit |
|---|---|---|---|---|
| Naive join@15 | any @ 15 | 15 | 0 | 0 |
| Push to CP=17 | 20,000 @ 17 | 17 | 20,000 | 58,000 |
| Push to CP=18 | 40,000 @ 20 | 18 | 40,000 | 76,000 |
| **Optimal** | **19,999 @ 17–20** | **16** | **19,999** | **77,996** |

**Why it works:** at Q=19,999, vol@16 = 91k and vol@17 = 90,999 — just 1 unit short of a tie — so **CP=16** (3.9 profit/unit). At Q=20,000, vol@17 hits 91k = vol@16, tie-break picks 17, and profit collapses to 2.9/unit.

Any bid price from **17 to 20** gives identical results: you need price > 16 for priority over the existing 10k@16, but going higher than 20 risks overpaying above buyback. The fill trace below uses bid@17 as the minimum safe choice:

Fill trace at CP=16, supply=91k:
```
existing 43k@20 → 48k left
existing 17k@19 → 31k left
existing  6k@18 → 25k left
existing  5k@17 → 20k left   ← existing same-price bids come first
me     19,999@17 →     1 left
existing 10k@16 →     0 left
```

**Order: 19,999 units @ price 17 → profit = 77,996 XIRECs**

---

### Total expected profit: ~87,995 XIRECs

Analysis notebook: [`research/round1/round1_manual.ipynb`](../research/round1/round1_manual.ipynb)




