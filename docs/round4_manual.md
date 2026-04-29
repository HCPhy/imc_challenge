# Round 4 Manual Challenge

Reference script:

- [research/round4/round4_manual_aether.py](/Users/hanchenliu/Desktop/imc_challenge/research/round4/round4_manual_aether.py)

## CLI Usage

Recommended portfolio:

```bash
python3 research/round4/round4_manual_aether.py \
  --use-recommended \
  --threads 8 \
  --portfolio-paths 2000000 \
  --fair-paths 600000
```

Custom portfolio:

```bash
python3 research/round4/round4_manual_aether.py \
  --portfolio-spec 'AC_50_P=2,AC_50_C=3,AC_35_P=-50,AC_45_P=50,AC_50_P_2=2,AC_50_CO=-3,AC_40_BP=-50,AC_45_KO=14' \
  --threads 8 \
  --portfolio-paths 2000000 \
  --fair-paths 600000 \
  --label custom_ticket \
  --plot-path outputs/round4_manual/custom_ticket.png
```

Optional AC hedge search on top of the supplied option book:

```bash
python3 research/round4/round4_manual_aether.py \
  --portfolio-spec 'AC_50_P=2,AC_50_C=3,AC_35_P=-50,AC_45_P=50,AC_50_P_2=2,AC_50_CO=-3,AC_40_BP=-50,AC_45_KO=14' \
  --auto-hedge \
  --hedge-min -100 \
  --hedge-max 100
```

## Assumptions

- `AETHER_CRYSTAL` spot mid is `50.0`.
- Annualized vol is `251%`.
- Time grid is `4` steps per trading day and `252` trading days per year.
- Vanilla options are European.
- `AC_50_CO` chooses at day 14 and then expires as the in-the-money side at day 21.
- `AC_40_BP` pays `10` if `S_T < 40`, else `0`.
- `AC_45_KO` is a `45` strike put with a `35` knockout barrier monitored through expiry.
- Each contract has size `3000`.

## Live Sheet Recommendation

Pure expected-value view:

- Buy `50` `AC_50_P`
- Buy `50` `AC_50_C`
- Buy `50` `AC_35_P`
- Buy `50` `AC_40_P`
- Buy `50` `AC_45_P`
- Buy `50` `AC_60_C`
- Buy `50` `AC_50_P_2`
- Buy `50` `AC_50_C_2`
- Buy `50` `AC_50_CO`
- Buy `50` `AC_40_BP`
- Sell `500` `AC_45_KO`

Risk-reduced version:

- Keep the full option ticket above
- Add a short hedge of about `75-80` `AC`

Current Monte Carlo runs in the script usually land near `SELL 78 AC` as the best hedge on the quoted sheet.
