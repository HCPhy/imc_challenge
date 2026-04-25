# Archived Round 3 HYDRO Experiments

These files are retained for reference but are not the selected HYDRO submission path.

The selected no-recycle HYDRO path remains in `rounds/round_3`:

```text
hydro_erf_inventory_mm.py
```

That file is standalone except for the IMC-provided `datamodel` import; it does not depend on any archived helper module.

Full-round wrappers and non-HYDRO/voucher placeholders are archived here because they were early-stage experiments, not selected strategies.

The recycle variant was archived despite higher historical backtest PnL because follow-up EV checks suggested the high-frequency crossing edge is fragile and likely overfit.
