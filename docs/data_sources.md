# Measured data used by the forecasting module

| File | What | Source | Licence / terms |
|---|---|---|---|
| `data/solar/india_pv_plants_15min.csv` | Two Indian PV plants, 15-min: plant irradiance (kW/m², stored as `ghi_kw_m2`), ambient and module temperature, summed inverter AC/DC output and number of inverters reporting. 15 May - 17 Jun 2020. | "Solar Power Generation Data", A. Kannal, Kaggle (kaggle.com/datasets/anikannal/solar-power-generation-data); copy taken from the GitHub mirror github.com/AmjadAzward/Solar-Power-Prediction-Using-Machine-Learning | Check the Kaggle page's licence before redistributing; credit the author |
| `data/load/kptcl_karnataka_hourly.csv` | Karnataka grid load (MW) and frequency (Hz), hourly, 2016 - 20 Aug 2026 | KPTCL daily load-curve reports, normalised by github.com/Vonter/kptcl-load-curve | Open Database License (ODbL) 1.0: attribute, share alike; some contents © KPTCL |

Processing (`sim/forecasting.py`): solar inverter rows are summed per timestamp onto a complete 15-min grid; load
rows are de-duplicated, put on an hourly grid, reporting spikes removed, short gaps filled.

Everything else in this repository (the feeder, households, devices, events) remains synthetic.
