# Solar and load forecasting on measured data

Reference code: `sim/forecasting.py` → `results/forecast_solar_15min.csv`, `results/forecast_load_hourly.csv`,
`results/forecast_summary.json`. Dashboard: **Forecasting (measured data)** tab. Data sources:
[data_sources.md](data_sources.md).

Unlike the v3 feeder (synthetic), these models are trained and tested on real measurements. Test periods are
never used for training.

## 1. Solar

**Data.** Two Indian PV plants, 15-minute plant pyranometer irradiance, module and ambient temperature, and AC
output of 22 inverters each, 15 May - 17 Jun 2020. Output is used per inverter (inverters drop out of the log) and
normalised to plant capacity (p.u.). Plant 2 has several under-performing inverters, which shows in its weaker
irradiance-to-PV fit.

**Split.** First 14 days train, last 20 days test.

**Method.**
1. *Clear-sky envelope:* 95th percentile of measured irradiance per 15-min slot (location-free; plant coordinates are
   not published), smoothed.
2. *PV model:* `PV = a · G/1000 · (1 + γ (T_mod − 25))`, least squares on training days. Module temperature from a
   NOCT model (45 °C) when forecasting.
3. *Day-ahead (issued D-1 16:00):* clear-sky index for D = ½ · yesterday's mean + ½ · last 7 days' mean;
   irradiance = envelope × index → PV with the model. P10/P90 band from training residuals per time-of-day block,
   widened until it covers 80% of training points (split-conformal style).
4. *Intraday (1 h ahead):* ridge regression on the last hour's clear-sky index and yesterday's mean, trained on both
   plants' training days. (A boosted-tree model over-fitted the two training weeks.)

**Results (test days, daylight, % of capacity).**

| | Plant 1 | Plant 2 |
|---|---:|---:|
| PV model fit on training days, R² | 0.987 | 0.613 |
| PV model on measured irradiance, nRMSE | 3.5% | 13.6% |
| PV day-ahead, nRMSE | **15.0%** | **17.5%** |
| PV day-ahead persistence (yesterday), nRMSE | 20.1% | 23.1% |
| Skill vs persistence | **+25%** | **+24%** |
| Irradiance 1 h ahead, nRMSE | **16.4%** | **15.8%** |
| Irradiance 1 h smart persistence, nRMSE | 18.9% | 17.8% |
| Daily PV energy error (MAPE) | 11.7% | 13.1% |
| P10-P90 coverage (target 80%) | 70% | 53% |

The band is too narrow because it is calibrated on seven forecast days; with a season of DT history it is
recalibrated monthly. A production version adds NWP irradiance (e.g. IMD / ECMWF) as a feature, which typically
matters most on monsoon days — not available in this offline dataset.

**On the feeder.** Rooftop PV per DT = number of systems × 3 kWp × 0.9 (rooftop derate) × p.u. output. The Live
operations tab can replace the v3 model's PV with any of the 34 measured days, and uses the day-ahead PV forecast
for that day in the DT net-load forecast.

## 2. Load

**Data.** Karnataka state grid load, hourly, from KPTCL daily load-curve reports, 2016 - 20 Aug 2026 (after
removing reporting spikes > 35% from the 24-hour median and filling gaps ≤ 3 h).

**Split.** Train 2017-2025; test 1 Jan - 20 Aug 2026 (4,979 hours, unseen).

**Method.** The forecast for every hour of day D is issued at 16:00 on D-1, so it may use load up to 15:00 on D-1.
Features: hour, weekday, season (day-of-year sine/cosine), month, fixed holidays, D-1 mean 00-15 h, D-1 15:00,
same hour on D-1 (if already observed) / D-2 / D-7 / D-14, D-7 daily mean. Gradient-boosted trees
(`HistGradientBoostingRegressor`) predict load **relative to last week's mean** — Karnataka's demand rose ~18%
from 2025 to 2026 and trees cannot extrapolate a level they never saw. Absolute loss for P50, quantile loss for
P10 / P90.

**Results (test period).**

| Metric | Value |
|---|---:|
| Hourly MAPE, P50 | **3.9%** |
| Same hour last week (seasonal naive) | 7.0% |
| D-2 persistence | 6.4% |
| Evening 18-22 h MAPE | 3.7% |
| Daily peak MAPE | 3.4% |
| P10-P90 coverage (target 80%) | 73% |

## 3. From state level to each DT

The state series is the measured load available offline; DT loads are smaller and noisier. In the pilot (Phase 1)
the same pipeline is retrained on each DT meter's 15-minute history from RDSS AMI. Until then the dashboard shows
the method on the synthetic feeder: DT net-load forecast = load forecast (v3 forecast error) − measured-data PV
forecast → forecast peak loading and hours above 100% per DT (the stress list), compared with what the realtime
simulation then delivers.
