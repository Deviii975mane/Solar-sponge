# ☀️ Solar Sponge

**Move flexible village load (pumps, e-rickshaw chargers, home inverters) out of the evening peak and into solar hours, sold to the DISCOM as a verified, day-ahead flexibility offer per distribution transformer, so shortfall evenings end in trimmed load instead of blackouts.**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://solarspongesapp.streamlit.app/)

**Live dashboard (DISCOM Grid Saathi view): https://solarspongesapp.streamlit.app/**

Prototype for the **Schneider Electric Yuva Yodha Energy Tech Hackathon - Challenge 03: Grid Reliability & Renewable Intermittency**.

> ⚠️ **All results are modelled on a synthetic (representative) feeder, not field data.**
> They show what the design can do under the stated assumptions. They are not measured results.

![Dashboard overview](docs/dashboard_overview.png)

---

## 1. Problem

Indian distribution feeders now get a midday solar surplus and an evening peak (18:00-22:00) that DISCOMs often cannot buy power for. When supply falls short, the main tool is **rostering**: whole feeders are switched off for hours. Distribution transformers (DTs) run overloaded every evening, which ages them early. Existing tools (Time-of-Day tariffs, behavioural demand response) shift only a small part of the load, and the DISCOM cannot count on them a day ahead.

## 2. Solution

```
 Controller on each device  ->  DT-level aggregation  ->  DISCOM dispatch  ->  Verification
 (pump, e-rickshaw charger,      day-ahead offer per DT     on shortfall        controller telemetry per event
  home inverter; ~Rs 2,500)      P50 + P90 commitment       evenings            + seasonal difference-in-differences audit
```

* **Every day:** enrolled pumps run at midday (12:00-13:00) instead of 18:00-19:00, and enrolled e-rickshaw chargers charge at midday (12:00-14:00) plus late night (23:00-03:00) instead of on evening arrival.
* **Shortfall days:** enrolled home inverters also carry up to 300 W of their home's load in the 18:30-21:30 window, then recharge from midday solar the next day.
* **Day-ahead offer:** for each DT the platform offers a P50 and a conservative **P90 commitment** (kW), from a binomial availability model of the enrolled devices.
* **Three home tiers on a shortfall evening:** Tier 1 Lifeline (~300 W per home: lights, fans, phone) is **never cut**. Tier 2 is the flexible devices above. Tier 3: if the request still isn't met, smart-meter load limits trim discretionary load above Lifeline across all homes, instead of rostering whole feeders to zero.
* **Verification:** the DISCOM pays only for verified flexibility. It is settled per event from controller telemetry and audited each season with a difference-in-differences comparison against un-equipped control DTs.

## 3. How the model works

`sim/solar_sponge_sim_v3.py` simulates one representative peri-urban/rural feeder:

| | |
|---|---|
| Feeder | 12 DTs of 100 / 160 / 200 kVA, ~2,050 homes, plus shops, a clinic, irrigation pumps, e-rickshaws and rooftop PV |
| Resolution | 15-minute steps, 365 days x **5 random seeds** (5 synthetic years) |
| Scenarios | **B0** today · **B1** existing tools (ToD + behavioural DR; the baseline) · **SS1** Solar Sponge core (pumps + e-rickshaws) · **SS2** SS1 + inverter extension on shortfall days · **SS3** SS2 + 25 kWh battery on the 3 most stressed DTs |
| Shortfall events | Seasonal probability (more often in summer and on cloudy days). The DISCOM request is 10-30% of the evening load |
| Transformer health | IEC 60076-7 thermal model (top-oil + hot-spot), relative ageing rate, hours above 100% / 120% of rating |
| Day-ahead offer | Binomial model of enrolled devices x 87% availability: P50 = median, P90 commitment = 10th percentile. Hit rate checked against modelled delivery |
| Verification estimators | (a) same-DT 5-day meter baseline per event; (b) event-day DiD vs control DTs; (c) seasonal DiD of evening kWh/home with a 60-day pre-period |
| Economics | Per DT per year, incremental to B1: shifted kWh x price gap + avoided ageing, minus controller annuity, comms, platform, O&M (and inverter battery wear) |

Not modelled in v3: voltage, LT power flow and phase imbalance (see [limitations](docs/limitations.md)); the
realtime layer below adds approximate voltage and phase currents for operations.
Full parameter list: [docs/assumptions.md](docs/assumptions.md).

### 3a. Realtime operations, forecasting on measured data, and how it works

| Added | What it does | Code / docs |
|---|---|---|
| **Realtime data simulator** | Replays a feeder-day at 1-minute resolution: every controller is simulated individually and sends real binary frames (24-byte telemetry, 35-byte signed schedule) over a lossy LoRa link; every DT meter reports P, Q, V, I per phase; the platform computes loading, voltage, neutral current, losses and IEC 60076-7 hot-spot temperature each minute and raises alarms. Dashboard tab **Live operations** runs it on a clock; `python sim/realtime.py` streams it as JSON lines (optionally to MQTT). | `sim/realtime.py`, `sim/telemetry.py`, `sim/grid_calcs.py` |
| **Solar forecasting on measured data** | Day-ahead and 1-hour-ahead irradiance and PV forecasts trained and tested on 15-min measured irradiance and inverter output from two Indian PV plants. Day-ahead PV nRMSE 15.0% vs 20.1% for persistence (+25% skill). | `sim/forecasting.py`, [docs/forecasting.md](docs/forecasting.md) |
| **Load forecasting on measured data** | Day-ahead (issued 16:00 D-1) P10/P50/P90 hourly load, trained 2017-2025 on Karnataka's measured grid load (KPTCL), tested on Jan-Aug 2026: MAPE 3.9% vs 7.0% for same-hour-last-week. | `sim/forecasting.py`, [docs/forecasting.md](docs/forecasting.md) |
| **Controller ↔ platform communication** | Radio, gateway, network server, MQTT, DERMS (OpenADR 2.0b / IEEE 2030.5) and MDMS paths; daily message cycle; frame layouts; LoRa air-time; security; verification from telemetry. | [docs/communication.md](docs/communication.md), tab **How it works** |
| **Loading calculations** | Top-down (DT meter) and bottom-up (load classes + telemetry) kVA loading, phase currents, neutral current, voltage, losses, IEC thermal model, 11 kV feeder current, with a worked example and an in-app calculator. | [docs/loading_calculations.md](docs/loading_calculations.md), tab **How it works** |

Measured data and licences: [docs/data_sources.md](docs/data_sources.md). The feeder itself is still synthetic.

## 4. How to run

```bash
pip install -r requirements.txt
```

```bash
python run_all.py
```

`run_all.py` runs the five v3 scripts in order (`solar_sponge_sim_v3.py`, `v3_analysis.py`, `v3_verify_events.py`, `v3_extras.py`, `v3_energy.py`), then `forecasting.py`, and writes every output into `results/`. It takes about 3-4 minutes on a laptop. It then builds the average-day profiles, checks the headline numbers (`results/reproduction_check.txt`) and draws the plots (`results/plots/`). To redo only the checks and plots from the existing results:

```bash
python run_all.py --skip-sim
```

Dashboard ("DISCOM Grid Saathi view"), live at https://solarspongesapp.streamlit.app/, or locally:

```bash
streamlit run dashboard/app.py
```

Realtime stream in a terminal (simulated minutes per second; add `--pv measured` for measured PV, `--mqtt host` to publish):

```bash
python sim/realtime.py --seed 0 --day 67 --start 17:00 --speed 60
```

Forecasts only (about 15 s; writes `results/forecast_*`):

```bash
python sim/forecasting.py
```

Tests:

```bash
pytest -q
```

The model code in `sim/` is the code behind the submitted deck. Only the packaging changed: the scripts run with `results/` as their working directory.

## 5. Results (modelled, 5 seeds x 365 days)

| Metric | B1 existing tools | SS1 core | SS2 + inverters |
|---|---:|---:|---:|
| Share of DISCOM request met on shortfall evenings | 17.2% | 28.2% | **49.0%** |
| Hours above 120% DT rating (vs B1) | - | **-22.8%** | -22.8% |
| DT insulation ageing (vs B1) | - | **-30.0%** | -30.0% |
| Forced curtailment (vs B1) | - | - | **-38.4%** |
| Share of discretionary household load kept in shortfall windows (Lifeline 300 W always kept) | 69.4% | 73.1% | **80.1%** |
| Evening energy 18-22h, kWh/DT/day | 610.6 | 595.9 | 591.5 |
| Solar-hours energy 10-14h, kWh/DT/day | 140.2 | 152.6 | 158.2 |
| Evening energy shifted, kWh/yr/DT | - | 5,355 | 6,991 |
| Day-ahead P90 commitment hit rate | - | 81.5% | 92.7% |
| Net value, Rs/DT/yr (lean case, Rs 6/kWh gap, Rs 2,500 controller, DT value Rs 4 lakh) | - | **+20,231** | +3,385 (wear Rs 8/kWh) |

SS3 (battery on 3 DTs) reaches 54.2%. Request share across seeds (min-max): B1 16.7-18.1%, SS1 26.2-29.5%, SS2 45.7-51.3%.

**Demo shortfall evening** (seed 0, day 67, summer): the DISCOM asks for **386.6 kW**. Existing tools give 68 kW and Solar Sponge 103 kW. The remaining **215.3 kW** comes from Tier 3 load limits, with Lifeline kept in every home. Feeder peak: **1,914 kW (B1) -> 1,826 kW (SS2)**.

Every number above is checked automatically against the regenerated outputs: see [`results/reproduction_check.txt`](results/reproduction_check.txt).

| | |
|---|---|
| ![Average day](results/plots/01_average_day_dt_load.png) | ![Demo evening](results/plots/02_demo_evening_feeder.png) |
| ![Shortfall split](results/plots/03_shortfall_day_split.png) | ![Request share](results/plots/04_request_share_by_scenario.png) |
| ![Robustness](results/plots/05_robustness.png) | ![Discretionary load kept](results/plots/06_discretionary_load_kept.png) |
| ![Offer calibration](results/plots/07_offer_calibration.png) | ![Economics waterfall](results/plots/08_economics_waterfall.png) |

![Net value heatmap](results/plots/09_net_value_heatmap.png)

## 6. Key assumptions

| Assumption | Value |
|---|---|
| Enrolment of eligible devices | 60% |
| Daily availability of an enrolled device | 87% (10% owner override, 3% comms/device failure) |
| Pumps / e-rickshaws already shifted by ToD tariff | 25% |
| Day-ahead forecast error | 8% |
| Shortfall window | 18:30-21:30 |
| Lifeline load per home | 0.30 kW, never curtailed |
| DT copper loss | 1.6% of rating at full load |
| Discount rate / horizon | 10% / 10 years |

Robustness: request share for SS2 is 38.0% at 40% enrolment and 59.6% at 80%; 45.4% at 77% availability and 51.9% at 95%. All values are in [docs/assumptions.md](docs/assumptions.md).

## 7. Honest limitations

* **Synthetic data.** The feeder, households and events are generated. No field data yet.
* **No voltage or LT power flow.** The model works at DT kW/kVA level only.
* **Meter-only event verification is too noisy.** A same-DT baseline has ~146% error per DT-event (~76% per feeder event). That is why settlement uses **controller telemetry**, and the seasonal DiD only audits the shift (error -2% to -40% per seed).
* **Inverter extension economics are marginal** (+Rs 3,385/DT/yr in the base case, negative at a Rs 3 gap or a Rs 4,500 controller). Hence a **gated pilot**, not a default roll-out.
* **Enrolment and owner overrides are unproven.** 60% / 87% are assumptions to test in Phase 1.

More: [docs/limitations.md](docs/limitations.md).

## 8. Integration path (designed, not implemented)

* **Schneider EcoStruxure DERMS / ADMS:** the day-ahead DT offers (P50 / P90 commitment) appear as aggregated flexible resources per DT. Dispatch uses **OpenADR 2.0b** (VEN per aggregator) or **IEEE 2030.5** to the device controllers.
* **RDSS smart meters (AMI / MDMS):** smart-meter data feeds the seasonal DiD audit and enforces Tier 3 load limits above Lifeline.
* **Settlement:** verified kW per DT per event from controller telemetry, reconciled with MDMS data.

## 9. Roadmap

| Phase | Scope |
|---|---|
| **Phase 0** (now) | Simulation, day-ahead offer and verification design, dashboard (this repo) |
| **Phase 1** | Pilot on 1 feeder: controllers on pumps and e-rickshaw chargers on ~6 DTs, the other DTs as controls. Measure enrolment, overrides and P90 hit rate |
| **Phase 2** | Gated inverter extension on shortfall days; telemetry settlement; DERMS / OpenADR integration with the DISCOM |
| **Phase 3** | Scale across feeders under RDSS; batteries only on the most stressed DTs where the economics hold |

## 10. Repository layout

```
README.md, requirements.txt, run_all.py
sim/          the v3 model and analysis scripts (logic unchanged)
              + realtime.py, telemetry.py, grid_calcs.py (realtime layer), forecasting.py (measured data)
data/         measured PV-plant and Karnataka load data used by forecasting.py
scripts/      check_reproduction.py, avg_day_profiles.py, make_plots.py
results/      all outputs (json, csv, txt) + plots/; original_outputs/ = the files behind the submitted deck
dashboard/    app.py (Streamlit, "DISCOM Grid Saathi view"), live_tabs.py (Live operations, Forecasting, How it works)
docs/         assumptions.md, limitations.md, communication.md, loading_calculations.md, forecasting.md, data_sources.md
tests/        test_sanity.py, test_realtime_forecast.py (pytest)
```

## Contact

**Devi Mane** - devimane975@gmail.com
