# Solar Sponge v3 - modelling assumptions

All results in this repository are **modelled on a synthetic (representative) feeder, not field data**.
Every value below is a constant in `sim/solar_sponge_sim_v3.py` (or the named analysis script) and was
not changed when the repository was packaged.

## Feeder
| Item | Value | Where |
|---|---|---|
| Distribution transformers (DTs) | 12 per feeder, 100 / 160 / 200 kVA (p = 0.30 / 0.45 / 0.25) | `N_DT`, `make_feeder` |
| Homes | ~2,050 per feeder (lifeline, inverter and pump homes, scaled by DT size x U(0.85, 1.25)) | `make_feeder` |
| Other loads per DT | shops, a clinic, e-rickshaws, rooftop PV | `make_feeder`, `dt_day` |
| Time step / horizon | 15 min (96 steps/day), 365 days, 5 random seeds | `STEPS`, `DAYS` |
| Power factor | 0.95 | `PF` |
| Seasons | summer / monsoon / winter / shoulder; ambient 36 / 30 / 18 / 27 °C | `season`, `AMBIENT` |
| Shortfall-event probability | 30 / 20 / 6 / 12% by season, + 0.25 x (1 - clear-sky index) | `EVENT_P` |
| DISCOM request on an event | U(10%, 30%) of the counterfactual feeder load in the window | `draw_feeder_day` |

## Programme
| Item | Value |
|---|---|
| Shortfall window | 18:30-21:30 (evening metrics 18:00-22:00) |
| Enrolment of eligible devices | 60%, fixed per DT per seed |
| Daily availability of an enrolled device | 87% (10% owner override + 3% comms/device failure) |
| Already shifted by Time-of-Day tariff | 25% of pumps and e-rickshaws (not eligible) |
| Day-ahead forecast error | 8% daily (SD), 4% per step (SD) - used for battery dispatch |
| Lifeline (essential) load | 0.30 kW per home, never curtailed |
| Inverter support on event days | up to 0.30 kW per enrolled inverter home; recharged 10:00-14:00 at 80% efficiency |
| Behavioural DR (B1) | trims 30% x 30% of non-essential lifeline-home load; responds on 85% of events |
| Battery (SS3) | 25 kWh on the 3 most stressed DTs, 0.5C, 20-100% SoC, 95% one-way efficiency |

## Scenarios
| Code | Description |
|---|---|
| B0 | Today: no ToD shift, no DR |
| B1 | Existing tools: ToD tariff + behavioural demand response (the comparison baseline) |
| SS1 | Solar Sponge core: controllers on pumps + e-rickshaw chargers, moved to solar hours |
| SS2 | SS1 + inverter extension on shortfall days |
| SS3 | SS2 + 25 kWh battery on the 3 most stressed DTs |

## Transformer ageing
IEC 60076-7 style thermal model: top-oil rise 52 K at rated load, ratio of load to no-load losses 6,
oil exponent 0.8, oil time constant 180 min, hot-spot gradient 23 K with exponent 1.6, relative ageing
rate 2^((θh - 98)/6). Avoided ageing is valued at DT replacement value / (25 x 365) per equivalent day.

## Day-ahead offer (binomial model)
For each DT the platform offers, for the window average:
P50 = median and "P90 commitment" = 10th percentile of Binomial(enrolled devices, 87%) x expected kW per
active device (pump 0.125 kW, e-rickshaw 0.70 kW, inverter 0.30 kW window averages).

## Verification estimators
* Event response: same-DT baseline = mean of the previous 5 non-event days (meter only).
* Event response with control DTs: difference-in-differences of equipped vs un-equipped DTs' drops
  from their own baseline (`sim/v3_verify_events.py`, 6 of 12 DTs equipped).
* Daily shifting: difference-in-differences of evening kWh per home, equipped vs control DTs,
  60-day pre-period, 50% of DTs equipped.

## Energy and economics
| Item | Value |
|---|---|
| DT copper (load) loss | 1.6% of rating x K² (`v3_energy.py`) |
| Discount rate / life | 10% / 10 years (CRF 0.1627) |
| Price gap evening vs solar hours | ₹3 / 6 / 9 per kWh (base ₹6) |
| Controller | ₹2,500 or ₹4,500 per device |
| DT replacement value | ₹2.5 / 4 / 6 lakh (base ₹4 lakh) |
| Lean case | no gateway, ₹150/device/yr comms, ₹10,000 platform, ₹10,000 O&M per DT/yr |
| Full case | ₹30,000 gateway, ₹600/device/yr comms, ₹25,000 platform, ₹30,000 O&M per DT/yr |
| Inverter battery wear (SS2) | ₹8 or ₹12 per kWh discharged |
| Owner credit (deck / dashboard) | ₹1 per kWh shifted (₹0-2 in the dashboard) |
