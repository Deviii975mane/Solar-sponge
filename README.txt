Solar Sponge - feeder simulation (Challenge 03)

Run order (Python 3, numpy, pandas, scipy):
  1. python solar_sponge_sim_v3.py   -> runs all scenarios, writes v3_runs.csv etc.
  2. python v3_analysis.py           -> headline results and economics (v3_summary.json, v3_economics.csv)
  3. python v3_verify_events.py      -> verification against control transformers
  4. python v3_extras.py             -> Lifeline outcome and robustness runs
  5. python v3_energy.py             -> average-day before/after energy (v3_energy.json)

Model: 12 distribution transformers (100-200 kVA), about 2,050 homes, 15-minute steps, 5 synthetic years.
Baseline: today's tools (ToD tariff + behavioural demand response).
Key assumptions: 60% enrolment, 87% availability, 25% of pumps/e-rickshaws already shifted by ToD,
8% day-ahead forecast error, evening window 18:30-21:30, transformer heating per IEC 60076-7,
economics at 10% discount rate over 10 years. All results are modelled, not field data.
