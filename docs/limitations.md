# Solar Sponge v3 - limitations

1. **Synthetic data.** The feeder, households, devices, weather and shortfall events are all generated.
   Nothing here is field data; results show what the design can do under stated assumptions. Only the
   forecasting module (`sim/forecasting.py`) uses measured data: PV-plant irradiance/output and state-level load.
2. **No voltage or LT power flow.** The model works on DT kW/kVA only. Voltage drop, phase imbalance and
   LT technical losses are not modelled (the 1.6% copper-loss figure in `v3_energy.py` is a DT-level estimate).
3. **Meter-only event verification is too noisy.** A same-DT 5-day baseline has ~146% mean absolute error
   per DT-event (~76% at feeder level), and an event-day DiD against control DTs is still ~76%. Settlement
   therefore uses controller telemetry per event; the seasonal DiD audit (errors -2% to -40% per seed)
   only checks that the shift is real over a season.
4. **Inverter extension economics are marginal.** SS2 is net +₹3,385/DT/yr at a ₹6 gap and ₹2,500 controller
   (wear ₹8/kWh) and negative at ₹3 or with a ₹4,500 controller. Hence a gated pilot, not a default roll-out.
5. **Enrolment and overrides are assumptions.** 60% enrolment and 87% daily availability are not yet
   measured; the robustness runs (40-80% enrolment, 77-95% availability) show the sensitivity.
6. **DISCOM integration is designed, not implemented.** OpenADR 2.0b / IEEE 2030.5 and EcoStruxure DERMS/ADMS
   and RDSS AMI/MDMS links are architecture only.
7. **Single feeder archetype.** One mixed peri-urban feeder type; other feeder mixes would change the numbers.
8. **Behaviour is simplified.** Pump and e-rickshaw shifting is all-or-nothing per active device; comfort,
   crop and livelihood constraints are represented only through the availability rate.
9. **Realtime layer is a replay, not a live system.** `sim/realtime.py` produces the data stream the platform
   would see (frames, meter readings) from the v3 model; voltage and phase currents use simple impedance and
   lumped-line approximations, not an LT power flow.
10. **Forecast data gaps.** Solar data covers only 34 days (pre-monsoon 2020), so P10-P90 bands are too narrow and
    monsoon behaviour is untested; load is state level, not DT level, until Phase 1 provides DT meter history.
