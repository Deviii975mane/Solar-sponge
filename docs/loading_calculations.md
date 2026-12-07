# How the application calculates transformer and network loading

Reference code: `sim/grid_calcs.py` (every formula below), used by `sim/realtime.py` and the dashboard's
**Live operations** and **How it works** tabs. The v3 deck results use only DT kVA loading and the IEC thermal
model; voltage, phase currents and the 11 kV feeder current were added for operations and are approximations.

## 1. Two independent paths, every interval

**Top-down (measured).** The RDSS DT meter on the LT side reports, per phase φ ∈ {R, Y, B}, voltage Vφ,
current Iφ and power factor (or P and Q directly):

```
Sφ = Vφ · Iφ          Pφ = Sφ cos θφ          Qφ = Sφ sin θφ
S  = √( (ΣPφ)² + (ΣQφ)² )                                      DT apparent power, kVA
K  = S / S_rated                                                 loading, per unit (×100 = %)
I_N = | I_R∠(0°−θ_R) + I_Y∠(−120°−θ_Y) + I_B∠(+120°−θ_B) |      neutral current (phasor sum)
imbalance = (max Iφ − mean Iφ) / mean Iφ
headroom  = 0.9 · S_rated − S                                    kVA left before the 90% planning limit
```

**Bottom-up (modelled + telemetry).** The platform rebuilds the same DT from its load classes:

```
P_net = P_homes + P_shops/clinic + P_pumps + P_chargers − P_inverter-discharge − P_rooftop-PV
Q     = Σ_c P_c · tan(arccos PF_c)      PF: homes 0.92, shops 0.90, pumps 0.80, chargers 0.97, PV unity
```

Controlled pumps, chargers and inverters come from controller telemetry; the rest from the v3 load model (in the
pilot, from AMI interval data). `unexplained = P_meter − P_net` flags meter faults, theft or a box reporting ON
while its appliance is off.

Why PF matters: rooftop PV cuts P but not Q, so at midday a DT's PF can fall to ~0.75-0.8 (seen in the realtime
simulation) and its kVA loading is higher than kW alone suggests.

## 2. Voltage (approximate)

Transformer impedance from IS 1180-style values: Z = 4.0% (100 kVA), 4.5% (160/200 kVA), X/R = 2.
Tap set for ~433 V line-to-line at no load (1.04 p.u.). Per phase, on a per-phase base S_rated/3:

```
ΔVφ ≈ R_pu · Pφ/(S_rated/3) + X_pu · Qφ/(S_rated/3)        small-drop approximation
Vφ   = (1.04 − ΔVφ) · 239.6 V
V_tail ≈ V_DT − 0.06 · K · (cos θ + 0.5 sin θ)             lumped LT line to the farthest consumer
```

Alarms: tail-end voltage below 94% or DT voltage above 106% (reverse flow at midday).

## 3. Losses

```
P_loss = S_rated · (0.0025 + 0.016 · K²)     kW; 0.25% core loss always, 1.6% copper loss at rated load (as v3)
```

## 4. Thermal state and ageing — IEC 60076-7 (ONAN distribution transformer)

Difference-equation form, stepped every minute in the live view (every 15 min in v3, same constants):

```
dθo/dt  = [ Δθor · ((1 + R·K²)/(1 + R))^x − (θo − θa) ] / (k11 · τo)
dΔθh/dt = [ Hgr · K^y − Δθh ] / (k22 · τw)
θh      = θo + Δθh
V       = 2^((θh − 98)/6)                     relative ageing rate (1.0 = normal life at 98 °C)
```

Δθor 52 K · R 6 · x 0.8 · τo 180 min · Hgr 23 K · y 1.6 · τw 4 min · k11 1 · k22 2. Ambient θa = seasonal mean
± 5 °C daily swing. Check: at K = 1 and θa = 30 °C the steady state is θo = 82 °C, θh = 105 °C (unit test).
Alarms: θh > 110 °C warn, > 120 °C critical; K > 100% warn, > 120% critical.

## 5. Feeder (11 kV) loading

```
S_feeder = Σ S_DT + Σ P_loss / 0.92
I_11kV   = S_feeder / (√3 · 11 kV)              compared with 300 A (ACSR "Dog" class conductor)
```

## 6. Worked example (160 kVA DT, summer evening)

P = 150 kW, PF 0.92 → Q = 63.9 kvar; phases R/Y/B carry 38/33/29% of the load; ambient 36 °C.

| Quantity | Value |
|---|---|
| S | √(150² + 63.9²) = 163.0 kVA |
| K | 163.0 / 160 = 102% |
| Phase currents R / Y / B | 259 / 223 / 195 A (rated 223 A) |
| Neutral current | 55 A (imbalance 15%) |
| Voltage at DT / tail-end | 100.5% / 93.7% → tail-end alarm |
| Losses | 160 × (0.0025 + 0.016 × 1.02²) = 3.1 kW |
| Hot-spot after 10 h at this load | ~112 °C, ageing ×4.9 |

The **How it works** tab has a calculator that runs this exact function with your inputs.

## 7. How loading feeds the product

* **Stress list (D-1 17:00):** forecast net load per DT (load forecast − PV forecast) ÷ typical evening PF ÷ rating;
  DTs with forecast hours above 100% are flagged to the DISCOM.
* **Offer sizing:** the binomial device model (v3) sizes P50 / P90 kW per DT; loading tells the DISCOM where that kW
  relieves an overloaded transformer.
* **Live view:** minute-by-minute K, θh and voltage per DT, alarms every 15 minutes, verified flexibility from
  telemetry.
