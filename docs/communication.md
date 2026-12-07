# How controllers communicate with the central platform

Reference code: `sim/telemetry.py` (frame formats, signing, airtime) and `sim/realtime.py` (a full day of
traffic). The dashboard's **How it works** tab shows the same content live, and **Live operations** shows real
frames as the network server receives them.

> Status: designed and simulated, not yet built in hardware. Phase 0 bench tests confirm the radio choice and costs.

## 1. Architecture

```
 Pump / charger / inverter box ──LoRa 865-867 MHz──► LoRaWAN gateway (DT pole or RDSS DCU) ──4G──► Network server (ChirpStack)
            │                                                                                          │
            └──────── or 4G / NB-IoT modem, MQTT over TLS, straight to the broker ────────────────────► MQTT broker
                                                                                                       │
 RDSS DT meter ──DLMS/COSEM──► DCU ──► AMI head-end / MDMS ──REST/CIM, 15 min──►  Solar Sponge platform
                                                                                  ingest → time-series store → loading engine
                                                                                  forecast + offer → scheduler → verification
                                                                                                       │
                                                       DISCOM ADMS / DERMS  ◄── OpenADR 2.0b VEN (or IEEE 2030.5) ──┘
```

| Layer | Choice | Why |
|---|---|---|
| Device radio | LoRa (SX1262-class) in 865-867 MHz; 4G Cat-1 / NB-IoT where a gateway is not worth it | Licence-exempt band in India; ~2-5 km reach in villages; ₹300-1,200 per radio |
| Gateway | One 8-channel LoRaWAN gateway per DT pole, or a LoRa card in the RDSS data-concentrator unit | 11 boxes per DT is far below gateway capacity; sharing the DCU saves a box |
| Backhaul | 4G from the gateway | Same SIM the DCU already uses, where available |
| Network server | ChirpStack (open source) with a join server | Handles OTAA joins, keys, dedupe, ADR |
| Broker | MQTT, TLS, one topic tree per feeder/DT: `solarsponge/<feeder>/<dt>/uplink`, `.../downlink` | LoRa and 4G boxes look identical to the platform |
| DT meter | RDSS DT meter → DCU → AMI head-end/MDMS → platform via REST/CIM every 15 min | Uses the DISCOM's existing data; no new meter |
| DISCOM link | OpenADR 2.0b (platform acts as VEN per aggregator) or IEEE 2030.5 to EcoStruxure DERMS/ADMS | Standard DR protocols DERMS already speak |

## 2. Daily message cycle

| When | Direction | Message |
|---|---|---|
| D-1 16:00 | platform | Forecast load and PV per DT (see `docs/forecasting.md`) |
| D-1 17:00 | platform → DERMS | Offer per DT: P50 and P90 commitment (OpenADR `EiOpt` / 2030.5 DER program), stress list |
| D-1 18:00 | DERMS → platform | Event request: window, kW per DT (`EiEvent`) |
| D-1 19:00 | platform → box | `SCHEDULE` downlink (35 B), box replies `ACK` (14 B); SMS/IVR to the household |
| D, all day | box → platform | `TELEMETRY` (24 B) every 15 min and on every relay change |
| D, every minute | DT meter → MDMS → platform | P, Q, V, I per phase → loading engine |
| D+1 | platform → DERMS | Verified kW per DT per event from telemetry (`EiReport`) |

The box runs the schedule from its own real-time clock, so the event happens even if the network is down that
evening. Safety rules on the box (tank low → run, charger "full by morning", low-voltage hold) and the owner's
override button always win. No valid schedule → no action; the relay is normally-closed, so the appliance runs as
it does today.

## 3. Frame formats (big-endian)

| Frame | Dir | Bytes | Fields |
|---|---|---:|---|
| `0x11 TELEMETRY` | up | 24 | type 1 · device_id 4 · unix time 4 · flags 1 · power W 2 · energy Wh 4 · voltage dV 2 · counter 2 · HMAC 4 |
| `0x12 HEARTBEAT` | up | 12 | type 1 · device_id 4 · time 4 · fw/health 1 · HMAC 2 |
| `0x13 ACK` | up | 14 | type 1 · device_id 4 · schedule seq 2 · status 1 · time 4 · HMAC 2 |
| `0x21 SCHEDULE` | down | 35 | type 1 · device_id 4 · day 2 · 96-slot run bitmap 12 · event 1 · window start/end slot 2 · max dkW 1 · stagger s 2 · seq 2 · HMAC 8 |

Flag bits (telemetry): relay_on, schedule_active, owner_override, tank_full, tank_low, low_voltage_hold,
offline_mode, event_day.

Example telemetry frame (device 10000234, pump ON, 750 W, 1,234 Wh, 231.4 V, counter 42):
`11 00 98 97 6a 6a 18 a5 00 01 02 ee 00 00 04 d2 09 0a 00 2a 30 fc 48 e3` — decode it with
`telemetry.decode_telemetry(bytes.fromhex(...))`.

## 4. Air-time and capacity

LoRa time-on-air (Semtech AN1200.13; BW 125 kHz, CR 4/5, +13 B LoRaWAN header):

| Frame | SF7 | SF9 | SF12 |
|---|---:|---:|---:|
| TELEMETRY 24 B | 82 ms | 267 ms | 1,974 ms |
| SCHEDULE 35 B | 98 ms | 308 ms | 2,302 ms |

One box at SF9 sends ~104 uplinks a day ≈ 28 s on air (0.03% duty cycle). Eleven boxes per DT ≈ 5 minutes of air
a day on one gateway, so collisions are rare; the realtime simulation still drops 2% of uplinks, and the platform
fills gaps from the next frame's cumulative energy counter (no energy is lost, only resolution).

## 5. Security

* LoRaWAN 1.0.4 OTAA: AES-128 network and application session keys per device.
* Application layer: every frame carries an HMAC-SHA256 tag with a per-device key derived in an HSM; schedules
  carry a sequence number, and a box rejects anything not newer than its last accepted schedule (no replay).
* Settlement counts only telemetry with a valid tag and a monotonic counter.
* 4G boxes: MQTT over TLS 1.3 with per-device client certificates.
* Production: keys in a secure element on each box; the demo uses HMAC with a derived key to show the mechanism.

## 6. Verification from telemetry

For each controlled device the platform knows its counterfactual (what it would have drawn without Solar Sponge:
pump 18:00-19:00, charger from evening arrival, inverter none). Verified flexibility per minute is

`verified = Σ (baseline_power − reported_power)` for pumps and chargers, `+ reported discharge` for inverters,

summed per DT and per event (`realtime.verified_kw`). The seasonal difference-in-differences audit against control
DTs (unchanged from v3) checks that the telemetry is honest.
