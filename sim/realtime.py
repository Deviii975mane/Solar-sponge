"""Solar Sponge - realtime data simulator (1-minute resolution).

Turns one feeder-day of the v3 model into the data stream the platform would actually see:

  * every controlled device (pump, e-rickshaw charger, inverter) is simulated individually,
    with its schedule, 0-15 min staggered restart, owner override or comms failure, and it
    sends real binary TELEMETRY frames (sim/telemetry.py) every 15 min and on relay changes,
    over a lossy LoRa link (2% packet loss, per-device RSSI/SNR);
  * the day-ahead SCHEDULE downlinks (D-1 19:00) and their ACKs open the message log;
  * every DT gets a 1-minute DT-meter reading (P, Q, per-phase V and I, PF) and the platform
    computes loading, voltage, neutral current, losses and IEC 60076-7 hot-spot temperature
    (sim/grid_calcs.py) and raises alarms;
  * rooftop PV can come from the v3 model or from MEASURED Indian PV-plant output
    (data/solar, scaled per kWp), with the day-ahead PV forecast from sim/forecasting.py.

The v3 model is used unchanged for the 15-min ground truth; this module only adds
1-minute detail, devices, telemetry and electrical calculations.
MODELLED (SYNTHETIC) FEEDER - NOT FIELD DATA, except the measured PV option.

CLI:
  python sim/realtime.py --seed 0 --day 67 --start 17:00 --speed 120      # stream JSON lines
  python sim/realtime.py --seed 0 --day 67 --csv out.csv                  # dump the whole day
  python sim/realtime.py ... --mqtt localhost                             # also publish (needs paho-mqtt)
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grid_calcs as G  # noqa: E402
import solar_sponge_sim_v3 as S  # noqa: E402
import telemetry as T  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MIN = 1440
tm = np.arange(MIN) / 60.0                         # hour of day for each minute
SS2 = S.SCEN["SS2 + inverter extension (shortfall days)"]
B1 = S.SCEN["B1 Existing tools (ToD + behavioural DR)"]
EPOCH_DAY0 = int(pd.Timestamp("2026-01-01", tz="Asia/Kolkata").timestamp())   # synthetic year starts 1 Jan
ROOF_KWP = 3.0
PUMP_KW, ERICK_KW = 0.75, 1.0


def mmask(h0, h1, offset_min=0):
    """Minute mask for [h0, h1) hours, shifted by offset minutes, wraps midnight."""
    t = (tm - offset_min / 60.0) % 24
    return ((t >= h0) & (t < h1)) if h0 < h1 else ((t >= h0) | (t < h1))


def up(x15, kind="linear"):
    """15-min series (value for each slot) -> 1-min series."""
    x15 = np.asarray(x15, float)
    if kind == "step":
        return np.repeat(x15, 15)
    xs = np.arange(96) * 15 + 7.5
    return np.interp(np.arange(MIN), xs, x15, period=MIN)


def measured_pv_pu(date_idx):
    """Per-unit output of measured Indian PV plant 1 for one of its 34 days, plus the day-ahead forecast."""
    f = ROOT / "results" / "forecast_solar_15min.csv"
    s = pd.read_csv(ROOT / "data" / "solar" / "india_pv_plants_15min.csv", parse_dates=["ts"])
    p = s[s.plant == 1].copy()
    p["pu"] = (p.ac_kw / p.n_inv)
    p["pu"] = (p.pu / p.pu.quantile(0.995)).clip(0, 1.05).interpolate(limit=4).fillna(0)
    days = sorted(p.ts.dt.normalize().unique())
    d = days[date_idx % len(days)]
    act = p[p.ts.dt.normalize() == d].pu.values[:96]
    fc = None
    if f.exists():
        ff = pd.read_csv(f, parse_dates=["ts", "date"])
        ff = ff[(ff.plant == 1) & (ff.date == d)]
        if len(ff) == 96:
            fc = ff.pv_da.values
    return act, fc, pd.Timestamp(d).date()


@dataclass
class Device:
    device_id: int
    dt: int
    kind: str                    # pump | erick_charger | inverter
    status: str                  # active | override | offline
    stagger_min: int
    rssi: float
    snr: float
    power_w: np.ndarray = field(repr=False, default=None)
    baseline_w: np.ndarray = field(repr=False, default=None)
    slots: list = field(repr=False, default=None)


@dataclass
class LiveDay:
    seed: int
    day: int
    fd: dict
    dts: list
    pv_label: str
    dt_ts: dict                  # per-DT DataFrame, 1-min
    feeder: pd.DataFrame
    devices: list
    messages: list
    alarm_log: list
    request_kw: float
    supply_kw: float


def _device_arrays(kind, status, stagger, fd, per_home_mid_1m):
    """Appliance power (W) under Solar Sponge, and its counterfactual (no Solar Sponge) baseline."""
    controlled = status == "active"
    if kind == "pump":
        base = PUMP_KW * (mmask(6, 7) | mmask(18, 19))
        run = PUMP_KW * (mmask(6, 7) | mmask(12, 13, stagger)) if controlled else base
    elif kind == "erick_charger":
        arrive = 18.5 + (stagger / 15.0) * 2.5                  # evening arrival 18:30-21:00
        base = 1.2 * mmask(arrive, (arrive + 5) % 24)
        run = ERICK_KW * (mmask(12, 14, stagger) | mmask(23, 3, stagger)) if controlled else base
    else:                                                       # inverter: battery carries home load
        base = np.zeros(MIN)
        run = np.zeros(MIN)
        if controlled and fd["event"]:
            win = mmask(18.5, 21.5)
            run = np.where(win, np.minimum(per_home_mid_1m, S.INV_SUPPORT_KW), 0.0)
    return run * 1000, base * 1000


def build_live_day(seed=0, day=67, pv_source="model", pv_day_idx=20):
    rng = np.random.default_rng(777 + seed * 1000 + day)
    dts = S.make_feeder(seed)
    fd = S.draw_feeder_day(seed, day)
    amb = S.AMBIENT[fd["season"]] + 5 * np.sin(2 * np.pi * (tm - 9) / 24)      # diurnal ambient
    pv_act, pv_fc, pv_date = (None, None, None)
    if pv_source == "measured":
        pv_act, pv_fc, pv_date = measured_pv_pu(pv_day_idx)
    devices, dt_ts, alarm_log = [], {}, []
    cf_win, b1_win = [], []
    for i, dt in enumerate(dts):
        c = S.dt_day(dt, fd, seed, day, i)
        if pv_act is not None:                                  # measured PV replaces model PV
            c["solar"] = dt["n_roof"] * ROOF_KWP * 0.9 * pv_act
        b1, cf, _ = S.build_net(dt, c, B1, False, fd)
        cf_win.append(cf[S.WINDOW].mean()); b1_win.append(b1[S.WINDOW].mean())
        n_homes_mid = dt["n_inv"] + dt["n_pump"]
        per_home_mid = up(c["mid"] / n_homes_mid)
        # ---- uncontrolled part of the DT (aggregate), at 1-min with AR(1) noise
        ar = np.zeros(MIN)
        e = rng.normal(0, 0.012, MIN)
        for t in range(1, MIN):
            ar[t] = 0.97 * ar[t - 1] + e[t]
        res = up(c["li"] + c["mid"]) * (1 + ar)
        if fd["event"] and B1["bdr"] and fd["bdr_ok"]:          # behavioural DR, as in v3
            gen = np.maximum(c["li"] / dt["n_li"] - S.ESSENTIAL_KW, 0) * dt["n_li"]
            res -= up(np.where(np.isin(np.arange(96), S.WINDOW), 0.09 * gen, 0), "step")
        shops = up(c["shops"] + c["clinic"]) * (1 + 0.5 * ar)
        pv = up(c["solar"]) * np.clip(1 + rng.normal(0, 0.03, MIN), 0.8, 1.2)
        # ---- devices: ToD-shifted pumps/chargers run at noon uncontrolled; enrolled ones get a box
        n_tod_p = round(S.TOD_SHIFT * dt["n_pump"]) if B1["tod"] else 0
        n_tod_e = round(S.TOD_SHIFT * dt["n_erick"]) if B1["tod"] else 0
        enr = {"pump": dt["enr_pump"], "erick_charger": dt["enr_erick"], "inverter": dt["enr_inv"]}
        act = {"pump": c["act_pump"], "erick_charger": c["act_erick"], "inverter": c["act_inv"]}
        dev_kw = {"pump": np.zeros(MIN), "erick_charger": np.zeros(MIN), "inverter": np.zeros(MIN)}
        for kind in ("pump", "erick_charger", "inverter"):
            statuses = ["active"] * act[kind]
            for _ in range(enr[kind] - act[kind]):              # 10% override : 3% comms failure
                statuses.append("override" if rng.random() < 10 / 13 else "offline")
            for k, stt in enumerate(statuses):
                did = 10_000_000 + seed * 100_000 + i * 1000 + {"pump": 0, "erick_charger": 300,
                                                                 "inverter": 600}[kind] + k
                stg = int(rng.integers(0, 15))
                pw, bw = _device_arrays(kind, stt, stg, fd, per_home_mid)
                slots = [bool(pw[s * 15: s * 15 + 15].max() > 0) for s in range(96)]
                devices.append(Device(did, i, kind, stt, stg, rssi=float(rng.uniform(-118, -92)),
                                      snr=float(rng.uniform(-8, 9)), power_w=pw, baseline_w=bw, slots=slots))
                dev_kw[kind] += pw / 1000 * (1 if kind != "inverter" else -1)
        # uncontrolled pumps / chargers (not enrolled, or ToD-shifted)
        unc_p = dt["n_pump"] - enr["pump"]
        unc_e = dt["n_erick"] - enr["erick_charger"]
        pumps_unc = PUMP_KW * (unc_p * mmask(6, 7) + n_tod_p * mmask(12, 13) + (unc_p - n_tod_p) * mmask(18, 19))
        erick_unc = (n_tod_e * ERICK_KW * (mmask(12, 14) | mmask(23, 3))
                     + up(c["erick"], "step") * (unc_e - n_tod_e) / max(dt["n_erick"], 1))
        pumps = pumps_unc + dev_kw["pump"]
        erick = erick_unc + dev_kw["erick_charger"]
        inv = dev_kw["inverter"]                                # negative = battery supplying homes
        p_net = res + inv + shops + pumps + erick - pv
        q = np.maximum(res + inv, 0) * np.tan(np.arccos(G.PF_RES)) + shops * np.tan(np.arccos(G.PF_SHOP)) \
            + pumps * np.tan(np.arccos(G.PF_PUMP)) + erick * np.tan(np.arccos(G.PF_ERICK))
        # DT meter (class 0.5S) measurement noise
        p_meas = p_net * (1 + rng.normal(0, 0.003, MIN))
        q_meas = q * (1 + rng.normal(0, 0.005, MIN))
        sh = np.array([1 / 3, 1 / 3, 1 / 3]) + rng.uniform(-0.06, 0.06, 3)
        sh = sh / sh.sum()
        e_ = G.dt_electrical(p_meas, q_meas, float(dt["kva"]), sh)
        # IEC 60076-7 thermal, warm-started by running the day twice
        th = G.ThermalIEC(amb[0], theta_o=amb[0] + 20)
        for _ in range(2):
            out = [th.step(kk, 1.0, aa) for kk, aa in zip(e_["k"], amb)]
        # day-ahead forecast of DT net load (load part: v3 forecast error; PV part: forecast module)
        load15 = (c["li"] + c["mid"] + c["shops"] + c["clinic"]) * (1 + fd["fc_err"] + c["fc_noise"])
        pv15_fc = (dt["n_roof"] * ROOF_KWP * 0.9 * pv_fc) if pv_fc is not None else c["solar"] * (1 + fd["fc_err"])
        dev15 = np.array([(pumps + erick + inv)[s * 15:(s + 1) * 15].mean() for s in range(96)])
        fc_net = up(load15 + dev15 - pv15_fc)
        df = pd.DataFrame(dict(minute=np.arange(MIN), hour=tm, p_kw=p_meas, q_kvar=q_meas, s_kva=e_["s_kva"],
                               k_pct=100 * e_["k"], pf=e_["pf"], v_dt_pu=e_["v_dt_pu"], v_tail_pu=e_["v_tail_pu"],
                               v_r=e_["v_ph"][0], v_y=e_["v_ph"][1], v_b=e_["v_ph"][2],
                               i_r=e_["i_ph"][0], i_y=e_["i_ph"][1], i_b=e_["i_ph"][2], i_n=e_["i_n"],
                               imbalance_pct=e_["imbalance_pct"], loss_kw=e_["loss_kw"],
                               headroom_kva=e_["headroom_kva"],
                               theta_o=[o["theta_o"] for o in out], theta_h=[o["theta_h"] for o in out],
                               ageing_rate=[o["ageing_rate"] for o in out], ambient=amb,
                               res_kw=res, shops_kw=shops, pumps_kw=pumps, erick_kw=erick, inv_kw=inv, pv_kw=pv,
                               bottom_up_kw=p_net, fc_net_kw=fc_net, b1_kw=up(b1)))
        dt_ts[i] = df
        # alarms, evaluated once per 15 minutes on the platform
        for m in range(0, MIN, 15):
            row = {kk: (vv[m] if isinstance(vv, np.ndarray) and vv.ndim == 1 else vv) for kk, vv in e_.items()}
            for lvl, txt in G.alarms(row, out[m]):
                alarm_log.append(dict(minute=m, dt=f"DT-{i + 1:02d}", level=lvl, text=txt))
    feeder = pd.DataFrame(dict(minute=np.arange(MIN), hour=tm))
    for col in ("p_kw", "q_kvar", "s_kva", "loss_kw", "pv_kw", "b1_kw", "fc_net_kw", "inv_kw"):
        feeder[col] = sum(dt_ts[i][col].values for i in dt_ts)
    feeder["i_11kv_a"] = (np.vstack([dt_ts[i].s_kva for i in dt_ts]).sum(0) + feeder.loss_kw / 0.92) / (np.sqrt(3) * 11)
    feeder["feeder_loading_pct"] = 100 * feeder.i_11kv_a / 300.0
    req = fd["req_frac"] * sum(cf_win) if fd["event"] else 0.0
    supply = sum(cf_win) - req if fd["event"] else float("nan")
    msgs = _messages(devices, dts, dt_ts, fd, day, rng)
    label = f"measured, Indian PV plant 1 ({pv_date})" if pv_source == "measured" else "v3 model"
    return LiveDay(seed, day, fd, dts, label, dt_ts, feeder, devices, msgs, alarm_log, req, supply)


def _messages(devices, dts, dt_ts, fd, day, rng):
    """Every frame on the air for the day: schedules (D-1 19:00), ACKs, telemetry, heartbeats."""
    msgs = []
    t0 = EPOCH_DAY0 + day * 86400
    win = (int(S.WINDOW[0]), int(S.WINDOW[-1]) + 1)
    for d in devices:
        if d.status == "offline":
            continue
        fr = T.encode_schedule(d.device_id, 20454 + day, d.slots, fd["event"], win[0], win[1],
                               {"pump": 0.75, "erick_charger": 1.0, "inverter": 0.3}[d.kind], d.stagger_min * 60,
                               seq=day)
        msgs.append(dict(minute=-300 + int(rng.integers(0, 30)), dir="DOWN", type="SCHEDULE", device=d.device_id,
                         dt=f"DT-{d.dt + 1:02d}", kind=d.kind, bytes=len(fr), hex=fr.hex(),
                         info=f"{sum(d.slots)} run slots, event={fd['event']}, stagger {d.stagger_min} min"))
        ack = T.encode_ack(d.device_id, day, 0, t0 - 4 * 3600)
        msgs.append(dict(minute=msgs[-1]["minute"] + 1, dir="UP", type="ACK", device=d.device_id,
                         dt=f"DT-{d.dt + 1:02d}", kind=d.kind, bytes=len(ack), hex=ack.hex(), info="schedule stored"))
        energy, fcnt, prev_on = 0.0, 0, None
        for m in range(MIN):
            energy += d.power_w[m] / 60.0
            on = d.power_w[m] > 0
            if m % 15 == 0 or on != prev_on:
                v = dt_ts[d.dt].v_tail_pu.values[m] * G.V_LN_NOM
                flags = T.pack_flags(relay_on=on, schedule_active=d.slots[m // 15],
                                     owner_override=d.status == "override", event_day=fd["event"],
                                     tank_full=(d.kind == "pump" and not on and 13 <= m / 60 < 18),
                                     low_voltage_hold=v < 0.85 * G.V_LN_NOM)
                fr = T.encode_telemetry(d.device_id, t0 + m * 60, flags, d.power_w[m], energy, v, fcnt)
                fcnt += 1
                if rng.random() > 0.02:                         # 2% of uplinks lost on air
                    msgs.append(dict(minute=m, dir="UP", type="TELEMETRY", device=d.device_id,
                                     dt=f"DT-{d.dt + 1:02d}", kind=d.kind, bytes=len(fr), hex=fr.hex(),
                                     info=f"{'ON ' if on else 'OFF'} {d.power_w[m]:.0f} W, {v:.0f} V"
                                          + (" (override)" if d.status == "override" else ""),
                                     rssi=round(d.rssi + rng.normal(0, 2), 1), snr=round(d.snr + rng.normal(0, 1), 1)))
            prev_on = on
    msgs.sort(key=lambda x: (x["minute"], x["device"]))
    return msgs


def verified_kw(live, dt=None):
    """Platform-side verification from controller telemetry: baseline minus reported, per minute."""
    tot = np.zeros(MIN)
    for d in live.devices:
        if (dt is None or d.dt == dt) and d.status == "active":
            tot += (d.baseline_w - d.power_w) / 1000 if d.kind != "inverter" else d.power_w / 1000
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--day", type=int, default=67)
    ap.add_argument("--start", default="17:00")
    ap.add_argument("--speed", type=float, default=60.0, help="simulated minutes per real second")
    ap.add_argument("--pv", choices=["model", "measured"], default="model")
    ap.add_argument("--csv", help="write the whole day (all DTs, 1-min) to this CSV and exit")
    ap.add_argument("--mqtt", help="MQTT broker host; publishes solarsponge/<dt>/meter and /uplink")
    a = ap.parse_args()
    live = build_live_day(a.seed, a.day, a.pv)
    if a.csv:
        pd.concat([df.assign(dt=f"DT-{i + 1:02d}") for i, df in live.dt_ts.items()]).to_csv(a.csv, index=False)
        print(f"wrote {a.csv}")
        return
    cli = None
    if a.mqtt:
        import paho.mqtt.client as mqtt                         # optional dependency
        cli = mqtt.Client()
        cli.connect(a.mqtt)
    h, mnt = map(int, a.start.split(":"))
    by_min = {}
    for msg in live.messages:
        by_min.setdefault(msg["minute"], []).append(msg)
    for m in range(h * 60 + mnt, MIN):
        for i, df in live.dt_ts.items():
            r = df.iloc[m]
            rec = dict(t=f"{m // 60:02d}:{m % 60:02d}", dt=f"DT-{i + 1:02d}", p_kw=round(r.p_kw, 1),
                       s_kva=round(r.s_kva, 1), loading_pct=round(r.k_pct, 1), v_tail_pu=round(r.v_tail_pu, 3),
                       hot_spot_c=round(r.theta_h, 1), i_n_a=round(r.i_n, 1))
            if m % 15 == 0:
                print(json.dumps({"topic": f"solarsponge/{rec['dt']}/meter", **rec}))
            if cli:
                cli.publish(f"solarsponge/{rec['dt']}/meter", json.dumps(rec))
        for msg in by_min.get(m, []):
            print(json.dumps({"topic": f"solarsponge/{msg['dt']}/uplink", **{k: msg[k] for k in
                                                                            ("type", "device", "hex", "info")}}))
            if cli:
                cli.publish(f"solarsponge/{msg['dt']}/uplink", json.dumps(msg))
        time.sleep(1.0 / a.speed)


if __name__ == "__main__":
    main()
