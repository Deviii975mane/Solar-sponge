"""
Solar Sponge - representative feeder simulation, v3 (Schneider Innovation Challenge 03)

MODELLED RESULTS ON REPRESENTATIVE (SYNTHETIC) FEEDER ASSUMPTIONS - NOT FIELD DATA.

Changes from v2:
  * Enrolment is fixed per DT (drawn once per seed); only daily availability varies.
    v2 re-drew enrolment every day and reported a day-0 device count.
  * Inverter discharge energy (kWh) is tracked; battery wear is costed on throughput.
  * Day-ahead flexibility offer per DT: median (P50) and conservative (P10-quantile,
    called "P90 commitment") of controllable-device response, from a binomial
    availability model. Its hit rate against modelled delivery is reported.
  * Verification estimators, compared with the model's true response:
      - event response (inverters): same-DT baseline from the previous 5 non-event days
      - daily shifting (pumps, e-rickshaws): difference-in-differences against
        un-equipped control DTs on the same feeder, with a 60-day pre-period
  * One-evening demo trace for the prototype story.

Unchanged from v2: 12 DTs, 15-min steps, 365 days, 60% enrolment, 87% daily availability,
ToD + behavioural DR baseline, forecast error for battery dispatch, feeder-level rostering.
Voltage and technical losses are not modelled (no LT power flow).
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import binom

STEPS, DT_H, DAYS = 96, 0.25, 365
PF = 0.95
t = np.arange(STEPS) * DT_H
WINDOW = np.arange(74, 86)              # 18:30-21:30 shortfall window
EVENING = np.arange(72, 88)             # 18:00-22:00

N_DT = 12
ENROL = 0.60
AVAIL = 1 - 0.10 - 0.03                 # 87%
TOD_SHIFT = 0.25
FORECAST_SD_DAY, FORECAST_SD_STEP = 0.08, 0.04
ESSENTIAL_KW = 0.30
INV_SUPPORT_KW = 0.30
INV_OUTAGE_KWH = 1.8
INV_RECHARGE_EFF = 0.80

# expected window-average reduction per active controlled device (kW) - used for offers
PUMP_WINDOW_KW = 0.75 * 2 / 12          # evening pump run 18:00-19:00 overlaps 2 of 12 window steps
ERICK_WINDOW_KW = 1.2 * (0.5 * 2.5 + 1.0 * 0.5) / 3.0   # arrivals U(18:30,21:00), 5 h charge
INV_WINDOW_KW = INV_SUPPORT_KW

LI_H = [0.15, 0.13, 0.12, 0.12, 0.13, 0.18, 0.28, 0.30, 0.25, 0.20, 0.18, 0.18,
        0.20, 0.20, 0.18, 0.18, 0.20, 0.28, 0.45, 0.55, 0.55, 0.50, 0.38, 0.22]
PROF = np.interp(t, np.arange(24), LI_H)
COOL_SHAPE = np.where((t >= 13) | (t < 5), 1.0, 0.3)
SHOP_OPEN = ((t >= 9) & (t < 22)).astype(float)
CLEAR_SKY = np.clip(np.sin(np.pi * (t - 6) / 12), 0, None) ** 1.3


def mask(h0, h1):
    return ((t >= h0) & (t < h1)) if h0 < h1 else ((t >= h0) | (t < h1))


def season(day):
    m = (day // 30.4) % 12
    if 2 <= m <= 5:
        return "summer"
    if 6 <= m <= 8:
        return "monsoon"
    if m >= 10 or m <= 0:
        return "winter"
    return "shoulder"


AMBIENT = {"summer": 36, "monsoon": 30, "winter": 18, "shoulder": 27}
COOL_LI = {"summer": 0.20, "monsoon": 0.10, "winter": 0.0, "shoulder": 0.05}
COOL_MID = {"summer": 0.45, "monsoon": 0.25, "winter": 0.0, "shoulder": 0.12}
EVENT_P = {"summer": 0.30, "monsoon": 0.20, "winter": 0.06, "shoulder": 0.12}


def make_feeder(seed):
    rng = np.random.default_rng(10_000 + seed)
    dts = []
    for i in range(N_DT):
        kva = rng.choice([100, 160, 200], p=[0.3, 0.45, 0.25])
        f = kva / 160 * rng.uniform(0.85, 1.25)
        d = dict(kva=kva, n_li=round(115 * f), n_inv=round(40 * f), n_pump=round(15 * f),
                 n_shop=round(20 * f), n_erick=round(10 * f), n_roof=round(15 * f))
        d["elig_pump"] = round(d["n_pump"] * (1 - TOD_SHIFT))
        d["elig_erick"] = round(d["n_erick"] * (1 - TOD_SHIFT))
        d["elig_inv"] = d["n_inv"]
        er = np.random.default_rng(20_000 + seed * 100 + i)     # fixed enrolment per DT
        d["enr_pump"] = er.binomial(d["elig_pump"], ENROL)
        d["enr_erick"] = er.binomial(d["elig_erick"], ENROL)
        d["enr_inv"] = er.binomial(d["elig_inv"], ENROL)
        dts.append(d)
    stress = np.argsort([-(d["n_li"] + d["n_inv"] + d["n_pump"]) / d["kva"] for d in dts])
    for r, i in enumerate(stress):
        dts[i]["stress_rank"] = r
    return dts


def draw_feeder_day(seed, day):
    rng = np.random.default_rng(seed * 1000 + day)
    s = season(day)
    clear = rng.uniform(0.25, 0.75) if s == "monsoon" else rng.uniform(0.7, 1.0)
    return dict(season=s, clear=clear,
                event=rng.random() < EVENT_P[s] + 0.25 * (1 - clear),
                req_frac=rng.uniform(0.10, 0.30),
                fc_err=rng.normal(0, FORECAST_SD_DAY),
                bdr_ok=rng.random() < 0.85)


def dt_day(dt, fd, seed, day, i):
    rng = np.random.default_rng(seed * 100_000 + day * 50 + i)
    s = fd["season"]
    noise = rng.normal(1.0, 0.06) * rng.normal(1.0, 0.03, STEPS)
    li = (PROF + COOL_LI[s] * COOL_SHAPE) * noise * dt["n_li"]
    mid = (PROF * 1.8 + COOL_MID[s] * COOL_SHAPE) * noise * (dt["n_inv"] + dt["n_pump"])
    shops = (0.15 + 0.45 * SHOP_OPEN) * dt["n_shop"] * noise
    clinic = mask(8, 20) * 1.0
    erick_kw = np.zeros(STEPS)
    for a in rng.uniform(18.5, 21.0, dt["n_erick"]):
        erick_kw += 1.2 * mask(a, (a + 5) % 24)
    solar = dt["n_roof"] * 3.0 * CLEAR_SKY * fd["clear"] * np.clip(
        rng.normal(1, 0.15 * (1.2 - fd["clear"]), STEPS), 0, 1.3)
    return dict(li=li, mid=mid, shops=shops, clinic=clinic, pump_kw=dt["n_pump"] * 0.75,
                erick=erick_kw, solar=solar, fc_noise=rng.normal(0, FORECAST_SD_STEP, STEPS),
                act_pump=rng.binomial(dt["enr_pump"], AVAIL),
                act_erick=rng.binomial(dt["enr_erick"], AVAIL),
                act_inv=rng.binomial(dt["enr_inv"], AVAIL))


def build_net(dt, c, sc, equipped, fd, inverters=True):
    """Net DT load before the feeder event outcome. Returns net, counterfactual (B0), inverter kWh."""
    pump_eve = mask(18, 19)
    cf = (c["li"] + c["mid"] + c["shops"] + c["clinic"]
          + c["pump_kw"] * (mask(6, 7) | pump_eve) + c["erick"] - c["solar"])
    n_pump, n_erick = dt["n_pump"], dt["n_erick"]
    pump_moved = (TOD_SHIFT * n_pump if sc["tod"] else 0)
    erick_moved = (TOD_SHIFT * n_erick if sc["tod"] else 0)
    if equipped and sc["devices"]:
        pump_moved += c["act_pump"]
        erick_moved += c["act_erick"]
    ps = min(pump_moved / max(n_pump, 1), 1)
    es = min(erick_moved / max(n_erick, 1), 1)
    pumps = c["pump_kw"] * (mask(6, 7) + (1 - ps) * pump_eve + ps * mask(12, 13))
    erick = (1 - es) * c["erick"] + es * n_erick * (1.0 * mask(12, 14) + 1.0 * mask(23, 3))
    net = c["li"] + c["mid"] + c["shops"] + c["clinic"] + pumps + erick - c["solar"]
    inv_kwh = 0.0
    if fd["event"]:
        if equipped and sc["inverters"] and inverters:
            per_home = c["mid"][WINDOW] / (dt["n_inv"] + dt["n_pump"])
            sup = np.minimum(per_home, INV_SUPPORT_KW) * c["act_inv"]
            net[WINDOW] -= sup
            inv_kwh = sup.sum() * DT_H
            net[mask(10, 14)] += inv_kwh / INV_RECHARGE_EFF / 4      # recharge next midday window
        if sc["bdr"] and fd["bdr_ok"]:
            general = np.maximum(c["li"][WINDOW] / dt["n_li"] - ESSENTIAL_KW, 0) * dt["n_li"]
            net[WINDOW] -= 0.30 * 0.30 * general
    return net, cf, inv_kwh


def battery(net, fc_net, kwh, event, req_kw, rating_kw):
    if kwh <= 0:
        return net, 0.0
    P, lo, hi, eta = 0.5 * kwh, 0.2 * kwh, kwh, 0.95
    soc, out = lo, 0.0
    for i in range(STEPS):
        if 40 <= i < 60 and soc < hi:
            ch = min(P, (hi - soc) / DT_H / eta)
            net[i] += ch
            soc += ch * DT_H * eta
        elif (i in WINDOW if event else 70 <= i < 92) and soc > lo:
            want = req_kw if event else max(fc_net[i] - 0.85 * rating_kw, 0)
            dis = min(P, max(want, 0), (soc - lo) / DT_H * eta)
            net[i] -= dis
            soc -= dis * DT_H / eta
            out += dis * DT_H
    return net, out


def ageing_day(k, amb, theta_o):
    aged = 0.0
    for ki in np.maximum(k, 0):
        ult = 52 * ((1 + 6 * ki ** 2) / 7) ** 0.8
        theta_o += (15 / 180) * (ult - (theta_o - amb))
        aged += 2 ** ((theta_o + 23 * ki ** 1.6 - 98) / 6) * DT_H
    return aged, theta_o


def offer(dt, sc):
    """Day-ahead offer for the controllable devices of one DT (kW, window average)."""
    out = {}
    for q, name in [(0.5, "p50"), (0.10, "p90")]:
        kw = (binom.ppf(q, dt["enr_pump"], AVAIL) * PUMP_WINDOW_KW
              + binom.ppf(q, dt["enr_erick"], AVAIL) * ERICK_WINDOW_KW)
        if sc["inverters"]:
            kw += binom.ppf(q, dt["enr_inv"], AVAIL) * INV_WINDOW_KW
        out[name] = kw
    return out


B1 = dict(tod=True, bdr=True, devices=False, inverters=False, batt=0)
SCEN = {
    "B0 Today": dict(tod=False, bdr=False, devices=False, inverters=False, batt=0),
    "B1 Existing tools (ToD + behavioural DR)": B1,
    "SS1 Core: pumps + e-rickshaws": dict(tod=True, bdr=True, devices=True, inverters=False, batt=0),
    "SS2 + inverter extension (shortfall days)": dict(tod=True, bdr=True, devices=True, inverters=True, batt=0),
    "SS3 + 25 kWh battery on 3 most stressed DTs": dict(tod=True, bdr=True, devices=True, inverters=True, batt=25),
}


def run_feeder(sc, deploy, never_zero, seed, pre_days=0, demo=False):
    dts = make_feeder(seed)
    order = np.random.default_rng(seed).permutation(N_DT)
    equipped = set(order[:round(deploy * N_DT)])
    homes = sum(d["n_li"] + d["n_inv"] + d["n_pump"] for d in dts)
    acc = dict(events=0, rostered=0, zero_hh=0.0, delivered_share=[], ov100=0.0, ov120=0.0,
               age=0.0, shift_kwh=0.0, inv_kwh=0.0, batt_out=0.0, extra_served=0.0)
    ev_rows, did_rows, demo_rows = [], [], []
    hist = [[] for _ in range(N_DT)]                 # non-event window means, for event baselines
    theta = [50.0] * N_DT
    for day in range(DAYS):
        fd = draw_feeder_day(seed, day)
        active_eq = equipped if day >= pre_days else set()
        nets, cfs, nb1, comps, inv_k, nss1 = [], [], [], [], [], []
        for i, dt in enumerate(dts):
            c = dt_day(dt, fd, seed, day, i)
            net, cf, ik = build_net(dt, c, sc, i in active_eq, fd)
            b1, _, _ = build_net(dt, c, B1, False, fd)
            s1, _, _ = build_net(dt, c, sc, i in active_eq, fd, inverters=False)
            nets.append(net); cfs.append(cf); nb1.append(b1); comps.append(c)
            inv_k.append(ik); nss1.append(s1)
            acc["inv_kwh"] += ik
        cf_feeder = sum(cfs)
        req = fd["req_frac"] * cf_feeder[WINDOW].mean()
        # offers and true device response (before battery and outcome)
        if fd["event"]:
            for i, dt in enumerate(dts):
                if i in active_eq and sc["devices"]:
                    o = offer(dt, sc)
                    base = np.mean(hist[i][-5:]) if len(hist[i]) >= 5 else np.nan
                    ev_rows.append(dict(seed=seed, day=day, dt=i, p50=o["p50"], p90=o["p90"],
                                        true_kw=(nb1[i][WINDOW] - nets[i][WINDOW]).mean(),
                                        inv_true=(nss1[i][WINDOW] - nets[i][WINDOW]).mean(),
                                        inv_est=base - nets[i][WINDOW].mean() if sc["inverters"] else np.nan,
                                        bdr_on=fd["bdr_ok"]))
        else:
            for i in range(N_DT):
                hist[i].append(nets[i][WINDOW].mean())
        for i, dt in enumerate(dts):
            if sc["batt"] and i in active_eq and dt["stress_rank"] < 3:
                fc = cfs[i] * (1 + fd["fc_err"] + comps[i]["fc_noise"])
                share = req * cfs[i][WINDOW].mean() / cf_feeder[WINDOW].mean()
                nets[i], out = battery(nets[i], fc, sc["batt"], fd["event"], share, dt["kva"] * PF)
                acc["batt_out"] += out
        for i, dt in enumerate(dts):
            acc["shift_kwh"] += (nb1[i][EVENING] - nets[i][EVENING]).sum() * DT_H
            hh = dt["n_li"] + dt["n_inv"] + dt["n_pump"]
            did_rows.append(dict(seed=seed, day=day, dt=i, eq=i in equipped, post=day >= pre_days,
                                 eve_kwh_home=nets[i][EVENING].sum() * DT_H / hh,
                                 true_red_home=(nb1[i][EVENING] - nets[i][EVENING]).sum() * DT_H / hh))
        delivered = sum((cfs[i][WINDOW] - nets[i][WINDOW]).mean() for i in range(N_DT))
        if demo and fd["event"] and not demo_rows and fd["season"] == "summer":
            s = [i for i in range(N_DT) if dts[i]["stress_rank"] == 0][0]
            demo_rows.append(dict(
                day=day, request_kw=req,
                existing_tools_kw=sum((cfs[i][WINDOW] - nb1[i][WINDOW]).mean() for i in range(N_DT)),
                ss_p50_kw=sum(offer(dts[i], sc)["p50"] for i in active_eq),
                ss_p90_kw=sum(offer(dts[i], sc)["p90"] for i in active_eq),
                ss_true_kw=sum((nb1[i][WINDOW] - nets[i][WINDOW]).mean() for i in range(N_DT)),
                ss_pumps_erick_true_kw=sum((nb1[i][WINDOW] - nss1[i][WINDOW]).mean() for i in range(N_DT)),
                ss_inverter_true_kw=sum((nss1[i][WINDOW] - nets[i][WINDOW]).mean() for i in range(N_DT)),
                total_delivered_kw=delivered,
                stressed_dt_kva=int(dts[s]["kva"]),
                stressed_dt_peak_b1_pct=100 * (nb1[s][EVENING].max() / PF) / dts[s]["kva"],
                stressed_dt_peak_ss_pct=100 * (nets[s][EVENING].max() / PF) / dts[s]["kva"],
                rostered_without_never_zero=bool(delivered < req),
                forced_curtailment_kw=max(req - delivered, 0)))
        if fd["event"]:
            acc["events"] += 1
            acc["delivered_share"].append(min(delivered / req, 1.5))
            if delivered < req:
                if never_zero:
                    gen = [np.maximum(comps[i]["li"][WINDOW] / dts[i]["n_li"] - ESSENTIAL_KW, 0) * dts[i]["n_li"]
                           + np.maximum(comps[i]["mid"][WINDOW] / (dts[i]["n_inv"] + dts[i]["n_pump"])
                                        - ESSENTIAL_KW, 0) * (dts[i]["n_inv"] + dts[i]["n_pump"])
                           for i in range(N_DT)]
                    frac = min(1.0, (req - delivered) / max(sum(g.mean() for g in gen), 1e-6))
                    for i in range(N_DT):
                        nets[i][WINDOW] -= frac * gen[i]
                    acc["extra_served"] += sum(np.maximum(nets[i][WINDOW], 0).sum() for i in range(N_DT)) * DT_H
                else:
                    acc["rostered"] += 1
                    win = len(WINDOW) * DT_H
                    for i, dt in enumerate(dts):
                        inv_h = min(win, INV_OUTAGE_KWH / 0.35)
                        acc["zero_hh"] += win * (dt["n_li"] + dt["n_pump"]) + (win - inv_h) * dt["n_inv"]
                        nets[i][WINDOW] = 0.0
                        after = np.arange(WINDOW[-1] + 1, WINDOW[-1] + 9)
                        if i in active_eq and sc["devices"]:
                            nets[i][after] += cfs[i][after] * 0.10 + dt["n_inv"] * 0.2
                        else:
                            nets[i][after[:2]] += cfs[i][after[:2]] * 0.4
                            nets[i][after] += dt["n_inv"] * 0.4
        for i, dt in enumerate(dts):
            k = nets[i] / PF / dt["kva"]
            acc["ov100"] += (k > 1.0).sum() * DT_H
            acc["ov120"] += (k > 1.2).sum() * DT_H
            a, theta[i] = ageing_day(k, AMBIENT[fd["season"]], theta[i])
            acc["age"] += a
    acc["delivered_share"] = float(np.mean(acc["delivered_share"]))
    acc["homes"] = homes
    acc["enrolled_pump"] = sum(dts[i]["enr_pump"] for i in equipped)
    acc["enrolled_erick"] = sum(dts[i]["enr_erick"] for i in equipped)
    acc["enrolled_inv"] = sum(dts[i]["enr_inv"] for i in equipped) if sc["inverters"] else 0
    acc["equipped_dts"] = len(equipped)
    return acc, ev_rows, did_rows, demo_rows


if __name__ == "__main__":
    SEEDS = 5
    rows, evs = [], []
    runs = [(n, 1.0) for n in SCEN] + [("SS2 + inverter extension (shortfall days)", d) for d in (0.25, 0.5)]
    for name, deploy in runs:
        for nz in (False, True):
            for seed in range(SEEDS):
                r, ev, _, _ = run_feeder(SCEN[name], deploy, nz, seed)
                r.update(scenario=name, deploy=deploy, never_zero=nz, seed=seed)
                rows.append(r)
                if not nz:
                    for e in ev:
                        e.update(scenario=name, deploy=deploy)
                    evs += ev
        print("done", name, deploy, flush=True)
    pd.DataFrame(rows).to_csv("v3_runs.csv", index=False)
    pd.DataFrame(evs).to_csv("v3_offers_events.csv", index=False)

    # verification of daily shifting: difference-in-differences, 50% of DTs equipped, 60-day pre-period
    dids = []
    for seed in range(SEEDS):
        _, _, did, _ = run_feeder(SCEN["SS1 Core: pumps + e-rickshaws"], 0.5, False, seed, pre_days=60)
        dids += did
    pd.DataFrame(dids).to_csv("v3_did_days.csv", index=False)

    # one-evening demo trace
    _, _, _, demo = run_feeder(SCEN["SS2 + inverter extension (shortfall days)"], 1.0, False, 0, demo=True)
    json.dump(demo[0], open("v3_demo_event.json", "w"), indent=2, default=float)
    print(demo[0])
