"""Headline metrics, offer calibration, verification error and economics from v3 outputs.
All results are modelled on representative feeder assumptions, not field data."""
import json
import numpy as np
import pandas as pd

N_DT = 12
runs = pd.read_csv("v3_runs.csv")
B1n, SS1n, SS2n, SS3n, B0n = ("B1 Existing tools (ToD + behavioural DR)", "SS1 Core: pumps + e-rickshaws",
                               "SS2 + inverter extension (shortfall days)",
                               "SS3 + 25 kWh battery on 3 most stressed DTs", "B0 Today")
r = runs[(runs.deploy == 1.0) & (~runs.never_zero)].copy()
r["ov120_dt"] = r.ov120 / N_DT
r["ov100_dt"] = r.ov100 / N_DT
r["age_days_dt"] = r.age / 24 / N_DT          # equivalent ageing-days per DT per year
r["zero_h_home"] = r.zero_hh / r.homes
r["avoided_pct"] = 100 * (1 - r.rostered / r.events)
r["share_pct"] = 100 * r.delivered_share


def stat(name, col):
    v = r[r.scenario == name].sort_values("seed")[col].to_numpy()
    return v.mean(), v.min(), v.max()


out = {}
for col in ["share_pct", "ov120_dt", "ov100_dt", "age_days_dt", "zero_h_home", "avoided_pct", "events"]:
    out[col] = {n: stat(n, col) for n in [B0n, B1n, SS1n, SS2n, SS3n]}


def paired_pct(base, scen, col):
    """Per-seed paired % reduction, then mean, min, max across seeds."""
    a = r[r.scenario == base].sort_values("seed")[col].to_numpy()
    b = r[r.scenario == scen].sort_values("seed")[col].to_numpy()
    p = 100 * (a - b) / a
    return p.mean(), p.min(), p.max()


head = {
    "request_share_B1": out["share_pct"][B1n],
    "request_share_SS1": out["share_pct"][SS1n],
    "request_share_SS2": out["share_pct"][SS2n],
    "request_share_SS3": out["share_pct"][SS3n],
    "ov120_reduction_SS1_vs_B1_pct": paired_pct(B1n, SS1n, "ov120_dt"),
    "ageing_reduction_SS1_vs_B1_pct": paired_pct(B1n, SS1n, "age_days_dt"),
    "forced_curtailment_reduction_SS2_vs_B1_pct": None,
}
fb1 = 100 - r[r.scenario == B1n].sort_values("seed").share_pct.to_numpy()
fs2 = 100 - r[r.scenario == SS2n].sort_values("seed").share_pct.to_numpy()
p = 100 * (fb1 - fs2) / fb1
head["forced_curtailment_reduction_SS2_vs_B1_pct"] = (p.mean(), p.min(), p.max())
dep = runs[(runs.scenario == SS2n) & (~runs.never_zero)].groupby("deploy").delivered_share.mean() * 100
head["deployment_share"] = dep.to_dict()

# --- offer calibration (event days, equipped DTs) ---
ev = pd.read_csv("v3_offers_events.csv")
cal = {}
for name in [SS1n, SS2n]:
    e = ev[(ev.scenario == name) & (ev.deploy == 1.0)]
    cal[name] = dict(n=len(e), hit_p90=100 * (e.true_kw >= e.p90).mean(),
                     hit_p50=100 * (e.true_kw >= e.p50).mean(),
                     mean_p50=e.p50.mean(), mean_p90=e.p90.mean(), mean_true=e.true_kw.mean())

# --- verification: inverter event response, same-DT 5-day baseline ---
e = ev[(ev.scenario == SS2n) & (ev.deploy == 1.0)].dropna(subset=["inv_est"])
err = e.inv_est - e.inv_true
ver_event = dict(n=len(e), mean_true=e.inv_true.mean(), bias=err.mean(), mae=err.abs().mean(),
                 mae_pct=100 * err.abs().mean() / e.inv_true.mean())
# feeder-level (sum over DTs per event)
fe = e.groupby(["seed", "day"])[["inv_true", "inv_est"]].sum()
ferr = fe.inv_est - fe.inv_true
ver_event_feeder = dict(n=len(fe), mean_true=fe.inv_true.mean(), mae=ferr.abs().mean(),
                        mae_pct=100 * ferr.abs().mean() / fe.inv_true.mean())

# --- verification: daily shifting, difference-in-differences vs control DTs ---
d = pd.read_csv("v3_did_days.csv")
res = []
for seed, g in d.groupby("seed"):
    m = g.groupby(["eq", "post"]).eve_kwh_home.mean()
    est = (m[(False, True)] - m[(False, False)]) - (m[(True, True)] - m[(True, False)])
    true = g[(g["eq"]) & (g["post"])].true_red_home.mean()
    res.append((est, true))
res = np.array(res)
ver_did = dict(seeds=len(res), est_mean=res[:, 0].mean(), true_mean=res[:, 1].mean(),
               err_pct_each=list(np.round(100 * (res[:, 0] - res[:, 1]) / res[:, 1], 1)))

# --- economics, per DT per year, incremental to B1 ---
CRF = lambda rate, n: rate * (1 + rate) ** n / ((1 + rate) ** n - 1)
crf10, crf7 = CRF(0.10, 10), CRF(0.10, 7)
g = r.groupby("scenario").mean(numeric_only=True)
econ = []
for name, inv in [(SS1n, False), (SS2n, True)]:
    s = g.loc[name]
    devices = (s.enrolled_pump + s.enrolled_erick + (s.enrolled_inv if inv else 0)) / N_DT
    shift = (s.shift_kwh) / N_DT                       # already incremental to B1 (nets vs B1 nets)
    age_days = (g.loc[B1n].age - s.age) / 24 / N_DT
    inv_kwh = s.inv_kwh / N_DT
    for gap in (3, 6, 9):
        for ctrl in (2500, 4500):
            for dtval in (250_000, 400_000, 600_000):
                for wear in ((8, 12) if inv else (0,)):
                    for case, gw, comms, plat, oper in [("lean", 0, 150, 10_000, 10_000),
                                                        ("full", 30_000, 600, 25_000, 30_000)]:
                        value = shift * gap + age_days * dtval / (25 * 365)
                        cost = ((devices * ctrl + gw) * crf10 + devices * comms + plat + oper
                                + inv_kwh * wear)
                        econ.append(dict(scenario=name, gap=gap, controller=ctrl, dt_value=dtval,
                                         wear_rs_per_kwh=wear, case=case, devices=devices,
                                         shift_kwh=shift, age_days=age_days, inv_kwh=inv_kwh,
                                         value=value, cost=cost, net=value - cost))
econ = pd.DataFrame(econ)
econ.to_csv("v3_economics.csv", index=False)

demo = json.load(open("v3_demo_event.json"))
summary = dict(headline=head, metrics=out, offers=cal, verification_event=ver_event,
               verification_event_feeder=ver_event_feeder, verification_did=ver_did,
               crf10=crf10, crf7=crf7, demo=demo)
json.dump(summary, open("v3_summary.json", "w"), indent=2, default=float)

np.set_printoptions(suppress=True)
print(json.dumps(summary, indent=1, default=lambda x: round(float(x), 2)))
base = econ[(econ.dt_value == 400_000) & (econ.controller == 2500)]
print(base[(base.wear_rs_per_kwh.isin([0, 8]))][["scenario", "gap", "case", "devices", "shift_kwh", "age_days", "inv_kwh", "value", "cost", "net"]].round(0).to_string(index=False))
e2 = econ[(econ.scenario == SS1n) & (econ.case == "lean") & (econ.gap == 6)]
print(e2[["controller", "dt_value", "value", "cost", "net"]].round(0).to_string(index=False))
