"""Extra analyses on the v3 model (MODELLED, representative feeder, not field data).
1. Worked evening: feeder load curves for B1 vs SS2 on the demo day (seed 0, day 67).
2. Lifeline outcome under smart-meter load limits: share of discretionary household load kept
   and average supply per home in shortfall windows, B1 vs SS1 vs SS2.
3. Robustness: request share vs enrolment and daily availability."""
import json
import numpy as np
import solar_sponge_sim_v3 as S

B1 = S.SCEN["B1 Existing tools (ToD + behavioural DR)"]
SS1 = S.SCEN["SS1 Core: pumps + e-rickshaws"]
SS2 = S.SCEN["SS2 + inverter extension (shortfall days)"]
W = S.WINDOW


def feeder_day(seed, day, sc, dts):
    fd = S.draw_feeder_day(seed, day)
    nets, cfs, comps = [], [], []
    for i, dt in enumerate(dts):
        c = S.dt_day(dt, fd, seed, day, i)
        n, cf, _ = S.build_net(dt, c, sc, True, fd)
        nets.append(n); cfs.append(cf); comps.append(c)
    return fd, nets, cfs, comps


# 1. worked evening
dts = S.make_feeder(0)
fd, nb1, cfs, _ = feeder_day(0, 67, B1, dts)
_, nss2, _, _ = feeder_day(0, 67, SS2, dts)
cf_f = sum(cfs)
req = fd["req_frac"] * cf_f[W].mean()
hours = [round(h, 2) for h in (np.arange(S.STEPS) * S.DT_H)]
curve = dict(hours=hours, b1=list(np.round(sum(nb1), 1)), ss2=list(np.round(sum(nss2), 1)),
             target=round(float(cf_f[W].mean() - req), 1), request_kw=round(float(req), 1))
json.dump(curve, open("v3_worked_evening.json", "w"))

# 2. Lifeline outcome under load limits (Never-Zero adopted by the DISCOM)
res = {}
for name, sc in [("B1", B1), ("SS1", SS1), ("SS2", SS2)]:
    kept, supply, ess_ok = [], [], []
    for seed in range(5):
        dts = S.make_feeder(seed)
        homes = sum(d["n_li"] + d["n_inv"] + d["n_pump"] for d in dts)
        for day in range(S.DAYS):
            fd = S.draw_feeder_day(seed, day)
            if not fd["event"]:
                continue
            fd_, nets, cfs, comps = feeder_day(seed, day, sc, dts)
            req = fd["req_frac"] * sum(cfs)[W].mean()
            delivered = sum((cfs[i][W] - nets[i][W]).mean() for i in range(S.N_DT))
            gen = sum((np.maximum(comps[i]["li"][W] / dts[i]["n_li"] - S.ESSENTIAL_KW, 0) * dts[i]["n_li"]
                       + np.maximum(comps[i]["mid"][W] / (dts[i]["n_inv"] + dts[i]["n_pump"]) - S.ESSENTIAL_KW, 0)
                       * (dts[i]["n_inv"] + dts[i]["n_pump"])).mean() for i in range(S.N_DT))
            frac = min(1.0, max(req - delivered, 0) / max(gen, 1e-6))
            kept.append(1 - frac)
            home_load = sum((comps[i]["li"][W] + comps[i]["mid"][W]).mean() for i in range(S.N_DT))
            supply.append((home_load - frac * gen) / homes)
            ess_ok.append(frac < 1.0)
    res[name] = dict(events=len(kept), discretionary_kept_pct=100 * float(np.mean(kept)),
                     supply_per_home_kw=float(np.mean(supply)),
                     events_cap_at_lifeline_only_pct=100 * (1 - float(np.mean(ess_ok))))

# 3. robustness
rob = {}
base_enrol, base_avail = S.ENROL, S.AVAIL
for label, enrol, avail in [("enrol 40%", 0.4, 0.87), ("enrol 60% (base)", 0.6, 0.87), ("enrol 80%", 0.8, 0.87),
                            ("availability 77%", 0.6, 0.77), ("availability 95%", 0.6, 0.95)]:
    S.ENROL, S.AVAIL = enrol, avail
    out = {}
    for n, sc in [("SS1", SS1), ("SS2", SS2)]:
        v = [S.run_feeder(sc, 1.0, False, s)[0]["delivered_share"] for s in range(5)]
        out[n] = 100 * float(np.mean(v))
    rob[label] = out
S.ENROL, S.AVAIL = base_enrol, base_avail

summary = dict(lifeline=res, robustness=rob, worked_evening=dict(request_kw=curve["request_kw"], target_kw=curve["target"]))
json.dump(summary, open("v3_extras_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=1))
i19 = int(19 * 4)
print("b1 peak", max(curve["b1"][68:92]), "ss2 peak", max(curve["ss2"][68:92]), "b1@19", curve["b1"][i19], "ss2@19", curve["ss2"][i19])
