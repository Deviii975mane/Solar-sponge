"""Average-day energy before vs after, per DT (MODELLED, representative feeder, not field data).
Operational effect only: loads before any rostering or load limiting are applied.
DT load (copper) loss = 1.6% of rating x K^2 at full load [assumption, typical of 100-200 kVA DTs]."""
import json
import numpy as np
import solar_sponge_sim_v3 as S

SCN = {"B1": S.SCEN["B1 Existing tools (ToD + behavioural DR)"],
       "SS1": S.SCEN["SS1 Core: pumps + e-rickshaws"],
       "SS2": S.SCEN["SS2 + inverter extension (shortfall days)"]}
EVE = S.EVENING                     # 18:00-22:00
SOL = np.arange(40, 56)             # 10:00-14:00
LL = 0.016
acc = {k: dict(eve=[], sol=[], tot=[], peak=[], peak_pct=[], loss=[], ov=[]) for k in SCN}
for seed in range(5):
    dts = S.make_feeder(seed)
    for day in range(S.DAYS):
        fd = S.draw_feeder_day(seed, day)
        for i, dt in enumerate(dts):
            c = S.dt_day(dt, fd, seed, day, i)
            for k, sc in SCN.items():
                n, _, _ = S.build_net(dt, c, sc, True, fd)
                p = np.maximum(n, 0)
                K = p / S.PF / dt["kva"]
                a = acc[k]
                a["eve"].append(p[EVE].sum() * S.DT_H)
                a["sol"].append(p[SOL].sum() * S.DT_H)
                a["tot"].append(p.sum() * S.DT_H)
                a["peak"].append(p[EVE].max())
                a["peak_pct"].append(100 * K[EVE].max())
                a["loss"].append((LL * dt["kva"] * K ** 2).sum() * S.DT_H)
                a["ov"].append((K > 1.0).sum() * S.DT_H)
out = {k: {m: float(np.mean(v)) for m, v in a.items()} for k, a in acc.items()}
for k in ("SS1", "SS2"):
    out[k]["loss_saving_kwh_yr_per_dt"] = (out["B1"]["loss"] - out[k]["loss"]) * 365
    out[k]["eve_shift_kwh_yr_per_dt"] = (out["B1"]["eve"] - out[k]["eve"]) * 365
json.dump(out, open("v3_energy.json", "w"), indent=2)
print(json.dumps(out, indent=1))
