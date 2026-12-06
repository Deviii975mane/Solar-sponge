"""Mean 96-step DT load profile (kW per DT) for B1, SS1, SS2 - same loop and same
build_net() calls as sim/v3_energy.py, nothing in the model changed.
Writes results/v3_avg_day_profiles.json. MODELLED, synthetic feeder, not field data."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
import solar_sponge_sim_v3 as S  # noqa: E402

SCN = {"B1": S.SCEN["B1 Existing tools (ToD + behavioural DR)"],
       "SS1": S.SCEN["SS1 Core: pumps + e-rickshaws"],
       "SS2": S.SCEN["SS2 + inverter extension (shortfall days)"]}
tot = {k: np.zeros(S.STEPS) for k in SCN}
n = 0
for seed in range(5):
    dts = S.make_feeder(seed)
    for day in range(S.DAYS):
        fd = S.draw_feeder_day(seed, day)
        for i, dt in enumerate(dts):
            c = S.dt_day(dt, fd, seed, day, i)
            for k, sc in SCN.items():
                net, _, _ = S.build_net(dt, c, sc, True, fd)
                tot[k] += np.maximum(net, 0)          # same clipping as v3_energy.py
            n += 1
    print("seed", seed, "done", flush=True)
out = dict(hours=list(np.arange(S.STEPS) * S.DT_H),
           **{k: list(np.round(v / n, 3)) for k, v in tot.items()},
           note="Mean DT load (kW) over 5 seeds x 365 days x 12 DTs; MODELLED, synthetic feeder.")
for k in SCN:   # cross-check with v3_energy.json evening energy
    print(k, "evening kWh/DT/day", round(sum(out[k][72:88]) * S.DT_H, 1))
(ROOT / "results" / "v3_avg_day_profiles.json").write_text(json.dumps(out))
