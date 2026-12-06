"""Event-response verification with control DTs (difference-in-differences on event days).
50% of DTs equipped with SS2; the estimator compares equipped vs un-equipped DTs' drop
from their own 5-day non-event baseline, per home. MODELLED, not field data."""
import numpy as np, pandas as pd
import solar_sponge_sim_v3 as S

rows = []
sc = S.SCEN["SS2 + inverter extension (shortfall days)"]
for seed in range(5):
    dts = S.make_feeder(seed)
    eq = set(np.random.default_rng(seed).permutation(S.N_DT)[:6])
    hist = [[] for _ in range(S.N_DT)]
    for day in range(S.DAYS):
        fd = S.draw_feeder_day(seed, day)
        for i, dt in enumerate(dts):
            c = S.dt_day(dt, fd, seed, day, i)
            net, _, _ = S.build_net(dt, c, sc, i in eq, fd)
            no_inv, _, _ = S.build_net(dt, c, sc, i in eq, fd, inverters=False)
            hh = dt["n_li"] + dt["n_inv"] + dt["n_pump"]
            w = net[S.WINDOW].mean() / hh
            if fd["event"] and len(hist[i]) >= 5:
                rows.append(dict(seed=seed, day=day, dt=i, eq=i in eq, hh=hh,
                                 drop=np.mean(hist[i][-5:]) - w,
                                 inv_true=(no_inv[S.WINDOW] - net[S.WINDOW]).mean()))
            elif not fd["event"]:
                hist[i].append(w)
df = pd.DataFrame(rows)
out = []
for (seed, day), g in df.groupby(["seed", "day"]):
    ctrl = g[~g["eq"]]["drop"].mean()
    e = g[g["eq"]]
    est = ((e["drop"] - ctrl) * e.hh).sum()          # kW across equipped DTs
    out.append((est, e.inv_true.sum()))
o = np.array(out)
err = o[:, 0] - o[:, 1]
naive = df[df["eq"]].assign(n=lambda x: x["drop"] * x.hh).groupby(["seed", "day"]).n.sum().to_numpy()
print(dict(events=len(o), true_mean_kw=o[:, 1].mean(), est_mean_kw=o[:, 0].mean(),
           bias_kw=err.mean(), mae_kw=np.abs(err).mean(), mae_pct=100 * np.abs(err).mean() / o[:, 1].mean(),
           naive_mae_pct=100 * np.abs(naive - o[:, 1]).mean() / o[:, 1].mean(),
           seasonal_total_err_pct=100 * (o[:, 0].sum() - o[:, 1].sum()) / o[:, 1].sum()))
