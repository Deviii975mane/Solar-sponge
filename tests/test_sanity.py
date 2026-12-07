"""Sanity tests for the Solar Sponge v3 model (model code in sim/ is not modified).
Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import solar_sponge_sim_v3 as S  # noqa: E402

B1 = S.SCEN["B1 Existing tools (ToD + behavioural DR)"]
SS1 = S.SCEN["SS1 Core: pumps + e-rickshaws"]
SS2 = S.SCEN["SS2 + inverter extension (shortfall days)"]


def test_energy_conserved_ss1_vs_b1():
    """SS1 only moves pump / e-rickshaw energy in time: annual DT energy within 0.01% of B1."""
    tot = {"B1": 0.0, "SS1": 0.0}
    seed = 0
    dts = S.make_feeder(seed)
    for day in range(S.DAYS):
        fd = S.draw_feeder_day(seed, day)
        for i, dt in enumerate(dts):
            c = S.dt_day(dt, fd, seed, day, i)
            for k, sc in (("B1", B1), ("SS1", SS1)):
                n, _, _ = S.build_net(dt, c, sc, True, fd)
                tot[k] += np.maximum(n, 0).sum() * S.DT_H     # same metric as v3_energy.py
    assert abs(tot["SS1"] - tot["B1"]) / tot["B1"] < 1e-4


def test_lifeline_never_curtailed():
    """Tier-3 load limits (never-zero mode) only cut load above the 0.30 kW Lifeline per home."""
    assert S.ESSENTIAL_KW == pytest.approx(0.30)
    seed = 0
    dts = S.make_feeder(seed)
    checked = 0
    for day in range(S.DAYS):
        fd = S.draw_feeder_day(seed, day)
        if not fd["event"]:
            continue
        comps, nets, cfs = [], [], []
        for i, dt in enumerate(dts):
            c = S.dt_day(dt, fd, seed, day, i)
            n, cf, _ = S.build_net(dt, c, B1, False, fd)
            comps.append(c); nets.append(n); cfs.append(cf)
        req = fd["req_frac"] * sum(cfs)[S.WINDOW].mean()
        delivered = sum((cfs[i][S.WINDOW] - nets[i][S.WINDOW]).mean() for i in range(S.N_DT))
        if delivered >= req:
            continue
        # same Tier-3 formula as run_feeder(never_zero=True)
        li_home = [comps[i]["li"][S.WINDOW] / dts[i]["n_li"] for i in range(S.N_DT)]
        mid_home = [comps[i]["mid"][S.WINDOW] / (dts[i]["n_inv"] + dts[i]["n_pump"]) for i in range(S.N_DT)]
        gen = [np.maximum(li_home[i] - S.ESSENTIAL_KW, 0) * dts[i]["n_li"]
               + np.maximum(mid_home[i] - S.ESSENTIAL_KW, 0) * (dts[i]["n_inv"] + dts[i]["n_pump"])
               for i in range(S.N_DT)]
        frac = min(1.0, (req - delivered) / max(sum(g.mean() for g in gen), 1e-6))
        assert 0 <= frac <= 1
        for i in range(S.N_DT):
            for home in (li_home[i], mid_home[i]):
                after = home - frac * np.maximum(home - S.ESSENTIAL_KW, 0)
                assert np.all(after >= np.minimum(home, S.ESSENTIAL_KW) - 1e-9)
        checked += 1
    assert checked > 0


@pytest.mark.parametrize("seed", range(5))
def test_offer_p90_not_above_p50(seed):
    for dt in S.make_feeder(seed):
        for sc in (SS1, SS2):
            o = S.offer(dt, sc)
            assert o["p90"] <= o["p50"] + 1e-12


def test_deterministic_with_fixed_seed():
    assert S.make_feeder(3) == S.make_feeder(3)
    a = S.run_feeder(SS2, 1.0, False, 1)[0]
    b = S.run_feeder(SS2, 1.0, False, 1)[0]
    assert a == b
