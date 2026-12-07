"""Tests for the realtime simulator, controller frames, loading calculations and forecasts.
Run: pytest -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
import grid_calcs as G  # noqa: E402
import realtime as R  # noqa: E402
import solar_sponge_sim_v3 as S  # noqa: E402
import telemetry as T  # noqa: E402


def test_telemetry_roundtrip_and_tamper():
    fr = T.encode_telemetry(10_000_123, 1_780_000_000, T.pack_flags(relay_on=True, event_day=True), 750, 4321, 231.4, 9)
    assert len(fr) == 24
    d = T.decode_telemetry(fr)
    assert d["mac_ok"] and d["power_w"] == 750 and d["relay_on"] and d["event_day"] and d["voltage_v"] == 231.4
    bad = bytearray(fr)
    bad[14] ^= 0x01                                         # flip one bit of the power field
    assert not T.decode_telemetry(bytes(bad))["mac_ok"]


def test_schedule_roundtrip_fits_lorawan():
    slots = [48 <= i < 52 for i in range(96)]
    fr = T.encode_schedule(10_000_123, 20_500, slots, True, 74, 86, 0.75, 420, 3)
    assert len(fr) <= 51                                     # IN865 max app payload at the slowest data rates
    d = T.decode_schedule(fr)
    assert d["mac_ok"] and d["slots"] == slots and d["window"] == (74, 86) and d["stagger_s"] == 420


def test_airtime_matches_reference():
    # 24-byte app payload + 13 B LoRaWAN = 37 B PHY payload: ~82 ms at SF7/125 kHz (TTN airtime calculator)
    assert abs(T.lora_airtime_ms(24, 7) - 82.2) < 1.0


def test_loading_balanced_case():
    e = G.dt_electrical(152.0, 50.0, 160, [1 / 3, 1 / 3, 1 / 3])
    assert e["s_kva"] == pytest.approx(np.hypot(152, 50))
    assert e["k"] == pytest.approx(np.hypot(152, 50) / 160)
    assert e["i_n"] < 1.0                                   # balanced load: no neutral current
    assert 0.98 < e["v_dt_pu"] < 1.04


def test_thermal_steady_state_matches_iec_closed_form():
    th = G.ThermalIEC(30.0)
    for _ in range(3000):
        out = th.step(1.0, 1.0)
    assert out["theta_o"] == pytest.approx(30 + 52, abs=0.2)
    assert out["theta_h"] == pytest.approx(30 + 52 + 23, abs=0.3)


def test_realtime_matches_v3_and_sends_frames():
    L = R.build_live_day(0, 67)
    dts = S.make_feeder(0)
    fd = S.draw_feeder_day(0, 67)
    ss2 = S.SCEN["SS2 + inverter extension (shortfall days)"]
    for i in range(12):
        c = S.dt_day(dts[i], fd, 0, 67, i)
        net, _, _ = S.build_net(dts[i], c, ss2, True, fd)
        live15 = L.dt_ts[i].bottom_up_kw.values.reshape(96, 15).mean(1)
        assert abs(live15.sum() - net.sum()) / abs(net.sum()) < 0.03      # same daily energy within 3%
    types = {m["type"] for m in L.messages}
    assert {"SCHEDULE", "ACK", "TELEMETRY"} <= types
    for m in L.messages[:50]:
        fr = bytes.fromhex(m["hex"])
        if m["type"] == "TELEMETRY":
            assert T.decode_telemetry(fr)["mac_ok"]
    win = slice(18 * 60 + 30, 21 * 60 + 30)
    assert R.verified_kw(L)[win].mean() > 50


@pytest.mark.skipif(not (ROOT / "results" / "forecast_summary.json").exists(), reason="run sim/forecasting.py")
def test_forecasts_beat_benchmarks():
    s = json.loads((ROOT / "results" / "forecast_summary.json").read_text())
    for p in (1, 2):
        m = s[f"solar_plant{p}"]["metrics"]
        assert m["pv_day_ahead"]["nrmse_pct"] < m["pv_day_ahead_persistence"]["nrmse_pct"]
        assert m["ghi_intraday_1h"]["nrmse_pct"] < m["ghi_intraday_1h_smart_persistence"]["nrmse_pct"]
    lm = s["load_kptcl"]["metrics"]
    assert lm["mape_p50_pct"] < lm["mape_seasonal_naive_pct"] and lm["mape_p50_pct"] < 6
