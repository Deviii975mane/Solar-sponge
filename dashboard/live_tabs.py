"""Solar Sponge dashboard - Live operations, Forecasting and How-it-works tabs.

Live operations replays one feeder-day from sim/realtime.py on a running clock (1-minute data,
real binary controller frames). Forecasting shows models trained on MEASURED data
(sim/forecasting.py). How it works documents the communication path and the loading formulas,
with calculators that call the same code the platform uses.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "sim"))
import grid_calcs as G  # noqa: E402
import realtime as R  # noqa: E402
import solar_sponge_sim_v3 as S  # noqa: E402
import telemetry as T  # noqa: E402

C = {"B1": "#257de0", "SS": "#00b894", "FC": "#6a4ce2", "PV": "#f2a600", "warn": "#f47230", "crit": "#ec4647",
     "grey": "#9a9a9a"}
KIND_LABEL = {"pump": "Tank pump", "erick_charger": "E-rickshaw charger", "inverter": "Home inverter"}


def _layout(fig, title, ytitle="", h=380):
    fig.update_layout(title=dict(text=title, y=0.97, yanchor="top"), height=h, margin=dict(l=10, r=10, t=70, b=30),
                      yaxis_title=ytitle, plot_bgcolor="white", hovermode="x unified",
                      legend=dict(orientation="h", y=1.0, x=0, yanchor="bottom"))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#e6e6e6")
    return fig


def _hours_axis(fig, row=None, col=None):
    kw = dict(row=row, col=col) if row else {}
    fig.update_xaxes(tickvals=list(range(0, 25, 3)), ticktext=[f"{x:02d}:00" for x in range(0, 25, 3)],
                     range=[0, 24], **kw)


def _hhmm(m):
    m = int(m) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


@st.cache_data(show_spinner="Simulating the feeder-day at 1-minute resolution...")
def live_day(seed, day, pv_source, pv_day_idx):
    L = R.build_live_day(seed, day, pv_source, pv_day_idx)
    verified = {i: R.verified_kw(L, i) for i in range(len(L.dts))}
    devs = pd.DataFrame([dict(device_id=d.device_id, dt=f"DT-{d.dt + 1:02d}", type=KIND_LABEL[d.kind],
                              status=d.status, stagger_min=d.stagger_min, rssi_dbm=round(d.rssi, 1),
                              snr_db=round(d.snr, 1), energy_kwh=round(d.power_w.sum() / 60000, 2))
                         for d in L.devices])
    dev_power = {d.device_id: d.power_w for d in L.devices}
    return dict(fd=L.fd, kva=[int(d["kva"]) for d in L.dts], dt_ts=L.dt_ts, feeder=L.feeder,
                messages=pd.DataFrame(L.messages), alarms=pd.DataFrame(L.alarm_log), devs=devs,
                dev_power=dev_power, request=L.request_kw, supply=L.supply_kw, pv_label=L.pv_label,
                verified=verified)


@st.cache_data
def event_days(seed):
    return [d for d in range(S.DAYS) if S.draw_feeder_day(seed, d)["event"]]


# =========================================================================== LIVE OPERATIONS
def render_live():
    st.markdown("**Realtime simulation of one feeder-day.** Every controller sends real 24-byte telemetry frames "
                "over a lossy LoRa link; every DT meter reports P, Q, V and I each minute; the platform computes "
                "loading, voltage, neutral current and IEC 60076-7 hot-spot temperature and raises alarms. "
                "Press **Start** and the clock runs.")
    c = st.columns([1, 1.2, 1.2, 1, 1])
    seed = c[0].selectbox("Feeder (seed)", range(5), key="lv_seed")
    days = event_days(seed)
    day = c[1].selectbox("Day", days, index=days.index(67) if (seed == 0 and 67 in days) else 0,
                         format_func=lambda d: f"day {d} ({S.season(d)}, shortfall)", key="lv_day")
    pv_src = c[2].radio("Rooftop PV", ["v3 model", "measured (India plant)"], key="lv_pv", horizontal=True)
    pv_idx = c[3].slider("Measured PV day", 0, 33, 20, key="lv_pvday",
                         disabled=pv_src.startswith("v3"), help="One of 34 measured days, 15 May-17 Jun 2020")
    speed = c[4].select_slider("Speed (sim min / s)", [1, 5, 15, 30, 60], value=15, key="lv_speed")
    L = live_day(seed, day, "measured" if pv_src.startswith("measured") else "model", pv_idx)
    ss = st.session_state
    key = (seed, day, pv_src, pv_idx)
    if ss.get("lv_key") != key:
        ss.lv_key, ss.lv_min, ss.lv_run = key, 17 * 60, False
    b = st.columns([1, 1, 1, 4])
    if b[0].button("▶ Start", width="stretch"):
        ss.lv_run = True
    if b[1].button("⏸ Pause", width="stretch"):
        ss.lv_run = False
    if b[2].button("⏮ 17:00", width="stretch"):
        ss.lv_min, ss.lv_run = 17 * 60, False
    jump = b[3].slider("Jump to time", 0, 1439, ss.lv_min, step=15, format="%d min", key=f"lv_jump_{key}",
                       help="Minutes after midnight")
    if jump != ss.get("lv_jump_prev", jump):
        ss.lv_min = jump
    ss.lv_jump_prev = jump
    focus = st.selectbox("Focus transformer", range(12), format_func=lambda i: f"DT-{i + 1:02d} ({L['kva'][i]} kVA)",
                         key="lv_focus")

    @st.fragment(run_every=1.0)
    def tick():
        if ss.lv_run:
            ss.lv_min = min(ss.lv_min + speed, 1439)
            if ss.lv_min >= 1439:
                ss.lv_run = False
        _live_view(L, ss.lv_min, focus)

    tick()


def _live_view(L, m, focus):
    fd = L["fd"]
    f = L["feeder"]
    in_win = 18.5 <= m / 60 < 21.5
    k_now = np.array([L["dt_ts"][i].k_pct.values[m] for i in range(12)])
    ver_now = sum(L["verified"][i][m] for i in range(12))
    msgs = L["messages"]
    recent = msgs[(msgs.minute > m - 15) & (msgs.minute <= m)]
    al = L["alarms"]
    al_now = al[(al.minute > m - 15) & (al.minute <= m)] if len(al) else al
    status = ("🔴 SHORTFALL WINDOW ACTIVE - schedules executing" if in_win and fd["event"]
              else "🟢 normal operation" + (" · shortfall event booked 18:30-21:30" if fd["event"] else ""))
    st.markdown(f"### 🕒 {_hhmm(m)} IST &nbsp; <span style='font-size:0.8em'>{status}</span>",
                unsafe_allow_html=True)
    k = st.columns(6)
    k[0].metric("Feeder load", f"{f.p_kw.values[m]:,.0f} kW", f"{f.p_kw.values[m] - f.b1_kw.values[m]:+,.0f} vs no SS",
                delta_color="inverse")
    k[1].metric("11 kV feeder current", f"{f.i_11kv_a.values[m]:.0f} A", f"{f.feeder_loading_pct.values[m]:.0f}% of 300 A",
                delta_color="off")
    k[2].metric("DTs above 100%", f"{int((k_now > 100).sum())} / 12", f"max {k_now.max():.0f}%", delta_color="off")
    k[3].metric("Verified flexibility now", f"{ver_now:,.0f} kW", "from controller telemetry", delta_color="off")
    k[4].metric("Frames, last 15 min", f"{len(recent):,}", f"{(recent.type == 'TELEMETRY').sum()} telemetry",
                delta_color="off")
    k[5].metric("Alarms, last 15 min", f"{len(al_now)}",
                f"{(al_now.level == 'CRITICAL').sum() if len(al_now) else 0} critical", delta_color="off")

    # ---- feeder chart: what has happened so far vs the day-ahead forecast
    h = f.hour.values
    fig = go.Figure()
    fig.add_scatter(x=h, y=f.fc_net_kw, name="day-ahead forecast", line=dict(color=C["FC"], dash="dot", width=1.5))
    fig.add_scatter(x=h[:m + 1], y=f.b1_kw[:m + 1], name="without Solar Sponge (B1)",
                    line=dict(color=C["grey"], width=1.2))
    fig.add_scatter(x=h[:m + 1], y=f.p_kw[:m + 1], name="measured (DT meters, sum)", line=dict(color=C["SS"], width=2.4))
    if fd["event"]:
        fig.add_hline(y=L["supply"], line_dash="dash", line_color="#191919",
                      annotation_text=f"supply available {L['supply']:,.0f} kW")
        fig.add_vrect(x0=18.5, x1=21.5, fillcolor="#f2a600", opacity=0.10, line_width=0)
    fig.add_vline(x=m / 60, line_color=C["crit"], line_width=1)
    _hours_axis(fig)
    st.plotly_chart(_layout(fig, f"Feeder, 12 DTs - PV: {L['pv_label']}", "kW", 330), width="stretch",
                    key="lv_feeder")

    # ---- DT tiles
    cols = st.columns(12)
    for i in range(12):
        d = L["dt_ts"][i]
        kk = d.k_pct.values[m]
        bg = C["crit"] if kk > 120 else C["warn"] if kk > 100 else "#2e9e6e" if kk > 70 else "#9ccfb5"
        cols[i].markdown(
            f"<div style='background:{bg};color:white;border-radius:6px;padding:6px 4px;text-align:center;"
            f"font-size:0.78em;line-height:1.25'><b>DT-{i + 1:02d}</b><br>{kk:.0f}%<br>{d.theta_h.values[m]:.0f}°C"
            f"<br>{100 * d.v_tail_pu.values[m]:.0f}% V</div>", unsafe_allow_html=True)
    st.caption("Tile: loading (% of kVA) · winding hot-spot (°C) · tail-end voltage (% of nominal). "
               "Green < 100%, orange 100-120%, red > 120%.")

    # ---- focus DT
    d = L["dt_ts"][focus]
    kva = L["kva"][focus]
    st.markdown(f"#### DT-{focus + 1:02d} · {kva} kVA")
    r = d.iloc[m]
    k = st.columns(6)
    k[0].metric("S = √(P²+Q²)", f"{r.s_kva:.1f} kVA", f"P {r.p_kw:.1f} kW · Q {r.q_kvar:.1f} kvar", delta_color="off")
    k[1].metric("Loading K = S/S_rated", f"{r.k_pct:.0f}%", f"headroom {r.headroom_kva:+.0f} kVA to 90%",
                delta_color="off")
    k[2].metric("Power factor", f"{r.pf:.3f}", "from load mix", delta_color="off")
    k[3].metric("Highest phase current", f"{max(r.i_r, r.i_y, r.i_b):.0f} A",
                f"R/Y/B {r.i_r:.0f}/{r.i_y:.0f}/{r.i_b:.0f} · N {r.i_n:.0f} A", delta_color="off")
    k[4].metric("Top-oil / hot-spot", f"{r.theta_o:.0f} / {r.theta_h:.0f} °C", f"ageing ×{r.ageing_rate:.2f}",
                delta_color="off")
    k[5].metric("Voltage DT / tail-end", f"{100 * r.v_dt_pu:.1f} / {100 * r.v_tail_pu:.1f}%",
                f"losses {r.loss_kw:.2f} kW", delta_color="off")
    sl = slice(0, m + 1)
    g1, g2 = st.columns(2)
    fig = go.Figure()
    for col, name, colr in [("res_kw", "homes", "#8fb3de"), ("shops_kw", "shops + clinic", "#b9a3e3"),
                            ("pumps_kw", "pumps", "#257de0"), ("erick_kw", "e-rickshaw charging", "#00b894")]:
        fig.add_scatter(x=d.hour[sl], y=d[col][sl], name=name, stackgroup="one", line=dict(width=0.5, color=colr))
    fig.add_scatter(x=d.hour[sl], y=d.inv_kw[sl] - d.pv_kw[sl], name="PV + inverter battery (−)",
                    fill="tozeroy", line=dict(width=0.5, color=C["PV"]))
    fig.add_scatter(x=d.hour[sl], y=d.p_kw[sl], name="net at DT (meter)", line=dict(color="#191919", width=1.5))
    _hours_axis(fig)
    g1.plotly_chart(_layout(fig, "What makes up the DT load (kW)", "kW", 380), width="stretch", key="lv_dt_mix")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=d.hour[sl], y=d.k_pct[sl], name="loading %", line=dict(color=C["crit"], width=2))
    fig.add_scatter(x=d.hour[sl], y=d.theta_h[sl], name="hot-spot °C (right)", line=dict(color=C["warn"], dash="dot"),
                    secondary_y=True)
    fig.add_hline(y=100, line_dash="dash", line_color=C["grey"])
    _hours_axis(fig)
    g2.plotly_chart(_layout(fig, "Loading (% of kVA) and winding hot-spot (°C)", "%", 380), width="stretch",
                    key="lv_dt_k")

    # ---- messages and alarms
    c1, c2 = st.columns([3, 2])
    mm = msgs[(msgs.dt == f"DT-{focus + 1:02d}") & (msgs.minute <= m)].tail(14).iloc[::-1]
    show = mm.assign(time=mm.minute.map(lambda x: ("D-1 " if x < 0 else "") + _hhmm(x)))[
        ["time", "dir", "type", "device", "kind", "bytes", "info", "hex"]]
    c1.markdown("**Air interface, this DT** (newest first; raw frames as received by the network server)")
    c1.dataframe(show, hide_index=True, width="stretch", height=300)
    tele = mm[mm.type == "TELEMETRY"]
    if len(tele):
        with c1.expander("Decode the newest telemetry frame"):
            fr = bytes.fromhex(tele.iloc[0].hex)
            st.code(f"hex  {fr.hex(' ')}\n" + json.dumps(T.decode_telemetry(fr), indent=1), language="json")
    c2.markdown("**Alarms (all DTs, newest first)**")
    if len(L["alarms"]):
        a = L["alarms"][L["alarms"].minute <= m].tail(14).iloc[::-1]
        c2.dataframe(a.assign(time=a.minute.map(_hhmm))[["time", "dt", "level", "text"]], hide_index=True,
                     width="stretch", height=300)
    devs = L["devs"][L["devs"].dt == f"DT-{focus + 1:02d}"].copy()
    devs["now_W"] = [int(L["dev_power"][x][m]) for x in devs.device_id]
    with st.expander(f"Controllers on DT-{focus + 1:02d}: {len(devs)} boxes "
                     f"({(devs.status == 'active').sum()} following schedule, {(devs.status == 'override').sum()} "
                     f"owner override, {(devs.status == 'offline').sum()} offline - appliance runs as before)"):
        st.dataframe(devs, hide_index=True, width="stretch")


# =========================================================================== FORECASTING
@st.cache_data
def fc_data():
    return dict(summary=json.loads((RES / "forecast_summary.json").read_text()),
                solar=pd.read_csv(RES / "forecast_solar_15min.csv", parse_dates=["ts", "date"]),
                load=pd.read_csv(RES / "forecast_load_hourly.csv", parse_dates=["ts"]))


def render_forecast():
    if not (RES / "forecast_summary.json").exists():
        st.error("Run `python sim/forecasting.py` first.")
        return
    D = fc_data()
    sm = D["summary"]
    st.info("These forecasts are trained and back-tested on **measured data**, not the synthetic feeder: "
            "15-min irradiance and inverter output from two Indian PV plants (May-Jun 2020) and Karnataka's hourly "
            "grid load from KPTCL load-curve reports (2016-Aug 2026). Sources in docs/data_sources.md.")
    st.subheader("☀️ Solar: day-ahead and 1-hour-ahead")
    s1 = sm["solar_plant1"]["metrics"]
    k = st.columns(5)
    k[0].metric("Day-ahead PV error (nRMSE)", f"{s1['pv_day_ahead']['nrmse_pct']:.1f}%",
                f"persistence {s1['pv_day_ahead_persistence']['nrmse_pct']:.1f}%", delta_color="off")
    k[1].metric("Skill vs persistence", f"{s1['skill_pv_da_vs_persistence_pct']:+.0f}%", "day-ahead, plant 1",
                delta_color="off")
    k[2].metric("1-h-ahead irradiance skill", f"{s1['skill_ghi_1h_vs_smart_persistence_pct']:+.0f}%",
                "vs smart persistence", delta_color="off")
    k[3].metric("Irradiance → PV model fit", f"R² {sm['solar_plant1']['pv_model']['r2']:.3f}",
                f"γ {100 * sm['solar_plant1']['pv_model']['gamma_per_C']:.2f} %/°C", delta_color="off")
    k[4].metric("Daily PV energy error", f"{s1['daily_energy_mape_pct']:.1f}%", f"{s1['test_days']} test days",
                delta_color="off")
    sol = D["solar"]
    c1, c2 = st.columns([1, 3])
    plant = c1.radio("Plant", [1, 2], format_func=lambda p: f"Plant {p}" + (" (some inverters faulty)" if p == 2 else ""))
    tdays = sorted(sol[(sol.plant == plant) & sol.test].date.dt.date.unique())
    dsel = c1.selectbox("Test day (not used for training)", tdays, index=min(5, len(tdays) - 1))
    kwp = c1.number_input("Scale to rooftop PV (kWp on one DT)", 10, 300, 45, 5,
                          help="A 160 kVA DT has ~15 rooftop systems of 3 kWp in the model")
    x = sol[(sol.plant == plant) & (sol.date.dt.date == dsel)]
    hh = x.tod / 4
    sc = kwp * 0.9
    g1, g2 = c2.columns(2)
    fig = go.Figure()
    fig.add_scatter(x=hh, y=x.pv_da_p90 * sc, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=hh, y=x.pv_da_p10 * sc, fill="tonexty", fillcolor="rgba(106,76,226,0.15)", line=dict(width=0),
                    name="P10-P90")
    fig.add_scatter(x=hh, y=x.pv_persist * sc, name="persistence", line=dict(color=C["grey"], dash="dot"))
    fig.add_scatter(x=hh, y=x.pv_da * sc, name="day-ahead", line=dict(color=C["FC"], width=2))
    fig.add_scatter(x=hh, y=x.pv_pu * sc, name="measured", line=dict(color="#191919", width=2))
    fig2 = go.Figure()
    fig2.add_scatter(x=hh, y=x.ghi_cs, name="clear-sky", line=dict(color=C["PV"], dash="dash"))
    fig2.add_scatter(x=hh, y=x.ghi_da, name="day-ahead", line=dict(color=C["FC"]))
    fig2.add_scatter(x=hh, y=x.ghi_1h, name="1 h ahead", line=dict(color=C["SS"]))
    fig2.add_scatter(x=hh, y=x.ghi, name="measured", line=dict(color="#191919"))
    for ff in (fig, fig2):
        ff.update_xaxes(range=[5, 19.5], tickvals=list(range(6, 20, 2)), ticktext=[f"{v:02d}:00" for v in range(6, 20, 2)])
    g1.plotly_chart(_layout(fig, f"PV on a {kwp} kWp DT (kW)", "kW", 380), width="stretch")
    g2.plotly_chart(_layout(fig2, "Irradiance (W/m²)", "W/m²", 380), width="stretch")
    rows = []
    for p in (1, 2):
        m_ = sm[f"solar_plant{p}"]["metrics"]
        for key, lab in [("pv_day_ahead", "PV day-ahead (model)"), ("pv_day_ahead_persistence", "PV day-ahead persistence"),
                         ("pv_model_on_measured_ghi", "PV model on measured irradiance"),
                         ("ghi_day_ahead", "Irradiance day-ahead"), ("ghi_intraday_1h", "Irradiance 1 h ahead"),
                         ("ghi_intraday_1h_smart_persistence", "Irradiance 1 h smart persistence")]:
            rows.append({"plant": p, "forecast": lab, **{kk: round(vv, 1) for kk, vv in m_[key].items()}})
    with st.expander("Error table (test days, daylight only; % of capacity or of 1,000 W/m²)"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"P10-P90 band coverage on test days: plant 1 {s1['pv_band_p10_p90_coverage_pct']:.0f}%, plant 2 "
                   f"{sm['solar_plant2']['metrics']['pv_band_p10_p90_coverage_pct']:.0f}% (target 80%; band calibrated "
                   "on 7 training days only, so it is too narrow - more history fixes this).")

    st.subheader("⚡ Load: day-ahead, issued 16:00 the day before")
    lm = sm["load_kptcl"]["metrics"]
    k = st.columns(5)
    k[0].metric("Hourly MAPE (P50)", f"{lm['mape_p50_pct']:.1f}%", f"same hour last week {lm['mape_seasonal_naive_pct']:.1f}%",
                delta_color="off")
    k[1].metric("Evening 18-22 h MAPE", f"{lm['evening_18_22_mape_pct']:.1f}%", "the hours Solar Sponge sells",
                delta_color="off")
    k[2].metric("Daily peak MAPE", f"{lm['daily_peak_mape_pct']:.1f}%", "", delta_color="off")
    k[3].metric("P10-P90 coverage", f"{lm['band_p10_p90_coverage_pct']:.0f}%", "target 80%", delta_color="off")
    k[4].metric("Test period", f"{lm['test_hours']:,} h", "Jan-Aug 2026, unseen", delta_color="off")
    ld = D["load"]
    c1, c2 = st.columns([1, 3])
    dmin, dmax = ld.ts.min().date(), ld.ts.max().date()
    start = c1.date_input("Week starting", pd.Timestamp("2026-04-13").date(), min_value=dmin, max_value=dmax)
    w = ld[(ld.ts >= pd.Timestamp(start)) & (ld.ts < pd.Timestamp(start) + pd.Timedelta(days=7))]
    c1.markdown("**Model:** gradient-boosted trees on calendar features and the load known at 16:00 on D-1 "
                "(D-1 up to 15:00, D-2, D-7, D-14 same hour), predicting load relative to last week's mean so it "
                "keeps up with Karnataka's demand growth. Quantile loss gives P10 / P90.")
    fig = go.Figure()
    fig.add_scatter(x=w.ts, y=w.p90, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=w.ts, y=w.p10, fill="tonexty", fillcolor="rgba(106,76,226,0.15)", line=dict(width=0),
                    name="P10-P90")
    fig.add_scatter(x=w.ts, y=w.seasonal_naive, name="same hour last week", line=dict(color=C["grey"], dash="dot"))
    fig.add_scatter(x=w.ts, y=w.p50, name="day-ahead P50", line=dict(color=C["FC"], width=2))
    fig.add_scatter(x=w.ts, y=w.actual, name="measured (KPTCL)", line=dict(color="#191919", width=2))
    c2.plotly_chart(_layout(fig, "Karnataka grid load, MW", "MW", 380), width="stretch")

    st.subheader("🔗 From forecasts to the day-ahead offer and stress list")
    st.markdown(
        "For each DT the platform forecasts **net load = load forecast − rooftop PV forecast**, converts it to kVA "
        "with the DT's measured power factor and divides by the rating. Hours above 100% put the DT on the "
        "**stress list** the DISCOM receives at 17:00; the binomial device model then sizes the P50 / P90 offer. "
        "In the pilot the same load model is retrained on each DT meter's own 15-minute history (RDSS AMI); here "
        "the state-level model shows the method and accuracy on real data.")
    seed, day = 0, 67
    L = live_day(seed, day, "measured", 20)
    rows = []
    for i in range(12):
        d = L["dt_ts"][i]
        pf_typ = float(d.pf[(d.hour >= 17) & (d.hour < 23)].mean())   # DT's typical evening PF
        fk = d.fc_net_kw.abs() / pf_typ / L["kva"][i] * 100
        rows.append({"DT": f"DT-{i + 1:02d}", "kVA": L["kva"][i], "forecast peak loading %": round(fk.max(), 0),
                     "forecast hours > 100%": round((fk > 100).sum() / 60, 1),
                     "actual peak loading %": round(d.k_pct.max(), 0),
                     "actual hours > 100%": round((d.k_pct > 100).sum() / 60, 1)})
    df = pd.DataFrame(rows).sort_values("forecast peak loading %", ascending=False)
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption("Seed 0, day 67 (demo shortfall day) with measured PV; 'actual' is the realtime simulation with "
               "Solar Sponge running. Synthetic feeder.")


# =========================================================================== HOW IT WORKS
ARCH = """
digraph G {
  rankdir=LR; splines=true; nodesep=0.35; ranksep=0.5;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, fillcolor="#f4f7fb", color="#9db4d0"];
  edge [fontname="Helvetica", fontsize=8, color="#6b7c93"];
  subgraph cluster_home { label="Behind each DT (last mile)"; style="rounded,dashed"; color="#c9d4e2"; fontsize=10;
    pump [label="Pump controller\\nrelay/contactor · CT · float"];
    erick [label="Charger controller\\n16 A smart socket / garage box"];
    inv [label="Inverter controller\\n(approved models)"];
    dtm [label="RDSS DT meter\\nP, Q, V, I per phase", fillcolor="#fff6e0"];
  }
  gw [label="LoRaWAN gateway\\non DT pole / DCU\\n(or 4G/NB-IoT direct)", fillcolor="#e7f7f1"];
  subgraph cluster_cloud { label="Solar Sponge platform"; style="rounded"; color="#c9d4e2"; fontsize=10;
    ns [label="Network server\\n(ChirpStack) + join server"];
    mq [label="MQTT broker\\nTLS, per-DT topics"];
    ing [label="Ingest + decode\\nHMAC check · dedupe"];
    ts [label="Time-series store\\n1-min DT, 15-min device"];
    calc [label="Loading engine\\nK, V, I_N, IEC hot-spot"];
    fc [label="Forecast + offer\\nload − PV · P50/P90"];
    sch [label="Scheduler\\nsign · stagger · 19:00"];
    ver [label="Verification\\ntelemetry kWh · DiD"];
  }
  derms [label="DISCOM ADMS / DERMS\\n(OpenADR 2.0b VEN\\nor IEEE 2030.5)", fillcolor="#fde8e8"];
  mdms [label="AMI head-end / MDMS", fillcolor="#fde8e8"];
  sms [label="SMS / IVR\\nhousehold notice"];
  pump -> gw [label="uplink 24 B / 15 min"]; erick -> gw; inv -> gw;
  gw -> pump [label="schedule 35 B / day", style=dashed];
  gw -> ns [label="UDP/Basics Station\\nover 4G backhaul"]; ns -> mq; mq -> ing; ing -> ts; ts -> calc; ts -> ver;
  dtm -> mdms [label="DLMS/COSEM via DCU"]; mdms -> ts [label="REST / CIM, 15 min"];
  calc -> fc; fc -> derms [label="offers, stress list 17:00"]; derms -> sch [label="event request 18:00"];
  sch -> mq [label="signed schedules"]; ver -> derms [label="verified kW / kWh"]; sch -> sms;
}
"""


def render_how():
    st.subheader("1 · How controllers talk to the central platform")
    st.graphviz_chart(ARCH, width="stretch")
    st.markdown("""
**Physical path.** Each box has a LoRa radio (865-867 MHz, the licence-exempt band in India) or a 4G/NB-IoT modem.
LoRa boxes talk to one gateway per DT pole (or the RDSS data-concentrator unit if it has a LoRa card); the gateway
backhauls over 4G to a LoRaWAN network server. 4G boxes skip the gateway and publish over MQTT/TLS directly.
Both paths end on the same MQTT topics (`solarsponge/<feeder>/<dt>/uplink`), so the platform does not care which
radio a box has.

**What travels.** Small fixed binary frames (below), not JSON: a telemetry frame is 24 bytes, a day's schedule is 35.
That keeps airtime under 0.3 s per uplink at SF9, so 11 boxes per DT use well under 1% of one channel.

**Offline-first.** The schedule is stored on the box and run from its own real-time clock, so the event happens even if
the network is down on the evening itself. Safety rules on the box (tank low → run, morning-ready for chargers,
low-voltage hold) and the owner's override button always win. If a box gets no valid schedule it does nothing, and
the relay is normally-closed, so the appliance runs as it does today.

**Security.** LoRaWAN encrypts every frame with AES-128 session keys; on top of that each frame carries an
HMAC-SHA256 tag with a per-device key and a sequence number, so a box only accepts schedules signed by the platform and
newer than the last one (no replay). Settlement uses only frames that pass the check.
""")
    st.markdown("**Daily cycle**")
    st.dataframe(pd.DataFrame([
        ("D-1 16:00", "Platform", "Load and PV forecasts per DT from AMI history + weather (Forecasting tab)"),
        ("D-1 17:00", "Platform → DERMS", "Day-ahead offer per DT (P50, P90 commitment) and stress list (OpenADR EiOpt / 2030.5 DER program)"),
        ("D-1 18:00", "DERMS → Platform", "Event request: window and kW per DT (OpenADR EiEvent)"),
        ("D-1 19:00", "Platform → boxes", "SCHEDULE downlink per box (96-slot bitmap, window, stagger), ACK uplink; SMS/IVR to owner"),
        ("D 00:00-24:00", "Boxes", "Run from local clock; TELEMETRY every 15 min and on every relay change"),
        ("D, each minute", "DT meter → MDMS → Platform", "P, Q, V, I per phase; platform recomputes loading, voltage, hot-spot"),
        ("D+1", "Platform → DERMS", "Verified kW per DT per event from telemetry (OpenADR EiReport); seasonal DiD audit"),
    ], columns=["When", "Who", "What"]), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.markdown("**Frame layouts** (big-endian)")
    c1.dataframe(pd.DataFrame([
        ("TELEMETRY 0x11 · up · 24 B", "type 1 · device_id 4 · unix time 4 · flags 1 · power W 2 · energy Wh 4 · voltage dV 2 · counter 2 · HMAC 4"),
        ("SCHEDULE 0x21 · down · 35 B", "type 1 · device_id 4 · day 2 · 96-slot bitmap 12 · event 1 · window start/end 2 · max dkW 1 · stagger s 2 · seq 2 · HMAC 8"),
        ("ACK 0x13 · up · 14 B", "type 1 · device_id 4 · seq 2 · status 1 · time 4 · HMAC 2"),
        ("HEARTBEAT 0x12 · up · 12 B", "type 1 · device_id 4 · time 4 · fw/health 1 · HMAC 2"),
    ], columns=["Message", "Fields (bytes)"]), hide_index=True, width="stretch")
    c1.caption("Flags bits: relay_on · schedule_active · owner_override · tank_full · tank_low · low_voltage_hold · "
               "offline_mode · event_day")
    c2.markdown("**LoRa time-on-air per frame (ms)**, Semtech formula, BW 125 kHz, CR 4/5, +13 B LoRaWAN header")
    c2.dataframe(pd.DataFrame(T.link_budget_table()), hide_index=True, width="stretch")
    up_ms = T.lora_airtime_ms(24, 9)
    c2.caption(f"Per box per day at SF9: 96 telemetry + ~8 change reports ≈ {104 * up_ms / 1000:.0f} s on air "
               f"({100 * 104 * up_ms / 86_400_000:.2f}% duty cycle). 11 boxes per DT ≈ "
               f"{11 * 104 * up_ms / 1000:.0f} s/day on one gateway.")
    with st.expander("Try it: encode and decode a frame"):
        a = st.columns(4)
        did = a[0].number_input("device_id", 0, 2 ** 32 - 1, 10_000_123)
        pw = a[1].number_input("power (W)", 0, 65535, 750)
        vv = a[2].number_input("voltage (V)", 150.0, 280.0, 231.4)
        on = a[3].checkbox("relay on", True)
        fr = T.encode_telemetry(int(did), 1_780_000_000, T.pack_flags(relay_on=on, schedule_active=True), pw,
                                1234, vv, 42)
        st.code(f"{len(fr)} bytes: {fr.hex(' ')}\n" + json.dumps(T.decode_telemetry(fr), indent=1), language="json")

    st.subheader("2 · How the platform calculates transformer and network loading")
    st.markdown("Two independent paths every interval, compared so faults show up:")
    c1, c2 = st.columns(2)
    c1.markdown("**Top-down, measured (DT meter, per phase φ = R, Y, B)**")
    c1.latex(r"S_\varphi = V_\varphi I_\varphi,\quad P_\varphi = S_\varphi\cos\theta_\varphi,\quad Q_\varphi = S_\varphi\sin\theta_\varphi")
    c1.latex(r"S = \sqrt{\big(\textstyle\sum P_\varphi\big)^2 + \big(\sum Q_\varphi\big)^2},\qquad K = \dfrac{S}{S_\text{rated}}")
    c1.latex(r"I_N = \big|\,I_R\angle(0-\theta_R) + I_Y\angle(-120^\circ-\theta_Y) + I_B\angle(120^\circ-\theta_B)\big|")
    c2.markdown("**Bottom-up, modelled (load classes + telemetry)**")
    c2.latex(r"P_\text{net} = P_\text{homes} + P_\text{shops} + P_\text{pumps} + P_\text{chargers} - P_\text{inverter} - P_\text{PV}")
    c2.latex(r"Q = \sum_c P_c \tan(\cos^{-1}\text{PF}_c)")
    c2.caption("Class power factors: homes 0.92 · shops 0.90 · pumps 0.80 · chargers 0.97 · PV at unity. "
               "PV cuts P but not Q, so a DT's PF drops at midday.")
    c2.latex(r"\text{unexplained} = P_\text{meter} - P_\text{net}\;\Rightarrow\;\text{meter fault, theft, or a box reporting wrongly}")
    st.markdown("**Voltage, losses and thermal state**")
    c1, c2 = st.columns(2)
    c1.latex(r"\Delta V_{\varphi,\text{pu}} \approx R_\text{pu}\,\frac{P_\varphi}{S_\text{rated}/3} + X_\text{pu}\,\frac{Q_\varphi}{S_\text{rated}/3},\quad V_\varphi = (1.04 - \Delta V_\varphi)\,V_\text{nom}")
    c1.latex(r"V_\text{tail} \approx V_\text{DT} - 0.06\,K\,(\cos\theta + 0.5\sin\theta)\quad\text{(lumped LT line)}")
    c1.latex(r"P_\text{loss} = S_\text{rated}\,(0.0025 + 0.016\,K^2)")
    c1.latex(r"I_\text{11kV} = \frac{\sum S_\text{DT} + \sum P_\text{loss}/0.92}{\sqrt{3}\cdot 11\,\text{kV}}")
    c2.latex(r"\frac{d\theta_o}{dt} = \frac{1}{k_{11}\tau_o}\Big[\Delta\theta_{or}\Big(\frac{1+RK^2}{1+R}\Big)^x - (\theta_o-\theta_a)\Big]")
    c2.latex(r"\frac{d\Delta\theta_{h}}{dt} = \frac{1}{k_{22}\tau_w}\big[H g_r K^y - \Delta\theta_h\big],\quad \theta_h = \theta_o + \Delta\theta_h")
    c2.latex(r"V_\text{ageing} = 2^{(\theta_h - 98)/6}")
    c2.caption("IEC 60076-7, ONAN: Δθ_or 52 K, R 6, x 0.8, τ_o 180 min, Hg_r 23 K, y 1.6, τ_w 4 min, k11 1, k22 2. "
               "Same constants as the v3 model, stepped every minute.")
    st.markdown("**Calculator** - the same function the live view calls")
    a = st.columns(6)
    kva = a[0].selectbox("DT rating (kVA)", [100, 160, 200], index=1)
    p = a[1].number_input("P (kW)", -200.0, 400.0, 150.0, 5.0)
    pf = a[2].slider("Load PF", 0.70, 1.00, 0.92, 0.01)
    rr = a[3].slider("Phase R share", 0.20, 0.50, 0.38, 0.01)
    yy = a[4].slider("Phase Y share", 0.20, 0.50, 0.33, 0.01)
    amb = a[5].slider("Ambient °C", 10, 45, 36)
    bb = max(1 - rr - yy, 0.05)
    q = abs(p) * np.tan(np.arccos(pf))
    e = G.dt_electrical(p, q, kva, [rr, yy, bb])
    th = G.ThermalIEC(amb)
    trace = [th.step(e["k"], 1.0) for _ in range(600)]
    k = st.columns(6)
    k[0].metric("S", f"{e['s_kva']:.1f} kVA")
    k[1].metric("Loading K", f"{100 * e['k']:.0f}%")
    k[2].metric("Highest phase current", f"{e['i_ph'].max():.0f} A",
                f"R/Y/B {e['i_ph'][0]:.0f}/{e['i_ph'][1]:.0f}/{e['i_ph'][2]:.0f} · rated {e['i_rated']:.0f}",
                delta_color="off")
    k[3].metric("Neutral current", f"{e['i_n']:.0f} A", f"imbalance {e['imbalance_pct']:.0f}%", delta_color="off")
    k[4].metric("Voltage DT / tail", f"{100 * e['v_dt_pu']:.1f}/{100 * e['v_tail_pu']:.1f}%")
    k[5].metric("Hot-spot after 10 h", f"{trace[-1]['theta_h']:.0f} °C", f"ageing ×{trace[-1]['ageing_rate']:.1f}",
                delta_color="off")
    fig = go.Figure()
    fig.add_scatter(x=np.arange(600) / 60, y=[t_["theta_h"] for t_ in trace], name="hot-spot θh")
    fig.add_scatter(x=np.arange(600) / 60, y=[t_["theta_o"] for t_ in trace], name="top-oil θo")
    fig.add_hline(y=98, line_dash="dash", annotation_text="98 °C = normal ageing")
    st.plotly_chart(_layout(fig, "Step response: constant load from a cold start", "°C", 300).update_xaxes(
        title="hours"), width="stretch")
    st.caption("Voltage and phase currents are approximations added for operations; the v3 results (deck numbers) "
               "use DT kVA loading and the thermal model only. Details: docs/loading_calculations.md.")
