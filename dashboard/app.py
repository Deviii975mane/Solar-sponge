"""Solar Sponge - DISCOM Grid Saathi view (Streamlit).

Reads the precomputed results in results/ and, for the Day-ahead tab, recomputes a single
feeder-day with the unchanged v3 model in sim/. The Live operations tab replays a feeder-day
at 1-minute resolution (sim/realtime.py); the Forecasting tab shows models trained on measured
data (sim/forecasting.py); How it works documents communication and loading calculations.
MODELLED RESULTS ON A SYNTHETIC FEEDER - NOT FIELD DATA (forecasts excepted, see that tab).

Run locally:  streamlit run dashboard/app.py
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "sim"))
import solar_sponge_sim_v3 as S  # noqa: E402

sys.path.insert(0, str(ROOT / "dashboard"))
import live_tabs as LT  # noqa: E402

B1n, SS1n, SS2n, SS3n, B0n = ("B1 Existing tools (ToD + behavioural DR)", "SS1 Core: pumps + e-rickshaws",
                               "SS2 + inverter extension (shortfall days)",
                               "SS3 + 25 kWh battery on 3 most stressed DTs", "B0 Today")
C = {"B0": "#9a9a9a", "B1": "#257de0", "SS1": "#f47230", "SS2": "#00b894", "SS3": "#6a4ce2"}
BANNER = "Modelled results on a synthetic feeder, not field data."

st.set_page_config(page_title="Solar Sponge - DISCOM Grid Saathi view", page_icon="☀️", layout="wide")


# ---------------------------------------------------------------- data
@st.cache_data
def load():
    j = lambda n: json.loads((RES / n).read_text())  # noqa: E731
    d = dict(summary=j("v3_summary.json"), extras=j("v3_extras_summary.json"), energy=j("v3_energy.json"),
             econ=pd.read_csv(RES / "v3_economics.csv"))
    for name in ("v3_worked_evening.json", "v3_avg_day_profiles.json"):
        d[name] = j(name) if (RES / name).exists() else None
    p = RES / "v3_verify_events_output.txt"
    d["verify"] = None
    if p.exists():
        txt = p.read_text().strip().replace("np.float64(", "(")
        try:
            d["verify"] = ast.literal_eval(txt)
        except (ValueError, SyntaxError):
            d["verify"] = {"raw": p.read_text()}
    return d


@st.cache_data
def feeder_table(seed):
    rows = []
    for i, d in enumerate(S.make_feeder(seed)):
        homes = d["n_li"] + d["n_inv"] + d["n_pump"]
        rows.append(dict(DT=f"DT-{i + 1:02d}", kVA=int(d["kva"]), stress_rank=d["stress_rank"] + 1,
                         homes_per_kVA=round(homes / d["kva"], 2), homes=homes,
                         lifeline_homes=d["n_li"], inverter_homes=d["n_inv"], pumps=d["n_pump"],
                         e_rickshaws=d["n_erick"], shops=d["n_shop"], rooftop_PV=d["n_roof"],
                         enrolled_pumps=int(d["enr_pump"]), enrolled_erick=int(d["enr_erick"]),
                         enrolled_inverters=int(d["enr_inv"])))
    return pd.DataFrame(rows)


@st.cache_data
def event_days(seed):
    return [day for day in range(S.DAYS) if S.draw_feeder_day(seed, day)["event"]]


@st.cache_data
def one_day(seed, day):
    """One feeder-day, all 12 DTs equipped (same set-up as v3_extras.py worked evening)."""
    dts = S.make_feeder(seed)
    fd = S.draw_feeder_day(seed, day)
    b1, ss2, cfs, offers = [], [], [], []
    for i, dt in enumerate(dts):
        c = S.dt_day(dt, fd, seed, day, i)
        nb, cf, _ = S.build_net(dt, c, S.SCEN[B1n], True, fd)
        ns, _, _ = S.build_net(dt, c, S.SCEN[SS2n], True, fd)
        b1.append(nb); ss2.append(ns); cfs.append(cf)
        o = S.offer(dt, S.SCEN[SS2n])
        offers.append(dict(DT=f"DT-{i + 1:02d}", kVA=int(dt["kva"]), P50_kW=float(o["p50"]),
                           P90_commitment_kW=float(o["p90"]),
                           modelled_delivery_kW=float((nb[S.WINDOW] - ns[S.WINDOW]).mean())))
    cf_f = sum(cfs)
    req = fd["req_frac"] * cf_f[S.WINDOW].mean()
    return dict(fd={k: (float(v) if not isinstance(v, str) else v) for k, v in fd.items()},
                b1=sum(b1).tolist(), ss2=sum(ss2).tolist(), target=float(cf_f[S.WINDOW].mean() - req),
                request=float(req), offers=pd.DataFrame(offers))


D = load()
summ, extras, energy, econ = D["summary"], D["extras"], D["energy"], D["econ"]
H = summ["headline"]
hours = np.arange(S.STEPS) * S.DT_H


def rs(v, sign=True):
    """Format rupees as +Rs 1,234 / -Rs 1,234."""
    return f"{'+' if v >= 0 and sign else ('-' if v < 0 else '')}₹{abs(v):,.0f}"


def fig_layout(fig, title, ytitle, h=420):
    fig.update_layout(title=dict(text=title, y=0.97, yanchor="top"), height=h,
                      margin=dict(l=10, r=10, t=90, b=40), yaxis_title=ytitle,
                      plot_bgcolor="white", legend=dict(orientation="h", y=1.0, x=0, yanchor="bottom"),
                      hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#e6e6e6")
    return fig


def window_band(fig):
    fig.update_xaxes(tickvals=list(range(0, 25, 3)), ticktext=[f"{x:02d}:00" for x in range(0, 25, 3)],
                     range=[0, 24])
    fig.add_vrect(x0=18.5, x1=21.5, fillcolor="#f2a600", opacity=0.10, line_width=0,
                  annotation_text="shortfall window 18:30-21:30", annotation_position="top left")


# ---------------------------------------------------------------- header
st.title("☀️ Solar Sponge - DISCOM Grid Saathi view")
st.caption("Schneider Electric Yuva Yodha Energy Tech Hackathon - Challenge 03: Grid Reliability & "
           "Renewable Intermittency. 12-DT synthetic feeder, 15-min steps, 365 days x 5 seeds.")
st.warning(f"⚠️ {BANNER} All numbers come from the v3 simulation in this repo.")

tabs = st.tabs(["Overview", "🔴 Live operations", "Forecasting (measured data)", "How it works",
                "Feeder map", "Day-ahead", "Shortfall day", "Robustness", "Verification", "Economics"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    ll = extras["lifeline"]
    net_row = econ[(econ.scenario == SS1n) & (econ.case == "lean") & (econ.gap == 6)
                   & (econ.controller == 2500) & (econ.dt_value == 400_000)].iloc[0]
    k = st.columns(5)
    k[0].metric("DISCOM request met", f"{H['request_share_SS2'][0]:.0f}%",
                f"from {H['request_share_B1'][0]:.0f}% (B1) with SS2")
    k[1].metric("DT hours >120% load", f"-{H['ov120_reduction_SS1_vs_B1_pct'][0]:.0f}%",
                f"-{H['ov120_reduction_SS1_vs_B1_pct'][0]:.1f}% SS1 vs B1", delta_color="inverse")
    k[2].metric("DT insulation ageing", f"-{H['ageing_reduction_SS1_vs_B1_pct'][0]:.0f}%",
                f"-{H['ageing_reduction_SS1_vs_B1_pct'][0]:.1f}% SS1 vs B1", delta_color="inverse")
    k[3].metric("Discretionary load kept", f"{ll['SS2']['discretionary_kept_pct']:.0f}%",
                f"from {ll['B1']['discretionary_kept_pct']:.0f}% (B1), shortfall windows")
    k[4].metric("Net value per DT/yr", rs(round(net_row.net, -2)), "SS1 lean, ₹6/kWh price gap")
    st.markdown(
        "**How it works:** a ₹2,500 controller on each enrolled pump, e-rickshaw charger and (on shortfall days) "
        "home inverter -> day-ahead flexibility offer per distribution transformer (P50 + P90 commitment) -> "
        "DISCOM dispatches on shortfall evenings -> delivery verified from controller telemetry per event and a "
        "seasonal difference-in-differences audit against control DTs.")
    if D["v3_avg_day_profiles.json"]:
        p = D["v3_avg_day_profiles.json"]
        fig = go.Figure()
        for s in ("B1", "SS1", "SS2"):
            fig.add_scatter(x=p["hours"], y=p[s], name=s, line=dict(color=C[s], width=2),
                            hovertemplate="%{y:.1f} kW")
        window_band(fig)
        st.plotly_chart(fig_layout(fig, "Average day, mean DT load (kW) - evening load moves to solar hours",
                                   "kW per DT"), width="stretch")
    e = pd.DataFrame({s: {"Evening 18-22h (kWh/DT/day)": energy[s]["eve"],
                          "Solar 10-14h (kWh/DT/day)": energy[s]["sol"],
                          "Evening shift (kWh/yr/DT)": energy[s].get("eve_shift_kwh_yr_per_dt", 0.0)}
                      for s in ("B1", "SS1", "SS2")}).T.round(1)
    st.dataframe(e, width="stretch")

# ---------------------------------------------------------------- live / forecasting / how it works
with tabs[1]:
    LT.render_live()
with tabs[2]:
    LT.render_forecast()
with tabs[3]:
    LT.render_how()

# ---------------------------------------------------------------- feeder map
with tabs[4]:
    seed = st.selectbox("Synthetic feeder (seed)", range(5), key="map_seed")
    ft = feeder_table(seed)
    st.markdown(f"**{len(ft)} distribution transformers, {ft.homes.sum():,} homes, "
                f"{ft.kVA.sum():,} kVA installed.** Stress rank 1 = highest homes per kVA "
                "(rank used for battery siting in SS3).")
    cols = st.columns(6)
    cmap = ["#08306b", "#08519c", "#2171b5", "#4292c6", "#6baed6", "#9ecae1",
            "#c6dbef", "#c6dbef", "#deebf7", "#deebf7", "#f7fbff", "#f7fbff"]
    for i, r in ft.iterrows():
        bg = cmap[r.stress_rank - 1]
        fg = "white" if r.stress_rank <= 5 else "#191919"
        cols[i % 6].markdown(
            f"<div style='background:{bg};color:{fg};border-radius:8px;padding:10px;margin-bottom:10px'>"
            f"<b>{r.DT}</b> - {r.kVA} kVA<br>stress rank <b>{r.stress_rank}</b><br>"
            f"{r.homes} homes ({r.homes_per_kVA}/kVA)<br>pumps {r.pumps} · e-rick {r.e_rickshaws}<br>"
            f"inverters {r.inverter_homes} · PV {r.rooftop_PV}</div>", unsafe_allow_html=True)
    srt = ft.sort_values("stress_rank")
    fig = go.Figure(go.Bar(x=srt.DT, y=srt.homes_per_kVA, marker_color=[cmap[r - 1] for r in srt.stress_rank],
                           text=srt.kVA.astype(str) + " kVA", hovertemplate="%{x}: %{y} homes/kVA"))
    st.plotly_chart(fig_layout(fig, "Homes per kVA, sorted by stress rank", "homes per kVA", 360),
                    width="stretch")
    st.dataframe(ft.set_index("DT"), width="stretch")

# ---------------------------------------------------------------- day-ahead
with tabs[5]:
    c1, c2 = st.columns([1, 3])
    seed_d = c1.selectbox("Seed", range(5), key="da_seed")
    days = event_days(seed_d)
    default = days.index(67) if (seed_d == 0 and 67 in days) else 0
    day = c1.selectbox(f"Shortfall (event) day - {len(days)} this year", days, index=default,
                       format_func=lambda d: f"day {d} ({S.season(d)})")
    res = one_day(seed_d, day)
    fd = res["fd"]
    c1.markdown(f"**Season:** {fd['season']}  \n**Clear-sky index:** {fd['clear']:.2f}  \n"
                f"**DISCOM request:** {res['request']:,.0f} kW  \n"
                f"**Behavioural DR responds:** {'yes' if fd['bdr_ok'] else 'no'}")
    o = res["offers"]
    c1.metric("Feeder offer P50", f"{o.P50_kW.sum():,.0f} kW")
    c1.metric("Feeder P90 commitment", f"{o.P90_commitment_kW.sum():,.0f} kW")
    c1.metric("Modelled delivery (SS2 vs B1)", f"{o.modelled_delivery_kW.sum():,.0f} kW")
    fig = go.Figure()
    fig.add_scatter(x=hours, y=res["b1"], name="B1 existing tools", line=dict(color=C["B1"], width=2),
                    hovertemplate="%{y:,.0f} kW")
    fig.add_scatter(x=hours, y=res["ss2"], name="SS2 Solar Sponge", line=dict(color=C["SS2"], width=2),
                    hovertemplate="%{y:,.0f} kW")
    fig.add_hline(y=res["target"], line_dash="dash", line_color="#191919",
                  annotation_text=f"supply available {res['target']:,.0f} kW")
    window_band(fig)
    pk = slice(68, 92)
    c2.plotly_chart(fig_layout(fig, f"Feeder load, seed {seed_d} day {day}: evening peak "
                               f"{max(res['b1'][pk]):,.0f} -> {max(res['ss2'][pk]):,.0f} kW (before Tier 3)",
                               "kW, 12 DTs"), width="stretch")
    c2.markdown("**Day-ahead offer per DT** (binomial availability model on enrolled devices; P90 commitment = "
                "10th percentile). All 12 DTs equipped, SS2 scenario.")
    c2.dataframe(o.set_index("DT").round(1), width="stretch")

# ---------------------------------------------------------------- shortfall day
with tabs[6]:
    d = summ["demo"]
    st.subheader(f"Demo shortfall evening (seed 0, day {d['day']}): request {d['request_kw']:,.0f} kW")
    parts = [("Existing tools (ToD + behavioural DR)", d["existing_tools_kw"], C["B1"]),
             ("Solar Sponge (pumps + e-rickshaws + inverters)", d["ss_true_kw"], C["SS2"]),
             ("Tier 3: smart-meter load limits", d["forced_curtailment_kw"], "#9a9a9a")]
    fig = go.Figure()
    for name, v, col in parts:
        fig.add_bar(y=["request"], x=[v], name=f"{name}: {v:,.0f} kW", orientation="h", marker_color=col,
                    text=f"{v:,.0f} kW", textposition="inside", hovertemplate=f"{name}: {v:,.0f} kW")
    fig.update_layout(barmode="stack", hovermode="closest")
    st.plotly_chart(fig_layout(fig, "How the request is met", "", 260), width="stretch")
    k = st.columns(4)
    k[0].metric("Solar Sponge: pumps + e-rickshaws", f"{d['ss_pumps_erick_true_kw']:,.0f} kW")
    k[1].metric("Solar Sponge: inverters", f"{d['ss_inverter_true_kw']:,.0f} kW")
    k[2].metric("Day-ahead P50 / P90 offer", f"{d['ss_p50_kw']:,.0f} / {d['ss_p90_kw']:,.0f} kW")
    k[3].metric("Most-stressed DT peak", f"{d['stressed_dt_peak_ss_pct']:.0f}% of kVA",
                f"{d['stressed_dt_peak_ss_pct'] - d['stressed_dt_peak_b1_pct']:.1f} pts vs B1", delta_color="inverse")
    st.markdown("#### Three home tiers on a shortfall evening")
    t = st.columns(3)
    t[0].success("**Tier 1 - Lifeline (~300 W per home)**  \nLights, fans, phone charging. "
                 "**Never cut** - the smart-meter limit only removes load above 0.30 kW.")
    t[1].info("**Tier 2 - Flexible devices (Solar Sponge)**  \nPumps and e-rickshaw chargers moved to solar "
              "hours; home inverters carry up to 0.30 kW each in the window. Owner gets a credit.")
    t[2].warning("**Tier 3 - Discretionary load**  \nIf the request is still not met, smart-meter load limits "
                 "trim load above Lifeline, shared across all homes, instead of rostering whole feeders to zero.")
    ll = extras["lifeline"]
    df = pd.DataFrame({s: {"Share of discretionary household load kept in shortfall windows (%)":
                           ll[s]["discretionary_kept_pct"], "Average supply per home (kW)": ll[s]["supply_per_home_kw"],
                           "Events capped at Lifeline only (%)": ll[s]["events_cap_at_lifeline_only_pct"]}
                       for s in ("B1", "SS1", "SS2")}).T.round(2)
    st.dataframe(df, width="stretch")
    st.caption(f"{ll['B1']['events']} shortfall events over 5 seeds. {BANNER}")

# ---------------------------------------------------------------- robustness
with tabs[7]:
    rob = extras["robustness"]
    m = summ["metrics"]["share_pct"]
    c1, c2 = st.columns(2)
    for col, labels, xs, xl in [(c1, ["enrol 40%", "enrol 60% (base)", "enrol 80%"], [40, 60, 80], "Enrolment (%)"),
                                (c2, ["availability 77%", "enrol 60% (base)", "availability 95%"], [77, 87, 95],
                                 "Daily availability (%)")]:
        fig = go.Figure()
        for s in ("SS1", "SS2"):
            fig.add_scatter(x=xs, y=[rob[lb][s] for lb in labels], name=s, mode="lines+markers+text",
                            text=[f"{rob[lb][s]:.1f}" for lb in labels], textposition="top center",
                            line=dict(color=C[s], width=2), marker=dict(size=9))
        fig.add_hline(y=m[B1n][0], line_dash="dash", line_color=C["B1"], annotation_text=f"B1 {m[B1n][0]:.1f}%")
        fig.update_xaxes(title=xl, tickvals=xs)
        fig.update_yaxes(range=[0, 70])
        col.plotly_chart(fig_layout(fig, f"Request share vs {xl.split(' (')[0].lower()}", "% of request met"),
                         width="stretch")
    rows = [dict(Scenario=k, mean=v[0], min=v[1], max=v[2]) for k, v in m.items()]
    st.markdown("**Request share by scenario across 5 seeds (%)**")
    st.dataframe(pd.DataFrame(rows).set_index("Scenario").round(1), width="stretch")
    dep = H["deployment_share"]
    st.markdown("**SS2 roll-out:** request share " + ", ".join(
        f"{float(kk) * 100:.0f}% of DTs -> {vv:.1f}%" for kk, vv in dep.items()))

# ---------------------------------------------------------------- verification
with tabs[8]:
    st.markdown(
        "**Design:** the DISCOM pays only for verified flexibility.\n"
        "1. **Per event - controller telemetry.** Each controller logs the device's state and power; the platform "
        "sums verified kW per DT per event.\n"
        "2. **Per season - difference-in-differences audit.** Evening kWh per home on equipped DTs vs un-equipped "
        "control DTs on the same feeder, with a 60-day pre-period, checks that the shift is real.\n\n"
        "Why not meter-only event baselines? The model shows they are far too noisy for single events:")
    ve, vf = summ["verification_event"], summ["verification_event_feeder"]
    k = st.columns(4)
    k[0].metric("Meter-only event MAE, per DT", f"{ve['mae_pct']:.0f}%", f"n={ve['n']:,} DT-events",
                delta_color="off")
    k[1].metric("Meter-only event MAE, feeder", f"{vf['mae_pct']:.0f}%", f"n={vf['n']} events", delta_color="off")
    v = D["verify"]
    if v and "mae_pct" in v:
        k[2].metric("Event DiD vs control DTs, MAE", f"{v['mae_pct']:.0f}%", f"naive {v['naive_mae_pct']:.0f}%",
                    delta_color="off")
        k[3].metric("Event DiD, seasonal total error", f"{v['seasonal_total_err_pct']:.1f}%", "", delta_color="off")
    did = summ["verification_did"]
    fig = go.Figure(go.Bar(x=[f"seed {i}" for i in range(len(did["err_pct_each"]))], y=did["err_pct_each"],
                           marker_color=C["SS1"], text=[f"{x:+.1f}%" for x in did["err_pct_each"]],
                           hovertemplate="%{x}: %{y:+.1f}%"))
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig_layout(fig, "Seasonal DiD audit of daily shifting: estimate error vs true shift, per seed",
                               "error (%)", 340), width="stretch")
    st.markdown(
        f"DiD estimate {did['est_mean']:.3f} vs true {did['true_mean']:.3f} kWh/home/evening (mean over seeds). "
        "The audit is good enough to confirm the season's shift and catch gaming, not to settle single events - "
        "hence telemetry for settlement and DiD for audit.")
    st.caption(BANNER)

# ---------------------------------------------------------------- economics
with tabs[9]:
    st.markdown("Same formula as `sim/v3_analysis.py` (lean case): value = shifted kWh x price gap + avoided "
                "ageing-days x DT value / (25 x 365); cost = devices x controller x CRF(10%, 10 y) + devices x "
                "₹150 comms + ₹10,000 platform + ₹10,000 O&M (+ inverter kWh x wear for SS2). "
                "Owner credit = shifted kWh x credit, paid out of the DISCOM's value.")
    c1, c2 = st.columns([1, 2])
    scen = c1.radio("Scenario", ["SS1 core (pumps + e-rickshaws)", "SS2 + inverter extension"])
    gap = c1.slider("Price gap evening vs solar (₹/kWh)", 2.0, 10.0, 6.0, 0.5)
    ctrl = c1.slider("Controller cost (₹/device)", 2500, 4500, 2500, 100)
    credit = c1.slider("Owner credit (₹/kWh shifted)", 0.0, 2.0, 1.0, 0.1)
    dtval = c1.select_slider("DT replacement value (₹)", [250_000, 400_000, 600_000], 400_000)
    is2 = scen.startswith("SS2")
    wear = c1.select_slider("Inverter battery wear (₹/kWh)", [8, 12], 8) if is2 else 0
    base = econ[(econ.scenario == (SS2n if is2 else SS1n))].iloc[0]
    crf10 = summ["crf10"]
    items = [("Evening energy shifted", base.shift_kwh * gap),
             ("Avoided DT ageing", base.age_days * dtval / (25 * 365)),
             ("Hardware annuity", -base.devices * ctrl * crf10),
             ("Comms + platform", -(base.devices * 150 + 10_000)),
             ("O&M", -10_000.0)]
    if is2:
        items.append(("Inverter battery wear", -base.inv_kwh * wear))
    net = sum(v for _, v in items)
    items += [("Net to DISCOM", net), ("Owner credits", -base.shift_kwh * credit),
              ("Net after owner credits", net - base.shift_kwh * credit)]
    k = st.columns(3)
    k[0].metric("Net to DISCOM", f"{rs(net)}/DT/yr")
    k[1].metric("Owner credits", f"₹{base.shift_kwh * credit:,.0f}/DT/yr",
                f"₹{base.shift_kwh * credit / base.devices:,.0f} per device/yr", delta_color="off")
    k[2].metric("Net after owner credits", f"{rs(net - base.shift_kwh * credit)}/DT/yr")
    measures = ["relative"] * (len(items) - 3) + ["total", "relative", "total"]
    fig = go.Figure(go.Waterfall(x=[i[0] for i in items], y=[i[1] for i in items], measure=measures,
                                 text=[f"{i[1]:+,.0f}" for i in items], textposition="outside",
                                 increasing=dict(marker_color=C["SS2"]), decreasing=dict(marker_color="#ec4647"),
                                 totals=dict(marker_color=C["B1"])))
    fig.update_xaxes(tickangle=0, tickvals=[i[0] for i in items],
                     ticktext=[i[0].replace(" ", "<br>", 1) for i in items])
    fig_layout(fig, "₹ per DT per year", "₹/DT/yr", 460)
    fig.update_layout(hovermode="closest", showlegend=False)
    c2.plotly_chart(fig, width="stretch")
    c2.caption(f"Per DT: {base.devices:.1f} enrolled devices, {base.shift_kwh:,.0f} kWh/yr shifted, "
               f"{base.age_days:.0f} equivalent ageing-days avoided/yr"
               + (f", {base.inv_kwh:,.0f} kWh/yr inverter discharge" if is2 else "") + f". {BANNER}")

st.divider()
st.caption(f"{BANNER} Solar Sponge v3 · Devi Mane · github.com/deviii975mane/solar-sponge")
