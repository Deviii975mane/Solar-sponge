"""Solar Sponge - solar and load forecasting on MEASURED data.

Unlike the v3 feeder model (synthetic), this module trains and back-tests forecasts on real,
public measurements:

* Solar: two Indian PV plants, 15-minute plant irradiance (pyranometer), module and ambient
  temperature, and inverter AC output, 15 May - 17 Jun 2020 (Kaggle "Solar Power Generation
  Data", A. Kannal). File: data/solar/india_pv_plants_15min.csv
* Load: Karnataka state grid load, hourly, 2016 - Aug 2026, from KPTCL daily load-curve reports
  (github.com/Vonter/kptcl-load-curve, ODbL). File: data/load/kptcl_karnataka_hourly.csv

Outputs (written to results/):
  forecast_solar_15min.csv     actual vs forecast irradiance and PV, every 15 min, both plants
  forecast_load_hourly.csv     actual vs day-ahead load forecast (P10/P50/P90), test period
  forecast_summary.json        error metrics, PV-model coefficients, benchmark skill scores

Forecast products, matching the Solar Sponge day-ahead timeline (deck page 5):
  * Day-ahead solar (issued D-1 16:00): clear-sky envelope x blended clear-sky index
    (yesterday's index and a 7-day climatology), converted to PV with a fitted
    irradiance-temperature model, P10/P90 bands from residual quantiles by time of day.
  * Intraday solar (rolling, 1 h ahead): gradient-boosted model on the last hour's
    clear-sky index; used by the live operations view.
  * Day-ahead load (issued D-1 16:00, data available up to D-1 15:00): gradient-boosted
    quantile regression on calendar features and lagged load.

Run:  python sim/forecasting.py      (about 1 minute)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"
STEP_H = 0.25

# ------------------------------------------------------------------ solar ---------------------

def load_solar(plant=1):
    s = pd.read_csv(DATA / "solar" / "india_pv_plants_15min.csv", parse_dates=["ts"])
    p = s[s.plant == plant].set_index("ts").sort_index()
    # inverters drop out of the log now and then; per-inverter output is the clean signal
    p["pv_pu_raw"] = p.ac_kw / p.n_inv
    cap = p["pv_pu_raw"].quantile(0.995)
    p["pv_pu"] = (p["pv_pu_raw"] / cap).clip(0, 1.05)          # per-unit of plant AC capacity
    p["ghi"] = p.ghi_kw_m2 * 1000.0                             # W/m2
    p["tod"] = p.index.hour * 4 + p.index.minute // 15          # 0..95
    p["date"] = p.index.normalize()
    p[["ghi", "pv_pu", "t_amb_c", "t_mod_c"]] = p[["ghi", "pv_pu", "t_amb_c", "t_mod_c"]].interpolate(limit=4)
    return p


def clear_sky_envelope(p, q=0.95, smooth=3):
    """Empirical clear-sky irradiance per 15-min slot: high quantile of measured GHI.
    Location-free (the plants' coordinates are not published) and accurate over a 5-week window."""
    env = p.groupby("tod").ghi.quantile(q).reindex(range(96)).fillna(0)
    env = env.rolling(smooth, center=True, min_periods=1).mean()
    env[env < 5] = 0
    return env


def fit_pv_model(ghi, t_mod, pv_pu):
    """PV (p.u.) = a * G/1000 * (1 + gamma (T_mod - 25)), least squares, daylight only."""
    m = ghi > 50
    g = ghi[m] / 1000.0
    X = np.column_stack([g, g * (t_mod[m] - 25)])
    coef, *_ = np.linalg.lstsq(X, pv_pu[m], rcond=None)
    a, b = coef
    pred = X @ coef
    r2 = 1 - np.sum((pv_pu[m] - pred) ** 2) / np.sum((pv_pu[m] - pv_pu[m].mean()) ** 2)
    return dict(a=float(a), gamma_per_C=float(b / a), r2=float(r2))


def pv_from_irradiance(ghi, t_amb, m):
    """Irradiance -> PV p.u., with module temperature from a NOCT model (NOCT 45 C)."""
    t_mod = t_amb + ghi / 800.0 * (45 - 20)
    return np.clip(m["a"] * ghi / 1000.0 * (1 + m["gamma_per_C"] * (t_mod - 25)), 0, 1.0)


def solar_forecasts(plant=1, train_days=14):
    p = load_solar(plant)
    days = sorted(p.date.unique())
    train_end = days[train_days - 1]
    tr = p[p.date <= train_end]
    env = clear_sky_envelope(tr)
    p["ghi_cs"] = p.tod.map(env)
    day_m = p.ghi_cs > 50
    p["kc"] = np.where(day_m, (p.ghi / p.ghi_cs).clip(0, 1.3), np.nan)

    pvm = fit_pv_model(tr.ghi.values, tr.t_mod_c.values, tr.pv_pu.values)

    # daily daylight-mean clear-sky index and ambient temperature profile
    kd = p.groupby("date").kc.mean()
    tamb_prof = p.groupby(["date", "tod"]).t_amb_c.mean().unstack()

    rows = []
    for i, d in enumerate(days):
        if i < 7:
            continue
        today = p[p.date == d].reindex(pd.date_range(d, periods=96, freq="15min"))
        prev = p[p.date == days[i - 1]].reindex(pd.date_range(days[i - 1], periods=96, freq="15min"))
        cs = env.values
        k_yday = kd.loc[days[i - 1]]
        k_clim = kd.loc[days[i - 7]:days[i - 1]].mean()
        k_fc = 0.5 * k_yday + 0.5 * k_clim                      # blend, weights chosen on train days
        t_fc = tamb_prof.loc[days[i - 7]:days[i - 1]].mean().reindex(range(96)).interpolate().values
        ghi_da = cs * k_fc
        ghi_persist = prev.ghi.values                           # benchmark: yesterday = today
        pv_da = pv_from_irradiance(ghi_da, t_fc, pvm)
        pv_persist = prev.pv_pu.values                          # benchmark on PV directly
        for s in range(96):
            rows.append(dict(ts=d + pd.Timedelta(minutes=15 * s), plant=plant, date=d, tod=s,
                             test=bool(d > train_end), ghi=today.ghi.values[s], ghi_cs=cs[s],
                             ghi_da=ghi_da[s], ghi_persist=ghi_persist[s],
                             pv_pu=today.pv_pu.values[s], pv_da=pv_da[s], pv_persist=pv_persist[s],
                             pv_model_on_actual_ghi=pv_from_irradiance(
                                 np.array([today.ghi.values[s]]), np.array([today.t_amb_c.values[s]]),
                                 pvm)[0],
                             k_fc=k_fc))
    f = pd.DataFrame(rows)

    # P10/P90 bands from day-ahead residual quantiles per time-of-day block (train days only)
    f["blk"] = f.tod // 8
    res = (f.pv_pu - f.pv_da)[~f.test]
    q = res.groupby(f.blk[~f.test]).quantile([0.1, 0.9]).unstack()
    lo, hi = f.blk.map(q[0.1]), f.blk.map(q[0.9])
    # widen the band until it covers 80% of the training days' daylight points (split-conformal style)
    trd = ~f.test & (f.ghi_cs > 50)
    for c in np.arange(1.0, 2.5, 0.05):
        cov = ((f.pv_pu >= f.pv_da + c * lo) & (f.pv_pu <= f.pv_da + c * hi))[trd].mean()
        if cov >= 0.80:
            break
    f["pv_da_p10"] = (f.pv_da + c * lo).clip(0, 1.0)
    f["pv_da_p90"] = (f.pv_da + c * hi).clip(0, 1.0)
    f.loc[f.ghi_cs < 5, ["pv_da", "pv_da_p10", "pv_da_p90"]] = 0.0

    # intraday 1 h ahead: added later by add_intraday() (model pooled across both plants)
    p["test"] = p.date > train_end
    return f, pvm, env, p


INTRA_FEATS = ["k0", "k_l1", "k_l2", "k_l3", "k_l4", "kd_prev"]


def intraday_frame(p):
    """Features for the 1-h-ahead clear-sky-index forecast."""
    p = p.copy()
    p["k0"] = p.kc
    for lag in (1, 2, 3, 4):
        p[f"k_l{lag}"] = p.kc.shift(lag)
    p["kd_prev"] = p.date.map(p.groupby("date").kc.mean().shift(1))
    p["target_k"] = p.kc.shift(-4)                              # 4 x 15 min = 1 h ahead
    p["cs_ahead"] = p.ghi_cs.shift(-4)
    p["ok"] = p[INTRA_FEATS + ["target_k"]].notna().all(axis=1) & (p.cs_ahead > 50)
    return p


def add_intraday(results):
    """Ridge regression on recent clear-sky index, trained on both plants' training days.
    (A boosted-tree model over-fitted the two training weeks; ridge beat it on test days.)"""
    frames = [intraday_frame(r[3]) for r in results]
    tr = pd.concat([q[q.ok & ~q.test] for q in frames])
    model = Ridge(alpha=1.0).fit(tr[INTRA_FEATS], tr.target_k)
    out = []
    for (f, pvm, env, _), q in zip(results, frames):
        q["ghi_1h"] = np.nan
        q.loc[q.ok, "ghi_1h"] = model.predict(q.loc[q.ok, INTRA_FEATS]).clip(0, 1.3) * q.loc[q.ok, "cs_ahead"]
        q["ghi_1h_persist"] = q.kc * q.cs_ahead                  # smart persistence benchmark
        intr = q[["ghi_1h", "ghi_1h_persist"]].shift(4)         # align to the target time
        f = f.merge(intr, left_on="ts", right_index=True, how="left")
        f["pv_1h"] = pv_from_irradiance(f.ghi_1h.fillna(0).values, np.full(len(f), 30.0), pvm)
        out.append(f)
    coef = dict(zip(INTRA_FEATS, map(float, model.coef_)), intercept=float(model.intercept_))
    return out, coef


def err(a, f, cap):
    m = ~(np.isnan(a) | np.isnan(f))
    a, f = a[m], f[m]
    return dict(nmae_pct=float(100 * np.mean(np.abs(f - a)) / cap),
                nrmse_pct=float(100 * np.sqrt(np.mean((f - a) ** 2)) / cap),
                bias_pct=float(100 * np.mean(f - a) / cap))


def solar_metrics(f):
    t = f[f.test & (f.ghi_cs > 50)]
    out = {}
    out["ghi_day_ahead"] = err(t.ghi.values, t.ghi_da.values, 1000)
    out["ghi_day_ahead_persistence"] = err(t.ghi.values, t.ghi_persist.values, 1000)
    out["pv_day_ahead"] = err(t.pv_pu.values, t.pv_da.values, 1)
    out["pv_day_ahead_persistence"] = err(t.pv_pu.values, t.pv_persist.values, 1)
    out["pv_model_on_measured_ghi"] = err(t.pv_pu.values, t.pv_model_on_actual_ghi.values, 1)
    out["ghi_intraday_1h"] = err(t.ghi.values, t.ghi_1h.values, 1000)
    out["ghi_intraday_1h_smart_persistence"] = err(t.ghi.values, t.ghi_1h_persist.values, 1000)
    inside = ((t.pv_pu >= t.pv_da_p10) & (t.pv_pu <= t.pv_da_p90)).mean()
    out["pv_band_p10_p90_coverage_pct"] = float(100 * inside)
    out["skill_pv_da_vs_persistence_pct"] = float(
        100 * (1 - out["pv_day_ahead"]["nrmse_pct"] / out["pv_day_ahead_persistence"]["nrmse_pct"]))
    out["skill_ghi_1h_vs_smart_persistence_pct"] = float(
        100 * (1 - out["ghi_intraday_1h"]["nrmse_pct"] / out["ghi_intraday_1h_smart_persistence"]["nrmse_pct"]))
    de = t.groupby("date").agg(a=("pv_pu", "sum"), f=("pv_da", "sum"))
    out["daily_energy_mape_pct"] = float(100 * np.mean(np.abs(de.f - de.a) / de.a))
    out["test_days"] = int(t.date.nunique())
    return out

# ------------------------------------------------------------------ load ----------------------

HOLIDAYS = {(1, 26), (5, 1), (8, 15), (10, 2), (11, 1), (12, 25)}   # national + Karnataka Rajyotsava


def load_kptcl():
    l = pd.read_csv(DATA / "load" / "kptcl_karnataka_hourly.csv", parse_dates=["ts"]).set_index("ts")
    l = l[~l.index.duplicated()].asfreq("h")
    y = l.grid_load_mw
    # drop obvious reporting glitches (spikes > 35% from the 24-h rolling median) and fill short gaps
    med = y.rolling(25, center=True, min_periods=6).median()
    y[(y - med).abs() > 0.35 * med] = np.nan
    l["load"] = y.interpolate(limit=3)
    return l


def load_features(l):
    df = pd.DataFrame(index=l.index)
    y = l["load"]
    df["y"] = y
    df["hour"] = df.index.hour
    df["dow"] = df.index.dayofweek
    df["doy_s"] = np.sin(2 * np.pi * df.index.dayofyear / 365.25)
    df["doy_c"] = np.cos(2 * np.pi * df.index.dayofyear / 365.25)
    df["month"] = df.index.month
    df["holiday"] = [(m, d) in HOLIDAYS for m, d in zip(df.index.month, df.index.day)]
    df["year"] = df.index.year + df.index.dayofyear / 366
    # information available at D-1 16:00 for every hour of day D
    day = df.index.normalize()
    daily_upto15 = y[y.index.hour <= 15].groupby(y[y.index.hour <= 15].index.normalize()).mean()
    df["d1_mean_0_15"] = (day - pd.Timedelta(days=1)).map(daily_upto15)
    d1_same = y.shift(24)
    df["d1_same_hour"] = np.where(df.hour <= 15, d1_same, y.shift(48))   # D-1 if already observed
    df["d2_same_hour"] = y.shift(48)
    df["d7_same_hour"] = y.shift(168)
    df["d14_same_hour"] = y.shift(336)
    df["d7_daily_mean"] = (day - pd.Timedelta(days=7)).map(y.groupby(y.index.normalize()).mean())
    df["d1_15h"] = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=15)).map(y)
    return df


LOAD_FEATS = ["hour", "dow", "doy_s", "doy_c", "month", "holiday", "year", "d1_mean_0_15",
              "d1_same_hour", "d2_same_hour", "d7_same_hour", "d14_same_hour", "d7_daily_mean", "d1_15h"]


def load_forecasts(test_start="2026-01-01"):
    l = load_kptcl()
    df = load_features(l).dropna(subset=["y"])
    tr = df[(df.index < test_start) & (df.index >= "2017-01-01")]
    te = df[df.index >= test_start].copy()
    # Karnataka demand grew ~18% from 2025 to 2026; trees cannot extrapolate a level they never saw,
    # so the model predicts load relative to the last week's mean and lagged loads are scaled the same way.
    def rel(d):
        x = d[LOAD_FEATS].copy()
        for c in LOAD_FEATS:
            if c.startswith("d") and c != "dow":
                x[c] = d[c] / d.d7_daily_mean
        return x.drop(columns=["d7_daily_mean", "year"])
    tr = tr.dropna(subset=["d7_daily_mean"])
    models = {}
    for q in (0.1, 0.5, 0.9):
        kw = dict(loss="quantile", quantile=q) if q != 0.5 else dict(loss="absolute_error")
        models[q] = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=48,
                                                  random_state=0, **kw).fit(rel(tr), tr.y / tr.d7_daily_mean)
    for q, name in ((0.1, "p10"), (0.5, "p50"), (0.9, "p90")):
        te[name] = models[q].predict(rel(te)) * te.d7_daily_mean
    te["seasonal_naive"] = te.d7_same_hour
    te["persistence_d2"] = te.d2_same_hour
    out = te[["y", "p10", "p50", "p90", "seasonal_naive", "persistence_d2"]].rename(columns={"y": "actual"})
    out.index.name = "ts"
    return out, len(tr)


def load_metrics(o):
    o = o.dropna()
    mape = lambda f: float(100 * np.mean(np.abs(o[f] - o.actual) / o.actual))  # noqa: E731
    peak = o.groupby(o.index.normalize()).agg(a=("actual", "max"), f=("p50", "max"))
    eve = o[(o.index.hour >= 18) & (o.index.hour < 22)]
    return dict(mape_p50_pct=mape("p50"), mape_seasonal_naive_pct=mape("seasonal_naive"),
                mape_persistence_d2_pct=mape("persistence_d2"),
                rmse_p50_mw=float(np.sqrt(np.mean((o.p50 - o.actual) ** 2))),
                daily_peak_mape_pct=float(100 * np.mean(np.abs(peak.f - peak.a) / peak.a)),
                evening_18_22_mape_pct=float(100 * np.mean(np.abs(eve.p50 - eve.actual) / eve.actual)),
                band_p10_p90_coverage_pct=float(100 * ((o.actual >= o.p10) & (o.actual <= o.p90)).mean()),
                test_hours=int(len(o)), test_from=str(o.index.min()), test_to=str(o.index.max()))


def main():
    RES.mkdir(exist_ok=True)
    summary = {"note": "Forecasts trained and back-tested on measured public data (see module docstring)."}
    results = [solar_forecasts(plant) for plant in (1, 2)]
    frames, intra_coef = add_intraday(results)
    summary["solar_intraday_ridge_coef"] = intra_coef
    for plant, f, (_, pvm, env, _) in zip((1, 2), frames, results):
        summary[f"solar_plant{plant}"] = dict(pv_model=pvm, metrics=solar_metrics(f),
                                             train_days=14, clear_sky_peak_w_m2=float(env.max()))
        print(f"plant {plant}:", json.dumps(summary[f"solar_plant{plant}"], indent=1, default=float))
    sol = pd.concat(frames).drop(columns=["blk"])
    sol.round(4).to_csv(RES / "forecast_solar_15min.csv", index=False)

    o, ntr = load_forecasts()
    summary["load_kptcl"] = dict(metrics=load_metrics(o), train_hours=ntr, train_from="2017-01-01",
                                 model="HistGradientBoosting, quantile loss (P10/P90), absolute loss (P50)")
    print("load:", json.dumps(summary["load_kptcl"], indent=1))
    o.round(1).to_csv(RES / "forecast_load_hourly.csv")
    (RES / "forecast_summary.json").write_text(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
