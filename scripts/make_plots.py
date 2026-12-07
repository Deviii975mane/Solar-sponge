"""Generate results/plots/*.png from the precomputed results. No model logic here.
Every figure carries the footnote "Modelled, synthetic feeder - not field data"."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "plots"
OUT.mkdir(parents=True, exist_ok=True)

C = {"B0": "#9a9a9a", "B1": "#257de0", "SS1": "#f47230", "SS2": "#00b894", "SS3": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FOOT = "Modelled, synthetic feeder - not field data. Solar Sponge v3 simulation."
B1n, SS1n, SS2n, SS3n, B0n = ("B1 Existing tools (ToD + behavioural DR)", "SS1 Core: pumps + e-rickshaws",
                               "SS2 + inverter extension (shortfall days)",
                               "SS3 + 25 kWh battery on 3 most stressed DTs", "B0 Today")

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.titleweight": "bold", "axes.titlesize": 12, "legend.frameon": False})

summ = json.loads((R / "v3_summary.json").read_text())
extra = json.loads((R / "v3_extras_summary.json").read_text())
eco = pd.read_csv(R / "v3_economics.csv")


def save(fig, name):
    fig.text(0.01, 0.01, FOOT, fontsize=8, color=INK2, style="italic")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)
    print("wrote", OUT / name)


def hour_ticks(ax):
    ax.set_xticks(range(0, 25, 3))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 3)])
    ax.set_xlim(0, 24)


def window(ax):
    ax.axvspan(18.5, 21.5, color="#f2a600", alpha=0.10, lw=0)
    ax.text(20, ax.get_ylim()[1] * 0.98, "shortfall window\n18:30-21:30", ha="center", va="top",
            fontsize=8, color=INK2)


def bar_labels(ax, bars, fmt):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt(b.get_height()), ha="center",
                va="bottom", fontsize=9, color=INK)


# 1. average-day DT load
p = R / "v3_avg_day_profiles.json"
if p.exists():
    prof = json.loads(p.read_text())
    h = np.array(prof["hours"])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for k in ("B1", "SS1", "SS2"):
        ax.plot(h, prof[k], color=C[k], lw=2, label=k)
    ax.set_ylim(0, max(max(prof[k]) for k in ("B1", "SS1", "SS2")) * 1.12)
    window(ax)
    hour_ticks(ax)
    ax.set_ylabel("Mean DT load (kW)")
    ax.set_title("Average day, per distribution transformer: evening load moves to solar hours")
    ax.legend(loc="upper left", ncol=3)
    en = json.loads((R / "v3_energy.json").read_text())
    ax.text(0.99, 0.03, f"Evening 18-22h: B1 {en['B1']['eve']:.1f} -> SS2 {en['SS2']['eve']:.1f} kWh/DT/day\n"
            f"Solar 10-14h: B1 {en['B1']['sol']:.1f} -> SS2 {en['SS2']['sol']:.1f} kWh/DT/day",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=INK)
    save(fig, "01_average_day_dt_load.png")

# 2. demo evening feeder curve
p = R / "v3_worked_evening.json"
if p.exists():
    c = json.loads(p.read_text())
    h = np.array(c["hours"])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(h, c["b1"], color=C["B1"], lw=2, label="B1 existing tools")
    ax.plot(h, c["ss2"], color=C["SS2"], lw=2, label="SS2 Solar Sponge + inverters")
    ax.axhline(c["target"], color=INK, lw=1.2, ls="--")
    ax.text(0.3, c["target"], f"supply available in window: {c['target']:,.0f} kW", va="bottom",
            fontsize=8, color=INK)
    ax.set_ylim(0, max(c["b1"]) * 1.15)
    window(ax)
    hour_ticks(ax)
    b1p, ss2p = max(c["b1"][68:92]), max(c["ss2"][68:92])
    ax.set_title(f"Demo shortfall evening (seed 0, day 67): feeder peak {b1p:,.0f} -> {ss2p:,.0f} kW")
    ax.set_ylabel("Feeder load, 12 DTs (kW)")
    ax.legend(loc="upper left")
    save(fig, "02_demo_evening_feeder.png")

# 3. shortfall day split
d = summ["demo"]
req, ex, ss, t3 = d["request_kw"], d["existing_tools_kw"], d["ss_true_kw"], d["forced_curtailment_kw"]
fig, ax = plt.subplots(figsize=(9, 3.2))
left = 0
for val, lab, col in [(ex, "Existing tools\n(ToD + behavioural DR)", C["B1"]),
                      (ss, "Solar Sponge\n(pumps, e-rickshaws, inverters)", C["SS2"]),
                      (t3, "Tier 3: smart-meter load limits\n(Lifeline 300 W kept)", "#9a9a9a")]:
    ax.barh(0, val, left=left, color=col, height=0.5, edgecolor="white", linewidth=2)
    ax.text(left + val / 2, 0, f"{val:,.0f} kW", ha="center", va="center", color="white", fontweight="bold")
    ax.text(left + val / 2, -0.38, lab, ha="center", va="top", fontsize=8.5, color=INK)
    left += val
ax.set_xlim(0, req * 1.02)
ax.set_ylim(-0.75, 0.3)
ax.set_yticks([])
ax.grid(False)
ax.set_xlabel("kW in the 18:30-21:30 window")
ax.set_title(f"Shortfall day: DISCOM request {req:,.0f} kW, how it is met")
save(fig, "03_shortfall_day_split.png")

# 4. request share by scenario
m = summ["metrics"]["share_pct"]
keys = [("B1", B1n), ("SS1", SS1n), ("SS2", SS2n), ("SS3", SS3n)]
fig, ax = plt.subplots(figsize=(8, 4.6))
x = np.arange(len(keys))
mean = [m[n][0] for _, n in keys]
lo = [m[n][0] - m[n][1] for _, n in keys]
hi = [m[n][2] - m[n][0] for _, n in keys]
bars = ax.bar(x, mean, color=[C[k] for k, _ in keys], width=0.6, edgecolor="white", linewidth=2)
ax.errorbar(x, mean, yerr=[lo, hi], fmt="none", ecolor=INK, capsize=5, lw=1.2)
for xi, v, top in zip(x, mean, hi):
    ax.text(xi + 0.32, v, f"{v:.1f}%", va="center", fontsize=9, color=INK)
ax.set_xticks(x)
ax.set_xticklabels(["B1 existing\ntools", "SS1 pumps +\ne-rickshaws", "SS2 + inverter\nextension",
                    "SS3 + 25 kWh\nbattery x3"])
ax.set_ylabel("Share of DISCOM request met (%)")
ax.set_title("Request met on shortfall evenings (bars: mean; whiskers: min-max over 5 seeds)")
save(fig, "04_request_share_by_scenario.png")

# 5. robustness
rob = extra["robustness"]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, labels, xs, xl in [(axs[0], ["enrol 40%", "enrol 60% (base)", "enrol 80%"], [40, 60, 80], "Enrolment (%)"),
                           (axs[1], ["availability 77%", "enrol 60% (base)", "availability 95%"], [77, 87, 95],
                            "Daily availability (%)")]:
    for k in ("SS1", "SS2"):
        ys = [rob[l][k] for l in labels]
        ax.plot(xs, ys, color=C[k], lw=2, marker="o", ms=7, label=k)
        for xv, yv in zip(xs, ys):
            ax.text(xv, yv + 1.5, f"{yv:.1f}", ha="center", fontsize=8.5, color=INK)
    b1 = m[B1n][0]
    ax.axhline(b1, color=C["B1"], ls="--", lw=1.2)
    ax.text(xs[0], b1 + 1, f"B1 {b1:.1f}%", fontsize=8, color=INK2)
    ax.set_xticks(xs)
    ax.set_xlabel(xl)
axs[0].set_ylabel("Share of request met (%)")
axs[0].set_ylim(0, 70)
axs[0].legend(loc="upper left")
fig.suptitle("Robustness: request share vs enrolment and availability (base 60% / 87%)", fontweight="bold")
save(fig, "05_robustness.png")

# 6. discretionary load kept
ll = extra["lifeline"]
fig, ax = plt.subplots(figsize=(7, 4.4))
ks = ["B1", "SS1", "SS2"]
bars = ax.bar(ks, [ll[k]["discretionary_kept_pct"] for k in ks], color=[C[k] for k in ks], width=0.55,
              edgecolor="white", linewidth=2)
bar_labels(ax, bars, lambda v: f"{v:.1f}%")
ax.set_ylim(0, 100)
ax.set_ylabel("% of discretionary household load kept")
ax.set_title("Share of discretionary household load kept\nin shortfall windows (Lifeline 300 W/home always kept)")
save(fig, "06_discretionary_load_kept.png")

# 7. offer calibration
off = summ["offers"]
fig, ax = plt.subplots(figsize=(7, 4.4))
ks = [("SS1", SS1n), ("SS2", SS2n)]
bars = ax.bar([k for k, _ in ks], [off[n]["hit_p90"] for _, n in ks], color=[C[k] for k, _ in ks], width=0.5,
              edgecolor="white", linewidth=2)
bar_labels(ax, bars, lambda v: f"{v:.1f}%")
ax.axhline(90, color=INK, ls="--", lw=1.2)
ax.text(1.3, 90.5, "90% design target", fontsize=8, ha="right", color=INK)
ax.set_ylim(0, 100)
ax.set_ylabel("Events where delivery >= P90 commitment (%)")
ax.set_title("Day-ahead offer calibration: P90 commitment hit rate\n(per DT, per event day)")
save(fig, "07_offer_calibration.png")

# 8. economics waterfall
row = eco[(eco.scenario == SS1n) & (eco.case == "lean") & (eco.gap == 6) & (eco.controller == 2500)
          & (eco.dt_value == 400_000)].iloc[0]
crf10 = summ["crf10"]
steps = [("Evening energy\nshifted (Rs 6/kWh)", row.shift_kwh * 6),
         ("Avoided DT\nageing", row.age_days * 400_000 / (25 * 365)),
         ("Hardware\nannuity", -row.devices * 2500 * crf10),
         ("Comms +\nplatform", -(row.devices * 150 + 10_000)),
         ("O&M", -10_000)]
net = sum(v for _, v in steps)
credit = -row.shift_kwh * 1.0
fig, ax = plt.subplots(figsize=(10, 4.8))
run = 0
for i, (lab, v) in enumerate(steps):
    ax.bar(i, v, bottom=run, color=C["SS2"] if v > 0 else "#ec4647", width=0.6, edgecolor="white", linewidth=2)
    ax.text(i, run + v + (800 if v > 0 else -800), f"{v:+,.0f}", ha="center", va="bottom" if v > 0 else "top",
            fontsize=9, color=INK)
    run += v
ax.bar(5, net, color=C["B1"], width=0.6)
ax.text(5, net + 800, f"{net:+,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=INK)
ax.bar(6, credit, bottom=net, color="#9a9a9a", width=0.6)
ax.text(6, net + credit - 800, f"{credit:+,.0f}", ha="center", va="top", fontsize=9, color=INK)
ax.bar(7, net + credit, color=C["B1"], width=0.6, alpha=0.6)
ax.text(7, net + credit + 800, f"{net + credit:+,.0f}", ha="center", va="bottom", fontsize=9, color=INK)
ax.set_xticks(range(8))
ax.set_xticklabels([s[0] for s in steps] + ["Net to\nDISCOM", "Owner credits\n(Rs 1/kWh)", "Net after\ncredits"],
                   fontsize=8.5)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_ylim(0, 52_000)
ax.set_ylabel("Rs per DT per year")
ax.set_title("Economics per DT/yr - SS1 lean case, Rs 6/kWh price gap, Rs 2,500 controller, DT value Rs 4 lakh")
save(fig, "08_economics_waterfall.png")

# 9. heatmap
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
fig.subplots_adjust(left=0.09, right=0.87, wspace=0.28, bottom=0.2, top=0.83)
sub = eco[(eco.case == "lean") & (eco.dt_value == 400_000)]
panels = [(SS1n, sub[sub.scenario == SS1n], "SS1 core (lean)"),
          (SS2n, sub[(sub.scenario == SS2n) & (sub.wear_rs_per_kwh == 8)], "SS2 + inverters (lean, wear Rs 8/kWh)")]
vmax = max(abs(s.net).max() for _, s, _ in panels)
for ax, (_, s, title) in zip(axs, panels):
    piv = s.pivot_table(index="controller", columns="gap", values="net")
    im = ax.imshow(piv.values, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"Rs {g}" for g in piv.columns])
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f"Rs {c:,}" for c in piv.index])
    ax.set_xlabel("Price gap evening vs solar (Rs/kWh)")
    if ax is axs[0]:
        ax.set_ylabel("Controller cost (Rs/device)")
    ax.grid(False)
    for (yi, xi), v in np.ndenumerate(piv.values):
        ax.text(xi, yi, f"{v:+,.0f}", ha="center", va="center", fontsize=9,
                color="white" if abs(v) > vmax * 0.55 else INK)
    ax.set_title(title, fontsize=10)
fig.colorbar(im, cax=fig.add_axes((0.9, 0.2, 0.015, 0.63)), label="Net Rs/DT/yr")
fig.suptitle("Net value per DT/yr vs price gap and controller cost (DT value Rs 4 lakh)", fontweight="bold")
fig.text(0.01, 0.01, FOOT, fontsize=8, color=INK2, style="italic")
fig.savefig(OUT / "09_net_value_heatmap.png", dpi=160)
plt.close(fig)
print("wrote", OUT / "09_net_value_heatmap.png")
