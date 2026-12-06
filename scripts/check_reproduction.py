"""Check that the regenerated results/ reproduce the numbers in the submitted deck.
Writes results/reproduction_check.txt. MODELLED results on a synthetic feeder, not field data."""
import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
B1n, SS1n, SS2n = ("B1 Existing tools (ToD + behavioural DR)", "SS1 Core: pumps + e-rickshaws",
                   "SS2 + inverter extension (shortfall days)")

summ = json.loads((R / "v3_summary.json").read_text())
extra = json.loads((R / "v3_extras_summary.json").read_text())
en = json.loads((R / "v3_energy.json").read_text())
eco = pd.read_csv(R / "v3_economics.csv")
h = summ["headline"]
ll = extra["lifeline"]
row = eco[(eco.scenario == SS1n) & (eco.case == "lean") & (eco.gap == 6)
          & (eco.controller == 2500) & (eco.dt_value == 400_000)].iloc[0]

# (label, expected, actual, decimals used in the deck)
checks = [
    ("Request share B1 (%)", 17.2, h["request_share_B1"][0], 1),
    ("Request share SS1 (%)", 28.2, h["request_share_SS1"][0], 1),
    ("Request share SS2 (%)", 49.0, h["request_share_SS2"][0], 1),
    ("Hours >120% reduction SS1 vs B1 (%)", 22.8, h["ov120_reduction_SS1_vs_B1_pct"][0], 1),
    ("Ageing reduction SS1 vs B1 (%)", 30.0, h["ageing_reduction_SS1_vs_B1_pct"][0], 1),
    ("Forced curtailment reduction SS2 vs B1 (%)", 38.4, h["forced_curtailment_reduction_SS2_vs_B1_pct"][0], 1),
    ("Discretionary load kept B1 (%)", 69.4, ll["B1"]["discretionary_kept_pct"], 1),
    ("Discretionary load kept SS1 (%)", 73.1, ll["SS1"]["discretionary_kept_pct"], 1),
    ("Discretionary load kept SS2 (%)", 80.1, ll["SS2"]["discretionary_kept_pct"], 1),
    ("Energy B1 evening (kWh/DT/day)", 610.6, en["B1"]["eve"], 1),
    ("Energy B1 solar hours (kWh/DT/day)", 140.2, en["B1"]["sol"], 1),
    ("Energy SS1 evening (kWh/DT/day)", 595.9, en["SS1"]["eve"], 1),
    ("Energy SS1 solar hours (kWh/DT/day)", 152.6, en["SS1"]["sol"], 1),
    ("Energy SS2 evening (kWh/DT/day)", 591.5, en["SS2"]["eve"], 1),
    ("Energy SS2 solar hours (kWh/DT/day)", 158.2, en["SS2"]["sol"], 1),
    ("Evening shift SS1 (kWh/yr/DT)", 5355, en["SS1"]["eve_shift_kwh_yr_per_dt"], 0),
    ("Evening shift SS2 (kWh/yr/DT)", 6991, en["SS2"]["eve_shift_kwh_yr_per_dt"], 0),
    ("Demo evening request (kW)", 386.6, summ["demo"]["request_kw"], 1),
    ("Demo evening forced curtailment (kW)", 215.3, summ["demo"]["forced_curtailment_kw"], 1),
    ("Net value SS1 lean, gap 6, ctrl 2500, DT 4 lakh (Rs/DT/yr)", 20231, row.net, 0),
]

lines = [f"{'Check':<62}{'Expected':>10}{'Actual':>12}  Result"]
ok_all = True
for label, exp, act, d in checks:
    ok = round(act, d) == exp
    ok_all &= ok
    lines.append(f"{label:<62}{exp:>10}{act:>12.{max(d, 1)}f}  {'PASS' if ok else 'FAIL'}")

wev = R / "v3_worked_evening.json"
if wev.exists():
    c = json.loads(wev.read_text())
    b1p, ss2p = max(c["b1"][68:92]), max(c["ss2"][68:92])
    lines.append("")
    lines.append(f"Feeder peak, demo evening (seed 0, day 67, 17:00-23:00): B1 {b1p:,.1f} kW -> SS2 {ss2p:,.1f} kW "
                 f"(deck: 1,910 -> 1,830 kW). Target line {c['target']:,.1f} kW.")
lines.append("")
lines.append("ALL PASS" if ok_all else "SOME CHECKS FAILED")
lines.append("Modelled results on a synthetic feeder, not field data.")
txt = "\n".join(lines)
print(txt)
(R / "reproduction_check.txt").write_text(txt + "\n")
