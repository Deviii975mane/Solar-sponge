"""Run the full Solar Sponge v3 pipeline and write every output into results/.

MODELLED RESULTS ON A SYNTHETIC (REPRESENTATIVE) FEEDER - NOT FIELD DATA.

The v3 scripts in sim/ are unchanged: they read and write files in their current
working directory, so each one is run with cwd=results/ and sim/ on PYTHONPATH.

Usage:
    python run_all.py              # full pipeline (~10 min on a laptop), then checks + plots
    python run_all.py --skip-sim   # keep existing results/, only re-run checks + plots
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIM = ROOT / "sim"
RESULTS = ROOT / "results"

STEPS = [
    ("solar_sponge_sim_v3.py", None),            # v3_runs.csv, v3_offers_events.csv, v3_did_days.csv, v3_demo_event.json
    ("v3_analysis.py", None),                    # v3_summary.json, v3_economics.csv
    ("v3_verify_events.py", "v3_verify_events_output.txt"),
    ("v3_extras.py", "v3_extras_output.txt"),    # v3_extras_summary.json, v3_worked_evening.json
    ("v3_energy.py", "v3_energy_output.txt"),    # v3_energy.json
    ("forecasting.py", "forecast_output.txt"),   # forecast_*.csv, forecast_summary.json (measured data)
]


def run(script, capture):
    env = dict(os.environ, PYTHONPATH=str(SIM) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYTHONUNBUFFERED="1")
    t0 = time.time()
    print(f"\n=== [{time.strftime('%H:%M:%S')}] running sim/{script} ===", flush=True)
    proc = subprocess.Popen([sys.executable, str(SIM / script)], cwd=RESULTS, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in proc.stdout:                      # stream progress live
        print("   " + line, end="", flush=True)
        lines.append(line)
    proc.wait()
    if capture:
        (RESULTS / capture).write_text("".join(lines))
    if proc.returncode != 0:
        sys.exit(f"sim/{script} failed with exit code {proc.returncode}")
    print(f"=== sim/{script} done in {time.time() - t0:.0f} s ===", flush=True)


def main():
    RESULTS.mkdir(exist_ok=True)
    if "--skip-sim" not in sys.argv:
        for script, capture in STEPS:
            run(script, capture)
        print("\n=== average-day profiles (for plot 1 / dashboard) ===", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "avg_day_profiles.py")], check=True)
    print("\n=== reproduction check ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "check_reproduction.py")], check=True)
    print("\n=== plots ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_plots.py")], check=True)


if __name__ == "__main__":
    main()
