"""Run the whole pipeline on synthetic data. No keys, no downloads, no cost.

Run (Windows, macOS, Linux or Colab):  python run_demo.py
Every output carries the line: SYNTHETIC DEMO DATA - not a result
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["00_check_env.py", "make_demo_data.py", "02_prepare_oulad.py", "03_split_check.py", "04_oulad_ladder.py",
         "05_prepare_knust.py", "06_knust_ladder.py", "07_positive_control.py", "08_tables_from_logs.py",
         "09_integrity_report.py"]


def main():
    t0 = time.time()
    for step in STEPS:
        print(f"\n=== {step} ===", flush=True)
        r = subprocess.run([sys.executable, str(ROOT / "04_src" / step)], cwd=ROOT)
        if r.returncode != 0:
            print(f"\nThe demo stopped at {step}. Read the message above, fix it, and run again.")
            sys.exit(r.returncode)
    m, s = divmod(int(time.time() - t0), 60)
    print(f"\nDemo finished in {m:02d}:{s:02d}. Tables: 06_results/tables. Figures: 06_results/figures.")
    print("These are SYNTHETIC DEMO DATA - not a result. Delete them before the real run:")
    print("  python 04_src/10_release_check.py --clean-demo")


if __name__ == "__main__":
    main()
