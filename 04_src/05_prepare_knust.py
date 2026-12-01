"""Build KNUST features at the prediction week (and the supporting weeks) from device logs and records.

Run: python 04_src/05_prepare_knust.py
Input: 02_data/synthetic/knust/ (demo) or 02_data/raw/knust/ (real): taps.csv, sessions.csv, roster.csv,
       records.csv, with the columns in 07_docs/data_contract.md.
Output: 02_data/processed/knust_week{4|6|8}.csv
"""
import pandas as pd

from common import cli_config, data_dir, next_step, say, stop
from features_knust import build_week


def main():
    cfg = cli_config()
    src = data_dir(cfg) / "knust"
    if not (src / "taps.csv").exists():
        stop(f"No KNUST files in {src}. Real data arrive only after the field-start gate (Appendix B).")
    taps, sessions, roster, records = (pd.read_csv(src / f"{n}.csv") for n in ["taps", "sessions", "roster", "records"])
    k = cfg["knust"]
    for week in [k["prediction_week"]] + k["supporting_weeks"]:
        f = build_week(taps, sessions, roster, records, week, k)
        f.to_csv(cfg["paths"]["processed"] / f"knust_week{week}.csv", index=False)
        events = int(f["failed"].sum())
        say(f"  week {week}: {len(f)} students, {events} at risk, attendance rate mean {f['attendance_rate'].mean():.2f}")
        if week == k["prediction_week"] and events < k["event_floor"]:
            say(f"  WARNING: {events} at-risk students is below the event floor of {k['event_floor']}. "
                "Results will be descriptive only (inconclusive row).")
    next_step("python 04_src/06_knust_ladder.py")


if __name__ == "__main__":
    main()
