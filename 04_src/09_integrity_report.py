"""Integrity report for device logs. It makes invented, copied or edited taps visible to the supervisor.

Run: python 04_src/09_integrity_report.py
Output: 06_results/tables/integrity_report.csv
Checks: phase mix (only measure rows reach results), taps per day, double taps, taps outside session
windows, bursts of many tags within seconds, tags not on the consent roster, and identical attendance
patterns between students (copied rows).
"""
import pandas as pd

from common import cli_config, data_dir, next_step, say


def main():
    cfg = cli_config()
    src = data_dir(cfg) / "knust"
    taps = pd.read_csv(src / "taps.csv")
    sessions = pd.read_csv(src / "sessions.csv")
    roster = pd.read_csv(src / "roster.csv")
    taps["tap_time"] = pd.to_datetime(taps["tap_time"], format="ISO8601")
    m = taps[taps["phase"] == "measure"].merge(sessions, on="session_id", how="left")
    m["start_time"] = pd.to_datetime(m["start_time"], format="ISO8601")
    late = (m["tap_time"] - m["start_time"]).dt.total_seconds() / 60
    dup = m.duplicated(["tag_hash", "session_id"], keep="first")
    m = m.sort_values("tap_time")
    gap = m["tap_time"].diff().dt.total_seconds()
    burst = int((gap < 0.3).sum())  # two taps under 0.3 s apart on one reader is not humanly possible
    pattern = m.groupby("tag_hash")["session_id"].apply(lambda s: "|".join(sorted(s.unique())))
    held = m.groupby("section")["session_id"].nunique()
    full = pattern.index.map(lambda t: len(pattern[t].split("|"))) == m.groupby("tag_hash")["section"].first().map(held).reindex(pattern.index).to_numpy()
    partial = pattern[~full]  # identical PARTIAL patterns are rare by chance; full attendance is common
    copied = int(partial.duplicated(keep=False).sum())
    rows = [
        ("rows by phase", taps["phase"].value_counts().to_dict(), "Only measure rows reach results"),
        ("tap rows per day (median, max)", (int(m.groupby(m["tap_time"].dt.date).size().median()),
                                            int(m.groupby(m["tap_time"].dt.date).size().max())), "A jump needs an explanation"),
        ("double taps (same tag, same session)", int(dup.sum()), "Kept once by the feature code"),
        ("taps outside the session window", int(((late < -15) | (late > 60)).sum()), "Not counted as attendance"),
        ("taps under 0.3 s apart", burst, "Investigate if above 0"),
        ("tags not on the consent roster", int((~m["tag_hash"].isin(roster["tag_hash"])).sum()), "Must be 0. Never analysed"),
        ("students sharing an identical partial attendance pattern", copied, "High counts can mean copied rows"),
    ]
    out = pd.DataFrame(rows, columns=["check", "value", "what it means"])
    out["value"] = out["value"].astype(str)
    out.to_csv(cfg["paths"]["tables"] / "integrity_report.csv", index=False)
    say(out.to_string(index=False))
    next_step("demo complete. Open 06_results/tables and 06_results/figures. Then delete the demo outputs "
              "before the real run (python 04_src/10_release_check.py --clean-demo).")


if __name__ == "__main__":
    main()
