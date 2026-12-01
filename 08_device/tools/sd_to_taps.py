"""Turn the device's /taps.csv into the data-contract taps.csv, by matching each tap to a scheduled session.

Run: python 08_device/tools/sd_to_taps.py --device-file SDCARD/taps.csv --sessions 02_data/raw/knust/sessions.csv \
         --out 02_data/raw/knust/taps.csv
A tap is matched to a session if it falls between 15 minutes before and 60 minutes after the start.
Unmatched taps keep session_id NONE and never count as attendance. The device file is never edited.
"""
import argparse

import pandas as pd


def assign_sessions(taps: pd.DataFrame, sessions: pd.DataFrame, early: int = 15, late: int = 60) -> pd.DataFrame:
    t = taps.copy()
    t["tap_time_dt"] = pd.to_datetime(t["tap_time"], format="ISO8601")
    s = sessions.copy()
    s["start"] = pd.to_datetime(s["start_time"], format="ISO8601")
    t["session_id"] = "NONE"
    for _, row in s.iterrows():
        lo, hi = row["start"] - pd.Timedelta(minutes=early), row["start"] + pd.Timedelta(minutes=late)
        hit = (t["tap_time_dt"] >= lo) & (t["tap_time_dt"] <= hi) & (t["session_id"] == "NONE")
        t.loc[hit, "session_id"] = row["session_id"]
    return t[["tag_hash", "session_id", "tap_time", "device_id", "phase", "battery_v"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device-file", required=True)
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = assign_sessions(pd.read_csv(a.device_file), pd.read_csv(a.sessions))
    out.to_csv(a.out, index=False)
    print(f"{len(out)} taps written, {(out['session_id'] == 'NONE').sum()} outside any session window -> {a.out}")


if __name__ == "__main__":
    main()
