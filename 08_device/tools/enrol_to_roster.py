"""Build roster.csv from an issuing session: the device runs with phase=enrol, and each new tag is tapped
once, in the order written on the paper issuing list (kept in 00_admin).

Run: python 08_device/tools/enrol_to_roster.py --device-file SDCARD/taps.csv --issue-list 00_admin/issue_list.csv \
         --out 02_data/raw/knust/roster.csv
issue_list.csv columns: order, student_key, section   (only consenting students are on it)
"""
import argparse

import pandas as pd


def build_roster(taps: pd.DataFrame, issue: pd.DataFrame) -> pd.DataFrame:
    enrol = taps[taps["phase"] == "enrol"].drop_duplicates("tag_hash", keep="first").reset_index(drop=True)
    issue = issue.sort_values("order").reset_index(drop=True)
    if len(enrol) != len(issue):
        raise ValueError(f"{len(enrol)} enrolled tags but {len(issue)} names on the issuing list. Re-run the issuing "
                         "session. Never match by guesswork.")
    return pd.DataFrame({"tag_hash": enrol["tag_hash"], "student_key": issue["student_key"], "section": issue["section"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device-file", required=True)
    ap.add_argument("--issue-list", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = build_roster(pd.read_csv(a.device_file), pd.read_csv(a.issue_list))
    r.to_csv(a.out, index=False)
    print(f"Roster of {len(r)} consenting students -> {a.out}")


if __name__ == "__main__":
    main()
