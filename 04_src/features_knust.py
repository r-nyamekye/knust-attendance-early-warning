"""KNUST week-k features from device tap logs and consented course records (data contract in 07_docs).

Cutoff first: sessions after the prediction week and quiz scores due after it are removed BEFORE any
aggregation. Only rows tagged phase == "measure" ever reach the model. Alpha and beta rows never do.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TAP_COLUMNS = ["tag_hash", "session_id", "tap_time", "device_id", "phase", "battery_v"]
SESSION_COLUMNS = ["session_id", "section", "week", "start_time"]
ROSTER_COLUMNS = ["tag_hash", "student_key", "section"]
RECORD_COLUMNS = ["student_key", "prior_cwa", "repeat_flag", "quiz1_score", "quiz1_week", "ca_total"]


def check_columns(df: pd.DataFrame, needed: list, name: str) -> None:
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns {missing}. See 07_docs/data_contract.md")


def measure_only(taps: pd.DataFrame) -> pd.DataFrame:
    """Keep only frozen-run rows. Alpha and beta logs never enter results."""
    return taps[taps["phase"] == "measure"].copy()


def attended_sessions(taps: pd.DataFrame, sessions: pd.DataFrame, roster: pd.DataFrame,
                      early_min: int = 15, late_min: int = 60) -> pd.DataFrame:
    """One row per (student, session attended): first tap inside [start - 15 min, start + 60 min]."""
    t = taps.merge(roster[["tag_hash", "student_key"]], on="tag_hash", how="inner")  # consenting tags only
    t = t.merge(sessions, on="session_id", how="inner")
    t["tap_time"] = pd.to_datetime(t["tap_time"], format="ISO8601")
    t["start_time"] = pd.to_datetime(t["start_time"], format="ISO8601")
    t["minutes_late"] = (t["tap_time"] - t["start_time"]).dt.total_seconds() / 60
    t = t[(t["minutes_late"] >= -early_min) & (t["minutes_late"] <= late_min)]
    t = t.sort_values("tap_time").groupby(["student_key", "session_id"], as_index=False).first()
    t["minutes_late"] = t["minutes_late"].clip(lower=0)
    return t


def build_week(taps, sessions, roster, records, week: int, cfg_knust: dict) -> pd.DataFrame:
    for df, cols, name in [(taps, TAP_COLUMNS, "taps"), (sessions, SESSION_COLUMNS, "sessions"),
                           (roster, ROSTER_COLUMNS, "roster"), (records, RECORD_COLUMNS, "records")]:
        check_columns(df, cols, name)
    taps = measure_only(taps)
    sess = sessions[sessions["week"] <= week].copy()  # cut first
    sess["start_time"] = pd.to_datetime(sess["start_time"], format="ISO8601")
    taps = taps[taps["session_id"].isin(sess["session_id"])]
    att = attended_sessions(taps, sess, roster)
    cutoff_time = sess["start_time"].max()
    rule = cfg_knust["lecturer_rule"]
    rows = []
    for _, st in roster.iterrows():
        s_sess = sess[sess["section"] == st["section"]].sort_values("start_time")
        held = len(s_sess)
        mine = att[att["student_key"] == st["student_key"]]
        present = s_sess["session_id"].isin(mine["session_id"]).to_numpy()
        streak = best = 0
        for p in present:
            streak = 0 if p else streak + 1
            best = max(best, streak)
        if len(mine):
            last = pd.to_datetime(mine["start_time"], format="ISO8601").max()
            days_since = (cutoff_time - last).days
        else:
            days_since = (cutoff_time - s_sess["start_time"].min()).days + 1 if held else np.nan
        first_n = present[: rule["first_sessions"]]
        rows.append({
            "student_key": st["student_key"], "section": st["section"], "sessions_held": held,
            "attendance_rate": present.mean() if held else np.nan,
            "minutes_late_median": float(mine["minutes_late"].median()) if len(mine) else np.nan,
            "longest_absence_streak": best / held if held else np.nan,
            "days_since_last_attended": days_since,
            "missed_first_sessions": int((~first_n).sum()),
            "elapsed_days": (cutoff_time - s_sess["start_time"].min()).days + 1 if held else np.nan,
        })
    f = pd.DataFrame(rows).merge(records, on="student_key", how="left")
    f.loc[f["quiz1_week"] > week, "quiz1_score"] = np.nan  # a quiz due after the cutoff is not known yet
    f["failed"] = (f["ca_total"] < cfg_knust["ca_pass_line"]).astype(int)
    # crosswalk features, same definitions as OULAD cutoff-first (07_docs/crosswalk.md)
    f["xw_active_ratio"] = f["attendance_rate"]
    f["xw_recency_frac"] = f["days_since_last_attended"] / f["elapsed_days"]
    f["xw_longest_gap_frac"] = f["longest_absence_streak"]
    f["xw_completed_first"] = f["quiz1_score"].notna().astype(int)
    f["xw_score_norm"] = (f["quiz1_score"] / 100).fillna(-1)
    return f.drop(columns=["ca_total"])  # the outcome column never sits beside the features
