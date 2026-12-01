import numpy as np
import pandas as pd
import yaml
from pathlib import Path

from features_knust import build_week

CFG = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "03_configs" / "config.yaml"))["knust"]


def frames():
    sessions = pd.DataFrame({"session_id": ["s1", "s2", "s3"], "section": "S1", "week": [1, 2, 5],
                             "start_time": ["2027-02-01T08:00", "2027-02-08T08:00", "2027-03-01T08:00"]})
    roster = pd.DataFrame({"tag_hash": ["a", "b"], "student_key": ["K1", "K2"], "section": "S1"})
    records = pd.DataFrame({"student_key": ["K1", "K2"], "prior_cwa": [60, 45], "repeat_flag": [0, 0],
                            "quiz1_score": [70, 30], "quiz1_week": [3, 6], "ca_total": [65, 40]})
    taps = pd.DataFrame({"tag_hash": ["a", "a", "b", "zz", "a"], "session_id": ["s1", "s2", "s3", "s1", "s1"],
                         "tap_time": ["2027-02-01T08:05", "2027-02-08T08:20", "2027-03-01T08:00",
                                      "2027-02-01T08:01", "2027-02-01T08:05"],
                         "device_id": "E1", "phase": ["measure", "measure", "measure", "measure", "alpha"],
                         "battery_v": 4.0})
    return taps, sessions, roster, records


def test_cut_first_and_phase_filter():
    f = build_week(*frames(), week=4, cfg_knust=CFG).set_index("student_key")
    assert f.loc["K1", "sessions_held"] == 2           # the week-5 session is not visible at week 4
    assert f.loc["K1", "attendance_rate"] == 1.0
    assert f.loc["K2", "attendance_rate"] == 0.0       # K2's only tap is in week 5
    assert np.isnan(f.loc["K2", "quiz1_score"])        # quiz due in week 6 is unknown at week 4
    assert f.loc["K1", "minutes_late_median"] == 12.5  # median of 5 and 20 minutes
    assert "ca_total" not in f.columns                 # the outcome never sits beside the features


def test_unconsented_tag_never_counted():
    f = build_week(*frames(), week=4, cfg_knust=CFG)
    assert set(f["student_key"]) == {"K1", "K2"}
