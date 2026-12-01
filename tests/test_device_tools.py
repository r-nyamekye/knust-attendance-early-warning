import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "08_device" / "tools"))
from enrol_to_roster import build_roster  # noqa: E402
from hash_check import tag_hash  # noqa: E402
from sd_to_taps import assign_sessions  # noqa: E402


def test_hash_rule_test_vector():
    # Same rule as the firmware: first 16 hex of SHA-256(salt + UID). Test salt only.
    assert tag_hash("000102030405060708090a0b0c0d0e0f", "04A1B2C3") == "7f89e18f64f74b7f"


def test_assign_sessions_window():
    taps = pd.DataFrame({"tag_hash": ["a", "b", "c"], "tap_time": ["2027-02-01T07:50:00", "2027-02-01T09:30:00",
                                                                    "2027-02-01T08:10:00"],
                         "device_id": "E1", "phase": "measure", "battery_v": 0.0})
    sessions = pd.DataFrame({"session_id": ["s1"], "section": ["S1"], "week": [1], "start_time": ["2027-02-01T08:00:00"]})
    out = assign_sessions(taps, sessions).set_index("tag_hash")
    assert out.loc["a", "session_id"] == "s1"      # 10 minutes early is inside the window
    assert out.loc["b", "session_id"] == "NONE"    # 90 minutes late is outside
    assert out.loc["c", "session_id"] == "s1"


def test_roster_refuses_mismatch():
    taps = pd.DataFrame({"tag_hash": ["x", "y"], "phase": ["enrol", "enrol"]})
    issue = pd.DataFrame({"order": [1, 2, 3], "student_key": ["K1", "K2", "K3"], "section": "S1"})
    with pytest.raises(ValueError):
        build_roster(taps, issue)


def test_roster_in_issue_order():
    taps = pd.DataFrame({"tag_hash": ["x", "x", "y"], "phase": ["enrol", "enrol", "enrol"]})
    issue = pd.DataFrame({"order": [2, 1], "student_key": ["K2", "K1"], "section": "S1"})
    r = build_roster(taps, issue)
    assert list(r["student_key"]) == ["K1", "K2"] and list(r["tag_hash"]) == ["x", "y"]
