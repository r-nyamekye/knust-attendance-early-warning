"""The leak guard: rows after the cutoff must never change cutoff-first features (they do change as released)."""
import numpy as np
import pandas as pd

from features_oulad import build


def tables(tmp_path, late_score=80.0, late_clicks=500):
    info = pd.DataFrame({"code_module": ["AAA"] * 2, "code_presentation": ["2013J"] * 2, "id_student": [1, 2],
                         "gender": ["M", "F"], "region": "x", "highest_education": "A Level or Equivalent",
                         "imd_band": "20-30%", "age_band": "0-35", "num_of_prev_attempts": 0, "studied_credits": 60,
                         "disability": "N", "final_result": ["Pass", "Fail"]})
    assess = pd.DataFrame({"code_module": ["AAA"], "code_presentation": ["2013J"], "id_assessment": [9],
                           "assessment_type": ["TMA"], "date": [20], "weight": [10]})
    sa = pd.DataFrame({"id_assessment": [9, 9], "id_student": [1, 2], "date_submitted": [10, 19],
                       "is_banked": 0, "score": [70.0, late_score]})
    vle = pd.DataFrame({"code_module": "AAA", "code_presentation": "2013J", "id_student": [1, 1, 2, 2, 2],
                        "id_site": 1, "date": [-3, 2, 5, 9, 25], "sum_click": [4, 6, 3, 2, late_clicks]})
    reg = pd.DataFrame({"code_module": "AAA", "code_presentation": "2013J", "id_student": [1, 2],
                        "date_registration": -10, "date_unregistration": np.nan})
    for n, d in [("studentInfo", info), ("assessments", assess), ("studentAssessment", sa), ("studentVle", vle),
                 ("studentRegistration", reg)]:
        d.to_csv(tmp_path / f"{n}.csv", index=False)
    return {"studentInfo": info, "assessments": assess, "studentAssessment": sa, "studentRegistration": reg,
            "vle_path": tmp_path / "studentVle.csv", "chunk_rows": 2}  # tiny chunks exercise the chunk merge


def test_cutoff_first_ignores_future(tmp_path):
    a = build(tables(tmp_path, 80.0, 500), 14, "cutoff")
    b = build(tables(tmp_path, 10.0, 1), 14, "cutoff")
    cols = ["total_clicks", "active_days_ratio", "first_assessment_score_norm", "completed_first_assessment"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert a.loc[a.id_student == 2, "first_assessment_score_norm"].item() == -1  # submitted on day 19 > 14


def test_released_timing_leaks_future_score(tmp_path):
    a = build(tables(tmp_path, 80.0), 14, "released")
    b = build(tables(tmp_path, 10.0), 14, "released")
    assert not np.isclose(a.loc[a.id_student == 2, "first_assessment_score_norm"].item(),
                          b.loc[b.id_student == 2, "first_assessment_score_norm"].item())


def test_released_counts_prestart_days(tmp_path):
    r = build(tables(tmp_path), 14, "released")
    c = build(tables(tmp_path), 14, "cutoff")
    assert r.loc[r.id_student == 1, "total_clicks"].item() == 10  # includes day -3
    assert c.loc[c.id_student == 1, "total_clicks"].item() == 6
