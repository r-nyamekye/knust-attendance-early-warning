"""OULAD features, built two ways.

timing="released": the baseline's code as released (commit c3f089a). Pre-start clicks are counted,
  day-14 denominators are fixed, and the first-assessment score is used whenever it exists.
timing="cutoff": cutoff-first. Every table is truncated at the prediction day BEFORE any join or
  aggregation, the window is day 0 to the cutoff, and denominators follow the cutoff.

Both keep the baseline's label: Fail = 1 and Pass or Distinction = 0, with every Withdrawn row removed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["code_module", "code_presentation", "id_student"]
RELEASED_FEATURES = [
    "total_clicks", "log_total_clicks", "active_days_ratio", "avg_clicks_per_day", "days_since_last_activity",
    "completed_first_assessment", "first_assessment_score_norm", "education_level", "age_group", "imd_numeric",
    "num_of_prev_attempts", "is_female", "has_disability", "credit_load_norm",
]
BLOCKS = {
    "activity": ["total_clicks", "log_total_clicks", "active_days_ratio", "avg_clicks_per_day",
                 "days_since_last_activity"],
    "assessment": ["completed_first_assessment", "first_assessment_score_norm"],
    "demographic": ["education_level", "age_group", "imd_numeric", "num_of_prev_attempts", "is_female",
                    "has_disability", "credit_load_norm"],
}
CROSSWALK = ["xw_active_ratio", "xw_recency_frac", "xw_longest_gap_frac", "xw_completed_first", "xw_score_norm"]


def load_tables(folder: Path, chunk_rows: int = 2_000_000) -> dict:
    folder = Path(folder)
    t = {name: pd.read_csv(folder / f"{name}.csv") for name in
         ["studentInfo", "assessments", "studentAssessment", "studentRegistration"]}
    t["vle_path"] = folder / "studentVle.csv"
    t["chunk_rows"] = chunk_rows
    return t


def _vle_chunks(t):
    yield from pd.read_csv(t["vle_path"], chunksize=t["chunk_rows"])


def _demographics(df: pd.DataFrame) -> pd.DataFrame:
    edu = {"No Formal quals": 0, "Lower Than A Level": 1, "A Level or Equivalent": 2, "HE Qualification": 3,
           "Post Graduate Qualification": 4}
    age = {"0-35": 0, "35-55": 1, "55<=": 2}
    imd = {f"{a}-{a + 10}%": i + 1 for i, a in enumerate(range(0, 100, 10))}
    imd["Unknown"] = -1
    # As released: a band spelled without "%" (for example "10-20") maps to missing and is median-imputed
    # inside the model pipeline. Kept for both timings so the attribution isolates timing and split (R13).
    df = df.copy()
    df["is_female"] = (df["gender"] == "F").astype(int)
    df["has_disability"] = (df["disability"].replace({"N": "No", "Y": "Yes"}) == "Yes").astype(int)
    df["education_level"] = df["highest_education"].map(edu)
    df["age_group"] = df["age_band"].map(age)
    df["imd_numeric"] = df["imd_band"].fillna("Unknown").map(imd)
    df["credit_load_norm"] = df["studied_credits"] / 60
    return df


def _first_assessment(t) -> pd.DataFrame:
    a = t["assessments"].sort_values(["code_module", "code_presentation", "date"])
    a = a[a.groupby(["code_module", "code_presentation"]).cumcount() == 0]
    return a[["code_module", "code_presentation", "id_assessment", "date"]].rename(
        columns={"id_assessment": "first_id", "date": "first_due"})


def _base(t) -> pd.DataFrame:
    s = t["studentInfo"].copy()
    s = s[s["final_result"] != "Withdrawn"].copy()  # as released: every Withdrawn row removed
    s["failed"] = (s["final_result"] == "Fail").astype(int)
    return _demographics(s)


def build(t: dict, cutoff: int, timing: str) -> pd.DataFrame:
    """Return one row per enrolment with RELEASED_FEATURES, CROSSWALK features and the label."""
    if timing not in {"released", "cutoff"}:
        raise ValueError("timing must be 'released' or 'cutoff'")
    base = _base(t)

    # ---- activity ----
    parts = []
    for ch in _vle_chunks(t):
        if timing == "released":
            early = ch[ch["date"] <= cutoff]  # includes pre-start (negative) days, as released
            agg = early.groupby(KEYS).agg(total_clicks=("sum_click", "sum"), active_days=("date", "nunique"),
                                          last_day=("date", "max"), first_day=("date", "min"))
        else:
            early = ch[(ch["date"] >= 0) & (ch["date"] <= cutoff)]  # cut first, window 0..cutoff
            agg = early.groupby(KEYS + ["date"])["sum_click"].sum().reset_index()  # one row per student-day
        parts.append(agg.reset_index() if timing == "released" else agg)
    if timing == "released":
        act = pd.concat(parts).groupby(KEYS).agg(total_clicks=("total_clicks", "sum"),
                                                 active_days=("active_days", "sum"),  # summed across chunks
                                                 last_day=("last_day", "max")).reset_index()
    else:
        days = pd.concat(parts).groupby(KEYS + ["date"])["sum_click"].sum().reset_index()
        act = days.groupby(KEYS).agg(total_clicks=("sum_click", "sum"), active_days=("date", "nunique"),
                                     last_day=("date", "max")).reset_index()
        gaps = days.sort_values("date").groupby(KEYS)["date"].apply(
            lambda d: _longest_gap(d.to_numpy(), cutoff)).rename("longest_gap").reset_index()
        act = act.merge(gaps, on=KEYS, how="left")
    df = base.merge(act, on=KEYS, how="left")
    df["total_clicks"] = df["total_clicks"].fillna(0)
    df["active_days"] = df["active_days"].fillna(0)
    if timing == "released":
        df["last_day"] = df["last_day"].fillna(0)
        denom = 14  # fixed at 14 in the released code, whatever the cutoff (R12)
        df["days_since_last_activity"] = (14 - df["last_day"]).clip(lower=0)
    else:
        denom = cutoff + 1
        df["days_since_last_activity"] = np.where(df["last_day"].isna(), cutoff + 1, cutoff - df["last_day"])
        df["longest_gap"] = df["longest_gap"].fillna(cutoff + 1)
    df["active_days_ratio"] = df["active_days"] / denom
    df["avg_clicks_per_day"] = np.where(df["active_days"] > 0, df["total_clicks"] / df["active_days"].clip(lower=1), 0)
    df["log_total_clicks"] = np.log1p(df["total_clicks"])

    # ---- first assessment ----
    fa = _first_assessment(t)
    sa = t["studentAssessment"].dropna(subset=["score"])
    df = df.merge(fa, on=["code_module", "code_presentation"], how="left")
    sc = sa.rename(columns={"id_assessment": "first_id"})[["id_student", "first_id", "score", "date_submitted"]]
    if timing == "cutoff":
        sc = sc[sc["date_submitted"] <= cutoff]  # a score exists only if it was submitted by the cutoff
    df = df.merge(sc, on=["id_student", "first_id"], how="left")
    sub_limit = 14 if timing == "released" else cutoff
    df["completed_first_assessment"] = (df["score"].notna() & (df["date_submitted"] <= sub_limit)).astype(int)
    df["first_assessment_score_norm"] = (df["score"] / 100).fillna(-1)

    # ---- crosswalk features (cutoff-first only; used for transfer to KNUST) ----
    if timing == "cutoff":
        w = cutoff + 1
        df["xw_active_ratio"] = df["active_days"] / w
        df["xw_recency_frac"] = df["days_since_last_activity"] / w
        df["xw_longest_gap_frac"] = df["longest_gap"] / w
        df["xw_completed_first"] = df["completed_first_assessment"]
        df["xw_score_norm"] = df["first_assessment_score_norm"]
    df["enrolment"] = df["code_module"] + "_" + df["code_presentation"] + "_" + df["id_student"].astype(str)
    return df.reset_index(drop=True)


def _longest_gap(active_days: np.ndarray, cutoff: int) -> int:
    """Longest run of inactive days between day 0 and the cutoff."""
    active = np.zeros(cutoff + 1, dtype=bool)
    active[np.asarray(active_days, dtype=int)] = True
    best = run = 0
    for a in active:
        run = 0 if a else run + 1
        best = max(best, run)
    return best


def split_released(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list]:
    """As released: the first int(0.7 * n) presentation codes in file order train, the rest test."""
    pres = list(pd.unique(df["code_presentation"]))
    cut = int(len(pres) * 0.7)
    tr = df["code_presentation"].isin(pres[:cut]).to_numpy()
    return tr, ~tr, pres


def split_chronological(df: pd.DataFrame, train: list, test: list) -> tuple[np.ndarray, np.ndarray]:
    return df["code_presentation"].isin(train).to_numpy(), df["code_presentation"].isin(test).to_numpy()
