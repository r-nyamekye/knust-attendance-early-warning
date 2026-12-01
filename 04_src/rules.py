"""Rule rungs, coded as scoring rules so they can be ranked at K like any model.

Each rule returns (score, tiebreak). Higher score = higher risk. The tie-break orders students
with the same score, so a list of exactly K names always exists.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def baseline_rule_as_released(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The authors' released rule: two flags (clicks < 50, active-days ratio < 0.2), score = share violated."""
    flags = (df["total_clicks"] < 50).astype(int) + (df["active_days_ratio"] < 0.2).astype(int)
    score = flags / 2.0
    return score.to_numpy(float), -df["total_clicks"].to_numpy(float)


def baseline_rule_as_written(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The rule as the paper describes it: a third flag for no first assessment, over applicable rules."""
    f1 = (df["total_clicks"] < 50).astype(int)
    f2 = (df["active_days_ratio"] < 0.2).astype(int)
    f3 = (df["completed_first_assessment"] == 0).astype(int)
    score = (f1 + f2 + f3) / 3.0
    return score.to_numpy(float), -df["total_clicks"].to_numpy(float)


def fewest_active_days(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """OULAD L2b: rank by fewest active days to the cutoff."""
    return -df["active_days_ratio"].to_numpy(float), -df["total_clicks"].to_numpy(float)


def lecturer_rule(df: pd.DataFrame, rule: dict) -> tuple[np.ndarray, np.ndarray]:
    """KNUST L2: the lecturer's written week-4 rule. Score = violations, tie-break = sessions missed."""
    missed = df["missed_first_sessions"].to_numpy(float)
    quiz = df["quiz1_score"].to_numpy(float)
    v1 = (missed >= rule["missed_sessions"]).astype(int)
    v2 = (np.nan_to_num(quiz, nan=100.0) < rule["quiz_cut"]).astype(int)
    return (v1 + v2).astype(float), missed


def lowest_prior_result(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """KNUST L2b: rank by lowest prior CWA (objective-greedy rule)."""
    cwa = df["prior_cwa"].to_numpy(float)
    return -np.nan_to_num(cwa, nan=np.nanmean(cwa)), -df["attendance_rate"].to_numpy(float)
