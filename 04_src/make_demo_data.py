"""Make synthetic demo data with the same columns as OULAD and the KNUST data contract.

Run: python 04_src/make_demo_data.py
Writes: 02_data/synthetic/*.csv (OULAD-shaped) and 02_data/synthetic/knust/*.csv (device and records).

The data come from a hidden truth (a latent engagement per student), so the demo shows real
behaviour: a leak in the released timing, a weaker attendance signal than records, and ties in rules.
Every number made from these files is SYNTHETIC DEMO DATA - not a result.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from common import cli_config, next_step, say, set_seed

MODULES = {"AAA": ["2013J", "2014J"], "BBB": ["2013B", "2013J", "2014B", "2014J"],
           "CCC": ["2014B", "2014J"], "DDD": ["2013B", "2013J", "2014B", "2014J"]}


def make_oulad(rng, out: Path, per_pres: int = 160) -> None:
    info, assess, sa, vle, reg = [], [], [], [], []
    sid = 100000
    aid = 1000
    for mod, pres_list in MODULES.items():  # file order: module, then presentation (as in the OU release)
        for pres in pres_list:
            hard = 0.4 if pres.endswith("B") else 0.0  # February runs are harder (as in the real test set)
            due = int(rng.integers(12, 26))  # first assessment due date, often after day 14
            assess.append({"code_module": mod, "code_presentation": pres, "id_assessment": aid,
                           "assessment_type": "TMA", "date": due, "weight": 10})
            for _ in range(per_pres):
                sid += 1
                eng = rng.normal()
                p_fail = 1 / (1 + np.exp(-(-1.0 + hard - 1.3 * eng + rng.normal(0, 0.8))))
                withdrawn = rng.random() < 0.25 * (1 / (1 + np.exp(1.5 * eng)))
                failed = rng.random() < p_fail
                result = "Withdrawn" if withdrawn else ("Fail" if failed else rng.choice(["Pass", "Distinction"], p=[0.8, 0.2]))
                info.append({"code_module": mod, "code_presentation": pres, "id_student": sid,
                             "gender": rng.choice(["M", "F"]), "region": "Demo Region",
                             "highest_education": rng.choice(["Lower Than A Level", "A Level or Equivalent", "HE Qualification"]),
                             "imd_band": rng.choice(["0-10%", "10-20", "20-30%", "50-60%", "90-100%"]),
                             "age_band": rng.choice(["0-35", "35-55"]), "num_of_prev_attempts": int(rng.random() < 0.12),
                             "studied_credits": int(rng.choice([60, 90, 120])), "disability": rng.choice(["N", "Y"], p=[0.9, 0.1]),
                             "final_result": result})
                reg.append({"code_module": mod, "code_presentation": pres, "id_student": sid,
                            "date_registration": -int(rng.integers(5, 60)),
                            "date_unregistration": int(rng.integers(15, 200)) if result == "Withdrawn" else np.nan})
                active_p = 1 / (1 + np.exp(-(0.3 + 1.1 * eng - (0.8 if result == "Fail" else 0))))
                for day in range(-8, 40):
                    if rng.random() < active_p * (0.5 if day < 0 else 1.0):
                        vle.append((mod, pres, sid, 5000 + day % 7, day, int(rng.integers(1, 12))))
                if rng.random() < 0.85:  # most students submit the first assessment, many after day 14
                    late = int(rng.integers(-6, 4))
                    score = float(np.clip(70 + 12 * eng - (18 if result == "Fail" else 0) + rng.normal(0, 8), 0, 100))
                    sa.append({"id_assessment": aid, "id_student": sid, "date_submitted": due + late,
                               "is_banked": 0, "score": round(score)})
            aid += 1
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(info).to_csv(out / "studentInfo.csv", index=False)
    pd.DataFrame(assess).to_csv(out / "assessments.csv", index=False)
    pd.DataFrame(sa).to_csv(out / "studentAssessment.csv", index=False)
    pd.DataFrame(reg).to_csv(out / "studentRegistration.csv", index=False)
    pd.DataFrame(vle, columns=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"]).to_csv(
        out / "studentVle.csv", index=False)
    say(f"  OULAD-shaped demo tables: {len(info)} enrolments, {len(vle)} VLE rows -> {out}")


def make_knust(rng, out: Path, n: int = 200, weeks: int = 10, per_week: int = 2, attendance_effect: float = 0.6,
               seed_salt: str = "demo") -> dict:
    """KNUST-shaped device logs, sessions, roster and records for one course with two sections."""
    out.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp("2027-02-01 08:00")
    sessions = []
    for sec in ["S1", "S2"]:
        for w in range(1, weeks + 1):
            for k in range(per_week):
                day = start + pd.Timedelta(days=7 * (w - 1) + 2 * k + (0 if sec == "S1" else 1))
                sessions.append({"session_id": f"{sec}-W{w:02d}-{k + 1}", "section": sec, "week": w,
                                 "start_time": day.isoformat()})
    sessions = pd.DataFrame(sessions)
    roster, records, taps = [], [], []
    for i in range(n):
        key = f"K{i + 1:04d}"
        tag = hashlib.sha256(f"{seed_salt}-{i}".encode()).hexdigest()[:16]
        sec = "S1" if i % 2 == 0 else "S2"
        risk = rng.normal()
        prior = float(np.clip(62 - 8 * risk + rng.normal(0, 6), 30, 90))
        p_attend = 1 / (1 + np.exp(-(2.0 - attendance_effect * risk + rng.normal(0, 0.3))))
        quiz = float(np.clip(65 - 9 * risk + rng.normal(0, 10), 0, 100))
        ca = 60 - 9 * risk - 4 * attendance_effect * (risk > 0.8) + rng.normal(0, 7)
        roster.append({"tag_hash": tag, "student_key": key, "section": sec})
        records.append({"student_key": key, "prior_cwa": round(prior, 1), "repeat_flag": int(rng.random() < 0.08),
                        "quiz1_score": round(quiz), "quiz1_week": 3, "ca_total": round(ca, 1)})
        for _, s in sessions[sessions["section"] == sec].iterrows():
            if rng.random() < p_attend:
                late = max(-10.0, rng.normal(4 + 4 * max(risk, 0), 6))
                t = pd.Timestamp(s["start_time"]) + pd.Timedelta(minutes=late)
                taps.append({"tag_hash": tag, "session_id": s["session_id"], "tap_time": t.isoformat(),
                             "device_id": "ESP32-01", "phase": "measure", "battery_v": round(4.1 - 0.01 * s["week"], 2)})
                if rng.random() < 0.03:  # an occasional double tap, kept so the integrity report has work
                    taps.append({**taps[-1], "tap_time": (t + pd.Timedelta(seconds=3)).isoformat()})
    for j in range(30):  # bench (alpha) rows from the lab, which must never reach results
        taps.append({"tag_hash": f"bench{j:03d}", "session_id": "BENCH", "tap_time": "2027-01-20T10:00:00",
                     "device_id": "ESP32-01", "phase": "alpha", "battery_v": 4.15})
    frames = {"sessions": sessions, "roster": pd.DataFrame(roster), "records": pd.DataFrame(records),
              "taps": pd.DataFrame(taps)}
    for name, df in frames.items():
        df.to_csv(out / f"{name}.csv", index=False)
    return frames


def main():
    cfg = cli_config()
    rng = set_seed(cfg["seed"])
    out = cfg["paths"]["synthetic"]
    say("Making synthetic demo data (no real student is in these files).")
    make_oulad(rng, out)
    k = make_knust(rng, out / "knust", n=cfg["knust"]["class_size"])
    say(f"  KNUST-shaped demo files: {len(k['roster'])} students, {len(k['taps'])} tap rows -> {out / 'knust'}")
    next_step("python 04_src/02_prepare_oulad.py")


if __name__ == "__main__":
    main()
