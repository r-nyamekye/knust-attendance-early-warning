"""Primary objective: the KNUST week-4 ladder on identical repeated stratified folds.

Run: python 04_src/06_knust_ladder.py
Output: 05_experiments/logs/knust_instances.csv (one row per student, rung, repeat and fold)
        05_experiments/logs/knust_folds.csv (the fold plan, so every rung uses the same instances)
The main model is LightGBM with Platt scaling on all six features. The matched comparator is the same
model without the attendance block. Nothing is tuned here.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

import models
import rules
from common import ROOT, cli_config, next_step, say
from features_oulad import CROSSWALK

LOG_COLS = ["arena", "week", "rung", "repeat", "fold", "id", "strata", "y", "p", "tiebreak", "is_prob",
            "n_train", "n_test"]


def fold_plan(df, cfg):
    k = cfg["knust"]
    rskf = RepeatedStratifiedKFold(n_splits=k["cv_folds"], n_repeats=k["cv_repeats"], random_state=cfg["seed"])
    strat = df["failed"].astype(str) + "_" + df["section"].astype(str)
    plan = []
    for i, (tr, te) in enumerate(rskf.split(df, strat)):
        plan.append((i // k["cv_folds"], i % k["cv_folds"], tr, te))
    return plan


def main():
    cfg = cli_config()
    k = cfg["knust"]
    att, rec = k["attendance_features"], k["record_features"]
    full = att + rec
    seeds = cfg["seeds"]
    xw_model = joblib.load(ROOT / "05_experiments" / "models" / "oulad_crosswalk_d28.pkl")
    oulad_xw = pd.read_csv(cfg["paths"]["processed"] / "oulad_crosswalk_d28_train.csv")
    logs, folds_out = [], []
    weeks = [k["prediction_week"]] + k["supporting_weeks"]
    for week in weeks:
        df = pd.read_csv(cfg["paths"]["processed"] / f"knust_week{week}.csv")
        y = df["failed"].to_numpy()
        plan = fold_plan(df, cfg)
        primary = week == k["prediction_week"]
        for rep, fold, tr, te in plan:
            seed = seeds[rep % len(seeds)]
            meta = dict(arena="KNUST", week=week, repeat=rep, fold=fold, n_train=len(tr), n_test=len(te))
            sub = df.iloc[te]

            def add(rung, p, tb=None, is_prob=True):
                logs.append(pd.DataFrame({"rung": rung, "id": sub["student_key"].to_numpy(),
                                          "strata": sub["section"].to_numpy(), "y": y[te], "p": np.asarray(p, float),
                                          "tiebreak": 0.0 if tb is None else np.asarray(tb, float),
                                          "is_prob": is_prob, **meta}))

            def fit(name, feats):
                m = models.make(name, cfg, seed).fit(df.iloc[tr][feats].to_numpy(float), y[tr])
                return m.predict_proba(sub[feats].to_numpy(float))[:, 1]

            add("MAIN_lgbm", fit("lgbm", full))
            add("L5_matched", fit("lgbm", rec))
            if week == k["prediction_week"]:
                folds_out.append(pd.DataFrame({"repeat": rep, "fold": fold, "id": sub["student_key"]}))
            if not primary:
                continue
            rng = np.random.default_rng(cfg["seed"] + rep)
            add("L1_prevalence", np.full(len(te), y[tr].mean()), rng.random(len(te)))
            s, tb = rules.lecturer_rule(sub, k["lecturer_rule"])
            add("L2_lecturer_rule", s, tb, False)
            s, tb = rules.lowest_prior_result(sub)
            add("L2b_lowest_prior", s, tb, False)
            add("L3_lr_two", fit("lr", ["prior_cwa", "attendance_rate"]))
            add("L3_lr_all", fit("lr", full))
            add("L4_transfer_0", xw_model.predict_proba(sub[CROSSWALK].to_numpy(float))[:, 1])
            for share in k["learning_curve_shares"][1:]:
                rng2 = np.random.default_rng(seed)
                pick = rng2.choice(tr, int(round(share * len(tr))), replace=False)
                X = np.vstack([oulad_xw[CROSSWALK].to_numpy(float), df.iloc[pick][CROSSWALK].to_numpy(float)])
                yy = np.concatenate([oulad_xw["failed"].to_numpy(), y[pick]])
                m = models.make("lgbm", cfg, seed).fit(X, yy)
                add(f"L4_transfer_{int(share * 100)}", m.predict_proba(sub[CROSSWALK].to_numpy(float))[:, 1])
            add("L5_attendance_only", fit("lgbm", att))
            add("L6_tabpfn", fit("tabpfn", full))
            add("L6_tabpfn_no_attendance", fit("tabpfn", rec))
        say(f"  week {week}: {len(plan)} folds done ({'full ladder' if primary else 'main vs matched only'})")
    out = pd.concat(logs, ignore_index=True)[LOG_COLS]
    out.to_csv(cfg["paths"]["logs"] / "knust_instances.csv", index=False)
    pd.concat(folds_out).to_csv(cfg["paths"]["logs"] / "knust_folds.csv", index=False)
    say(f"Logged {len(out)} instance rows -> 05_experiments/logs/knust_instances.csv")
    next_step("python 04_src/07_positive_control.py")


if __name__ == "__main__":
    main()
