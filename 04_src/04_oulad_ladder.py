"""Supporting Objective A on OULAD: rebuild as released, attribute the gap, run the full ladder.

Run: python 04_src/04_oulad_ladder.py
Output: 05_experiments/logs/oulad_instances.csv (one row per enrolment, rung, seed and analysis)
        05_experiments/models/oulad_crosswalk_d28.pkl (the L4 transfer model for KNUST)
Every metric is computed later by scorer.py, from these logs only.
"""
import joblib
import numpy as np
import pandas as pd

import models
import rules
from common import ROOT, cli_config, next_step, say
from features_oulad import BLOCKS, CROSSWALK, RELEASED_FEATURES, split_chronological, split_released

LOG_COLS = ["arena", "analysis", "cutoff", "timing", "split", "rung", "seed", "repeat", "id", "student",
            "strata", "y", "p", "tiebreak", "is_prob"]


def log_rows(df, mask, rung, p, tb, is_prob, **meta):
    sub = df.loc[mask]
    return pd.DataFrame({"arena": "OULAD", "rung": rung, "id": sub["enrolment"].to_numpy(),
                         "student": sub["id_student"].to_numpy(), "strata": sub["code_module"].to_numpy(),
                         "y": sub["failed"].to_numpy(), "p": np.asarray(p, float),
                         "tiebreak": np.asarray(tb, float) if tb is not None else 0.0,
                         "is_prob": is_prob, **meta})


def fit_predict(cfg, name, seed, X_tr, y_tr, X_te):
    m = models.make(name, cfg, seed)
    m.fit(X_tr, y_tr)
    return m.predict_proba(X_te)[:, 1]


def learned(cfg, df, tr, te, feats, name, seeds, rung, meta, rows_cap=None, repeats=None):
    out = []
    X, y = df[feats].to_numpy(float), df["failed"].to_numpy()
    for r, seed in enumerate(seeds if repeats is None else seeds[:repeats]):
        idx = np.where(tr)[0]
        if rows_cap and len(idx) > rows_cap:  # TabPFN: stratified training subsample within the row limit
            rng = np.random.default_rng(seed)
            pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
            n_pos = int(round(rows_cap * len(pos) / len(idx)))
            idx = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, rows_cap - n_pos, replace=False)])
        p = fit_predict(cfg, name, seed, X[idx], y[idx], X[te])
        out.append(log_rows(df, te, rung, p, None, True, seed=seed, repeat=r, **meta))
    return out


def main():
    cfg = cli_config()
    proc = cfg["paths"]["processed"]
    seeds = cfg["seeds"]
    logs = []

    # A. Rebuild as released (L4a): day 14, released timing and split, seed 42
    d = pd.read_csv(proc / "oulad_released_d14.csv")
    tr, te, _ = split_released(d)
    meta = dict(analysis="rebuild", cutoff=14, timing="released", split="released")
    for rung, fn in [("rule_released", rules.baseline_rule_as_released), ("rule_written", rules.baseline_rule_as_written)]:
        s, tb = fn(d.loc[te])
        logs.append(log_rows(d, te, rung, s, tb, False, seed=0, repeat=0, **meta))
    for rung, name in [("lr", "lr"), ("lgbm", "lgbm"), ("rf", "rf")]:
        logs += learned(cfg, d, tr, te, RELEASED_FEATURES, name, [cfg["seed"]], rung, meta)
    say("  A. rebuild as released: done")

    # B. Attribution (2 x 2): timing x split, LightGBM, day 14, seed 42
    for timing in ["released", "cutoff"]:
        d = pd.read_csv(proc / f"oulad_{timing}_d14.csv")
        for split in ["released", "chronological"]:
            if split == "released":
                tr, te, _ = split_released(d)
            else:
                tr, te = split_chronological(d, cfg["oulad"]["chronological_train"], cfg["oulad"]["chronological_test"])
            logs += learned(cfg, d, tr, te, RELEASED_FEATURES, "lgbm", [cfg["seed"]], "lgbm",
                            dict(analysis="attribution", cutoff=14, timing=timing, split=split))
    say("  B. split and timing attribution: done")

    # C. Full ladder, cutoff-first, chronological, day 14 and day 28
    for cutoff in cfg["oulad"]["cutoffs"]:
        d = pd.read_csv(proc / f"oulad_cutoff_d{cutoff}.csv")
        tr, te = split_chronological(d, cfg["oulad"]["chronological_train"], cfg["oulad"]["chronological_test"])
        meta = dict(analysis="ladder", cutoff=cutoff, timing="cutoff", split="chronological")
        rng = np.random.default_rng(cfg["seed"])
        prev = d.loc[tr, "failed"].mean()
        logs.append(log_rows(d, te, "L1_prevalence", np.full(te.sum(), prev), rng.random(te.sum()), True,
                             seed=0, repeat=0, **meta))
        for rung, fn in [("L2_rule_released", rules.baseline_rule_as_released),
                         ("L2_rule_written", rules.baseline_rule_as_written), ("L2b_fewest_active_days", rules.fewest_active_days)]:
            s, tb = fn(d.loc[te])
            logs.append(log_rows(d, te, rung, s, tb, False, seed=0, repeat=0, **meta))
        logs += learned(cfg, d, tr, te, ["active_days_ratio", "first_assessment_score_norm"], "lr", seeds, "L3_lr_two", meta)
        logs += learned(cfg, d, tr, te, RELEASED_FEATURES, "lr", seeds, "L3_lr_all", meta)
        logs += learned(cfg, d, tr, te, RELEASED_FEATURES, "lgbm", seeds, "L4_lgbm", meta)
        logs += learned(cfg, d, tr, te, RELEASED_FEATURES, "rf", seeds, "L4_rf", meta)
        for block in BLOCKS:
            keep = [f for f in RELEASED_FEATURES if f not in BLOCKS[block]]
            logs += learned(cfg, d, tr, te, keep, "lgbm", seeds, f"L5_without_{block}", meta)
        logs += learned(cfg, d, tr, te, BLOCKS["activity"], "lgbm", seeds, "L5_activity_only", meta)
        logs += learned(cfg, d, tr, te, RELEASED_FEATURES, "tabpfn", seeds, "L6_tabpfn", meta,
                        rows_cap=cfg["oulad"]["tabpfn_train_rows"], repeats=cfg["oulad"]["tabpfn_repeats"])
        say(f"  C. ladder at day {cutoff}: done")

    # D. Module-held-out robustness (day 28, LightGBM, seed 42)
    d = pd.read_csv(proc / "oulad_cutoff_d28.csv")
    for mod in sorted(d["code_module"].unique()):
        te = (d["code_module"] == mod).to_numpy()
        logs += learned(cfg, d, ~te, te, RELEASED_FEATURES, "lgbm", [cfg["seed"]], "L4_lgbm",
                        dict(analysis=f"module_heldout_{mod}", cutoff=28, timing="cutoff", split="module"))
    say("  D. module-held-out check: done")

    # E. The L4 transfer model for KNUST: crosswalk features only, all OULAD rows, day 28
    m = models.make("lgbm", cfg, cfg["seed"]).fit(d[CROSSWALK].to_numpy(float), d["failed"].to_numpy())
    (ROOT / "05_experiments" / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(m, ROOT / "05_experiments" / "models" / "oulad_crosswalk_d28.pkl")
    d[CROSSWALK + ["failed"]].to_csv(proc / "oulad_crosswalk_d28_train.csv", index=False)

    out = pd.concat(logs, ignore_index=True)[LOG_COLS]
    out.to_csv(cfg["paths"]["logs"] / "oulad_instances.csv", index=False)
    say(f"Logged {len(out)} instance rows -> 05_experiments/logs/oulad_instances.csv")
    next_step("python 04_src/05_prepare_knust.py")


if __name__ == "__main__":
    main()
