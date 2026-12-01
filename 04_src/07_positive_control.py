"""Positive control: the evaluation must detect a planted effect before any null verdict is believed.

Run: python 04_src/07_positive_control.py
Checks (all on the matched comparator's pooled week-4 scores, so nothing else changes):
  1. Margin-size plant: exactly `margin` more at-risk students are moved into the list of K.
     Reported as RESOLVED or NOT RESOLVABLE. With about 200 students it is often not resolvable,
     and the proposal already says what that means (inconclusive row, never "no difference").
  2. Smallest detectable difference: the smallest planted gain whose 95% interval sits above 0.
     It must be at most K/2, otherwise the evaluation is blind and the check FAILS.
  3. Degraded model (labels shuffled in training) must rank worse than the main model (AUC). Otherwise FAIL.
Output: 06_results/tables/positive_control.csv. A FAIL stops the pipeline.
"""
import numpy as np
import pandas as pd

import analysis
import models
import stats
from common import cli_config, next_step, say, stop
from scorer import top_k_mask


def plant(df: pd.DataFrame, m: int, k: int) -> pd.DataFrame:
    """Copy of a pooled score table with exactly m more at-risk students inside the top-k list."""
    out = df.copy()
    p = out["p"].to_numpy().copy()
    y = out["y"].to_numpy()
    inside = top_k_mask(p, k, out["tiebreak"].to_numpy())
    cut = p[inside].min()
    up = np.where(~inside & (y == 1))[0][:m]          # at-risk students outside the list
    down = np.where(inside & (y == 0))[0]
    down = down[np.argsort(p[down])][:len(up)]        # the lowest-ranked non-risk students inside it
    p[up] = cut + 1.0
    p[down] = p.min() - 1.0
    out["p"] = p
    return out


def main():
    cfg = cli_config()
    week = cfg["knust"]["prediction_week"]
    logs = pd.read_csv(cfg["paths"]["logs"] / "knust_instances.csv")
    logs = logs[logs["week"] == week]
    margin = cfg["statistics"]["margin_students"]
    base = analysis.pooled(logs, "L5_matched")
    k = analysis.k_for(cfg, len(base))
    rows = []

    point, boot = analysis.boot_delta(plant(base, margin, k), base, cfg, k)
    lo, hi = stats.percentile_ci(boot)
    rows.append({"check": f"planted gain = margin ({margin} student)", "planted": margin, "delta": point,
                 "ci95_low": lo, "ci95_high": hi,
                 "status": "RESOLVED" if lo > 0 else "NOT RESOLVABLE AT THIS SAMPLE SIZE"})

    smallest = None
    for m in range(1, k + 1):
        point, boot = analysis.boot_delta(plant(base, m, k), base, cfg, k, n_boot=1000)
        lo, hi = stats.percentile_ci(boot)
        if lo > 0:
            smallest = (m, point, lo, hi)
            break
    ok = smallest is not None and smallest[0] <= k / 2
    rows.append({"check": "smallest detectable planted gain (students per list)", "planted": smallest[0] if smallest else None,
                 "delta": smallest[1] if smallest else None, "ci95_low": smallest[2] if smallest else None,
                 "ci95_high": smallest[3] if smallest else None, "status": "PASS" if ok else "FAIL"})

    # degraded copy of the main model: shuffled training labels, first three repeats, identical folds
    df = pd.read_csv(cfg["paths"]["processed"] / f"knust_week{week}.csv")
    feats = cfg["knust"]["attendance_features"] + cfg["knust"]["record_features"]
    rng = np.random.default_rng(cfg["seed"])
    keep = logs[(logs["rung"] == "MAIN_lgbm") & (logs["repeat"] < 3)]
    deg = []
    for (rep, fold), d in keep.groupby(["repeat", "fold"]):
        te = df["student_key"].isin(d["id"]).to_numpy()
        y_shuf = rng.permutation(df.loc[~te, "failed"].to_numpy())
        mdl = models.make("lgbm", cfg, cfg["seeds"][0]).fit(df.loc[~te, feats].to_numpy(float), y_shuf)
        deg.append(pd.DataFrame({"rung": "DEGRADED", "id": df.loc[te, "student_key"].to_numpy(), "repeat": rep, "fold": fold,
                                 "y": df.loc[te, "failed"].to_numpy(), "p": mdl.predict_proba(df.loc[te, feats].to_numpy(float))[:, 1],
                                 "tiebreak": 0.0, "strata": df.loc[te, "section"].to_numpy(), "is_prob": True}))
    both = pd.concat([keep, pd.concat(deg)], ignore_index=True)
    point, boot = analysis.boot_delta(analysis.pooled(both, "DEGRADED"), analysis.pooled(both, "MAIN_lgbm"), cfg, k, "auc")
    lo, hi = stats.percentile_ci(boot)
    rows.append({"check": "degraded model minus main model (AUC)", "planted": None, "delta": point,
                 "ci95_low": lo, "ci95_high": hi, "status": "PASS" if hi < 0 else "FAIL"})

    res = pd.DataFrame(rows)
    res.to_csv(cfg["paths"]["tables"] / "positive_control.csv", index=False)
    say(res.to_string(index=False))
    if (res["status"] == "FAIL").any():
        stop("The positive control failed. Do not read any null result until the pipeline is fixed.")
    if rows[0]["status"].startswith("NOT"):
        say(f"\nNOTE: a gain of {margin} student per list cannot be resolved with {len(base)} students. "
            f"The smallest resolvable gain here is {smallest[0]} students. Read a null as INCONCLUSIVE, never as "
            "'no difference'. Tell your supervisor (it was planned for in Section 6.5b).")
    next_step("python 04_src/08_tables_from_logs.py")


if __name__ == "__main__":
    main()
