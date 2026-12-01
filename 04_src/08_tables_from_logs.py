"""Every table and figure in the proposal, made from the per-instance logs by code. Nothing is typed by hand.

Run: python 04_src/08_tables_from_logs.py
Output: 06_results/tables/*.csv and *.md, 06_results/figures/*.png and *.pdf
In demo mode every file carries the line: SYNTHETIC DEMO DATA - not a result
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analysis  # noqa: E402
import scorer  # noqa: E402
import stats  # noqa: E402
from common import cli_config, next_step, say, stamp  # noqa: E402

OLIVE = "#556B2F"
GREYS = ["#000000", "#555555", "#888888", "#BBBBBB"]


def write(df: pd.DataFrame, name: str, cfg, title: str) -> None:
    t = cfg["paths"]["tables"]
    mark = stamp(cfg)
    df.to_csv(t / f"{name}.csv", index=False)
    with open(t / f"{name}.md", "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        if mark:
            f.write(f"**{mark}**\n\n")
        try:
            f.write(df.to_markdown(index=False, floatfmt=".3f"))
        except ImportError:  # tabulate not installed: plain text table
            f.write(df.to_string(index=False))
        f.write("\n")
    say(f"  table {name}")


def figure(fig, name, cfg):
    mark = stamp(cfg)
    if mark:
        fig.text(0.5, 0.5, mark, ha="center", va="center", fontsize=14, color="#BBBBBB", alpha=0.6, rotation=20)
    for ext in ["png", "pdf"]:
        fig.savefig(cfg["paths"]["figures"] / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    say(f"  figure {name}")


def seed_pooled(d):
    return d.groupby("id").agg(y=("y", "first"), p=("p", "mean"), tiebreak=("tiebreak", "mean"),
                               strata=("strata", "first"), is_prob=("is_prob", "first"))


def oulad_tables(cfg):
    logs = pd.read_csv(cfg["paths"]["logs"] / "oulad_instances.csv")
    share = cfg["oulad"]["k_share"]
    pub = cfg["oulad"]["published"]
    # O1: published vs rebuilt (as released)
    rows = []
    for rung, label, pub_auc in [("rule_released", "Threshold rule (as released)", pub["auc_rule"]),
                                 ("rule_written", "Threshold rule (as written)", None),
                                 ("lr", "Logistic regression + Platt", pub["auc_lr"]),
                                 ("lgbm", "LightGBM + Platt", pub["auc_lgbm"]), ("rf", "Random forest + Platt", None)]:
        d = logs[(logs["analysis"] == "rebuild") & (logs["rung"] == rung)]
        k = int(round(share * len(d)))
        s = scorer.score(d["y"], d["p"], k, d["tiebreak"], bool(d["is_prob"].iloc[0]))
        rows.append({"model": label, "n_test": s["n"], "prevalence": s["prevalence"], "auc": s["auc"],
                     "published_auc": pub_auc, "ap": s["ap"], "brier": s["brier"], "tp_at_15pct": s["tp_at_k"],
                     "fp_at_15pct": s["k"] - s["tp_at_k"]})
    o1 = pd.DataFrame(rows)
    o1.loc[o1["model"].str.startswith("LightGBM"), "published_tp_fp"] = f"{pub['tp_at_15']} / {pub['fp_at_15']}"
    write(o1, "O1_rebuild_vs_published", cfg, "Table O1. Published vs rebuilt numbers (day 14, as released)")
    # O2: attribution
    rows = []
    for (timing, split), d in logs[logs["analysis"] == "attribution"].groupby(["timing", "split"]):
        k = int(round(share * len(d)))
        s = scorer.score(d["y"], d["p"], k)
        ci = stats.percentile_ci(stats.stratified_bootstrap(
            lambda i: scorer.score(d["y"].to_numpy()[i], d["p"].to_numpy()[i], k)["auc"],
            d["id"], d["strata"], min(500, cfg["statistics"]["bootstrap_resamples"]), cfg["seed"]))
        rows.append({"timing": timing, "split": split, "n_test": s["n"], "prevalence": s["prevalence"], "auc": s["auc"],
                     "auc_ci95": f"{ci[0]:.3f} to {ci[1]:.3f}", "ap": s["ap"], "recall_at_15pct": s["recall_at_k"],
                     "precision_at_15pct": s["precision_at_k"]})
    write(pd.DataFrame(rows), "O2_split_timing_attribution", cfg,
          "Table O2. How the split and the feature timing move LightGBM at day 14")
    # O3: ladder
    rows = []
    for cutoff in cfg["oulad"]["cutoffs"]:
        lad = logs[(logs["analysis"] == "ladder") & (logs["cutoff"] == cutoff)]
        for rung, d in lad.groupby("rung", sort=False):
            pooled = seed_pooled(d)
            k = int(round(share * len(pooled)))
            s = scorer.score(pooled["y"], pooled["p"], k, pooled["tiebreak"], bool(pooled["is_prob"].iloc[0]))
            per_seed = [scorer.score(g["y"], g["p"], k, g["tiebreak"], bool(g["is_prob"].iloc[0]))["auc"]
                        for _, g in d.groupby("seed")]
            rows.append({"day": cutoff, "rung": rung, "n_test": s["n"], "auc": s["auc"],
                         "auc_sd_over_seeds": float(np.std(per_seed)) if len(per_seed) > 1 else np.nan,
                         "ap": s["ap"], "brier": s["brier"], "recall_at_15pct": s["recall_at_k"],
                         "precision_at_15pct": s["precision_at_k"]})
    write(pd.DataFrame(rows), "O3_oulad_ladder", cfg, "Table O3. OULAD ladder, cutoff-first, chronological split")
    mh = logs[logs["analysis"].str.startswith("module_heldout")]
    rows = [{"held_out_module": a.split("_")[-1], "n_test": len(d),
             "auc": scorer.score(d["y"], d["p"], int(round(share * len(d))))["auc"]} for a, d in mh.groupby("analysis")]
    write(pd.DataFrame(rows), "O3b_module_heldout", cfg, "Table O3b. Module-held-out check (day 28, LightGBM)")


def knust_tables(cfg):
    logs = pd.read_csv(cfg["paths"]["logs"] / "knust_instances.csv")
    wk = cfg["knust"]["prediction_week"]
    main = "MAIN_lgbm"
    w = logs[logs["week"] == wk]
    feats = pd.read_csv(cfg["paths"]["processed"] / f"knust_week{wk}.csv")
    # K1 cohort
    k1 = pd.DataFrame([{"students": len(feats), "at_risk": int(feats["failed"].sum()),
                        "prevalence": feats["failed"].mean(), "sessions_held_per_section": feats["sessions_held"].median(),
                        "mean_attendance_rate": feats["attendance_rate"].mean(),
                        "quiz1_known_by_week": int(feats["quiz1_score"].notna().sum()),
                        "event_floor_met": bool(feats["failed"].sum() >= cfg["knust"]["event_floor"])}])
    write(k1, "K1_cohort", cfg, f"Table K1. KNUST cohort at week {wk}")
    # K2 ladder with comparisons
    rungs = [r for r in w["rung"].unique() if r != main]
    rows, comps = [], []
    for rung in [main] + rungs:
        p = analysis.pooled(w, rung)
        k = analysis.k_for(cfg, len(p))
        s = scorer.score(p["y"], p["p"], k, p["tiebreak"], bool(p["is_prob"].iloc[0]))
        rows.append({"rung": rung, "k": k, "tp_at_k": s["tp_at_k"], "recall_at_k": s["recall_at_k"],
                     "precision_at_k": s["precision_at_k"], "auc": s["auc"], "ap": s["ap"], "brier": s["brier"],
                     "flagged_gap": s["flagged_gap"]})
    fam = {"L1": "L1_prevalence", "L2": "L2_lecturer_rule", "L2b": "L2b_lowest_prior", "L3": "L3_lr_all",
           "L4": "L4_transfer_0", "L5_matched": "L5_matched", "L6": "L6_tabpfn"}
    for code in cfg["statistics"]["family"]:
        comps.append({"family_code": code, **analysis.compare(w, main, fam[code], cfg)})
    c = pd.DataFrame(comps)
    c["p_holm"] = stats.holm(c["p_raw"].to_numpy())
    # The primary test decides. The bootstrap is the check. A bootstrap "gain" that the Holm-adjusted
    # primary test does not confirm is reported as inconclusive, never as a gain.
    c.loc[(c["verdict"] == "gain") & (c["p_holm"] >= 0.05), "verdict"] = "inconclusive (tests disagree)"
    c.loc[(c["verdict"] == "worse") & (c["p_holm"] >= 0.05), "verdict"] = "inconclusive (tests disagree)"
    ladder = pd.DataFrame(rows).merge(c.rename(columns={"other": "rung"})[
        ["rung", "family_code", "delta_tp_at_k", "ci95_low", "ci95_high", "p_raw", "p_holm", "equivalent", "verdict"]],
        on="rung", how="left")
    write(ladder, "K2_knust_ladder", cfg, f"Table K2. KNUST week-{wk} ladder at K (main model minus each rung)")
    primary = c[c["family_code"] == cfg["statistics"]["primary_comparison"]].iloc[0]
    say(f"  PRIMARY (main vs matched comparator): delta TP@K = {primary['delta_tp_at_k']:+.0f}, "
        f"95% CI {primary['ci95_low']:.1f} to {primary['ci95_high']:.1f}, Holm p = {primary['p_holm']:.3f}, "
        f"verdict = {primary['verdict'].upper()}")
    # K2b supporting: other weeks, TabPFN with and without attendance, K sweep
    sup = []
    for week in cfg["knust"]["supporting_weeks"]:
        sup.append({"comparison": f"week {week}: main vs matched", **analysis.compare(logs[logs["week"] == week], main, "L5_matched", cfg)})
    sup.append({"comparison": f"week {wk}: TabPFN with vs without attendance",
                **analysis.compare(w, "L6_tabpfn", "L6_tabpfn_no_attendance", cfg)})
    for kk in cfg["knust"]["k_sweep"]:
        sup.append({"comparison": f"week {wk}: main vs matched at K = {kk}", **analysis.compare(w, main, "L5_matched", cfg, k=kk)})
    write(pd.DataFrame(sup)[["comparison", "k", "delta_tp_at_k", "ci95_low", "ci95_high", "p_raw", "verdict"]],
          "K2b_supporting", cfg, "Table K2b. Supporting comparisons (not in the Holm family)")
    # O4 learning curve and K3 figures
    lc = [r for r in rows if r["rung"].startswith("L4_transfer") or r["rung"] == main]
    write(pd.DataFrame(lc)[["rung", "recall_at_k", "ap", "brier"]], "O4_transfer_learning_curve", cfg,
          "Table O4. OULAD-trained model on KNUST, with growing shares of local data")
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    shares = [int(r["rung"].split("_")[-1]) for r in lc if r["rung"] != main]
    vals = [r["recall_at_k"] for r in lc if r["rung"] != main]
    ax.plot(shares, vals, "o-", color=GREYS[1], label="OULAD model + local share")
    ax.axhline([r["recall_at_k"] for r in lc if r["rung"] == main][0], color=OLIVE, lw=2, label="Main model (local only)")
    ax.set_xlabel("Share of local training folds added (%)")
    ax.set_ylabel("Recall at K")
    ax.legend(frameon=False, fontsize=8)
    figure(fig, "O4_transfer_learning_curve", cfg)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for rung, col, lw in [(main, OLIVE, 2.2), ("L5_matched", GREYS[0], 1.2), ("L2_lecturer_rule", GREYS[2], 1.2),
                          ("L2b_lowest_prior", GREYS[3], 1.2)]:
        p = analysis.pooled(w, rung)
        ks = cfg["knust"]["k_sweep"]
        ax.plot(ks, [scorer.at_k(p["y"], p["p"], analysis.k_for(cfg, len(p), kk), p["tiebreak"])["recall_at_k"] for kk in ks],
                "o-", color=col, lw=lw, label=rung)
    ax.set_xlabel("Weekly capacity K")
    ax.set_ylabel("Recall at K")
    ax.legend(frameon=False, fontsize=8)
    figure(fig, "K3a_k_sweep", cfg)
    p = analysis.pooled(w, main)
    order = np.argsort(p["p"].to_numpy())
    bins = np.array_split(order, 8)
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], "--", color=GREYS[2], lw=1)
    ax.plot([p["p"].to_numpy()[b].mean() for b in bins], [p["y"].to_numpy()[b].mean() for b in bins], "o-", color=OLIVE)
    ax.set_xlabel("Mean predicted risk (equal-count bins)")
    ax.set_ylabel("Observed at-risk rate")
    figure(fig, "K3b_calibration", cfg)


def main():
    cfg = cli_config()
    oulad_tables(cfg)
    knust_tables(cfg)
    next_step("python 04_src/09_integrity_report.py")


if __name__ == "__main__":
    main()
