"""Turn per-instance logs into comparisons. All metrics come from scorer.py, all tests from stats.py."""
from __future__ import annotations

import numpy as np
import pandas as pd

import scorer
import stats


def pooled(logs: pd.DataFrame, rung: str, repeats=None) -> pd.DataFrame:
    """Mean out-of-fold score per student across repeats (each student is tested once per repeat)."""
    d = logs[logs["rung"] == rung]
    if repeats is not None:
        d = d[d["repeat"].isin(repeats)]
    g = d.groupby("id").agg(y=("y", "first"), p=("p", "mean"), tiebreak=("tiebreak", "mean"),
                            strata=("strata", "first"), is_prob=("is_prob", "first"))
    return g.sort_index()


def k_for(cfg, n_rows: int, k: int | None = None) -> int:
    """K scaled to the number of rows scored (a fold holds a share of the class)."""
    kk = cfg["knust"]["k_per_week"] if k is None else k
    return int(round(kk * n_rows / cfg["knust"]["class_size"]))


def fold_metrics(logs: pd.DataFrame, rung: str, cfg, k: int | None = None) -> pd.DataFrame:
    rows = []
    for (rep, fold), d in logs[logs["rung"] == rung].groupby(["repeat", "fold"]):
        s = scorer.score(d["y"], d["p"], k_for(cfg, len(d), k), d["tiebreak"], bool(d["is_prob"].iloc[0]))
        rows.append({"repeat": rep, "fold": fold, "n_train": d["n_train"].iloc[0], "n_test": len(d), **s})
    return pd.DataFrame(rows)


def compare(logs: pd.DataFrame, main: str, other: str, cfg, k: int | None = None,
            main_df: pd.DataFrame | None = None, other_df: pd.DataFrame | None = None) -> dict:
    """Main minus other: corrected resampled t on fold recall@K, student bootstrap on pooled TP@K."""
    st_cfg = cfg["statistics"]
    fm, fo = fold_metrics(logs, main, cfg, k), fold_metrics(logs, other, cfg, k)
    m = fm.merge(fo, on=["repeat", "fold"], suffixes=("_m", "_o"))
    diffs = (m["recall_at_k_m"] - m["recall_at_k_o"]).to_numpy()
    t = stats.corrected_resampled_t(diffs, int(m["n_train_m"].mean()), int(m["n_test_m"].mean()))
    a = pooled(logs, main) if main_df is None else main_df
    b = pooled(logs, other) if other_df is None else other_df
    kk = k_for(cfg, len(a), k)
    point, boot = boot_delta(a, b, cfg, kk, "tp_at_k")
    ci95 = stats.percentile_ci(boot, 0.95)
    ci90 = stats.percentile_ci(boot, 0.90)
    margin = st_cfg["margin_students"]
    return {"main": main, "other": other, "k": kk, "delta_tp_at_k": point, "ci95_low": ci95[0], "ci95_high": ci95[1],
            "ci90_low": ci90[0], "ci90_high": ci90[1], "boot_sd": float(np.std(boot)),
            "delta_recall_folds_mean": t["mean"], "t": t["t"], "df": t["df"], "p_raw": t["p"],
            "equivalent": bool(ci90[0] > -margin and ci90[1] < margin),
            "verdict": stats.verdict(point, ci95, ci90, margin)}


def boot_delta(a: pd.DataFrame, b: pd.DataFrame, cfg, k: int, metric: str = "tp_at_k", n_boot: int | None = None):
    """Paired student bootstrap (stratified by section) of metric(a) - metric(b) on pooled scores.

    Returns the full-sample difference and the bootstrap differences.
    """
    b = b.loc[a.index]
    y = a["y"].to_numpy()
    pa, pb = a["p"].to_numpy(), b["p"].to_numpy()
    ta, tb = a["tiebreak"].to_numpy(), b["tiebreak"].to_numpy()

    def f(idx):
        if metric == "tp_at_k":
            return (scorer.at_k(y[idx], pa[idx], k, ta[idx])["tp_at_k"]
                    - scorer.at_k(y[idx], pb[idx], k, tb[idx])["tp_at_k"])
        return scorer.score(y[idx], pa[idx], k)[metric] - scorer.score(y[idx], pb[idx], k)[metric]

    n = n_boot or cfg["statistics"]["bootstrap_resamples"]
    point = f(np.arange(len(a)))
    return point, stats.stratified_bootstrap(f, a.index, a["strata"], n, cfg["seed"])
