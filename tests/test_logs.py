"""Checks on the logs after a run (skipped before the first run)."""
from pathlib import Path

import pandas as pd
import pytest

import analysis
import scorer

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "05_experiments" / "logs" / "knust_instances.csv"
TAB = ROOT / "06_results" / "tables" / "K2_knust_ladder.csv"


@pytest.mark.skipif(not LOG.exists(), reason="run the pipeline first")
def test_identical_instances_for_every_rung():
    d = pd.read_csv(LOG)
    w = d[d["week"] == d["week"].min()]
    sets = {r: set(map(tuple, g[["repeat", "fold", "id"]].to_numpy())) for r, g in w.groupby("rung")}
    first = next(iter(sets.values()))
    assert all(s == first for s in sets.values())


@pytest.mark.skipif(not (LOG.exists() and TAB.exists()), reason="run the pipeline first")
def test_tables_match_the_scorer():
    import yaml
    cfg = yaml.safe_load(open(ROOT / "03_configs" / "config.yaml"))
    d = pd.read_csv(LOG)
    w = d[d["week"] == cfg["knust"]["prediction_week"]]
    tab = pd.read_csv(TAB).set_index("rung")
    p = analysis.pooled(w, "MAIN_lgbm")
    s = scorer.score(p["y"], p["p"], analysis.k_for(cfg, len(p)), p["tiebreak"])
    assert abs(s["recall_at_k"] - tab.loc["MAIN_lgbm", "recall_at_k"]) < 1e-9
