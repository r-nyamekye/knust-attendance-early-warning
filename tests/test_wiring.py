"""Wiring tests: each claimed component must change the output, or the claim is empty."""
import numpy as np
import yaml
from pathlib import Path

import models

CFG = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "03_configs" / "config.yaml"))


def data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    att = rng.normal(size=(n, 2))
    rec = rng.normal(size=(n, 2))
    y = (att[:, 0] + rec[:, 0] + rng.normal(0, 0.5, n) > 0.5).astype(int)
    return att, rec, y


def test_attendance_block_changes_predictions():
    att, rec, y = data()
    full = models.make("lgbm", CFG, 1).fit(np.hstack([att, rec]), y)
    p = full.predict_proba(np.hstack([att, rec]))[:, 1]
    shuffled = att.copy()
    np.random.default_rng(2).shuffle(shuffled)
    p2 = full.predict_proba(np.hstack([shuffled, rec]))[:, 1]
    assert np.mean(np.abs(p - p2)) > 0.01


def test_matched_comparator_differs_from_main():
    att, rec, y = data()
    p_full = models.make("lgbm", CFG, 1).fit(np.hstack([att, rec]), y).predict_proba(np.hstack([att, rec]))[:, 1]
    p_rec = models.make("lgbm", CFG, 1).fit(rec, y).predict_proba(rec)[:, 1]
    assert np.mean(np.abs(p_full - p_rec)) > 0.01


def test_mock_tabpfn_is_offline_and_probabilistic():
    att, rec, y = data()
    p = models.make("tabpfn", CFG, 0).fit(rec, y).predict_proba(rec)[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
