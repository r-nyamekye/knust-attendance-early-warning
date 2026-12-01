import numpy as np
from sklearn.metrics import roc_auc_score

import scorer


def test_at_k_hand_example():
    y = np.array([1, 0, 1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.05])
    r = scorer.at_k(y, p, 3)
    assert r["tp_at_k"] == 2 and r["k"] == 3
    assert abs(r["recall_at_k"] - 2 / 3) < 1e-12
    assert abs(r["precision_at_k"] - 2 / 3) < 1e-12


def test_ties_give_exactly_k_and_use_tiebreak():
    p = np.array([1, 1, 1, 1, 0.0])
    tb = np.array([0, 5, 3, 1, 9])
    m = scorer.top_k_mask(p, 2, tb)
    assert m.sum() == 2
    assert list(np.where(m)[0]) == [1, 2]


def test_flagged_gap_sign():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.6, 0.6, 0.1, 0.1])
    assert abs(scorer.flagged_calibration_gap(y, p, 2) - 0.4) < 1e-12  # observed 1.0 minus predicted 0.6


def test_scorer_matches_sklearn_auc():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = rng.random(200)
    assert abs(scorer.score(y, p, 20)["auc"] - roc_auc_score(y, p)) < 1e-12
