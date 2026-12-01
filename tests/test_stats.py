import numpy as np

import stats


def test_holm_textbook():
    adj = stats.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])


def test_corrected_resampled_t_hand_value():
    r = stats.corrected_resampled_t([0.1, 0.2, 0.3], n_train=160, n_test=40)
    # mean 0.2, variance 0.01, denominator sqrt((1/3 + 0.25) * 0.01) = 0.0763763
    assert abs(r["t"] - 0.2 / np.sqrt((1 / 3 + 0.25) * 0.01)) < 1e-9
    assert r["df"] == 2


def test_tost_equivalent_and_not():
    rng = np.random.default_rng(1)
    small = rng.normal(0, 0.1, 200)
    big = rng.normal(2, 0.1, 200)
    assert stats.tost_t(small, margin=0.5)["equivalent"]
    assert not stats.tost_t(big, margin=0.5)["equivalent"]


def test_verdict_rows():
    assert stats.verdict(3, (1, 5), (1.5, 4.5), 1) == "gain"
    assert stats.verdict(0.5, (0.2, 2), (0.3, 1.8), 1) == "inconclusive"  # gain smaller than the margin
    assert stats.verdict(0, (-0.8, 0.8), (-0.6, 0.6), 1) == "equivalent"
    assert stats.verdict(-3, (-5, -1), (-4.5, -1.5), 1) == "worse"


def test_bootstrap_is_stratified():
    strata = np.array(["a"] * 10 + ["b"] * 30)
    seen = []
    stats.stratified_bootstrap(lambda idx: seen.append((strata[idx] == "a").sum()) or 0, np.arange(40), strata, 20, 0)
    assert all(s == 10 for s in seen)
