"""Inference on the replicate unit (the student): bootstrap, corrected resampled t-test, TOST and Holm.

Each function is tested against hand-worked values in tests/test_stats.py.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st


def holm(pvals) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values, in the input order."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def corrected_resampled_t(diffs, n_train: int, n_test: int) -> dict:
    """Nadeau and Bengio (2003) corrected resampled t-test over J fold-level differences."""
    d = np.asarray(diffs, dtype=float)
    j = len(d)
    mean = d.mean()
    var = d.var(ddof=1)
    denom = np.sqrt((1.0 / j + n_test / n_train) * var) if var > 0 else np.nan
    t = mean / denom if denom and denom > 0 else (np.inf if mean > 0 else -np.inf if mean < 0 else 0.0)
    p = 2 * st.t.sf(abs(t), df=j - 1) if np.isfinite(t) else 0.0
    return {"mean": float(mean), "t": float(t), "df": j - 1, "p": float(p)}


def stratified_bootstrap(stat_fn, ids, strata, n_boot: int, seed: int) -> np.ndarray:
    """Resample students with replacement within each stratum (lecture section). Returns n_boot statistics.

    stat_fn receives an index array into the original rows.
    """
    rng = np.random.default_rng(seed)
    ids = np.asarray(ids)
    strata = np.asarray(strata)
    groups = [np.where(strata == s)[0] for s in np.unique(strata)]
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        out[b] = stat_fn(idx)
    return out


def percentile_ci(samples, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.nanpercentile(samples, 100 * a)), float(np.nanpercentile(samples, 100 * (1 - a)))


def tost_from_bootstrap(samples, margin: float, alpha: float = 0.05) -> dict:
    """Two one-sided tests by the (1 - 2*alpha) interval: equivalent when it sits inside +/- margin."""
    lo, hi = percentile_ci(samples, level=1 - 2 * alpha)
    return {"ci90_low": lo, "ci90_high": hi, "margin": margin, "equivalent": bool(lo > -margin and hi < margin)}


def tost_t(diffs, margin: float, alpha: float = 0.05) -> dict:
    """Paired two one-sided t-tests (Schuirmann, 1987) on a vector of differences."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    t_low = (d.mean() + margin) / se
    t_high = (d.mean() - margin) / se
    p_low = st.t.sf(t_low, df=n - 1)
    p_high = st.t.cdf(t_high, df=n - 1)
    p = max(p_low, p_high)
    return {"p_tost": float(p), "equivalent": bool(p < alpha)}


def verdict(point: float, ci95, ci90, margin: float) -> str:
    """Map an estimate and its intervals to the pre-committed outcome rows.

    gain: 95% interval above 0 and point estimate at or above the margin.
    worse: 95% interval below 0.
    equivalent: 90% interval inside +/- margin.
    inconclusive: anything else (including a gain smaller than the margin).
    """
    lo95, hi95 = ci95
    lo90, hi90 = ci90
    if lo95 > 0 and point >= margin:
        return "gain"
    if hi95 < 0:
        return "worse"
    if lo90 > -margin and hi90 < margin:
        return "equivalent"
    return "inconclusive"
