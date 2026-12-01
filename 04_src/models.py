"""Model factory: the baseline's learners with Platt scaling, the rule rungs and the TabPFN wrapper.

Every learned model is a pipeline (median imputer, scaler where needed, model) wrapped in Platt
calibration, so nothing is fitted on test rows. Settings come from the settings file only.
"""
from __future__ import annotations

import os

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover
    LGBMClassifier = None


def _calibrated(base, cfg):
    cal = cfg["models"]["calibration"]
    return CalibratedClassifierCV(base, cv=cal["cv"], method=cal["method"])


def lgbm(cfg, seed):
    if LGBMClassifier is None:
        raise ImportError("lightgbm is not installed. Run: pip install -r requirements.txt")
    m = cfg["models"]["lgbm"]
    base = make_pipeline(SimpleImputer(strategy="median"),
                         LGBMClassifier(n_estimators=m["n_estimators"], learning_rate=m["learning_rate"],
                                        max_depth=m["max_depth"], random_state=seed, verbose=-1))
    return _calibrated(base, cfg)


def logistic(cfg, seed, C=None):
    m = cfg["models"]["lr"]
    base = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C or m["C"], max_iter=m["max_iter"], random_state=seed))
    return _calibrated(base, cfg)


def forest(cfg, seed):
    m = cfg["models"]["rf"]
    base = make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=m["n_estimators"], max_depth=m["max_depth"],
                                                random_state=seed, n_jobs=-1))
    return _calibrated(base, cfg)


class MockTabPFN(BaseEstimator, ClassifierMixin):
    """Offline stand-in for TabPFN in demo mode. It costs nothing and needs no token.

    It is a calibrated logistic regression on squared and raw features. Its numbers mean nothing
    about TabPFN. Real runs set models.tabpfn.backend: local.
    """

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y):
        X = np.nan_to_num(np.asarray(X, dtype=float))
        self.mu_ = X.mean(0)
        self.sd_ = X.std(0) + 1e-9
        Z = (X - self.mu_) / self.sd_
        self.m_ = LogisticRegression(C=0.5, max_iter=1000, random_state=self.seed).fit(np.hstack([Z, Z ** 2]), y)
        self.classes_ = self.m_.classes_
        return self

    def predict_proba(self, X):
        X = np.nan_to_num(np.asarray(X, dtype=float))
        Z = (X - self.mu_) / self.sd_
        return self.m_.predict_proba(np.hstack([Z, Z ** 2]))


def tabpfn(cfg, seed):
    """TabPFN v2, pinned and selected explicitly. NOT TESTED HERE (needs the package, weights and a token)."""
    t = cfg["models"]["tabpfn"]
    if t["backend"] == "mock":
        return MockTabPFN(seed=seed)
    if not os.environ.get("TABPFN_TOKEN"):
        raise RuntimeError("Set TABPFN_TOKEN (Colab secret or environment variable) after accepting the "
                           "licence at ux.priorlabs.ai. Never paste the token into code.")
    from tabpfn import TabPFNClassifier  # noqa: E402
    try:  # newer packages: choose the checkpoint version explicitly (CHECK against the installed docs)
        from tabpfn.constants import ModelVersion
        return TabPFNClassifier.create_default_for_version(ModelVersion.V2, random_state=seed)
    except (ImportError, AttributeError) as err:
        raise RuntimeError("Could not select TabPFN v2 explicitly with this package version. Check the "
                           "package documentation and pin the version in requirements-extra.txt.") from err


LEARNERS = {"lgbm": lgbm, "lr": logistic, "rf": forest, "tabpfn": tabpfn}


def make(name, cfg, seed):
    return LEARNERS[name](cfg, seed)
