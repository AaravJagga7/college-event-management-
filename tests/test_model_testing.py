"""Fairlearn bias-check logic and the Deepchecks NumPy-2 shim (no ClearML / lakeFS needed)."""

import numpy as np
import pandas as pd
import pytest

from mlops_clearml import model_testing as mt


def sf(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"event_category": rng.choice(["cultural", "technical"], n),
                         "faculty_designation": rng.choice(["Professor", "Assistant Professor"], n)})


def test_classification_fairness_flags_disparate_selection():
    s = sf()
    y = np.ones(len(s), dtype=int)
    fair_pred = np.ones(len(s), dtype=int)
    res = mt.classification_fairness(y, fair_pred, s)
    assert res["event_category"]["demographic_parity_ratio"] == pytest.approx(1.0) and res["event_category"]["passed"]
    biased = np.where(s["event_category"] == "cultural", np.arange(len(s)) % 2, 1)  # cultural approved 50%, technical 100%
    res = mt.classification_fairness(y, biased, s)
    assert res["event_category"]["demographic_parity_ratio"] == pytest.approx(0.5, abs=0.05)
    assert not res["event_category"]["passed"] and res["faculty_designation"]["demographic_parity_ratio"] > 0.6


def test_regression_fairness_detects_group_overestimation():
    s = sf()
    y = np.full(len(s), 100.0)
    pred = np.where(s["event_category"] == "cultural", 140.0, 100.0)  # +40% for cultural only
    res = mt.regression_fairness(y, pred, s)["event_category"]
    assert res["most_overestimated"] == "cultural" and res["worst_group_mean_error_pct"] == pytest.approx(40.0)
    assert not res["passed"]
    ok = mt.regression_fairness(y, y + np.random.default_rng(1).normal(0, 1, len(y)), s)["event_category"]
    assert ok["passed"]


def test_sensitive_features_from_engineered_columns():
    X = pd.DataFrame({"designation_level": [1, 3], "cat_academic": [1, 0], "cat_cultural": [0, 0], "cat_fun_club": [0, 0],
                      "cat_sports": [0, 1], "cat_technical": [0, 0]})
    out = mt.sensitive_features(X)
    assert out.to_dict("list") == {"event_category": ["academic", "sports"],
                                   "faculty_designation": ["Assistant Professor", "Professor"]}


def test_numpy2_shim_only_adds_missing_aliases():
    mt._numpy2_compat()
    assert np.Inf == np.inf and np.NINF == -np.inf and np.isnan(np.NaN)
    from deepchecks.tabular.suites import model_evaluation  # importable under NumPy 2 with the shim
    assert model_evaluation().checks
