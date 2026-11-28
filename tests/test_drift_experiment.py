"""Drift/degradation experiment: shift generators, threshold derivation, Aim logging (mocked), config write."""

import os
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import drift_degradation_experiment as exp  # noqa: E402

from tests.test_lifecycle_components import FakeAimRun  # noqa: E402


@pytest.fixture(autouse=True)
def fake_aim(monkeypatch):
    import aim
    FakeAimRun.instances = []
    monkeypatch.setattr(aim, "Run", FakeAimRun)


def test_drift_at_performance_drop_interpolates():
    pts = [{"severity": 0.0, "drift_share": 0.0, "accuracy_drop": 0.0},
           {"severity": 0.5, "drift_share": 0.2, "accuracy_drop": 0.02},
           {"severity": 1.0, "drift_share": 0.4, "accuracy_drop": 0.08}]
    assert exp.drift_at_performance_drop(pts) == pytest.approx(0.2 + 0.5 * 0.2)
    assert exp.drift_at_performance_drop(pts[:2]) is None


def test_shift_generators_are_deterministic_and_targeted():
    df = pd.read_csv("features_ready.csv").head(200)
    X, y = df.drop(columns=["TARGET_registers", "TARGET_accept", "TARGET_budget"]), df["TARGET_accept"]
    stats = {"std": X.std().replace(0, 1.0)}
    a, _ = exp.apply_shift(X, y, "noise_missing", 0.5, "lead_days", np.random.default_rng(0), stats)
    b, _ = exp.apply_shift(X, y, "noise_missing", 0.5, "lead_days", np.random.default_rng(0), stats)
    pd.testing.assert_frame_equal(a, b)
    assert a.isna().any().any()
    cov, _ = exp.apply_shift(X, y, "covariate", 1.0, "lead_days", np.random.default_rng(0), stats)
    assert (cov.drop(columns="lead_days") == X.drop(columns="lead_days")).all().all()
    _, y_c = exp.apply_shift(X, y, "concept", 1.0, "lead_days", np.random.default_rng(0), stats)
    assert (y_c != y).mean() > 0.3
    unseen, _ = exp.apply_shift(X, y, "unseen_category", 1.0, "lead_days", np.random.default_rng(0), stats)
    assert (unseen.filter(like="cat_").sum(axis=1) == 0).all()


def test_experiment_end_to_end_writes_threshold(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("project:\n  name: x\n")
    summary = exp.main(["--drift-method", "ks", "--out-dir", str(tmp_path / "out"), "--config", str(cfg)])
    assert len(summary["results"]) == 4 * len(exp.SEVERITIES)
    assert (tmp_path / "out" / "drift_vs_performance.png").stat().st_size > 10_000
    assert summary["threshold"] is not None and 0 < summary["threshold"] <= 1
    written = yaml.safe_load(cfg.read_text())
    assert written["project"]["name"] == "x"
    assert written["monitoring"]["retraining"]["drift_share_threshold"] == round(summary["threshold"], 4)
    assert written["monitoring"]["retraining"]["drift_threshold_provenance"]["scenario"] in exp.INPUT_DRIFT_SCENARIOS
    # one Aim run per scenario, one tracked step per severity
    runs = {r.name: r for r in FakeAimRun.instances}
    assert set(runs) == {f"drift_{s}" for s in ("covariate", "concept", "noise_missing", "unseen_category")}
    steps = {s for n, s, *_ in runs["drift_covariate"].tracked if n == "accuracy"}
    assert steps == set(range(len(exp.SEVERITIES)))
