"""
Unit tests for lifecycle components: comparison gate, model card, governance,
Aim tracking (mocked), config persistence and the Optuna sweep (mocked Aim).
"""

import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from mlops_lifecycle.comparison import (ComparisonThresholds, compare_models, comparison_figure,
                                        comparison_markdown)
from mlops_lifecycle.governance import (append_audit_event, build_risk_checklist, extract_drift_summary,
                                        load_drift_status, read_audit_log, registry_event_to_audit)
from mlops_lifecycle.lifecycle_config import load_lifecycle_config, save_retraining_threshold
from mlops_lifecycle.model_card import (build_model_card_context, derive_event_category, fairness_report,
                                        render_model_card, segment_metrics)
from mlops_lifecycle.tracking import AimRunLogger, staged_classifier_metrics


# ------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------
class FakeAimRun:
    """Records everything an aim.Run would receive."""
    instances = []

    def __init__(self, repo=None, experiment=None):
        self.repo, self.experiment, self.name = repo, experiment, None
        self.hash = f"fakehash{len(FakeAimRun.instances)}"
        self.items, self.tracked, self.closed = {}, [], False
        FakeAimRun.instances.append(self)

    def __setitem__(self, k, v):
        self.items[k] = v

    def track(self, value, name, step=None, context=None):
        self.tracked.append((name, step, value, context))

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def _reset_fake_aim():
    FakeAimRun.instances = []


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + 0.5 * X["b"] + rng.normal(0, 0.8, 400) > 0).astype(int))
    return X, y


def fixed_latency(a_ms, b_ms):
    return lambda a, b, X: (a_ms, b_ms)


# ------------------------------------------------------------------------------
# comparison gate
# ------------------------------------------------------------------------------
class TestBeatsChampion:
    def test_bootstrap_when_no_champion(self, data):
        X, y = data
        res = compare_models(LogisticRegression().fit(X, y), None, X, y, latency_fn=fixed_latency(1, 1))
        assert res.passed and res.bootstrap

    def test_passes_with_improvement_and_no_regression(self, data):
        X, y = data
        weak = LogisticRegression().fit(X[["c"]].assign(a=0, b=0, d=0)[list("abcd")], y)  # nearly useless
        strong = LogisticRegression().fit(X, y)
        res = compare_models(strong, weak, X, y, latency_fn=fixed_latency(1.0, 1.0), size_fn=lambda m: 1000)
        assert res.passed, res.reasons
        assert any(r["metric"] == "roc_auc" and r["status"] == "PASS" for r in res.rows)

    def test_fails_when_improvement_below_min(self, data):
        X, y = data
        m = LogisticRegression().fit(X, y)
        res = compare_models(m, m, X, y, ComparisonThresholds(min_improvement=0.01),
                             latency_fn=fixed_latency(1, 1), size_fn=lambda m: 1000)
        assert not res.passed and "roc_auc improved by +0.0000" in res.reasons[0]

    def test_fails_on_latency_regression_above_limit(self, data):
        X, y = data
        weak, strong = LogisticRegression(C=1e-4).fit(X[["d"]].assign(a=0, b=0, c=0)[list("abcd")], y), LogisticRegression().fit(X, y)
        res = compare_models(strong, weak, X, y, ComparisonThresholds(max_latency_regression_pct=10),
                             latency_fn=fixed_latency(3.0, 2.0), size_fn=lambda m: 1000)  # +50%, +1ms
        assert not res.passed and any("latency regressed" in r for r in res.reasons)

    def test_latency_noise_floor_ignores_tiny_absolute_changes(self, data):
        X, y = data
        weak, strong = LogisticRegression(C=1e-4).fit(X[["d"]].assign(a=0, b=0, c=0)[list("abcd")], y), LogisticRegression().fit(X, y)
        res = compare_models(strong, weak, X, y, latency_fn=fixed_latency(0.15, 0.10), size_fn=lambda m: 1000)  # +50% but 0.05ms
        assert res.passed, res.reasons

    def test_fails_on_size_regression(self, data):
        X, y = data
        weak, strong = LogisticRegression(C=1e-4).fit(X[["d"]].assign(a=0, b=0, c=0)[list("abcd")], y), LogisticRegression().fit(X, y)
        sizes = {id(strong): 1200, id(weak): 1000}
        res = compare_models(strong, weak, X, y, latency_fn=fixed_latency(1, 1), size_fn=lambda m: sizes[id(m)])
        assert not res.passed and any("size regressed +20.0%" in r for r in res.reasons)

    def test_markdown_table_and_plotly_figure(self, data):
        X, y = data
        m = LogisticRegression().fit(X, y)
        res = compare_models(m, m, X, y, latency_fn=fixed_latency(1, 1), size_fn=lambda m: 1000)
        md = comparison_markdown(res)
        assert md.startswith("| Metric | Champion | Challenger |") and "**Gate FAILED**" in md
        fig = comparison_figure(res)
        assert {t.name for t in fig.data} >= {"champion", "challenger"}
        json.loads(fig.to_json())

    def test_thresholds_from_config(self):
        t = ComparisonThresholds.from_config({"min_improvement": "0.02", "max_size_regression_pct": 5, "unknown": 1})
        assert t.min_improvement == 0.02 and t.max_size_regression_pct == 5.0


# ------------------------------------------------------------------------------
# model card
# ------------------------------------------------------------------------------
class TestModelCard:
    def test_derive_event_category(self):
        df = pd.DataFrame({"cat_academic": [1, 0, 0], "cat_cultural": [0, 1, 0], "cat_fun_club": 0,
                           "cat_sports": 0, "cat_technical": 0})
        assert list(derive_event_category(df)) == ["academic", "cultural", "unknown"]

    def test_segments_and_fairness(self):
        y = np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1])
        pred = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1])
        seg = pd.Series(["a"] * 6 + ["b"] * 6)
        rows = segment_metrics(y, pred, pred.astype(float), seg)
        assert [r["segment"] for r in rows] == ["a", "b"]
        fair = fairness_report(rows, "event_category")
        assert fair["disparate_impact"] == pytest.approx(min(r["selection_rate"] for r in rows) / max(r["selection_rate"] for r in rows))
        assert fair["min_group"] in ("a", "b")

    def test_render_contains_all_sections(self):
        ctx = build_model_card_context(
            model_name="approval", version="v3", algorithm="RandomForestClassifier", params={"max_depth": 6},
            target="TARGET_accept", feature_count=22, metrics={"roc_auc": 0.87, "f1": 0.91, "accuracy": 0.86},
            segments=[{"segment": "cultural", "n": 50, "accuracy": 0.9, "f1": 0.92, "roc_auc": None, "selection_rate": 0.8}],
            segment_column="event_category",
            fairness={"column": "event_category", "disparate_impact": 0.91, "passes_four_fifths": True,
                      "equal_opportunity_gap": 0.05, "min_group": "sports", "max_group": "cultural"},
            training_data={"data_commit": "c_abc123", "uri": "lakefs://repo/c_abc123/processed/features_ready.csv",
                           "n_train": 1200, "n_test": 300, "positive_rate": 0.78, "split": "80/20"},
            drift={"status": "STABLE", "drift_share": 0.12, "drifted_columns": 3, "source": "evidently"},
            retraining={"drift_share_threshold": 0.3, "accuracy_drop_threshold": 0.05, "new_rows_threshold": 500, "cooldown_hours": 24},
            comparison={"primary_metric": "roc_auc", "min_improvement": 0.01, "max_latency_regression_pct": 10.0, "max_size_regression_pct": 10.0},
            lineage={"git_sha": "deadbeef", "aim_run_hash": "aimhash", "dagster_run_id": "run-1"},
            owner="rvce-mlops-team",
            version_history=[{"version": "v2", "commit_id": "f" * 64, "created_at": "2026-11-01", "tags": ["champion"], "metrics": {"roc_auc": 0.86}}],
        )
        md = render_model_card(ctx)
        for heading in ("Model details", "Intended use", "Training data", "Overall metrics", "Per-segment metrics",
                        "Fairness (event_category)", "Limitations", "Drift status", "Retraining policy", "Owner",
                        "Version history"):
            assert heading in md, heading
        assert "`c_abc123`" in md and "disparate-impact rule PASSED" in md and "| v2 | `ffffffffffff`" in md
        assert "drift share > **0.3**" in md and "n/a" in md  # roc_auc None for segment renders n/a


# ------------------------------------------------------------------------------
# governance
# ------------------------------------------------------------------------------
class TestGovernance:
    def test_audit_log_append_dedupe_and_order(self, tmp_path):
        path = str(tmp_path / "audit.jsonl")
        e1 = append_audit_event({"action": "promote", "actor": "alice", "timestamp": "t1"}, path)
        dup = append_audit_event({"action": "promote", "actor": "alice", "timestamp": "t1"}, path)
        append_audit_event({"action": "rollback", "actor": "bob", "timestamp": "t2"}, path)
        assert dup.get("duplicate") and not e1.get("duplicate")
        assert [e["action"] for e in read_audit_log(path)] == ["rollback", "promote"]

    def test_registry_event_uses_commit_as_stable_id(self):
        ev = registry_event_to_audit("approval", {"commit_id": "a" * 64, "event": "promote",
                                                  "metadata": {"approver": "alice", "reason": "ok", "promoted_version": "v2"}})
        assert ev["event_id"] == "a" * 16 and ev["actor"] == "alice" and ev["version"] == "v2"

    def test_drift_summary_from_saved_evidently_json(self):
        saved = {"metrics": [{"metric_name": "DriftedColumnsCount(drift_share=0.5)", "value": {"count": 5.0, "share": 0.2}}]}
        assert extract_drift_summary(saved) == {"drift_share": 0.2, "drifted_columns": 5}

    def test_load_drift_status(self, tmp_path):
        p = tmp_path / "d.json"
        p.write_text(json.dumps({"metrics": [{"metric_name": "DriftedColumnsCount()", "value": {"count": 9, "share": 0.4}}]}))
        assert load_drift_status(str(p), 0.3)["status"] == "DRIFT_DETECTED"
        assert load_drift_status(str(tmp_path / "missing.json"), 0.3)["status"] == "UNKNOWN"

    def test_risk_checklist_pass_and_fail(self):
        df = pd.DataFrame({"a": range(600), "TARGET_accept": [0, 1] * 300})
        ok_fair = {"column": "event_category", "disparate_impact": 0.9, "passes_four_fifths": True, "equal_opportunity_gap": 0.05}
        stable = {"status": "STABLE", "drift_share": 0.1, "threshold": 0.3}
        assert build_risk_checklist(df, fairness=ok_fair, drift=stable, required_columns=["a"])["passed"]

        biased = {**ok_fair, "disparate_impact": 0.6, "passes_four_fifths": False}
        res = build_risk_checklist(df, fairness=biased, drift={"status": "DRIFT_DETECTED", "drift_share": 0.5, "threshold": 0.3})
        failed = {i["check"] for i in res["items"] if i["status"] == "FAIL"}
        assert not res["passed"] and failed == {"disparate_impact", "data_drift"}

        lenient = build_risk_checklist(df, fairness=biased, drift=stable, min_disparate_impact=0.55)
        assert lenient["passed"]

        with_nulls = df.astype(float).copy()
        with_nulls.loc[0, "a"] = np.nan
        assert not build_risk_checklist(with_nulls, fairness=ok_fair, drift=stable)["passed"]


# ------------------------------------------------------------------------------
# tracking
# ------------------------------------------------------------------------------
class TestTracking:
    def test_aim_logger_records_params_and_steps(self):
        with AimRunLogger("train", experiment="exp", run_factory=FakeAimRun) as run:
            run.log_params({"n_estimators": 10, "class_weight": None, "obj": object()})
            run.track_series({"auc": [0.7, 0.8]}, steps=[1, 5])
            run.track(float("nan"), name="skipped")
        fake = FakeAimRun.instances[0]
        assert fake.name == "train" and fake.experiment == "exp" and fake.closed
        assert fake.items["hparams"]["n_estimators"] == 10 and isinstance(fake.items["hparams"]["obj"], str)
        assert [(n, s, v) for n, s, v, _ in fake.tracked] == [("auc", 1, 0.7), ("auc", 5, 0.8)]
        assert run.hash == "fakehash0"

    def test_aim_failures_never_raise(self):
        broken = MagicMock(side_effect=RuntimeError("repo locked"))
        log = MagicMock()
        run = AimRunLogger("x", run_factory=broken, logger=log)
        run.track(1.0, "m")
        run.close()
        assert not run.active and run.hash == "" and log.warning.called

    def test_staged_metrics_for_random_forest(self, data):
        X, y = data
        rf = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
        curve = staged_classifier_metrics(rf, X, y, checkpoints=[1, 10, 20])
        assert curve["steps"] == [1, 10, 20]
        full = rf.predict_proba(X)[:, 1]
        from sklearn.metrics import roc_auc_score
        assert curve["roc_auc"][-1] == pytest.approx(roc_auc_score(y, full))  # k=all trees == the forest


# ------------------------------------------------------------------------------
# config + optuna
# ------------------------------------------------------------------------------
def test_save_retraining_threshold_preserves_rest_of_config(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("# top comment\nproject:\n  name: x  # inline\n\nmodeling:\n  seed: 42\n\n"
                   "# governance comment\ngovernance:\n  owner: me\n")
    save_retraining_threshold(0.2345, {"scenario": "covariate"}, path=str(cfg))   # appended at end
    save_retraining_threshold(0.31, {"scenario": "noise_missing"}, path=str(cfg))  # replaced in place (last section)
    text = cfg.read_text()
    # move monitoring to the middle and rewrite again: following section + its comment must survive
    text = text.replace("# governance comment\ngovernance:\n  owner: me\n", "")
    cfg.write_text(text + "\n# governance comment\ngovernance:\n  owner: me\n")
    save_retraining_threshold(0.31, {"scenario": "noise_missing"}, path=str(cfg))
    text = cfg.read_text()
    assert "# top comment" in text and "name: x  # inline" in text and "seed: 42" in text
    assert "# governance comment\ngovernance:\n  owner: me" in text
    assert text.count("drift_share_threshold is written by") == 1
    assert text.count("monitoring:") == 1
    loaded = load_lifecycle_config(str(cfg))
    assert loaded["monitoring"]["retraining"]["drift_share_threshold"] == 0.31
    assert loaded["monitoring"]["retraining"]["drift_threshold_provenance"]["scenario"] == "noise_missing"
    assert loaded["monitoring"]["retraining"]["cooldown_hours"] == 24


def test_optuna_sweep_logs_each_trial_to_aim(data):
    from dagster_orchestration.jobs import run_optuna_sweep
    X, y = data
    result = run_optuna_sweep(X, y, n_trials=3, cv_folds=2, run_factory=FakeAimRun)
    assert result["n_trials"] == 3 and set(result["best_params"]) >= {"n_estimators", "max_depth"}
    trial_runs = [r for r in FakeAimRun.instances if (r.name or "").startswith("optuna_trial_")]
    assert len(trial_runs) == 3
    assert all(r.experiment == "optuna_approval_sweep" and r.closed for r in trial_runs)
    assert all(any(n == "cv_roc_auc" for n, *_ in r.tracked) for r in trial_runs)
    assert result["best_aim_run_hash"] in {r.hash for r in trial_runs}
