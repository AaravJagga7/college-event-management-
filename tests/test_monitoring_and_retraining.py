"""
Production monitoring + retraining trigger tests.

* Parquet prediction log + delayed-label join
* Evidently monitoring (drift always, performance only once enough labels arrive)
* Pure trigger logic: drift, accuracy drop, new rows, cooldown, dedupe
* The real Dagster sensor, driven by monitoring materializations reported into an
  ephemeral instance (one simulation per trigger)
"""

import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from dagster import AssetMaterialization, DagsterInstance, MetadataValue, RunRequest, SkipReason, build_sensor_context

from mlops_lifecycle.monitoring import TaskSpec, join_delayed_labels, run_monitoring
from mlops_lifecycle.prediction_logger import PredictionLogger, load_labels, load_predictions
from mlops_lifecycle.triggers import (REASON_ACCURACY, REASON_DRIFT, REASON_ROWS, RetrainingThresholds,
                                      TriggerState, evaluate_retraining)

T = RetrainingThresholds(drift_share_threshold=0.30, accuracy_drop_threshold=0.05, new_rows_threshold=500, cooldown_hours=24)
NOW = 1_800_000_000.0
HOUR = 3600.0


# ------------------------------------------------------------------------------
# prediction log + delayed labels
# ------------------------------------------------------------------------------
def test_prediction_logger_roundtrip_and_label_join(tmp_path):
    log = PredictionLogger(log_dir=str(tmp_path), flush_every=1000)
    for i in range(4):
        log.log_prediction(request_id=f"r{i}", task="approval", endpoint="/predict/approval",
                           features={"lead_days": i, "room_capacity": 100}, prediction=i % 2, probability=0.4 + i / 10,
                           model_version="v1", model_commit="c1", model_source="lakefs:champion", latency_ms=1.0)
    log.log_label(request_id="r1", task="approval", label=1)
    log.log_label(request_id="r3", task="approval", label=0)
    log.log_label(request_id="r3", task="approval", label=1)  # corrected later: latest wins
    written = log.flush()
    assert len(written) == 2 and all(p.endswith(".parquet") for p in written)

    preds, labels = load_predictions(str(tmp_path), "approval"), load_labels(str(tmp_path), "approval")
    assert len(preds) == 4 and {"lead_days", "prediction", "model_commit"} <= set(preds.columns)
    joined = join_delayed_labels(preds, labels).set_index("request_id")
    assert joined.loc["r1", "label"] == 1 and joined.loc["r3", "label"] == 1
    assert joined["label"].isna().sum() == 2  # still pending


def test_logger_disabled_writes_nothing(tmp_path):
    log = PredictionLogger(log_dir=str(tmp_path), enabled=False)
    log.log_label(request_id="x", task="approval", label=1)
    assert log.flush() == []


@pytest.fixture(scope="module")
def monitoring_frames():
    rng = np.random.default_rng(1)
    n = 300
    ref = pd.DataFrame({"f1": rng.normal(size=n), "f2": rng.normal(size=n), "f3": rng.uniform(size=n)})
    ref["TARGET_accept"] = (ref["f1"] > 0).astype(int)
    cur = pd.DataFrame({"f1": rng.normal(size=n) + 2.0, "f2": rng.normal(size=n) + 2.0, "f3": rng.uniform(size=n)})
    cur["prediction"] = (cur["f1"] > 0).astype(int)
    cur["request_id"] = [f"r{i}" for i in range(n)]
    truth = (cur["f1"] > 0.5).astype(int)
    return TaskSpec("approval", "TARGET_accept", "classification", ["f1", "f2", "f3"]), ref, cur, truth


def test_monitoring_waits_for_delayed_labels(monitoring_frames):
    spec, ref, cur, truth = monitoring_frames
    labels = pd.DataFrame({"request_id": cur["request_id"][:10], "label": truth[:10]})
    r = run_monitoring(spec, ref, join_delayed_labels(cur, labels), min_labelled_rows=30)["result"]
    assert r.performance_status == "pending_labels" and r.current_accuracy is None
    assert r.drift_share == pytest.approx(2 / 3) and r.drifted_columns == 2  # drift does not wait for labels
    assert set(r.drifted_features) == {"f1", "f2"}
    assert r.n_labelled == 10 and r.label_coverage == pytest.approx(10 / 300, abs=1e-3)


def test_monitoring_computes_performance_once_labelled(monitoring_frames):
    spec, ref, cur, truth = monitoring_frames
    labels = pd.DataFrame({"request_id": cur["request_id"][:200], "label": truth[:200]})
    out = run_monitoring(spec, ref, join_delayed_labels(cur, labels), min_labelled_rows=30)
    r = out["result"]
    expected = float((cur["prediction"][:200] == truth[:200]).mean())
    assert r.performance_status == "ok" and r.current_accuracy == pytest.approx(expected)
    assert r.target_drift_score is not None and set(out["snapshots"]) == {"drift", "performance"}


def test_monitoring_no_data():
    spec = TaskSpec("approval", "TARGET_accept", "classification", ["f1"])
    r = run_monitoring(spec, pd.DataFrame({"f1": [1.0], "TARGET_accept": [1]}), pd.DataFrame())["result"]
    assert r.status == "no_data" and r.drift_share is None


# ------------------------------------------------------------------------------
# pure trigger logic
# ------------------------------------------------------------------------------
class TestTriggerDecision:
    def _state(self, **kw):
        return TriggerState(**{"rows_baseline": 1000, **kw})

    def test_drift_trigger(self):
        d = evaluate_retraining(self._state(), NOW, T, drift_share=0.45, monitoring_event_id=7, current_rows=1000)
        assert d.should_trigger and d.reasons == [REASON_DRIFT]
        assert d.run_config()["ops"]["approval_model"]["config"]["trigger_reason"] == REASON_DRIFT
        assert json.loads(d.run_config()["ops"]["approval_model"]["config"]["trigger_details"])[REASON_DRIFT]["value"] == 0.45
        assert d.tags["retrain/reasons"] == REASON_DRIFT and d.tags["retrain/run_key"] == d.run_key

    def test_drift_at_threshold_does_not_trigger(self):
        d = evaluate_retraining(self._state(), NOW, T, drift_share=0.30, monitoring_event_id=7, current_rows=1000)
        assert not d.should_trigger and d.new_state.last_monitoring_event == 7  # healthy evidence consumed

    def test_accuracy_drop_trigger(self):
        d = evaluate_retraining(self._state(), NOW, T, drift_share=0.1, current_accuracy=0.80,
                                champion_accuracy=0.86, monitoring_event_id=8, current_rows=1000)
        assert d.should_trigger and d.reasons == [REASON_ACCURACY]
        assert d.details["accuracy"]["relative_drop"] == pytest.approx((0.86 - 0.80) / 0.86, abs=1e-4)

    def test_small_accuracy_drop_does_not_trigger(self):
        d = evaluate_retraining(self._state(), NOW, T, current_accuracy=0.84, champion_accuracy=0.86,
                                monitoring_event_id=8, current_rows=1000)
        assert not d.should_trigger

    def test_new_rows_trigger_and_baseline_reset(self):
        d = evaluate_retraining(self._state(), NOW, T, current_rows=1500)
        assert d.should_trigger and d.reasons == [REASON_ROWS] and d.new_state.rows_baseline == 1500

    def test_first_observation_only_sets_row_baseline(self):
        d = evaluate_retraining(TriggerState(), NOW, T, current_rows=1500)
        assert not d.should_trigger and d.new_state.rows_baseline == 1500

    def test_multiple_reasons_combined(self):
        d = evaluate_retraining(self._state(), NOW, T, drift_share=0.5, current_accuracy=0.7, champion_accuracy=0.86,
                                monitoring_event_id=9, current_rows=2000)
        assert d.reasons == [REASON_DRIFT, REASON_ACCURACY, REASON_ROWS]

    def test_cooldown_blocks_and_keeps_evidence(self):
        state = self._state(last_triggered_at=NOW - 3 * HOUR)
        d = evaluate_retraining(state, NOW, T, drift_share=0.5, monitoring_event_id=10, current_rows=1000)
        assert not d.should_trigger and "cooldown" in d.skip_reason and "21.0h remaining" in d.skip_reason
        assert d.new_state.last_monitoring_event is None  # not consumed: fires once cooldown ends
        later = evaluate_retraining(d.new_state, NOW + 22 * HOUR, T, drift_share=0.5, monitoring_event_id=10, current_rows=1000)
        assert later.should_trigger

    def test_same_monitoring_event_never_triggers_twice(self):
        first = evaluate_retraining(self._state(), NOW, T, drift_share=0.5, monitoring_event_id=11, current_rows=1000)
        again = evaluate_retraining(first.new_state, NOW + 48 * HOUR, T, drift_share=0.5, monitoring_event_id=11,
                                    current_rows=1000)
        assert first.should_trigger and not again.should_trigger

    def test_run_key_is_deterministic_per_evidence(self):
        a = evaluate_retraining(self._state(), NOW, T, drift_share=0.5, monitoring_event_id=12, current_rows=1000)
        b = evaluate_retraining(self._state(), NOW + 5, T, drift_share=0.6, monitoring_event_id=12, current_rows=1000)
        c = evaluate_retraining(self._state(), NOW, T, drift_share=0.5, monitoring_event_id=13, current_rows=1000)
        assert a.run_key == b.run_key != c.run_key

    def test_state_roundtrip_and_corrupt_cursor(self):
        s = TriggerState(last_triggered_at=1.5, rows_baseline=3, last_monitoring_event=4)
        assert TriggerState.from_json(s.to_json()) == s
        assert TriggerState.from_json("not json") == TriggerState()

    def test_thresholds_from_config(self):
        t = RetrainingThresholds.from_config({"drift_share_threshold": "0.2", "new_rows_threshold": 50.0})
        assert t.drift_share_threshold == 0.2 and t.new_rows_threshold == 50 and t.cooldown_hours == 24


# ------------------------------------------------------------------------------
# Dagster sensor simulations
# ------------------------------------------------------------------------------
class FakeRegistryResource:
    """Stands in for ModelRegistryResource; champion accuracy 0.86."""
    def __init__(self, accuracy=0.86):
        champ = SimpleNamespace(metrics={"accuracy": accuracy}) if accuracy is not None else None
        self._reg = SimpleNamespace(get_champion=lambda name: champ)

    def get_registry(self):
        return self._reg


@pytest.fixture
def instance():
    with DagsterInstance.ephemeral() as inst:
        yield inst


def report_monitoring(instance, drift_share, accuracy="n/a"):
    instance.report_runless_asset_event(AssetMaterialization(
        asset_key="approval_production_monitoring",
        metadata={"drift_share": MetadataValue.float(drift_share),
                  "current_accuracy": MetadataValue.float(accuracy) if isinstance(accuracy, float) else MetadataValue.text(accuracy)},
    ))


def make_sensor(rows):
    from dagster_orchestration.jobs import approval_retraining_job
    from dagster_orchestration.sensors import make_retraining_trigger_sensor
    holder = {"rows": rows}
    return make_retraining_trigger_sensor(approval_retraining_job, row_counter=lambda: holder["rows"]), holder


def evaluate(sensor, instance, cursor=None, accuracy=0.86):
    ctx = build_sensor_context(instance=instance, cursor=cursor, resources={"model_registry": FakeRegistryResource(accuracy)})
    results = list(sensor(ctx))
    return results, ctx.cursor


@pytest.fixture
def fixed_thresholds(monkeypatch):
    """Pin thresholds so sensor tests don't depend on the experiment-written config.yaml value."""
    import mlops_lifecycle.triggers as triggers
    monkeypatch.setattr(triggers.RetrainingThresholds, "from_config", classmethod(lambda cls, cfg=None: T))


@pytest.mark.usefixtures("fixed_thresholds")
class TestRetrainingSensor:
    def test_drift_triggers_run_with_reason_in_config_and_tags(self, instance):
        sensor, _ = make_sensor(rows=1000)
        _, cursor = evaluate(sensor, instance)            # baseline rows
        report_monitoring(instance, drift_share=0.42)
        results, cursor = evaluate(sensor, instance, cursor)
        (req,) = results
        assert isinstance(req, RunRequest) and req.run_key.startswith("retrain-")
        cfg = req.run_config["ops"]["approval_model"]["config"]
        assert cfg["trigger_reason"] == "drift_share" and json.loads(cfg["trigger_details"])["drift_share"]["value"] == 0.42
        assert req.tags["retrain/reasons"] == "drift_share" and req.tags["retrain/trigger"] == "sensor"

    def test_accuracy_drop_triggers(self, instance):
        sensor, _ = make_sensor(rows=1000)
        _, cursor = evaluate(sensor, instance)
        report_monitoring(instance, drift_share=0.05, accuracy=0.79)   # (0.86-0.79)/0.86 = 8.1% > 5%
        (req,), _ = evaluate(sensor, instance, cursor)
        assert req.tags["retrain/reasons"] == "accuracy_drop"

    def test_pending_labels_do_not_trigger_accuracy(self, instance):
        sensor, _ = make_sensor(rows=1000)
        _, cursor = evaluate(sensor, instance)
        report_monitoring(instance, drift_share=0.05, accuracy="n/a")
        (skip,), _ = evaluate(sensor, instance, cursor)
        assert isinstance(skip, SkipReason)

    def test_new_rows_trigger(self, instance):
        sensor, holder = make_sensor(rows=1000)
        _, cursor = evaluate(sensor, instance)
        holder["rows"] = 1499
        (skip,), cursor = evaluate(sensor, instance, cursor)
        assert isinstance(skip, SkipReason)
        holder["rows"] = 1500
        (req,), cursor = evaluate(sensor, instance, cursor)
        assert req.tags["retrain/reasons"] == "new_rows"
        assert json.loads(cursor)["rows_baseline"] == 1500

    def test_cooldown_then_dedupe(self, instance):
        sensor, holder = make_sensor(rows=1000)
        _, cursor = evaluate(sensor, instance)
        report_monitoring(instance, drift_share=0.5)
        (req,), cursor = evaluate(sensor, instance, cursor)
        assert isinstance(req, RunRequest)

        report_monitoring(instance, drift_share=0.6)    # new evidence inside the 24h cooldown
        (skip,), cursor = evaluate(sensor, instance, cursor)
        assert isinstance(skip, SkipReason) and "cooldown" in skip.skip_message

        # pretend 25h passed: the pending drift evidence fires exactly once
        state = json.loads(cursor)
        state["last_triggered_at"] -= 25 * HOUR
        (req2,), cursor = evaluate(sensor, instance, json.dumps(state))
        assert isinstance(req2, RunRequest) and req2.run_key != req.run_key
        state = json.loads(cursor)
        state["last_triggered_at"] -= 25 * HOUR
        (skip2,), _ = evaluate(sensor, instance, json.dumps(state))
        assert isinstance(skip2, SkipReason)         # same monitoring event is not reused

    def test_no_monitoring_yet_skips(self, instance):
        sensor, _ = make_sensor(rows=None)
        (skip,), _ = evaluate(sensor, instance, accuracy=None)
        assert isinstance(skip, SkipReason)


def test_retraining_job_runs_champion_gate_automatically():
    """The sensor's target job contains the blocking beats_champion check upstream of promote_model."""
    from dagster_orchestration.definitions import defs
    job = defs.get_job_def("approval_retraining_job")
    check_names = {k.name for k in job.asset_layer.asset_graph.asset_check_keys}
    assert "beats_champion" in check_names
    assets = {k.to_user_string() for k in job.asset_layer.asset_graph.get_all_asset_keys()}
    assert {"approval_model", "model_card", "register_challenger", "promote_model", "audit_log"} <= assets
    sensor = next(s for s in defs.sensors if s.name == "retraining_trigger_sensor")
    assert sensor.job_name == "approval_retraining_job"
