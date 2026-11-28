"""
Step 1 (ClearML pipeline) tests with mocked ClearML + lakeFS clients.
No ClearML server or lakeFS server is needed.
"""

import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from mlops_clearml import approve, modeling, registry, scheduler, steps
from mlops_clearml.config import load_config
from mlops_clearml.validation import validate_raw

CFG = load_config()


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv("rvce_8th_mile_data.csv")


@pytest.fixture(scope="module")
def features():
    return pd.read_csv("features_ready.csv")


# ------------------------------------------------------------------------------ fakes
class FakeModel:
    """Stand-in for clearml.Model / OutputModel (tags, metadata, weights)."""
    _registry = {}

    def __init__(self, model_id=None, name="m", tags=None, metrics=None, weights=None, **kw):
        if model_id in FakeModel._registry and not kw:
            self.__dict__ = FakeModel._registry[model_id].__dict__
            return
        self.id = model_id or f"id{len(FakeModel._registry)}"
        self.name, self.tags, self.metadata, self.weights, self.published = name, list(tags or []), {}, weights, False
        if metrics is not None:
            self.metadata["metrics"] = json.dumps(metrics)
        FakeModel._registry[self.id] = self

    def get_metadata(self, key):
        return self.metadata.get(key)

    def set_metadata(self, key, value):
        self.metadata[key] = value
        return True

    def get_local_copy(self):
        return self.weights

    @classmethod
    def query_models(cls, project_name=None, model_name=None, tags=None, max_results=None, **kw):
        out = [m for m in cls._registry.values() if model_name in m.name and all(t in m.tags for t in (tags or []))]
        return list(reversed(out))[:max_results]


@pytest.fixture(autouse=True)
def _reset_fakes(monkeypatch):
    FakeModel._registry = {}
    monkeypatch.setattr(registry, "assign_project", lambda model, project: None)  # no real ClearML server in tests


class FakeOutputModel(FakeModel):
    def __init__(self, task=None, name=None, framework=None, tags=None, comment=None):
        super().__init__(name=name, tags=tags, framework=framework)
        self.comment, self.framework = comment, framework

    def update_weights(self, weights_filename=None, async_enable=True, **kw):
        import joblib
        self.weights_obj = joblib.load(weights_filename)
        return "http://files/model.pkl"

    def publish(self):
        self.published = True


def fake_task():
    task = MagicMock()
    task.id = "task123"
    return task


# ------------------------------------------------------------------------------ validation
class TestValidation:
    def test_real_dataset_passes(self, raw):
        report = validate_raw(raw)
        assert report["passed"], [c for c in report["checks"] if not c["passed"]]
        assert report["rows"] == 1500 and 0.7 < report["accept_rate"] < 0.9

    def test_detects_corruption(self, raw):
        bad = raw.copy()
        bad.loc[0, "Event_Category"] = "concert"
        bad.loc[1, "Registers"] = -5
        bad.loc[2, "Request Submitted On"] = "12/31/2099"
        bad.loc[3, "Faculty_id"] = None
        failed = {c["check"] for c in validate_raw(bad)["checks"] if not c["passed"]}
        assert failed == {"domain_Event_Category", "non_negative_numbers", "submitted_before_event", "no_nulls_in_key_fields"}

    def test_missing_columns_short_circuit(self, raw):
        report = validate_raw(raw.drop(columns=["Budget"]))
        assert not report["passed"] and report["checks"][0]["check"] == "required_columns"


# ------------------------------------------------------------------------------ lakeFS IO
def test_lakefs_resolve_and_read():
    from mlops_clearml import lakefs_io
    client = MagicMock()
    client.refs_api.log_commits.return_value = SimpleNamespace(results=[SimpleNamespace(
        id="abc123def4567890", message="ingest", creation_date=1, metadata={"k": "v"})])
    client.objects_api.get_object.return_value = bytearray(b"a,b\n1,2\n")
    ref = lakefs_io.resolve_ref(client, "repo", "main")
    assert ref["commit_id"] == "abc123def4567890" and ref["ref_type"] == "branch_or_tag"
    assert lakefs_io.resolve_ref(client, "repo", "abc123")["ref_type"] == "commit"
    df = lakefs_io.read_csv(client, "repo", ref["commit_id"], "raw/x.csv")
    assert df.to_dict("records") == [{"a": 1, "b": 2}]
    client.objects_api.get_object.assert_called_with(repository="repo", ref="abc123def4567890", path="raw/x.csv")


# ------------------------------------------------------------------------------ modeling
class TestModeling:
    @pytest.mark.parametrize("key", ["attendance", "budget", "room"])
    def test_train_evaluate_each_model(self, features, key):
        spec = CFG["models"][key]
        model, train_metrics, sizes = modeling.train(features, spec)
        assert sizes == {"n_train": 1200, "n_test": 300, "n_features": len(modeling.feature_columns(features, spec))}
        assert spec["target"] not in model.feature_names_in_
        _, X_te, _, y_te = modeling.split(features, spec, 0.2, 42)
        held = modeling.evaluate_model(model, X_te, y_te, spec["kind"])
        assert spec["primary_metric"] in held
        slices = modeling.slice_metrics(model, X_te, y_te, spec["kind"])
        assert set(slices["slice"]) <= {"academic", "cultural", "fun_club", "sports", "technical"} and len(slices) >= 4

    def test_no_target_leakage_in_feature_sets(self, features):
        for key, spec in CFG["models"].items():
            cols = modeling.feature_columns(features, spec)
            assert spec["target"] not in cols
            if key == "attendance":
                assert "fill_ratio" not in cols and "TARGET_budget" not in cols

    def test_split_is_deterministic(self, features):
        spec = CFG["models"]["room"]
        a, b = modeling.split(features, spec, 0.2, 42), modeling.split(features, spec, 0.2, 42)
        assert list(a[1].index) == list(b[1].index)

    def test_is_better_direction_and_threshold(self):
        mae = CFG["models"]["attendance"]   # lower is better, min 0.5
        assert modeling.is_better({"mae": 80.0}, {"mae": 81.0}, mae)[0]
        assert not modeling.is_better({"mae": 80.8}, {"mae": 81.0}, mae)[0]
        assert not modeling.is_better({"mae": 82.0}, {"mae": 81.0}, mae)[0]
        auc = CFG["models"]["room"]         # higher is better, min 0.005
        assert modeling.is_better({"roc_auc": 0.90}, {"roc_auc": 0.89}, auc)[0]
        assert not modeling.is_better({"roc_auc": 0.893}, {"roc_auc": 0.89}, auc)[0]
        ok, reason = modeling.is_better({"roc_auc": 0.8}, None, auc)
        assert ok and "first model" in reason

    def test_figures_are_plotly_json(self, features):
        spec = CFG["models"]["room"]
        model, _, _ = modeling.train(features, spec)
        _, X_te, _, y_te = modeling.split(features, spec, 0.2, 42)
        fig = modeling.classification_figure(y_te, model.predict_proba(X_te)[:, 1], "t")
        assert {"data", "layout"} <= set(fig) and modeling.importance_figure(model, "imp")["data"]
        assert modeling.regression_figure([1, 2, 3], [1.1, 2.2, 2.9], "r")["data"]


# ------------------------------------------------------------------------------ registry
class TestRegistry:
    def test_find_champion_exact_name_and_production_tag(self):
        FakeModel(name="room-booking-classifier", tags=["staging"])
        champ = FakeModel(name="room-booking-classifier", tags=["staging", "production"])
        FakeModel(name="room-booking-classifier-v2", tags=["production"])  # pattern match must be excluded
        assert registry.find_champion("p", "room-booking-classifier", FakeModel) is champ
        assert registry.find_champion("p", "budget-regressor", FakeModel) is None

    def test_register_model_writes_weights_metadata_and_project(self, features):
        assigned = []
        model, _, _ = modeling.train(features, CFG["models"]["budget"])
        out = registry.register_model(
            fake_task(), model, model_name="budget-regressor", metrics={"mae": 3600.0}, lakefs_commit="c" * 64,
            lakefs_repository="college-event-data", params={"n_estimators": 150}, tags=["staging", "lakefs:cccccccccccc"],
            comment="x", project="RVCE", output_model_cls=FakeOutputModel,
            project_assigner=lambda m, p: assigned.append((m.id, p)))
        assert out.published and out.framework == "ScikitLearn" and out.tags == ["staging", "lakefs:cccccccccccc"]
        assert json.loads(out.metadata["metrics"]) == {"mae": 3600.0}
        assert out.metadata["lakefs_commit"] == "c" * 64 and out.metadata["clearml_task_id"] == "task123"
        assert type(out.weights_obj).__name__ == "GradientBoostingRegressor"
        assert assigned == [(out.id, "RVCE")]

    def test_promote_moves_production_and_heals_duplicates(self):
        old = FakeModel(name="m", tags=["staging", "production"])
        stale = FakeModel(name="m", tags=["staging", "production"])
        new = FakeModel(name="m", tags=["staging", "pending-approval"])
        res = registry.promote(new, old, reason="better", approver="alice", other_production=[stale])
        assert res == {"promoted": new.id, "replaced": old.id, "reason": "better"}
        assert new.tags == ["staging", "production"] and new.metadata["promoted_by"] == "alice"
        assert old.tags == ["staging", "archived"] and "production" not in stale.tags
        assert old.metadata["archived_reason"] == f"replaced by {new.id}" and "archived" in stale.tags

    def test_approve_requires_approver_and_reason(self):
        m = FakeModel(name="m", tags=["staging"])
        with pytest.raises(ValueError):
            registry.approve(m, approver="", reason="x")
        registry.approve(m, approver="dr.rao", reason="reviewed slices")
        assert "approved" in m.tags and m.metadata["approved_by"] == "dr.rao"


# ------------------------------------------------------------------------------ steps (mocked ClearML + lakeFS)
@pytest.fixture
def clearml_task():
    task = fake_task()
    with patch("clearml.Task.current_task", return_value=task):
        yield task


def test_load_data_step_logs_lakefs_commit(raw, clearml_task):
    client = MagicMock()
    commit = "f" * 64
    client.refs_api.log_commits.return_value = SimpleNamespace(results=[SimpleNamespace(
        id=commit, message="ingest", creation_date=1, metadata={})])
    buf = io.BytesIO(); raw.to_csv(buf, index=False)
    client.objects_api.get_object.return_value = bytearray(buf.getvalue())
    with patch("mlops_clearml.lakefs_io.make_client", return_value=client):
        raw_df, processed_df, got_commit = steps.load_data("college-event-data", "main", "raw/a.csv", "processed/b.csv")
    assert got_commit == commit and len(raw_df) == 1500
    params = clearml_task.set_parameters.call_args.args[0]
    assert params["lakefs/commit_id"] == commit and params["lakefs/ref"] == "main"
    clearml_task.add_tags.assert_called_with([f"lakefs:{commit[:12]}"])


def test_validate_step_fails_pipeline_on_bad_data(raw, clearml_task):
    bad = raw.copy(); bad.loc[0, "Type"] = "Mega"
    with pytest.raises(ValueError, match="domain_Type"):
        steps.validate_data(bad, "c" * 64)
    assert steps.validate_data(raw, "c" * 64) is raw


def test_features_step_reuses_existing_feature_engineering(raw, features, clearml_task):
    out = steps.build_features(raw, features, "c" * 64)
    pd.testing.assert_frame_equal(out, features, check_dtype=False)
    logged = {c.args[0]: c.args[1] for c in clearml_task.get_logger().report_single_value.call_args_list}
    assert logged["matches_lakefs_processed_snapshot"] == 1 and logged["feature_columns"] == 25


@pytest.mark.parametrize("champion_auc,mode,expected", [
    (None, "challenger", "promoted"),        # bootstrap: first model of a name
    (0.50, "challenger", "challenger"),      # never promotes on its own, even when clearly better
    (0.99, "challenger", "challenger"),
    (0.50, "auto", "promoted"),              # legacy auto mode
    (0.99, "auto", "kept-in-staging"),
])
def test_register_step_promotion_rules(features, clearml_task, monkeypatch, champion_auc, mode, expected):
    spec = CFG["models"]["room"]
    model, _, _ = modeling.train(features, spec)
    champion = older = None
    if champion_auc is not None:
        champion = FakeModel(name=spec["model_name"], tags=["staging", "production"])
        older = FakeModel(name=spec["model_name"], tags=["staging", "challenger"])
        monkeypatch.setattr(registry, "load_weights", lambda m: (_ for _ in ()).throw(OSError("no fileserver")))
        champion.metadata["metrics"] = json.dumps({"roc_auc": champion_auc})
    monkeypatch.setattr(registry, "production_models", lambda p, n, cls=None: [champion] if champion else [])
    monkeypatch.setattr(registry, "challenger_models", lambda p, n, cls=None: [older] if older else [])
    monkeypatch.setattr(registry, "register_model", lambda task, m, **kw: FakeModel(name=kw["model_name"], tags=kw["tags"]))
    evaluation = {"metrics": {"roc_auc": 0.89, "f1": 0.9, "accuracy": 0.88, "precision": 0.9, "recall": 0.95}}
    res = steps.register_model(features, model, evaluation, "room", "c" * 64, "college-event-data", promotion_mode=mode)
    assert res["decision"] == expected
    tags = FakeModel._registry[res["model_id"]].tags
    assert ("production" in tags) == (expected == "promoted")
    if expected == "challenger":
        assert "challenger" in tags and "challenger" not in older.tags and "production" in champion.tags
    if champion is not None and expected == "promoted":
        assert "archived" in champion.tags and "production" not in champion.tags


def test_compare_step_skips_non_challengers():
    assert steps.compare_challenger({"decision": "promoted", "model_id": "x"}, "room")["skipped"]


# ------------------------------------------------------------------------------ approval + scheduler
def test_promote_if_approved():
    reloads = []
    notify = lambda url: reloads.append(url) or {"status": "ok"}  # noqa: E731
    champ = FakeModel(name="room-booking-classifier", tags=["staging", "production"], metrics={"roc_auc": 0.88})
    not_compared = FakeModel(name="room-booking-classifier", tags=["staging", "challenger", "approved"])
    assert "comparison" in approve.promote_if_approved(not_compared.id, FakeModel, CFG, notify)["reason"]
    unapproved = FakeModel(name="room-booking-classifier", tags=["staging", "challenger", "comparison-passed", "pending-approval"])
    assert approve.promote_if_approved(unapproved.id, FakeModel, CFG, notify)["reason"] == "not approved"
    assert reloads == [] and "production" in champ.tags

    cand = FakeModel(name="room-booking-classifier",
                     tags=["staging", "challenger", "comparison-passed", "pending-approval", "approved"])
    cand.metadata.update(approved_by="dr.rao", approval_reason="slices reviewed", comparison_task_id="t123")
    res = approve.promote_if_approved(cand.id, FakeModel, CFG, notify)
    assert res["promoted"] and res["replaced"] == champ.id
    assert "approved by dr.rao: slices reviewed; comparison task t123" in cand.metadata["promotion_reason"]
    assert "production" in cand.tags and not {"challenger", "pending-approval"} & set(cand.tags)
    assert champ.tags == ["staging", "archived"] and reloads == [CFG["promotion"]["serving_reload_url"]]

    ui = FakeModel(name="budget-regressor", tags=["staging", "comparison-passed", "approved"])  # tag added in ClearML UI
    assert approve.promote_if_approved(ui.id, FakeModel, CFG, notify)["promoted"] and ui.metadata["promoted_by"] == "clearml-ui"


def test_rollback_restores_archived_champion():
    old = FakeModel(name="budget-regressor", tags=["staging", "archived"])
    old.metadata["archived_at"] = "2026-11-01T00:00:00+00:00"
    current = FakeModel(name="budget-regressor", tags=["staging", "production"])
    res = registry.rollback("p", "budget-regressor", approver="oncall", reason="MAE spike", model_cls=FakeModel)
    assert res["rollback"] and res["promoted"] == old.id
    assert "production" in old.tags and "archived" in current.tags and "production" not in current.tags
    with pytest.raises(ValueError):
        registry.rollback("p", "budget-regressor", approver="", reason="x", model_cls=FakeModel)


def test_scheduler_launches_once_per_new_lakefs_commit(tmp_path):
    heads = iter(["a" * 64, "a" * 64, "b" * 64, "b" * 64])
    client = MagicMock()
    client.refs_api.log_commits.side_effect = lambda **kw: SimpleNamespace(results=[SimpleNamespace(
        id=next(heads), message="m", creation_date=1, metadata={})])
    launched = []
    runner = lambda cmd, cwd, env: launched.append((cmd, env["RVCE_PIPELINE_TRIGGER"])) or 0  # noqa: E731
    state = str(tmp_path / "state.json")
    assert scheduler.check_lakefs_and_launch(client, CFG, state, runner)["reason"] == "baseline recorded"
    assert scheduler.check_lakefs_and_launch(client, CFG, state, runner)["reason"] == "no new lakeFS commit"
    res = scheduler.check_lakefs_and_launch(client, CFG, state, runner)
    assert res["launched"] and launched[0][0][-2:] == ["--ref", "b" * 64] and "new lakeFS commit" in launched[0][1]
    assert not scheduler.check_lakefs_and_launch(client, CFG, state, runner)["launched"]
    assert len(launched) == 1


def test_failed_launch_is_retried(tmp_path):
    client = MagicMock()
    heads = iter(["a" * 64, "b" * 64, "b" * 64])
    client.refs_api.log_commits.side_effect = lambda **kw: SimpleNamespace(results=[SimpleNamespace(
        id=next(heads), message="m", creation_date=1, metadata={})])
    state = str(tmp_path / "s.json")
    scheduler.check_lakefs_and_launch(client, CFG, state, lambda *a, **k: 0)
    assert scheduler.check_lakefs_and_launch(client, CFG, state, lambda *a, **k: 1)["exit_code"] == 1
    assert scheduler.check_lakefs_and_launch(client, CFG, state, lambda *a, **k: 0)["launched"]  # retried


# ------------------------------------------------------------------------------ pipeline DAG
def test_pipeline_dag(monkeypatch):
    calls = []

    class FakePipe:
        def __init__(self, **kw): self.kw, self.params = kw, {}
        def add_parameter(self, name, default, description=None): self.params[name] = default
        def set_default_execution_queue(self, q): self.queue = q
        def add_function_step(self, name, function, **kw): calls.append((name, function.__name__, kw))

    import clearml
    monkeypatch.setattr(clearml, "PipelineController", FakePipe)
    from mlops_clearml.pipeline import build_pipeline
    pipe = build_pipeline(CFG, lakefs_ref="feature-branch")
    assert pipe.params == {"lakefs_repository": "college-event-data", "lakefs_ref": "feature-branch",
                           "promotion_mode": "challenger"}
    assert pipe.queue == "default"
    names = [c[0] for c in calls]
    assert names[:3] == ["load_data", "validate_data", "build_features"]
    for key in ("attendance", "budget", "room"):
        assert {f"train_{key}", f"evaluate_{key}", f"register_{key}", f"compare_{key}"} <= set(names)
    by_name = {n: kw for n, _, kw in calls}
    assert by_name["register_room"]["parents"] == ["evaluate_room"]
    assert by_name["compare_room"]["parents"] == ["register_room"]
    assert by_name["register_room"]["function_kwargs"]["promotion_mode"] == "${pipeline.promotion_mode}"
    for n, kw in by_name.items():
        if n == "load_data" or n.startswith("compare_") or "faculty" in n or "router" in n:
            continue  # faculty branch carries ${load_faculty_data.lakefs_commit} (tests/test_faculty_allocation.py)
        if True:
            assert kw["function_kwargs"]["lakefs_commit"] == "${load_data.lakefs_commit}"  # lineage on every step
