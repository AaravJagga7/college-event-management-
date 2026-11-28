"""
End-to-end Dagster lifecycle in an isolated workspace (offline lakeFS store, mocked Aim):

  run 0  default fairness policy (DI >= 0.80): risk checklist blocks promotion (real model DI ~0.71)
  run 1  policy DI >= 0.70: no champion -> beats_champion bootstrap -> promoted
  run 2  same data + params -> identical challenger -> beats_champion FAILS -> promote_model skipped
  manual_approval_job promotes v2 (approver/reason in lakeFS commit metadata)
  rollback_job restores v1
  production monitoring on logged predictions with delayed labels
"""

import json
import os
import shutil

import pandas as pd
import pytest
from dagster import DagsterInstance

from tests.test_lifecycle_components import FakeAimRun

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["features_ready.csv", "rvce_8th_mile_data.csv", "config.yaml", "reports/evidently_drift_report.json",
         "reports/champion_metrics.json", "reports/models/cls_random_forest.joblib",
         "reports/models/reg_random_forest.joblib", "reports/models/champion_attendance_model.joblib",
         "reports/models/champion_budget_model.joblib"]


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    ws = tmp_path_factory.mktemp("lifecycle_ws")
    for f in FILES:
        src = os.path.join(REPO, f)
        if os.path.isfile(src):
            os.makedirs(ws / os.path.dirname(f), exist_ok=True)
            shutil.copy(src, ws / f)
    old_cwd = os.getcwd()
    os.chdir(ws)
    mp = pytest.MonkeyPatch()
    import aim
    mp.setattr(aim, "Run", FakeAimRun)
    mp.setenv("AUDIT_LOG_PATH", str(ws / "reports" / "audit_log.jsonl"))
    mp.setenv("PREDICTION_LOG_DIR", str(ws / "prediction_logs"))
    mp.delenv("SERVING_RELOAD_URL", raising=False)
    from dagster_orchestration.resources import LakeFSResource, ModelRegistryResource
    lakefs = LakeFSResource(endpoint="http://127.0.0.1:9/api/v1")
    resources = {"lakefs": lakefs,
                 "model_registry": ModelRegistryResource(lakefs=lakefs, local_store_root=str(ws / "store"))}
    yield ws, resources
    mp.undo()
    os.chdir(old_cwd)


def run_job(name, resources, run_config=None):
    from dagster import Definitions
    from dagster_orchestration.definitions import defs
    job = Definitions(assets=defs.assets, asset_checks=defs.asset_checks, jobs=defs.jobs,
                      resources=resources).get_job_def(name)
    with DagsterInstance.ephemeral() as instance:
        result = job.execute_in_process(run_config=run_config or {}, instance=instance, raise_on_error=False)
        checks = {e.asset_check_evaluation_data.asset_check_key.name: e.asset_check_evaluation_data.passed
                  for e in result.all_events if e.event_type_value == "ASSET_CHECK_EVALUATION"}
        materialized = {e.asset_key.to_user_string() for e in result.all_events if e.event_type_value == "ASSET_MATERIALIZATION"}
        mat_meta = {e.asset_key.to_user_string(): {k: v.value for k, v in e.materialization.metadata.items()}
                    for e in result.all_events if e.event_type_value == "ASSET_MATERIALIZATION"}
        return result, checks, materialized, mat_meta


def test_full_lifecycle(workspace):
    ws, resources = workspace
    registry = resources["model_registry"].get_registry()

    # ---- run 0: default fairness policy (0.80) blocks promotion ----------------------
    import yaml
    cfg = yaml.safe_load(open("config.yaml"))
    cfg["governance"]["fairness"]["min_disparate_impact"] = 0.80
    cfg["monitoring"]["retraining"]["drift_share_threshold"] = 0.30
    yaml.safe_dump(cfg, open("config.yaml", "w"))
    result, checks, mats, meta = run_job("approval_retraining_job", resources)
    assert result.success and checks["beats_champion"] is True  # bootstrap: no champion yet
    assert meta["risk_checklist"]["passed"] is False
    assert meta["promote_model"]["status"] == "BLOCKED_BY_RISK_CHECKLIST"
    risk = json.load(open("reports/governance/risk_checklist.json"))
    assert {i["check"] for i in risk["items"] if i["status"] == "FAIL"} == {"disparate_impact"}
    assert registry.get_champion("approval") is None
    assert registry.get_challenger("approval").version == "v1"
    m = meta["approval_model"]
    for key in ("accuracy", "f1_score", "roc_auc", "git_sha", "lakefs_data_commit", "aim_run_hash", "dagster_run_id",
                "duration_seconds"):
        assert key in m, key
    assert m["dagster_run_id"] == result.run_id and m["aim_run_hash"].startswith("fakehash")
    aim_run = next(r for r in FakeAimRun.instances if r.name == "task_b_approval_rf")
    assert aim_run.items["hparams"]["n_estimators"] == 150
    assert len({s for n, s, v, c in aim_run.tracked if n == "roc_auc" and c.get("curve") == "n_trees"}) > 5  # per-step

    # ---- run 1: policy set to 0.70 (the existing model_quality_gate level) -> promoted
    cfg = yaml.safe_load(open("config.yaml"))
    cfg["governance"]["fairness"]["min_disparate_impact"] = 0.70
    cfg["monitoring"]["retraining"]["drift_share_threshold"] = 0.30  # pin: don't inherit the experiment-written value
    yaml.safe_dump(cfg, open("config.yaml", "w"))
    result, checks, mats, meta = run_job("approval_retraining_job", resources)
    assert result.success, [e.message for e in result.all_events if e.is_failure]
    assert checks["beats_champion"] is True
    assert {"approval_model", "model_card", "register_challenger", "risk_checklist", "promote_model", "audit_log"} <= mats
    v1 = registry.get_champion("approval")
    assert v1.version == "v2" and meta["promote_model"]["status"] == "PROMOTED"
    card = registry.read_model_card("approval", v1.commit_id)
    assert "Model Card" in card and v1.data_commit in card and "Fairness (event_category)" in card
    assert json.loads(registry.read_artifact("approval", v1.commit_id, "metrics.json"))["metrics"]["roc_auc"] > 0.78

    # ---- run 2: identical challenger must NOT beat the champion -----------------------
    result2, checks2, mats2, _ = run_job("approval_retraining_job", resources)
    assert checks2["beats_champion"] is False
    assert "promote_model" not in mats2 and "audit_log" not in mats2  # blocked by the blocking check
    assert registry.get_champion("approval").commit_id == v1.commit_id
    v2 = registry.get_challenger("approval")
    assert v2.version == "v3"
    gate = json.load(open("reports/comparison/beats_champion_latest.json"))
    assert gate["challenger_commit"] == v2.commit_id and not gate["passed"]
    assert any(r["metric"] == "roc_auc" for r in gate["rows"]) and os.path.isfile(gate["chart_path"])

    # ---- manual approval overrides the gate, with audit trail --------------------------
    res, *_ = run_job("manual_approval_job", resources, {"ops": {"approve_and_promote": {"config": {
        "approver": "dr.rao", "reason": "accepted equal-quality retrain on new data"}}}})
    assert res.success
    assert registry.get_champion("approval").commit_id == v2.commit_id
    assert registry.get_previous_champion("approval").commit_id == v1.commit_id
    promo = registry.store.get_commit(registry.list_history("approval")[0]["commit_id"])
    assert promo["metadata"]["approver"] == "dr.rao" and promo["metadata"]["approval_type"] == "manual"

    # ---- rollback --------------------------------------------------------------------
    res, *_ = run_job("rollback_job", resources, {"ops": {"rollback_champion": {"config": {
        "approver": "oncall", "reason": "latency regression in prod"}}}})
    assert res.success and registry.get_champion("approval").commit_id == v1.commit_id
    from mlops_lifecycle.governance import read_audit_log
    actions = [e["action"] for e in read_audit_log()]
    assert "rollback" in actions and "manual_approval" in actions

    # ---- production monitoring with delayed labels -----------------------------------
    from mlops_lifecycle.prediction_logger import PredictionLogger
    df = pd.read_csv("features_ready.csv").iloc[:300]
    model = registry.load_model("approval", v1.commit_id)
    feats = list(model.feature_names_in_)
    log = PredictionLogger(log_dir=os.environ["PREDICTION_LOG_DIR"], flush_every=10_000)
    preds = model.predict(df[feats])
    for i, (row, p) in enumerate(zip(df[feats].to_dict("records"), preds)):
        log.log_prediction(request_id=f"r{i}", task="approval", endpoint="/predict/approval", features=row, prediction=p,
                           probability=None, model_version="v1", model_commit=v1.commit_id, model_source="lakefs:champion",
                           latency_ms=1.0)
    for i in range(150):  # only half the labels have arrived
        log.log_label(request_id=f"r{i}", task="approval", label=df["TARGET_accept"].iloc[i])
    log.flush()

    res, _, mats, meta = run_job("production_monitoring_job", resources)
    assert res.success, [e.message for e in res.all_events if e.is_failure]
    mon = meta["approval_production_monitoring"]
    assert isinstance(mon["drift_share"], float) and isinstance(mon["drifted_columns"], int)
    assert mon["performance_status"] == "ok" and mon["n_labelled"] == 150 and mon["n_current"] == 300
    expected_acc = float((preds[:150] == df["TARGET_accept"].iloc[:150].values).mean())
    assert mon["current_accuracy"] == pytest.approx(expected_acc, abs=1e-4)
    assert mon["reference_source"].startswith("local:")  # offline ledger commit has no stored objects
    assert meta["attendance_production_monitoring"]["status"] == "no_data"
    assert os.path.isdir("evidently_workspace")
    assert any(c["metadata"].get("task") == "approval" for c in registry.store.log("monitoring-reports"))
