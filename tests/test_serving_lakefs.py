"""
Serving tests: champion loaded from the lakeFS registry, /reload hot-swap,
request/prediction logging to Parquet, delayed-label /feedback, and the
dashboard data endpoints (Dagster GraphQL mocked as unavailable).
"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from app.main import app
from app.registry import registry
from mlops_lifecycle import dashboard_data
from mlops_lifecycle.lakefs_store import LocalLakeFSStore
from mlops_lifecycle.prediction_logger import load_labels, load_predictions, prediction_logger
from mlops_lifecycle.registry import ModelRegistry


@pytest.fixture
def served(tmp_path, monkeypatch):
    """Point the serving registry at a temp lakeFS store + temp prediction log, restore afterwards."""
    saved = (registry._lakefs_registry, dict(registry._models_cache),
             {k: dict(v) for k, v in registry._metadata_cache.items()}, prediction_logger.log_dir, prediction_logger.flush_every)
    lakefs_reg = ModelRegistry(LocalLakeFSStore(root=str(tmp_path / "store")))
    registry._lakefs_registry = lakefs_reg
    prediction_logger.log_dir, prediction_logger.flush_every = str(tmp_path / "logs"), 1
    monkeypatch.setattr(dashboard_data, "get_dagster_client",
                        lambda: (_ for _ in ()).throw(ConnectionError("dagster not running")))
    with TestClient(app) as client:
        yield client, lakefs_reg, str(tmp_path / "logs")
    (registry._lakefs_registry, registry._models_cache, registry._metadata_cache,
     prediction_logger.log_dir, prediction_logger.flush_every) = saved


def _approval_payload_and_model():
    df = pd.read_csv("features_ready.csv")
    feats = registry.FEATURE_SETS["approval"]
    model = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=0).fit(df[feats], df["TARGET_accept"])
    return df[feats].iloc[0].to_dict(), model


def test_reload_hot_swaps_to_lakefs_champion_and_logs_predictions(served):
    client, lakefs_reg, log_dir = served
    payload, model = _approval_payload_and_model()

    before = client.post("/predict/approval", json=payload).json()
    assert before["model_version"] == "1.0.0"  # local artifact, no champion yet

    v = lakefs_reg.register_model("approval", model, {"roc_auc": 0.8, "accuracy": 0.8}, "# card", "c_data")
    lakefs_reg.promote("approval", approver="test", reason="hot swap")

    res = client.post("/reload")
    assert res.status_code == 200
    report = res.json()["models"]
    assert report["approval"]["source"] == "lakefs:champion" and report["approval"]["commit_id"] == v.commit_id
    assert report["approval"]["changed"] and report["attendance"]["source"] == "local"

    resp = client.post("/predict/approval", json=payload, headers={"X-Request-ID": "req-123"})
    assert resp.json()["model_version"] == "v1" and resp.headers["X-Request-ID"] == "req-123"

    logged = load_predictions(log_dir, "approval")
    row = logged[logged["request_id"] == "req-123"].iloc[0]
    assert row["model_commit"] == v.commit_id and row["model_source"] == "lakefs:champion"
    assert row["endpoint"] == "/predict/approval" and set(registry.FEATURE_SETS["approval"]) <= set(logged.columns)

    fb = client.post("/feedback", json={"request_id": "req-123", "task": "approval", "label": 1})
    assert fb.status_code == 200
    assert load_labels(log_dir, "approval").set_index("request_id").loc["req-123", "label"] == 1


def test_generated_request_ids_are_unique(served):
    client, _, log_dir = served
    payload, _ = _approval_payload_and_model()
    ids = {client.post("/predict/approval", json=payload).headers["X-Request-ID"] for _ in range(3)}
    assert len(ids) == 3
    assert ids <= set(load_predictions(log_dir, "approval")["request_id"])


def test_reload_failure_keeps_serving_previous_models(served, monkeypatch):
    client, _, _ = served
    payload, _ = _approval_payload_and_model()
    old = registry.load_model("approval")
    monkeypatch.setattr(registry, "_fetch_model", lambda task: (_ for _ in ()).throw(OSError("lakeFS down")))
    assert client.post("/reload").status_code == 503
    assert registry.load_model("approval") is old
    assert client.post("/predict/approval", json=payload).status_code == 200


def test_reload_token_enforced(served, monkeypatch):
    client, _, _ = served
    monkeypatch.setenv("RELOAD_TOKEN", "s3cret")
    assert client.post("/reload").status_code == 401
    assert client.post("/reload", headers={"X-Reload-Token": "s3cret"}).status_code == 200


def test_dashboard_endpoints(served):
    client, lakefs_reg, _ = served
    _, model = _approval_payload_and_model()
    lakefs_reg.register_model("approval", model, {"roc_auc": 0.8, "f1": 0.9, "accuracy": 0.85}, "# Model Card v1",
                              "c_data", git_sha="abc", aim_run_hash="", dagster_run_id="run-1")
    lakefs_reg.promote("approval", approver="alice", reason="first")

    champ = client.get("/api/mlops/champion").json()
    assert champ["champion"]["version"] == "v1" and champ["model_card"] == "# Model Card v1"
    assert client.get("/api/mlops/comparison").json()["champion"]["version"] == "v1"
    trends = client.get("/api/mlops/trends").json()
    assert trends["source"].startswith("local-history") and "drift_share_threshold" in trends["thresholds"]
    assert client.get("/api/mlops/retraining").json()["source"].startswith("local-history")
    lineage = client.get("/api/mlops/lineage").json()["lineage"]
    assert lineage["git_sha"] == "abc" and lineage["data_commit"] == "c_data"
    gov = client.get("/api/mlops/governance").json()
    assert [p["event"] for p in gov["promotions"]] == ["promote"]


def test_dagster_graphql_client_parses_responses():
    class Resp:
        def __init__(self, data): self._d = data
        def raise_for_status(self): pass
        def json(self): return {"data": self._d}

    class Session:
        def __init__(self): self.calls = []
        def post(self, url, json, timeout):
            self.calls.append(json)
            if "assetOrError" in json["query"]:
                return Resp({"assetOrError": {"assetMaterializations": [{"runId": "r1", "timestamp": "1700000000000",
                            "metadataEntries": [{"label": "drift_share", "floatValue": 0.42}, {"label": "status", "text": "ok"}]}]}})
            return Resp({"runsOrError": {"results": [{"runId": "r2", "jobName": "approval_retraining_job", "status": "SUCCESS",
                         "startTime": 1.0, "endTime": 2.0, "tags": [{"key": "retrain/reasons", "value": "drift_share"}]}]}})

    session = Session()
    gql = dashboard_data.DagsterGraphQLClient(url="http://dagster/graphql", session=session)
    mats = gql.asset_materializations("approval_production_monitoring")
    assert mats == [{"run_id": "r1", "timestamp": 1700000000.0, "metadata": {"drift_share": 0.42, "status": "ok"}}]
    assert session.calls[0]["variables"]["assetKey"] == {"path": ["approval_production_monitoring"]}
    runs = gql.runs(tags={"retrain/trigger": "sensor"})
    assert runs[0]["tags"]["retrain/reasons"] == "drift_share"
    assert session.calls[1]["variables"]["filter"] == {"tags": [{"key": "retrain/trigger", "value": "sensor"}]}

    trends = dashboard_data.get_drift_performance_trends(client=gql)
    assert trends["source"] == "dagster-graphql" and trends["points"][0]["drift_share"] == 0.42
    hist = dashboard_data.get_retraining_history(client=gql)
    assert hist["items"][0]["reasons"] == ["drift_share"]

    class Manual:
        def runs(self, tags=None, limit=20):
            return [{"runId": "m", "jobName": "approval_retraining_job", "status": "SUCCESS", "tags": {}},
                    {"runId": "x", "jobName": "production_monitoring_job", "status": "SUCCESS", "tags": {}}]

    manual = dashboard_data.get_retraining_history(client=Manual())["items"]
    assert [(i["run_id"], i["reasons"]) for i in manual] == [("m", ["manual"])]
