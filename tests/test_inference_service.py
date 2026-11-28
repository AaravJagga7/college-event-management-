"""Inference service tests (FastAPI TestClient, models from a fake ClearML fetcher / local cache)."""

import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier

from inference_service.main import create_app
from inference_service.model_store import ModelNotLoaded, ModelStore
from inference_service.settings import Settings
from inference_service.store import PredictionStore
from mlops_clearml import modeling
from mlops_clearml.config import load_config

KEY = "test-key"
NAMES = {"attendance": "attendance-regressor", "budget": "budget-regressor", "room": "room-booking-classifier"}
BODY = {"event_date": "2025-10-16", "submitted_date": "2025-10-02", "start_time": "2:00pm", "duration_min": 120,
        "room_no": 101, "room_capacity": 350, "category": "cultural", "event_type": "Important",
        "faculty_designation": "Associate Professor", "faculty_event_count": 72, "room_usage_count": 122,
        "earlier_clash_count": 0}


@pytest.fixture(scope="module")
def model_files(tmp_path_factory):
    """Small real models with the production feature sets, saved like ClearML weights."""
    feats, cfg = pd.read_csv("features_ready.csv"), load_config()
    d = tmp_path_factory.mktemp("weights")
    files = {}
    for key, est in (("attendance", GradientBoostingRegressor(n_estimators=20)),
                     ("budget", GradientBoostingRegressor(n_estimators=20)),
                     ("room", RandomForestClassifier(n_estimators=20, random_state=0))):
        spec = cfg["models"][key]
        X = feats[modeling.feature_columns(feats, spec)]
        path = d / f"{key}.pkl"
        joblib.dump(est.fit(X, feats[spec["target"]]), path)
        files[key] = str(path)
    return files


def fetcher_from(files, fail=()):
    def fetch(key, name, project):
        if key in fail:
            raise ConnectionError("ClearML unreachable")
        return {"path": files[key], "model_id": f"{key}-id-1", "name": name, "lakefs_commit": "c" * 64,
                "metrics": {"mae": 1.0}, "tags": ["production"]}
    return fetch


@pytest.fixture
def client_factory(tmp_path, model_files):
    def make(fail=(), api_keys=(KEY,)):
        settings = Settings(api_keys=list(api_keys), model_cache_dir=str(tmp_path / "cache"),
                            prediction_db=str(tmp_path / "pred.sqlite"), drift_status_file=str(tmp_path / "drift.json"))
        store = ModelStore(NAMES, settings.model_cache_dir, "p", fetcher=fetcher_from(model_files, fail),
                           shadow_fetcher=lambda *a: None)
        return TestClient(create_app(settings, store)), settings, store
    return make


@pytest.fixture
def client(client_factory):
    c, settings, store = client_factory()
    with c:
        yield c, settings, store


H = {"X-API-Key": KEY}


def test_health_ready_and_model_info(client):
    c, _, _ = client
    assert c.get("/health").json()["status"] == "ok"
    ready = c.get("/ready").json()
    assert ready["status"] == "ready" and ready["models"] == {"attendance": "clearml", "budget": "clearml", "room": "clearml"}
    info = c.get("/model-info", headers=H).json()["models"]
    assert info["room"]["model_id"] == "room-id-1" and info["room"]["lakefs_commit"] == "c" * 64


def test_api_key_required(client):
    c, _, _ = client
    for path in ("/predict/attendance", "/predict/budget", "/predict/room"):
        r = c.post(path, json=BODY)
        assert r.status_code == 401 and r.json()["error"] == "invalid or missing X-API-Key" and r.json()["request_id"]
        assert c.post(path, json=BODY, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/model-info").status_code == 401 and c.post("/reload").status_code == 401


def test_no_keys_configured_fails_closed(client_factory):
    c, _, _ = client_factory(api_keys=())
    with c:
        assert c.post("/predict/attendance", json=BODY, headers=H).status_code == 503


def test_predictions_and_schemas(client):
    c, _, _ = client
    a = c.post("/predict/attendance", json=BODY, headers=H)
    assert a.status_code == 200 and a.json()["predicted_registrations"] >= 0
    assert a.headers["X-Request-ID"] == a.json()["request_id"]
    b = c.post("/predict/budget", json={**BODY, "expected_registrations": 300}, headers=H).json()
    assert b["registrations_source"] == "provided" and b["registrations_used"] == 300 and b["predicted_budget_inr"] > 0
    b2 = c.post("/predict/budget", json=BODY, headers=H).json()
    assert b2["registrations_source"] == "predicted"
    r = c.post("/predict/room", json={**BODY, "expected_registrations": 700}, headers=H).json()
    assert 0 <= r["approval_probability"] <= 1 and r["decision"] in ("ACCEPT", "REJECT") and r["fill_ratio"] == 2.0


@pytest.mark.parametrize("patch,field", [
    ({"start_time": "25:99"}, "start_time"), ({"category": "concert"}, "category"),
    ({"duration_min": 5}, "duration_min"), ({"submitted_date": "2025-10-20"}, None),
])
def test_validation_errors(client, patch, field):
    c, _, _ = client
    r = c.post("/predict/attendance", json={**BODY, **patch}, headers=H)
    assert r.status_code == 422 and r.json()["error"] == "validation_error"
    if field:
        assert any(field in e["loc"] for e in r.json()["detail"])


def test_predictions_are_stored_and_feedback_joins(client):
    c, settings, _ = client
    rid = c.post("/predict/attendance", json=BODY, headers=H).json()["request_id"]
    assert c.post("/feedback", json={"request_id": rid, "model": "attendance", "actual": 250}, headers=H).status_code == 200
    assert c.post("/feedback", json={"request_id": "nope", "model": "attendance", "actual": 1}, headers=H).status_code == 404
    df = PredictionStore(settings.prediction_db).frame("attendance", labelled_only=True)
    assert len(df) == 1 and df.loc[0, "actual"] == 250 and df.loc[0, "model_id"] == "attendance-id-1"
    assert {"input_hash", "latency_ms", "room_capacity", "lead_days"} <= set(df.columns)


def test_metrics_endpoint(client, tmp_path):
    c, settings, _ = client
    rid = c.post("/predict/budget", json={**BODY, "expected_registrations": 300}, headers=H).json()["request_id"]
    c.post("/feedback", json={"request_id": rid, "model": "budget", "actual": 100000}, headers=H)
    c.post("/predict/attendance", json={**BODY, "category": "x"}, headers=H)  # validation error
    with open(settings.drift_status_file, "w") as f:
        json.dump({"models": {"budget": {"drift_share": 0.25, "drifted_columns": 5}}}, f)
    text = c.get("/metrics").text
    for metric in ("inference_requests_total", "inference_request_latency_seconds_bucket", "inference_prediction_value_bucket",
                   'inference_model_info{lakefs_commit="cccccccccccc",model="budget"', 'inference_drift_share{model="budget"} 0.25',
                   'inference_rolling_mae{model="budget"}', 'inference_errors_total{endpoint="/predict/attendance",error_type="validation"}'):
        assert metric in text, metric


def test_cache_fallback_when_clearml_down(client_factory, tmp_path):
    c1, settings, _ = client_factory()
    with c1:  # first start: ClearML up -> cache written
        pass
    assert json.load(open(f"{settings.model_cache_dir}/manifest.json"))["room"]["model_id"] == "room-id-1"
    c2, _, store = client_factory(fail=("attendance", "budget", "room"))
    with c2:
        assert c2.get("/ready").json()["models"] == {"attendance": "cache", "budget": "cache", "room": "cache"}
        assert c2.post("/predict/room", json=BODY, headers=H).json()["model"]["source"] == "cache"


def test_not_ready_without_any_model(client_factory):
    c, _, _ = client_factory(fail=("attendance", "budget", "room"))
    with c:
        assert c.get("/ready").status_code == 503
        r = c.post("/predict/attendance", json=BODY, headers=H)
        assert r.status_code == 503 and r.json()["error"] == "model_not_loaded"


def test_reload_keeps_old_model_when_clearml_fails(client, model_files):
    c, _, store = client
    store._fetch = fetcher_from(model_files, fail=("room",))
    res = c.post("/reload", headers=H).json()
    assert res["status"] == "partial" and "room" in res["errors"]
    assert res["loaded"]["room"] == "cache"  # falls back to the cached production model
    assert c.post("/predict/room", json=BODY, headers=H).status_code == 200


def test_model_store_get_unknown():
    with pytest.raises(ModelNotLoaded):
        ModelStore(NAMES, "/nonexistent", "p", fetcher=lambda *a: (_ for _ in ()).throw(OSError()),
                   shadow_fetcher=lambda *a: None).get("room")
