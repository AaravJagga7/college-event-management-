"""Retraining trigger, champion-vs-challenger gates and shadow deployment (no ClearML / lakeFS servers needed)."""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier

from mlops_clearml import compare, modeling
from mlops_clearml.config import load_config
from mlops_clearml.retrain_trigger import evaluate

CFG = load_config()
R = CFG["retraining"]
NOW = datetime(2026, 11, 20, 3, 0, tzinfo=timezone.utc)


def sig(n=500, labelled=300, drift=0.05, mae=90.0, champ=88.0):
    return {"n": n, "labelled": labelled, "drift_share": drift, "rolling_mae": mae, "champion_mae": champ}


# ------------------------------------------------------------------------------ trigger decisions
class TestTrigger:
    def test_healthy_skips(self):
        d = evaluate({"attendance": sig(), "budget": sig(mae=3700, champ=3687)}, 0, None, NOW, R)
        assert d["decision"] == "skip" and not d["reasons"]

    def test_drift_triggers(self):
        d = evaluate({"attendance": sig(drift=0.30)}, 0, None, NOW, R)
        assert d["decision"] == "retrain" and "drift share 0.300" in d["reasons"][0]

    def test_mae_degradation_triggers(self):
        d = evaluate({"budget": sig(mae=5000, champ=3687)}, 0, None, NOW, R)
        assert d["decision"] == "retrain" and "1.36x champion" in d["reasons"][0]

    def test_new_data_triggers(self):
        assert evaluate({}, 600, None, NOW, R)["decision"] == "retrain"
        assert evaluate({}, 499, None, NOW, R)["decision"] == "skip"

    def test_new_faculty_events_trigger(self):
        d = evaluate({}, 0, None, NOW, R, new_faculty_events=250, faculty_events_threshold=200)
        assert d["decision"] == "retrain" and "department events" in d["reasons"][0]

    def test_min_sample_sizes_suppress_untrustworthy_signals(self):
        d = evaluate({"attendance": sig(n=60, labelled=36, drift=0.40, mae=300)}, 0, None, NOW, R)
        assert d["decision"] == "skip" and len(d["ignored"]) == 2
        assert "n=60 < 200" in d["ignored"][0] and "labelled=36 < 100" in d["ignored"][1]

    def test_cooldown_blocks_then_releases(self):
        recent = NOW - timedelta(days=R["cooldown_days"] - 1)
        d = evaluate({"attendance": sig(drift=0.4)}, 0, recent, NOW, R)
        assert d["decision"] == "cooldown" and d["cooldown_until"].startswith("2026-11-21")
        old = NOW - timedelta(days=R["cooldown_days"] + 1)
        assert evaluate({"attendance": sig(drift=0.4)}, 0, old, NOW, R)["decision"] == "retrain"

    def test_force_respects_cooldown(self):
        assert evaluate({}, 0, None, NOW, R, force_reason="new semester")["decision"] == "retrain"
        assert evaluate({}, 0, NOW - timedelta(hours=1), NOW, R, force_reason="x")["decision"] == "cooldown"


# ------------------------------------------------------------------------------ comparison statistics + gates
def test_paired_bootstrap_detects_real_vs_noise_improvement():
    rng = np.random.default_rng(0)
    y = rng.normal(100, 20, 400)
    champ = y + rng.normal(0, 10, 400)
    better = y + rng.normal(0, 7, 400)
    noise = champ + rng.normal(0, 0.05, 400)
    from sklearn.metrics import mean_absolute_error
    real = compare.paired_bootstrap(y, champ, better, mean_absolute_error, False, 500)
    tiny = compare.paired_bootstrap(y, champ, noise, mean_absolute_error, False, 500)
    assert real["significant"] and real["ci_low"] > 0
    assert not tiny["significant"]
    assert compare.paired_ttest_abs_errors(y, champ, better)["p_value"] < 0.01
    assert compare.paired_ttest_abs_errors(y, champ, champ)["p_value"] == 1.0


@pytest.fixture(scope="module")
def data():
    feats = pd.read_csv("features_ready.csv")
    raw = pd.read_csv("rvce_8th_mile_data.csv")
    return feats, raw


def test_holdout_excludes_rows_seen_by_champion(data):
    feats, raw = data
    spec = CFG["models"]["budget"]
    X, y, info = compare.build_holdout(raw, spec, CFG["split"], raw)
    assert info["holdout_rows"] == info["test_split_rows"] == 300 and info["excluded_seen_by_champion"] == 0
    shuffled = raw.sample(frac=1, random_state=7)  # champion trained on a different split of the same rows
    X2, _, info2 = compare.build_holdout(raw, spec, CFG["split"], shuffled)
    assert info2["excluded_seen_by_champion"] > 200 and len(X2) == info2["holdout_rows"]
    seen = set(shuffled.reset_index(drop=True).loc[modeling.split(
        __import__("feature_engineering").extract_features(shuffled.reset_index(drop=True)).reset_index(drop=True),
        spec, 0.2, 42)[0].index, "SNO"])
    assert not seen & set(info2["holdout_sno"])


def test_slices_cover_category_type_designation_venue(data):
    feats, _ = data
    sl = compare.slice_columns(feats.head(200))
    assert list(sl.columns) == ["event_category", "event_type", "faculty_designation", "venue_size"]
    assert set(sl["event_type"]) <= {"Normal", "Important", "Very important"}


def _models(feats, spec, **kw):
    X = feats[modeling.feature_columns(feats, spec)]
    y = feats[spec["target"]]
    return X, y


def test_identical_challenger_fails_primary_and_significance(data):
    feats, _ = data
    spec = CFG["models"]["budget"]
    X_tr, X_te, y_tr, y_te = modeling.split(feats, spec, 0.2, 42)
    m = GradientBoostingRegressor(n_estimators=30, random_state=0).fit(X_tr, y_tr)
    lat = {"champion": {"p50_ms": 1, "p95_ms": 1, "size_kb": 10, "batch_rows_per_s": 1},
           "challenger": {"p50_ms": 1, "p95_ms": 1, "size_kb": 10, "batch_rows_per_s": 1}}
    res = compare.compare_models(m, m, X_te, y_te, spec, CFG["comparison"], latency=lat)
    gates = {g["gate"]: g["passed"] for g in res["gates"]}
    assert not res["passed"] and not gates["primary_metric"] and not gates["significance"]
    assert gates["slices"] and gates["fairness"] and gates["latency"]


def test_better_challenger_passes_and_latency_gate_blocks(data):
    feats, _ = data
    spec = CFG["models"]["budget"]
    X_tr, X_te, y_tr, y_te = modeling.split(feats, spec, 0.2, 42)
    weak = GradientBoostingRegressor(n_estimators=15, max_depth=2, random_state=0).fit(X_tr, y_tr)
    strong = GradientBoostingRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=0).fit(X_tr, y_tr)
    fast = {"champion": {"p50_ms": 1, "p95_ms": 1.0, "size_kb": 10, "batch_rows_per_s": 1},
            "challenger": {"p50_ms": 1, "p95_ms": 1.1, "size_kb": 50, "batch_rows_per_s": 1}}
    res = compare.compare_models(weak, strong, X_te, y_te, spec, CFG["comparison"], latency=fast)
    assert res["passed"], [g for g in res["gates"] if not g["passed"]]
    slow = {**fast, "challenger": {**fast["challenger"], "p95_ms": 80.0}}
    res2 = compare.compare_models(weak, strong, X_te, y_te, spec, CFG["comparison"], latency=slow)
    assert not res2["passed"] and [g["gate"] for g in res2["gates"] if not g["passed"]] == ["latency"]


def test_slice_regression_blocks_promotion(data):
    feats, _ = data
    spec = CFG["models"]["budget"]
    X_tr, X_te, y_tr, y_te = modeling.split(feats, spec, 0.2, 42)
    champ = GradientBoostingRegressor(n_estimators=150, random_state=0).fit(X_tr, y_tr)

    class Biased:  # better overall except much worse on cultural events
        feature_names_in_ = champ.feature_names_in_
        def predict(self, X):
            p = champ.predict(X) * 0.0 + np.asarray(y_te.loc[X.index]) if len(X) == len(y_te) else champ.predict(X)
            return np.where(X["cat_cultural"] == 1, p * 1.6, p)
    lat = {"champion": {"p50_ms": 1, "p95_ms": 1, "size_kb": 1, "batch_rows_per_s": 1},
           "challenger": {"p50_ms": 1, "p95_ms": 1, "size_kb": 1, "batch_rows_per_s": 1}}
    res = compare.compare_models(champ, Biased(), X_te, y_te, spec, CFG["comparison"], latency=lat)
    failing = [r for r in res["slices"].to_dict("records") if not r["passed"]]
    assert any(r["group"] == "cultural" for r in failing) and not res["passed"]


def test_evidently_comparison_report(tmp_path):
    y = np.r_[np.zeros(50), np.ones(50)]
    path = compare.evidently_comparison(y, np.linspace(0, 1, 100), np.r_[np.full(50, .2), np.full(50, .8)], "classification",
                                        str(tmp_path / "c.html"))
    assert open(path).read(200).lower().startswith("<!doctype html") or "html" in open(path).read(500).lower()


# ------------------------------------------------------------------------------ shadow deployment
def test_shadow_challenger_scored_but_never_returned(tmp_path):
    import joblib
    from inference_service.main import create_app
    from inference_service.model_store import ModelStore
    from inference_service.settings import Settings
    from inference_service.store import PredictionStore

    feats = pd.read_csv("features_ready.csv")
    files = {}
    for key, est in (("attendance", GradientBoostingRegressor(n_estimators=10)),
                     ("budget", GradientBoostingRegressor(n_estimators=10)),
                     ("room", RandomForestClassifier(n_estimators=10, random_state=0))):
        spec = CFG["models"][key]
        est.fit(feats[modeling.feature_columns(feats, spec)], feats[spec["target"]])
        joblib.dump(est, tmp_path / f"{key}.pkl")
        files[key] = str(tmp_path / f"{key}.pkl")
    shadow_attendance = GradientBoostingRegressor(n_estimators=3).fit(
        feats[modeling.feature_columns(feats, CFG["models"]["attendance"])], feats["TARGET_registers"] * 0 + 999)
    joblib.dump(shadow_attendance, tmp_path / "shadow.pkl")

    fetch = lambda k, n, p: {"path": files[k], "model_id": f"{k}-prod", "name": n, "lakefs_commit": "c" * 64}  # noqa: E731
    shadow = lambda k, n, p: ({"path": str(tmp_path / "shadow.pkl"), "model_id": "att-challenger", "name": n}  # noqa: E731
                              if k == "attendance" else None)
    settings = Settings(api_keys=["k"], model_cache_dir=str(tmp_path / "cache"), prediction_db=str(tmp_path / "p.sqlite"),
                        drift_status_file=str(tmp_path / "d.json"))
    app = create_app(settings, ModelStore(CFG_NAMES, settings.model_cache_dir, "p", fetcher=fetch, shadow_fetcher=shadow))
    body = {"event_date": "2025-10-16", "submitted_date": "2025-10-02", "start_time": "2:00pm", "duration_min": 120,
            "room_no": 101, "room_capacity": 350, "category": "cultural", "event_type": "Important",
            "faculty_designation": "Associate Professor", "faculty_event_count": 72, "room_usage_count": 122,
            "earlier_clash_count": 0}
    with TestClient(app) as c:
        r = c.post("/predict/attendance", json=body, headers={"X-API-Key": "k"}).json()
        assert r["model"]["model_id"] == "attendance-prod" and r["predicted_registrations"] < 990  # champion returned
        c.post("/feedback", json={"request_id": r["request_id"], "model": "attendance", "actual": 300},
               headers={"X-API-Key": "k"})
        info = c.get("/model-info", headers={"X-API-Key": "k"}).json()
        assert info["shadow"]["attendance"]["model_id"] == "att-challenger"
        live = info["shadow"]["attendance"]["live_comparison"]
        assert live["shadow_predictions"] == 1 and live["labelled"] == 1 and live["challenger_mae"] == pytest.approx(699, abs=1)
        metrics = c.get("/metrics").text
        assert 'inference_shadow_predictions_total{model="attendance",status="ok"} 1.0' in metrics
        assert 'inference_shadow_rolling_mae{model="attendance",variant="challenger"}' in metrics
    row = PredictionStore(settings.prediction_db).shadow_comparison("attendance", "att-challenger")
    assert row["shadow_predictions"] == 1


CFG_NAMES = {k: v["model_name"] for k, v in CFG["models"].items()}
