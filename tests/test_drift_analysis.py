"""Shared drift calculation: PSI behaviour, labelled scenarios, Evidently publishing and the dashboard endpoint."""

import json

import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from app import models_hub
from app.main import app
from mlops_lifecycle import drift_analysis as drift


@pytest.fixture(scope="module")
def prepared():
    features, years = drift.load_data()
    models = {}
    for task, target in drift.TARGETS.items():
        kind = RandomForestClassifier if task == "approval" else RandomForestRegressor
        columns = [c for c in features.columns if not c.startswith("TARGET")]
        models[task] = {"model": kind(n_estimators=10, random_state=1).fit(features[columns], features[target]),
                        "source": "test"}
    return features, years, models


def test_psi_is_zero_for_identical_data_and_large_after_a_shift():
    values = list(range(200))
    assert drift.psi(values, values) == pytest.approx(0, abs=1e-9)
    assert drift.psi(values, [v + 150 for v in values]) > drift.PSI_ALERT


def test_scenarios_change_only_what_they_name(prepared):
    features = prepared[0]
    inflated = drift.scenario(features, "Cost inflation", 0.5)
    assert inflated.drop(columns="TARGET_budget").equals(features.drop(columns="TARGET_budget"))
    assert (inflated["TARGET_budget"] > features["TARGET_budget"]).all()


def test_summary_covers_all_four_views(prepared):
    summary = drift.summarise(*prepared)
    assert set(summary["data_drift_editions"]) == {"2025", "2026"}
    assert set(summary["data_drift_simulated"]) == {"No change", *drift.SCENARIOS}
    assert all(len(v) == len(summary["features"]) for v in summary["data_drift_simulated"].values())
    assert set(summary["model_drift_editions"]) == set(drift.TARGETS)
    curve = summary["model_drift_simulated"][1]
    assert curve["mae"][-1] > curve["retrain_limit"]          # cost inflation must be caught by the error limit


def test_publish_replaces_only_its_own_project(prepared, tmp_path):
    from evidently.ui.workspace import Workspace

    path = str(tmp_path / "workspace")
    Workspace.create(path).create_project("someone-elses-project")
    first = drift.publish(path, *prepared)
    second = drift.publish(path, *prepared)
    ws = Workspace.create(path)
    assert sorted(p.name for p in ws.list_projects()) == [drift.PROJECT, "someone-elses-project"]
    assert first["runs"] == second["runs"] == len(ws.list_runs(second["project_id"])) == 15


def test_dashboard_endpoint(monkeypatch, tmp_path):
    client = TestClient(app)
    monkeypatch.setattr(models_hub, "SUMMARY_PATH", str(tmp_path / "missing.json"))
    assert client.get("/api/drift/summary").json()["analysis"] is None
    saved = tmp_path / "drift.json"
    saved.write_text(json.dumps({"rows": 900}))
    monkeypatch.setattr(models_hub, "SUMMARY_PATH", str(saved))
    assert client.get("/api/drift/summary").json()["analysis"] == {"rows": 900}
    assert 'id="tab-drift"' in client.get("/ui").text
