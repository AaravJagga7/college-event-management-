"""Lint and smoke endpoints, and the live drift sent to Prometheus, Grafana and Evidently."""

import importlib.util
import json
import os
import time

import pytest
from fastapi.testclient import TestClient

from app import checks_api, live_activity, live_drift, live_evidently, public_demo
from app.main import app

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("DASHBOARD_STATE_DIR", str(tmp_path / "state"))
    live_drift.reset()
    live_activity.reset()
    yield TestClient(app)
    live_drift.reset()


def test_lint_endpoint_reports_ruff(client):
    result = client.get("/api/checks/lint").json()
    assert result["passed"] and result["findings"] == 0 and result["tool"] == "ruff"


def test_smoke_endpoint_runs_the_script_against_this_server(client, monkeypatch):
    seen = {}

    def fake(args):
        seen["args"] = args
        return {"exit_code": 1, "seconds": 0.1, "stderr": "",
                "stdout": "PASS  health is HEALTHY\nFAIL  metrics are exposed\nSMOKE FAILED: 1/2 checks\n"}

    monkeypatch.setattr(checks_api, "_run", fake)
    result = client.get("/api/checks/smoke").json()
    assert not result["passed"] and [c["passed"] for c in result["checks"]] == [True, False]
    assert seen["args"][-1].startswith("http://127.0.0.1:")


def test_checks_are_closed_on_a_public_site():
    assert not public_demo.allowed("GET", "/api/checks/lint")


def test_live_drift_reaches_prometheus_only_once_measurable(client):
    empty = client.get("/metrics").text
    assert "rvce_live_window_bookings 0.0" in empty and "rvce_live_max_psi " not in empty
    for seed in range(2):
        live_drift.add_batch("Longer events", 60, severity=0.8, seed=seed)
    text = client.get("/metrics").text
    assert 'rvce_live_input_psi{feature="duration_min"}' in text and 'rvce_live_error_ratio{task="budget"}' in text
    assert "rvce_live_retrain_recommended 1.0" in text


def test_grafana_dashboard_queries_only_exported_metrics(client):
    spec = importlib.util.spec_from_file_location(
        "builder", os.path.join(ROOT, "infra", "monitoring", "grafana", "build_live_dashboard.py"))
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    for seed in range(2):
        live_drift.add_batch("Cost inflation", 60, severity=0.8, seed=seed)
    live_activity.record("booking", "x", "y")
    exported = client.get("/metrics").text
    for _, _, _, queries, _ in builder.DRIFT_PANELS:
        for query, _ in queries:
            name = next((w for w in query.replace("(", " ").replace("{", " ").replace(")", " ").split()
                         if w.startswith("rvce_")), None)
            assert name is None or name in exported, query
    with open(os.path.join(ROOT, "infra", "monitoring", "grafana", "dashboards", "rvce-live-drift.json")) as f:
        assert json.load(f) == builder.build(builder.DRIFT_PANELS, "rvce-live-drift", "RVCE Live Drift")


def test_evidently_gets_a_report_only_for_new_measurable_data(client, tmp_path):
    from evidently.ui.workspace import Workspace

    path = str(tmp_path / "workspace")
    assert not live_evidently.publish(path)                              # nothing to measure yet
    for seed in range(2):
        live_drift.add_batch("Cost inflation", 60, severity=0.8, seed=seed)
    assert live_evidently.publish(path) and not live_evidently.publish(path)     # once per change
    workspace = Workspace.create(path)
    project = workspace.search_project(live_evidently.PROJECT)[0]
    assert len(workspace.list_runs(project.id)) == 4                     # data drift + three models


def test_evidently_background_thread_publishes(client, monkeypatch, tmp_path):
    from evidently.ui.workspace import Workspace

    path = str(tmp_path / "workspace")
    monkeypatch.setenv("EVIDENTLY_LIVE_WORKSPACE", path)
    monkeypatch.setattr(live_evidently, "INTERVAL", 0.2)
    for seed in range(2):
        live_drift.add_batch("Normal", 60, seed=seed)
    stop = live_evidently.start()
    try:
        for _ in range(150):
            time.sleep(0.2)
            if live_evidently._published.get("key", ("",))[0] == path:
                break
    finally:
        stop()
    workspace = Workspace.create(path)
    assert len(workspace.list_runs(workspace.search_project(live_evidently.PROJECT)[0].id)) == 4
