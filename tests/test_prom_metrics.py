"""Prometheus gauges for drift and model scores, and the live Grafana dashboard definition."""

import importlib.util
import json
import os
import re

from fastapi.testclient import TestClient

from app import prom_metrics
from app.main import app

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_metrics_include_model_gauges_and_do_not_count_scrapes(monkeypatch, tmp_path):
    summary = {"features": ["hour"], "years": [2024, 2025], "data_drift_editions": {"2025": [0.04]},
               "data_drift_simulated": {"Longer events": [1.6]},
               "model_drift_editions": {"budget": {"metric": "Mean absolute error", "values": [4000, 3500]}}}
    saved = tmp_path / "drift.json"
    saved.write_text(json.dumps(summary))
    (tmp_path / "approval_history.jsonl").write_text('{"drift_share": 0.5, "n_current": 9}\n')
    monkeypatch.setattr(prom_metrics, "SUMMARY_PATH", str(saved))
    monkeypatch.setattr(prom_metrics, "MONITORING_DIR", str(tmp_path))
    client = TestClient(app)
    first, second = client.get("/metrics").text, client.get("/metrics").text
    assert 'rvce_data_drift_psi{comparison="2025 vs 2024",feature="hour"} 0.04' in second
    assert 'rvce_live_drift_requests{task="approval"} 9.0' in second
    total = lambda text: re.search(r"^rvce_requests_total (\d+)", text, re.M).group(1)
    assert total(first) == total(second)
    for line in second.splitlines():
        assert not line or line.startswith("#") or re.match(r'^[a-zA-Z_:][\w:]*(\{.*\})? -?[\d.eE+-]+$', line), line


def test_metrics_work_without_any_saved_results(monkeypatch, tmp_path):
    monkeypatch.setattr(prom_metrics, "SUMMARY_PATH", str(tmp_path / "none.json"))
    monkeypatch.setattr(prom_metrics, "MONITORING_DIR", str(tmp_path))
    text = prom_metrics.model_metrics_text()
    assert "rvce_data_drift" not in text and "rvce_live_drift_share" not in text    # nothing saved: nothing claimed


def test_live_dashboard_refreshes_and_fits_the_grid():
    spec = importlib.util.spec_from_file_location("live", os.path.join(ROOT, "infra/monitoring/grafana/build_live_dashboard.py"))
    live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    board = live.build()
    assert board["refresh"] == "5s" and all(p["gridPos"]["x"] + p["gridPos"]["w"] <= 24 for p in board["panels"])
