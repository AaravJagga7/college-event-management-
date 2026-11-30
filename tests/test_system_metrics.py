"""CPU, memory, latency, request count, error rate and container health reach Prometheus."""

import importlib.util
import json
import os

import yaml
from fastapi.testclient import TestClient

from app.main import app

MONITORING = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "infra", "monitoring")


def load(name, *parts):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MONITORING, *parts))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_requests_errors_latency_cpu_and_memory_are_exported():
    client = TestClient(app)
    client.get("/health")
    client.post("/predict/all", json={})
    client.get("/no/such/page/123")
    client.delete("/api/duty/assignments/abc123")
    text = client.get("/metrics").text
    assert 'rvce_http_requests_total{endpoint="/health",status="200"}' in text
    assert 'rvce_http_requests_total{endpoint="/predict/all",status="422"}' in text
    assert 'endpoint="unmatched",status="404"' in text and "/no/such/page" not in text
    assert "abc123" not in text                                              # route pattern, not the raw path
    assert 'rvce_http_request_duration_seconds_bucket{endpoint="/health",le="+Inf"}' in text
    assert "rvce_system_cpu_percent" in text and "rvce_system_memory_percent" in text


def fake_docker(path):
    if path.startswith("/containers/json"):
        return [{"Id": "a", "Names": ["/good"]}, {"Id": "b", "Names": ["/stopped"]}]
    if path == "/containers/a/json":
        return {"State": {"Running": True, "Health": {"Status": "healthy"}}, "RestartCount": 2}
    if path == "/containers/b/json":
        return {"State": {"Running": False}, "RestartCount": 0}
    return {"cpu_stats": {"cpu_usage": {"total_usage": 300}, "system_cpu_usage": 2000, "online_cpus": 4},
            "precpu_stats": {"cpu_usage": {"total_usage": 100}, "system_cpu_usage": 1000},
            "memory_stats": {"usage": 500, "limit": 1000, "stats": {"inactive_file": 100}}}


def test_container_exporter_reports_health_cpu_memory_and_restarts():
    text = load("exporter", "container_exporter.py").collect(fake_docker)
    for line in ('rvce_container_up{name="good"} 1.0', 'rvce_container_up{name="stopped"} 0.0',
                 'rvce_container_healthy{name="good"} 1.0', 'rvce_container_restarts{name="good"} 2.0',
                 'rvce_container_cpu_percent{name="good"} 80.0', 'rvce_container_memory_bytes{name="good"} 400.0'):
        assert line in text
    assert 'cpu_percent{name="stopped"}' not in text


def test_system_dashboard_file_matches_builder_and_alerts_parse():
    builder = load("builder", "grafana", "build_live_dashboard.py")
    with open(os.path.join(MONITORING, "grafana", "dashboards", "rvce-system.json")) as f:
        assert json.load(f) == builder.build(builder.SYSTEM_PANELS, "rvce-system", "RVCE System Health")
    with open(os.path.join(MONITORING, "prometheus", "alerts.yml")) as f:
        names = {r["alert"] for g in yaml.safe_load(f)["groups"] for r in g["rules"]}
    assert {"HighCpuUsage", "HighMemoryUsage", "DashboardApiSlow", "DashboardHighErrorRate", "ContainerDown"} <= names
