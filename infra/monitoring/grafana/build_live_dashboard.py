"""Generates grafana/dashboards/rvce-live.json: a 5-second live view of the Prometheus metrics."""

import json
import os

DS = {"type": "prometheus", "uid": "prometheus"}
P95 = 'histogram_quantile(0.95, sum by (le) (rate(inference_request_latency_seconds_bucket{endpoint=~"/predict/.*"}[1m])))'
# (type, title, width, [(query, legend)], unit)
PANELS = [
    ("stat", "Targets up", 6, [("sum(up)", "up")], None),
    ("stat", "Inference requests / s", 6, [('sum(rate(inference_requests_total{endpoint!~"/metrics|/health|/ready"}[1m])) or vector(0)', "req/s")], "reqps"),
    ("stat", "p95 latency", 6, [(P95, "p95")], "s"),
    ("stat", "Dashboard host memory", 6, [("rvce_system_memory_percent", "memory")], "percent"),
    ("timeseries", "Requests per second by endpoint", 12, [('sum by (endpoint) (rate(inference_requests_total{endpoint!~"/metrics|/health|/ready"}[1m]))', "{{endpoint}}")], "reqps"),
    ("timeseries", "p95 latency", 12, [(P95, "inference p95")], "s"),
    ("timeseries", "Predictions per second by model", 12, [("sum by (model) (rate(inference_predictions_total[1m]))", "{{model}}")], None),
    ("timeseries", "Booking dashboard predictions per second", 12, [("sum(rate(rvce_requests_total[1m]))", "all requests"), ('rate(rvce_predictions_total{task="all"}[1m])', "booking checks")], "reqps"),
    ("timeseries", "Rolling error: attendance (students)", 12, [('inference_rolling_mae{model="attendance"}', "attendance")], None),
    ("timeseries", "Rolling error: budget (rupees)", 12, [('inference_rolling_mae{model="budget"}', "budget")], "currencyINR"),
    ("timeseries", "Dashboard host CPU and memory", 12, [("rvce_system_cpu_percent", "CPU"), ("rvce_system_memory_percent", "memory")], "percent"),
    ("timeseries", "Live drift share (needs 200+ requests to judge)", 12, [("rvce_live_drift_share", "{{task}}")], "percentunit"),
    ("bargauge", "Data drift between editions: highest PSI", 12, [("max by (comparison) (rvce_data_drift_psi)", "{{comparison}}")], None),
    ("bargauge", "SIMULATED drift scenarios: highest PSI", 12, [("rvce_simulated_drift_max_psi", "{{scenario}}")], None),
]


# the dashboard's Live tab: appears once bookings flow through the app on port 8050
DRIFT_PANELS = [
    ("stat", "Bookings in window (drift needs 100)", 6, [("rvce_live_window_bookings", "bookings")], None),
    ("stat", "Highest live drift (PSI, limit 0.25)", 6, [("rvce_live_max_psi", "PSI")], None),
    ("stat", "Retraining recommended (1 = yes)", 6, [("rvce_live_retrain_recommended", "retrain")], None),
    ("stat", "Requests made in the dashboard", 6, [("sum(rvce_live_user_requests)", "requests")], None),
    ("timeseries", "Live data drift: highest PSI", 12, [("rvce_live_max_psi", "highest PSI"), ("rvce_live_psi_limit", "limit")], None),
    ("timeseries", "Live model drift: error vs starting error", 12, [("rvce_live_error_ratio", "{{task}}"), ("vector(1.2)", "retrain above")], None),
    ("bargauge", "Live drift by input (PSI)", 24, [("sort_desc(rvce_live_input_psi)", "{{feature}}")], None),
    ("timeseries", "Approval accuracy", 8, [('rvce_live_model_score{task="approval"}', "now"), ('rvce_live_model_baseline{task="approval"}', "start")], "percentunit"),
    ("timeseries", "Attendance mean error (students)", 8, [('rvce_live_model_score{task="attendance"}', "now"), ('rvce_live_model_baseline{task="attendance"}', "start")], None),
    ("timeseries", "Budget mean error (rupees)", 8, [('rvce_live_model_score{task="budget"}', "now"), ('rvce_live_model_baseline{task="budget"}', "start")], "currencyINR"),
    ("timeseries", "Input drift over time", 12, [("rvce_live_input_psi", "{{feature}}")], None),
    ("timeseries", "Blue-green traffic", 6, [("rvce_live_slot_traffic", "{{slot}}")], "percent"),
    ("timeseries", "Dashboard requests by type", 6, [("rvce_live_user_requests", "{{kind}}")], None),
]


ERRORS = ('100 * (sum(rate(rvce_http_requests_total{status=~"%s"}[1m])) or vector(0)) '
          '/ clamp_min(sum(rate(rvce_http_requests_total[1m])), 1e-9)')
LATENCY = 'histogram_quantile(%s, sum by (le) (rate(rvce_http_request_duration_seconds_bucket[1m])))'
# the basic service measures, in order: CPU, memory, latency, requests, errors, container health
SYSTEM_PANELS = [
    ("stat", "CPU usage", 4, [("rvce_system_cpu_percent", "computer")], "percent"),
    ("stat", "Memory usage", 4, [("rvce_system_memory_percent", "computer")], "percent"),
    ("stat", "API latency (p95)", 4, [(LATENCY % 0.95, "p95")], "s"),
    ("stat", "Requests per second", 4, [("sum(rate(rvce_http_requests_total[1m]))", "dashboard")], "reqps"),
    ("stat", "Error rate (5xx)", 4, [(ERRORS % "5..", "5xx")], "percent"),
    ("stat", "Containers running", 4, [("sum(rvce_container_up)", "running"), ("count(rvce_container_up)", "total")], None),
    ("timeseries", "CPU usage by container (100 = one processor)", 12, [("rvce_container_cpu_percent", "{{name}}")], "percent"),
    ("timeseries", "Memory usage by container", 12, [("rvce_container_memory_bytes", "{{name}}")], "bytes"),
    ("timeseries", "Computer CPU and memory", 12, [("rvce_system_cpu_percent", "CPU"), ("rvce_system_memory_percent", "memory")], "percent"),
    ("timeseries", "API latency", 12, [(LATENCY % 0.5, "dashboard p50"), (LATENCY % 0.95, "dashboard p95"), (P95, "inference p95")], "s"),
    ("timeseries", "Requests per second by endpoint", 12, [("sum by (endpoint) (rate(rvce_http_requests_total[1m])) > 0", "{{endpoint}}")], "reqps"),
    ("timeseries", "Error rate", 12, [(ERRORS % "5..", "server errors (5xx)"), (ERRORS % "4..", "rejected requests (4xx)")], "percent"),
    ("bargauge", "Container health: 1 = passing its check", 12, [("sort(rvce_container_healthy)", "{{name}}")], None),
    ("bargauge", "Container running: 1 = up", 12, [("sort(rvce_container_up)", "{{name}}")], None),
]


def build(definitions: list = PANELS, uid: str = "rvce-live", title_text: str = "RVCE Live Metrics") -> dict:
    panels, x, y = [], 0, 0
    for number, (kind, title, width, queries, unit) in enumerate(definitions, 1):
        height = 4 if kind == "stat" else 8
        if x + width > 24:
            x, y = 0, y + panels[-1]["gridPos"]["h"]
        targets = [{"datasource": DS, "expr": q, "legendFormat": legend, "refId": chr(65 + i),
                    **({"instant": True, "range": False} if kind == "bargauge" else {})} for i, (q, legend) in enumerate(queries)]
        defaults = {"unit": unit} if unit else {}
        if "PSI" in title and kind in ("stat", "bargauge"):          # red above the significant-drift limit
            defaults["thresholds"] = {"mode": "absolute", "steps": [
                {"color": "green", "value": None}, {"color": "orange", "value": 0.1}, {"color": "red", "value": 0.25}]}
        if title.startswith("Container ") and kind == "bargauge":     # red when 0
            defaults["thresholds"] = {"mode": "absolute", "steps": [{"color": "red", "value": None},
                                                                     {"color": "green", "value": 1}]}
        panels.append({"id": number, "type": kind, "title": title, "datasource": DS, "targets": targets,
                       "gridPos": {"x": x, "y": y, "w": width, "h": height},
                       "fieldConfig": {"defaults": defaults, "overrides": []},
                       "options": {"orientation": "horizontal"} if kind == "bargauge" else {}})
        x += width
    return {"uid": uid, "title": title_text, "tags": ["rvce", "live"], "schemaVersion": 39,
            "refresh": "5s", "time": {"from": "now-15m", "to": "now"}, "panels": panels}


if __name__ == "__main__":
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboards")
    for name, dashboard in (("rvce-live.json", build()),
                            ("rvce-system.json", build(SYSTEM_PANELS, "rvce-system", "RVCE System Health")),
                            ("rvce-live-drift.json", build(DRIFT_PANELS, "rvce-live-drift", "RVCE Live Drift"))):
        with open(os.path.join(folder, name), "w") as f:
            json.dump(dashboard, f, indent=2)
        print(f"wrote {name} ({len(dashboard['panels'])} panels)")
