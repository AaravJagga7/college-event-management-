"""Generates grafana/dashboards/rvce-inference.json (run: python infra/monitoring/grafana/build_dashboard.py)."""

import json
import os

DS = {"type": "prometheus", "uid": "prometheus"}
MODELS = ["attendance", "budget", "room"]
_id = iter(range(1, 1000))


def target(expr, legend="", instant=False, fmt=None):
    t = {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": chr(65 + len(legend) % 26)}
    if instant:
        t.update(instant=True, range=False)
    if fmt:
        t["format"] = fmt
    return t


def panel(kind, title, grid, targets, unit=None, desc="", options=None, field=None, transformations=None):
    p = {"id": next(_id), "type": kind, "title": title, "description": desc, "datasource": DS,
         "gridPos": dict(zip("xywh", grid)), "targets": targets,
         "fieldConfig": {"defaults": {**({"unit": unit} if unit else {}), **(field or {})}, "overrides": []},
         "options": options or {}}
    for i, t in enumerate(p["targets"]):
        t["refId"] = chr(65 + i)
    if transformations:
        p["transformations"] = transformations
    return p


def thresholds(*steps):
    return {"thresholds": {"mode": "absolute", "steps": [{"color": c, "value": v} for v, c in steps]}}


panels = [
    {"id": next(_id), "type": "row", "title": "Traffic & latency", "gridPos": {"x": 0, "y": 0, "w": 24, "h": 1}, "collapsed": False},
    panel("stat", "Requests / s", (0, 1, 4, 4), [target('sum(rate(inference_requests_total{endpoint=~"/predict/.*"}[$__rate_interval]))')],
          unit="reqps"),
    panel("stat", "Error rate", (4, 1, 4, 4), [target(
        # "or vector(0)": no failed requests means 0%, not "No data"
        '(sum(rate(inference_requests_total{status=~"4..|5..",endpoint!~"/metrics|/health|/ready"}[$__rate_interval])) or vector(0)) / '
        'clamp_min(sum(rate(inference_requests_total{endpoint!~"/metrics|/health|/ready"}[$__rate_interval])), 1e-9)')],
          unit="percentunit", field=thresholds((None, "green"), (0.01, "orange"), (0.05, "red"))),
    panel("stat", "p95 latency (predict)", (8, 1, 4, 4), [target(
        'histogram_quantile(0.95, sum by (le) (rate(inference_request_latency_seconds_bucket{endpoint=~"/predict/.*"}[$__rate_interval])))')],
          unit="s", field=thresholds((None, "green"), (0.05, "orange"), (0.1, "red"))),
    panel("stat", "Predictions served", (12, 1, 4, 4), [target("sum by (model) (inference_predictions_total)", "{{model}}")],
          options={"textMode": "value_and_name", "colorMode": "none"}),
    panel("table", "Active model versions", (16, 1, 8, 4), [target("inference_model_info", instant=True, fmt="table")],
          desc="ClearML production model per endpoint, with source (clearml|cache) and lakeFS training commit",
          transformations=[{"id": "organize", "options": {
              "excludeByName": {"Time": True, "Value": True, "__name__": True, "instance": True, "job": True, "service": True},
              "renameByName": {"model": "endpoint", "model_name": "model", "model_id": "ClearML model id",
                               "lakefs_commit": "lakeFS commit"}}}]),
    panel("timeseries", "Latency p50 / p95 by endpoint", (0, 5, 12, 8), [
        target('histogram_quantile(0.50, sum by (le, endpoint) (rate(inference_request_latency_seconds_bucket{endpoint=~"/predict/.*"}[$__rate_interval])))', "p50 {{endpoint}}"),
        target('histogram_quantile(0.95, sum by (le, endpoint) (rate(inference_request_latency_seconds_bucket{endpoint=~"/predict/.*"}[$__rate_interval])))', "p95 {{endpoint}}")],
          unit="s"),
    panel("timeseries", "Requests by status", (12, 5, 12, 8), [
        target('sum by (status) (rate(inference_requests_total{endpoint!~"/metrics|/health|/ready"}[$__rate_interval]))', "{{status}}"),
        target('sum by (error_type) (rate(inference_errors_total[$__rate_interval]))', "error: {{error_type}}")],
          unit="reqps"),
    {"id": next(_id), "type": "row", "title": "Predictions", "gridPos": {"x": 0, "y": 13, "w": 24, "h": 1}, "collapsed": False},
]
y = 14
for i, (m, _unit) in enumerate([("attendance", "short"), ("budget", "currencyINR"), ("room", "percentunit")]):
    panels.append(panel("bargauge", f"Prediction distribution — {m}", (i * 8, y, 8, 8), [target(
        f'sum by (le) (increase(inference_prediction_value_bucket{{model="{m}"}}[$__range]))', "{{le}}", instant=True, fmt="heatmap")],
        desc="Histogram of predicted values over the selected range",
        options={"orientation": "horizontal", "displayMode": "gradient", "showUnfilled": True}))
y += 8
panels += [
    {"id": next(_id), "type": "row", "title": "Model health (drift & performance)", "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "collapsed": False},
    panel("gauge", "Drift share (Evidently)", (0, y + 1, 8, 7), [target("max by (model) (inference_drift_share)", "{{model}}")],
          desc="Share of drifted input columns vs the lakeFS reference tag (serving monitor). Red = above the experiment-derived retraining threshold 0.1818.",
          unit="percentunit", field={"min": 0, "max": 1, **thresholds((None, "green"), (0.1, "orange"), (0.1818, "red"))}),
    panel("stat", "Rolling MAE", (8, y + 1, 8, 7), [target(f'inference_rolling_mae{{model="{m}"}}', m) for m in ("attendance", "budget")],
          desc="Mean absolute error over the most recent labelled predictions (ground truth from /feedback)",
          options={"textMode": "value_and_name", "colorMode": "background"},
          field=thresholds((None, "green"))),
    panel("stat", "Labelled predictions", (16, y + 1, 8, 7), [target("inference_labelled_predictions", "{{model}}")],
          options={"textMode": "value_and_name", "colorMode": "none"}),
    panel("timeseries", "Rolling MAE over time", (0, y + 8, 12, 8), [target(f'inference_rolling_mae{{model="{m}"}}', m) for m in ("attendance", "budget")],
          field={"custom": {"axisSoftMin": 0}}),
    panel("timeseries", "Drift share over time", (12, y + 8, 12, 8), [target("inference_drift_share", "{{model}}")],
          unit="percentunit", field={"min": 0, "max": 1, "custom": {"thresholdsStyle": {"mode": "line"}},
                                     **thresholds((None, "transparent"), (0.1818, "red"))}),
]

panels += [
    panel("timeseries", "Shadow: champion vs challenger MAE (live, labelled requests)", (0, y + 16, 12, 8),
          [target("inference_shadow_rolling_mae", "{{model}} {{variant}}")],
          desc="The challenger scores every request in the background; only the champion's prediction is returned."),
    panel("stat", "Shadow predictions", (12, y + 16, 12, 8),
          [target("sum by (model, status) (inference_shadow_predictions_total)", "{{model}} {{status}}"),
           target("inference_shadow_model_info", "challenger {{model}} {{model_id}}")],
          options={"textMode": "value_and_name", "colorMode": "none"}),
]
panels += [
    panel("timeseries", "Faculty allocations by department", (0, y + 24, 12, 8),
          [target("sum by (department, outcome) (increase(inference_faculty_allocations_total[$__rate_interval]))",
                  "{{department}} {{outcome}}")]),
    panel("stat", "Coordinator notifications queued", (12, y + 24, 12, 8),
          [target("sum(inference_notifications_queued_total) or vector(0)", "queued")], options={"colorMode": "none"}),
]
panels += [
    panel("bargauge", "Events routed to departments (router)", (0, y + 32, 12, 8),
          [target("sum by (department, source) (inference_event_routing_total)", "{{department}} ({{source}})", instant=True)],
          options={"orientation": "horizontal", "displayMode": "gradient"}),
    panel("bargauge", "Teacher roles assigned", (12, y + 32, 12, 8),
          [target("sum by (role) (inference_event_roles_assigned_total)", "{{role}}", instant=True)],
          options={"orientation": "horizontal", "displayMode": "gradient"}),
]
y += 24
LOKI = {"type": "loki", "uid": "loki"}
y += 16
panels += [
    {"id": next(_id), "type": "row", "title": "Logs (Loki — structlog JSON via Promtail)", "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "collapsed": False},
    {**panel("timeseries", "Log volume by level", (0, y + 1, 12, 7), [], unit="short"), "datasource": LOKI,
     "targets": [{"datasource": LOKI, "refId": "A", "legendFormat": "{{level}}",
                  "expr": 'sum by (level) (count_over_time({container="rvce-inference"}[$__auto]))'}]},
    {**panel("timeseries", "Predictions per model (from logs)", (12, y + 1, 12, 7), [], unit="short"), "datasource": LOKI,
     "targets": [{"datasource": LOKI, "refId": "A", "legendFormat": "{{model}}",
                  "expr": 'sum by (model) (count_over_time({container="rvce-inference", event="prediction"}[$__auto]))'}]},
    {"id": next(_id), "type": "logs", "title": "Inference logs (prediction / ground_truth / errors)", "datasource": LOKI,
     "gridPos": {"x": 0, "y": y + 8, "w": 24, "h": 12},
     "options": {"showTime": True, "wrapLogMessage": True, "prettifyLogMessage": False, "enableLogDetails": True,
                 "sortOrder": "Descending", "dedupStrategy": "none"},
     "targets": [{"datasource": LOKI, "refId": "A",
                  "expr": '{container="rvce-inference", event=~"prediction|ground_truth|models_loaded|models_reloaded|prediction_failed|unhandled_error"} | json'}]},
]

dashboard = {
    "uid": "rvce-inference", "title": "RVCE Inference — Model Monitoring", "tags": ["rvce", "inference", "mlops"],
    "timezone": "browser", "schemaVersion": 39, "version": 1, "refresh": "10s",
    "time": {"from": "now-1h", "to": "now"}, "editable": False, "panels": panels,
}
out = os.path.join(os.path.dirname(__file__), "dashboards", "rvce-inference.json")
with open(out, "w") as f:
    json.dump(dashboard, f, indent=2)
print(f"wrote {out} ({len(panels)} panels)")
