"""Generates grafana/dashboards/rvce-release.json (run: python infra/monitoring/grafana/build_release_dashboard.py)."""
import json
import os

DS = {"type": "prometheus", "uid": "prometheus"}
SEL = 'env=~"$env"'


def panel(i, kind, title, x, y, w, h, targets, unit=None, field=None):
    return {"id": i, "type": kind, "title": title, "datasource": DS, "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "fieldConfig": {"defaults": {**({"unit": unit} if unit else {}), **(field or {})}, "overrides": []}, "options": {},
            "targets": [{"datasource": DS, "refId": chr(65 + n), "expr": e, "legendFormat": label} for n, (e, label) in enumerate(targets)]}


panels = [
    panel(1, "stat", "Targets up (colour running)", 0, 0, 24, 4, [(f'up{{job="rvce-release",{SEL}}}', "{{env}} {{slot}}")]),
    panel(2, "timeseries", "Traffic by colour (req/s)", 0, 4, 12, 8,
          [(f'sum by (env, slot) (rate(inference_requests_total{{{SEL},endpoint=~"/predict/.*"}}[1m]))', "{{env}} {{slot}}")], "reqps"),
    panel(3, "timeseries", "5xx error rate by colour", 12, 4, 12, 8,
          [(f'sum by (env, slot) (rate(inference_requests_total{{{SEL},status=~"5.."}}[1m])) / clamp_min(sum by (env, slot) '
            f'(rate(inference_requests_total{{{SEL}}}[1m])), 1e-9)', "{{env}} {{slot}}")], "percentunit"),
    panel(4, "timeseries", "p95 latency by colour (canary limit 250 ms)", 0, 12, 12, 8,
          [(f'histogram_quantile(0.95, sum by (env, slot, le) (rate(inference_request_latency_seconds_bucket{{{SEL},'
            f'endpoint=~"/predict/.*"}}[1m])))', "{{env}} {{slot}}")], "s"),
    panel(5, "table", "Model versions serving", 12, 12, 12, 8, [(f"inference_model_info{{{SEL}}}", "")]),
]
panels[-1]["targets"][0].update(instant=True, format="table")
dashboard = {"uid": "rvce-release", "title": "RVCE Release — Blue/Green & Canary", "tags": ["rvce", "release"], "schemaVersion": 39,
             "version": 1, "refresh": "10s", "time": {"from": "now-30m", "to": "now"}, "editable": False, "panels": panels,
             "templating": {"list": [{"name": "env", "type": "custom", "query": "staging,production,rehearsal", "includeAll": True,
                                      "allValue": ".*", "current": {"text": "All", "value": "$__all"}}]}}
out = os.path.join(os.path.dirname(__file__), "dashboards", "rvce-release.json")
with open(out, "w") as f:
    json.dump(dashboard, f, indent=2)
print("wrote", out)
