"""
Governance helpers: append-only audit log and the pre-promotion risk checklist.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

def audit_log_path() -> str:
    return os.getenv("AUDIT_LOG_PATH", os.path.join("reports", "audit_log.jsonl"))


def _event_id(event: Dict[str, Any]) -> str:
    basis = {k: v for k, v in event.items() if k not in ("event_id", "logged_at")}
    return hashlib.sha1(json.dumps(basis, sort_keys=True, default=str).encode(), usedforsecurity=False).hexdigest()[:16]


def read_audit_log(path: Optional[str] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Audit events, newest first."""
    path = path or audit_log_path()
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        events = [json.loads(line) for line in f if line.strip()]
    events.reverse()
    return events[:limit] if limit else events


def append_audit_event(event: Dict[str, Any], path: Optional[str] = None) -> Dict[str, Any]:
    """Append an event; identical events (same content) are written only once."""
    path = path or audit_log_path()
    event = dict(event)
    event.setdefault("timestamp", datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"))
    event["event_id"] = event.get("event_id") or _event_id(event)
    existing = {e.get("event_id") for e in read_audit_log(path)}
    if event["event_id"] in existing:
        return {**event, "duplicate": True}
    event["logged_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(event, default=str) + "\n")
    return event


def registry_event_to_audit(model_name: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a ``ModelRegistry.list_history`` entry; event_id = lakeFS commit id (stable dedupe key)."""
    md = entry.get("metadata", {})
    return {
        "event_id": entry["commit_id"][:16],
        "source": "lakefs-model-registry",
        "action": entry.get("event"),
        "model_name": model_name,
        "lakefs_commit": entry["commit_id"],
        "version": entry.get("version") or md.get("promoted_version") or md.get("restored_version", ""),
        "actor": md.get("approver") or md.get("dagster_run_id") or "pipeline",
        "reason": md.get("reason", ""),
        "timestamp": md.get("timestamp") or md.get("registered_at", ""),
        "details": {k: v for k, v in md.items() if k in (
            "promoted_commit", "previous_champion", "restored_commit", "demoted_commit",
            "approval_type", "gate", "dagster_run_id", "git_sha", "data_commit")},
    }


def extract_drift_summary(report: Dict[str, Any]) -> Dict[str, Any]:
    """Pull drift share / drifted column count from an Evidently 0.7 snapshot dict or saved JSON."""
    for m in report.get("metrics", []):
        name = m.get("metric_name") or m.get("metric_id") or ""
        if name.startswith("DriftedColumnsCount"):
            value = m.get("value") or {}
            return {"drift_share": float(value.get("share", 0.0)), "drifted_columns": int(value.get("count", 0))}
    return {"drift_share": None, "drifted_columns": None}


def load_drift_status(json_path: str, drift_share_threshold: float) -> Dict[str, Any]:
    if not os.path.isfile(json_path):
        return {"status": "UNKNOWN", "drift_share": None, "drifted_columns": None, "source": f"{json_path} (missing)"}
    with open(json_path) as f:
        summary = extract_drift_summary(json.load(f))
    share = summary["drift_share"]
    status = "UNKNOWN" if share is None else ("DRIFT_DETECTED" if share > drift_share_threshold else "STABLE")
    return {**summary, "status": status, "source": json_path, "threshold": drift_share_threshold}


def build_risk_checklist(
    df: pd.DataFrame,
    *,
    fairness: Dict[str, Any],
    drift: Dict[str, Any],
    min_rows: int = 500,
    max_null_fraction: float = 0.0,
    required_columns: Optional[List[str]] = None,
    min_disparate_impact: float = 0.80,
    max_equal_opportunity_gap: float = 0.20,
) -> Dict[str, Any]:
    """Data quality, bias and drift checks; ``passed`` is False if any item FAILs (WARN does not block)."""
    items: List[Dict[str, Any]] = []

    def add(category: str, check: str, ok: bool, detail: str, warn_only: bool = False) -> None:
        items.append({"category": category, "check": check, "status": "PASS" if ok else ("WARN" if warn_only else "FAIL"),
                      "detail": detail})

    null_frac = float(df.isnull().mean().max()) if len(df.columns) else 0.0
    dup = int(df.duplicated().sum())
    missing_cols = sorted(set(required_columns or []) - set(df.columns))
    add("data_quality", "row_count", len(df) >= min_rows, f"{len(df)} rows (min {min_rows})")
    add("data_quality", "null_values", null_frac <= max_null_fraction, f"max column null fraction {null_frac:.3f}")
    add("data_quality", "schema", not missing_cols, "all required columns present" if not missing_cols else f"missing {missing_cols}")
    add("data_quality", "duplicate_rows", dup <= 0.05 * max(len(df), 1), f"{dup} duplicate rows", warn_only=True)

    di = fairness.get("disparate_impact", 1.0)
    add("bias", "disparate_impact", di >= min_disparate_impact,
        f"disparate impact {di:.3f} on '{fairness.get('column')}' (min {min_disparate_impact:.2f}; "
        f"lowest selection: {fairness.get('min_group')}, highest: {fairness.get('max_group')})")
    gap = fairness.get("equal_opportunity_gap", 0.0)
    add("bias", "equal_opportunity", gap <= max_equal_opportunity_gap,
        f"TPR gap {gap:.3f} (limit {max_equal_opportunity_gap:.2f})", warn_only=True)

    status = drift.get("status", "UNKNOWN")
    add("drift", "data_drift", status != "DRIFT_DETECTED",
        f"{status}: drift share {drift.get('drift_share')} (threshold {drift.get('threshold')})")
    if status == "UNKNOWN":
        items[-1]["status"] = "WARN"

    passed = all(i["status"] != "FAIL" for i in items)
    return {"passed": passed, "items": items,
            "summary": {s: sum(i["status"] == s for i in items) for s in ("PASS", "WARN", "FAIL")}}


def notify_serving_reload(url: Optional[str] = None, token: Optional[str] = None, timeout: float = 5.0) -> Dict[str, Any]:
    """Best-effort POST to the API's /reload after a promotion or rollback (set SERVING_RELOAD_URL to enable)."""
    url = url or os.getenv("SERVING_RELOAD_URL")
    if not url:
        return {"status": "skipped", "detail": "SERVING_RELOAD_URL not set"}
    token = token or os.getenv("RELOAD_TOKEN")
    try:
        import requests
        resp = requests.post(url, headers={"X-Reload-Token": token} if token else {}, timeout=timeout)
        return {"status": "ok" if resp.ok else "error", "http_status": resp.status_code}
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


def checklist_markdown(checklist: Dict[str, Any]) -> str:
    icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}
    lines = ["| Category | Check | Status | Detail |", "|---|---|---|---|"]
    lines += [f"| {i['category']} | {i['check']} | {icon[i['status']]} {i['status']} | {i['detail']} |" for i in checklist["items"]]
    return "\n".join(lines)
