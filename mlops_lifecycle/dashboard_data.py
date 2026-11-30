"""
Dashboard data-access layer.

Sources:
  * Dagster GraphQL API  (DAGSTER_GRAPHQL_URL, default http://127.0.0.1:3000/graphql)
      - monitoring asset materializations -> drift / performance trends
      - runs tagged retrain/trigger=sensor -> retraining history
      - run status for lineage
  * Aim  (AIM_REPO, default .aim) -> params / final metrics of the champion's training run
  * lakeFS model registry -> champion, challenger, model card, registry events

Every function returns JSON-serialisable dicts with a ``source`` field and falls
back to the files the pipeline writes (reports/...) when Dagster is unreachable,
so the dashboard keeps rendering without the Dagster webserver.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional

DAGSTER_GRAPHQL_URL = os.getenv("DAGSTER_GRAPHQL_URL", "http://127.0.0.1:3000/graphql")
REPORTS_DIR = "reports"


# ------------------------------------------------------------------------------
# Clients
# ------------------------------------------------------------------------------
class DagsterGraphQLClient:
    MATERIALIZATIONS = """
    query Materializations($assetKey: AssetKeyInput!, $limit: Int!) {
      assetOrError(assetKey: $assetKey) {
        ... on Asset {
          assetMaterializations(limit: $limit) {
            runId
            timestamp
            metadataEntries {
              label
              ... on FloatMetadataEntry { floatValue }
              ... on IntMetadataEntry { intValue }
              ... on TextMetadataEntry { text }
              ... on BoolMetadataEntry { boolValue }
            }
          }
        }
      }
    }"""

    RUNS = """
    query Runs($filter: RunsFilter, $limit: Int!) {
      runsOrError(filter: $filter, limit: $limit) {
        ... on Runs {
          results { runId jobName status startTime endTime tags { key value } }
        }
      }
    }"""

    RUN = """
    query Run($runId: ID!) {
      runOrError(runId: $runId) {
        ... on Run { runId jobName status startTime endTime tags { key value } }
      }
    }"""

    def __init__(self, url: str = DAGSTER_GRAPHQL_URL, timeout: float = 2.0, session: Any = None):
        self.url = url
        self.timeout = timeout
        if session is None:
            import requests
            session = requests.Session()
        self.session = session

    def query(self, query: str, variables: Dict[str, Any]) -> Dict[str, Any]:
        resp = self.session.post(self.url, json={"query": query, "variables": variables}, timeout=self.timeout)
        resp.raise_for_status()
        body = resp.json()
        if body.get("errors"):
            raise RuntimeError(body["errors"][0].get("message", "GraphQL error"))
        return body["data"]

    def asset_materializations(self, asset_key: str, limit: int = 50) -> List[Dict[str, Any]]:
        data = self.query(self.MATERIALIZATIONS, {"assetKey": {"path": asset_key.split("/")}, "limit": limit})
        out = []
        for m in (data.get("assetOrError") or {}).get("assetMaterializations", []) or []:
            md = {}
            for e in m["metadataEntries"]:
                for k in ("floatValue", "intValue", "text", "boolValue"):
                    if k in e and e[k] is not None:
                        md[e["label"]] = e[k]
            out.append({"run_id": m["runId"], "timestamp": float(m["timestamp"]) / 1000.0, "metadata": md})
        return out

    def runs(self, tags: Optional[Dict[str, str]] = None, limit: int = 20) -> List[Dict[str, Any]]:
        flt = {"tags": [{"key": k, "value": v} for k, v in (tags or {}).items()]} if tags else None
        data = self.query(self.RUNS, {"filter": flt, "limit": limit})
        results = (data.get("runsOrError") or {}).get("results", []) or []
        for r in results:
            r["tags"] = {t["key"]: t["value"] for t in r.get("tags", [])}
        return results

    def run(self, run_id: str) -> Optional[Dict[str, Any]]:
        data = self.query(self.RUN, {"runId": run_id}).get("runOrError") or {}
        if "runId" not in data:
            return None
        data["tags"] = {t["key"]: t["value"] for t in data.get("tags", [])}
        return data


def get_dagster_client() -> DagsterGraphQLClient:
    return DagsterGraphQLClient()


def get_registry():
    from app.registry import registry as serving_registry
    return serving_registry.get_lakefs_registry()


@lru_cache(maxsize=64)
def get_aim_run_summary(run_hash: str, repo: str = os.getenv("AIM_REPO", ".aim")) -> Dict[str, Any]:
    """Params + last value of each tracked metric for one Aim run (cached; runs are immutable once closed)."""
    if not run_hash:
        return {"available": False}
    try:
        from aim import Repo
        run = Repo(repo).get_run(run_hash)
        if run is None:
            return {"available": False, "hash": run_hash}
        metrics = {}
        for seq in run.metrics():
            ctx = seq.context.to_dict() if hasattr(seq.context, "to_dict") else {}
            if ctx.get("curve") == "n_trees":
                continue
            _, values = seq.values.sparse_numpy()
            if len(values):
                metrics[seq.name] = round(float(values[-1]), 4)
        return {"available": True, "hash": run_hash, "name": run.name, "experiment": run.experiment,
                "params": run.get("hparams", {}) or {}, "metrics": metrics}
    except Exception as exc:
        return {"available": False, "hash": run_hash, "error": str(exc)}


def _read_jsonl(path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[-limit:] if limit else rows


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------------------------
# Dashboard sections
# ------------------------------------------------------------------------------
def get_champion_info(task: str = "approval") -> Dict[str, Any]:
    reg = get_registry()
    champion = reg.get_champion(task)
    if champion is None:
        return {"task": task, "champion": None, "model_card": None, "source": "lakefs"}
    return {
        "task": task,
        "champion": champion.to_dict(),
        "model_card": reg.read_model_card(task, champion.commit_id),
        "source": "lakefs",
    }


def get_champion_vs_challenger(task: str = "approval") -> Dict[str, Any]:
    reg = get_registry()
    champion, challenger = reg.get_champion(task), reg.get_challenger(task)
    gate = _read_json(os.path.join(REPORTS_DIR, "comparison", "beats_champion_latest.json"))
    return {
        "task": task,
        "champion": champion.to_dict() if champion else None,
        "challenger": challenger.to_dict() if challenger else None,
        "gate": gate,  # latest beats_champion result (rows, passed, reasons)
        "source": "lakefs+beats_champion",
    }


def get_drift_performance_trends(task: str = "approval", limit: int = 50, client: Any = None) -> Dict[str, Any]:
    keys = ("drift_share", "drifted_columns", "current_accuracy", "current_f1", "current_mae", "current_r2",
            "n_current", "n_labelled", "label_coverage")
    try:
        client = client or get_dagster_client()
        mats = client.asset_materializations(f"{task}_production_monitoring", limit)
        points = [{"timestamp": m["timestamp"], "run_id": m["run_id"],
                   **{k: m["metadata"].get(k) for k in keys}} for m in mats]
        points.sort(key=lambda p: p["timestamp"])
        source = "dagster-graphql"
    except Exception as exc:
        from datetime import datetime
        rows = _read_jsonl(os.path.join(REPORTS_DIR, "monitoring", f"{task}_history.jsonl"), limit)
        points = [{"timestamp": datetime.fromisoformat(r["timestamp"]).timestamp(), "run_id": r.get("dagster_run_id"),
                   **{k: r.get(k) for k in keys}} for r in rows]
        source = f"local-history (dagster unavailable: {type(exc).__name__})"
    from mlops_lifecycle.lifecycle_config import load_lifecycle_config
    thresholds = load_lifecycle_config()["monitoring"]["retraining"]
    return {"task": task, "points": points, "thresholds": thresholds, "source": source}


TRAINING_JOBS = {"approval_retraining_job": "manual",                      # job -> trigger shown when no sensor reason
                 "rvce_event_intelligence_dagster_pipeline": "full pipeline"}


def get_retraining_history(limit: int = 20, client: Any = None) -> Dict[str, Any]:
    try:
        client = client or get_dagster_client()
        # every real training run, manual or sensor-triggered (monitoring and release runs are left out)
        runs = [r for r in client.runs(limit=200) if r["jobName"] in TRAINING_JOBS][:limit]
        items = [{"run_id": r["runId"], "job": r["jobName"], "status": r["status"], "started_at": r.get("startTime"),
                  "ended_at": r.get("endTime"), "reasons": r["tags"].get("retrain/reasons", TRAINING_JOBS[r["jobName"]]).split(","),
                  "run_key": r["tags"].get("retrain/run_key")} for r in runs]
        source = "dagster-graphql"
    except Exception as exc:
        rows = list(reversed(_read_jsonl(os.path.join(REPORTS_DIR, "retraining_history.jsonl"), limit)))
        items = [{"run_id": r.get("dagster_run_id"), "job": "approval_retraining_job", "status": "SUCCESS",
                  "started_at": r.get("trained_at"), "reasons": str(r.get("trigger_reason", "")).split(","),
                  "details": r.get("trigger_details"), "metrics": r.get("metrics")} for r in rows]
        source = f"local-history (dagster unavailable: {type(exc).__name__})"
    return {"items": items, "source": source}


def get_lineage(task: str = "approval", client: Any = None) -> Dict[str, Any]:
    champion = get_registry().get_champion(task)
    if champion is None:
        return {"task": task, "lineage": None, "source": "lakefs"}
    dagster_run = None
    try:
        dagster_run = (client or get_dagster_client()).run(champion.dagster_run_id) if champion.dagster_run_id else None
    except Exception as exc:
        dagster_run = {"error": f"dagster unavailable: {type(exc).__name__}"}
    return {
        "task": task,
        "lineage": {
            "model_version": champion.version,
            "model_commit": champion.commit_id,
            "model_uri": champion.uri,
            "git_sha": champion.git_sha,
            "data_commit": champion.data_commit,
            "aim_run_hash": champion.aim_run_hash,
            "dagster_run_id": champion.dagster_run_id,
        },
        "aim_run": get_aim_run_summary(champion.aim_run_hash),
        "dagster_run": dagster_run,
        "source": "lakefs+aim+dagster",
    }


def get_governance_log(task: str = "approval", limit: int = 30) -> Dict[str, Any]:
    from mlops_lifecycle.governance import read_audit_log
    events = [e for e in read_audit_log(limit=None) if e.get("model_name") in (task, None)][:limit]
    registry_events = get_registry().list_history(task, limit=limit)
    return {
        "task": task,
        "audit_log": events,
        "promotions": [e for e in registry_events if e["event"] in ("promote", "rollback")],
        "source": "audit_log+lakefs",
    }


def get_registry_status() -> Dict[str, Any]:
    """Which lakeFS backend the serving registry is using right now."""
    from mlops_lifecycle.lakefs_store import LakeFSClientStore
    store = get_registry().store
    live = isinstance(store, LakeFSClientStore)
    from lakefs_versioning import DEFAULT_ENDPOINT
    return {"backend": "lakefs-server" if live else "offline-store", "repository": store.repository,
            "endpoint": DEFAULT_ENDPOINT if live else None}


def get_risk_checklist() -> Optional[Dict[str, Any]]:
    return _read_json(os.path.join(REPORTS_DIR, "governance", "risk_checklist.json"))


def latest_drift_status(task: str = "approval") -> Dict[str, Any]:
    """Latest real monitoring result (no hardcoded status): from the monitoring history file."""
    rows = _read_jsonl(os.path.join(REPORTS_DIR, "monitoring", f"{task}_history.jsonl"), 1)
    if not rows:
        return {"status": "NO_MONITORING_RUNS", "drift_share": None}
    from mlops_lifecycle.lifecycle_config import load_lifecycle_config
    thr = load_lifecycle_config()["monitoring"]["retraining"]["drift_share_threshold"]
    r = rows[-1]
    share = r.get("drift_share")
    status = "NO_DATA" if share is None else ("DRIFT_DETECTED" if share > thr else "STABLE")
    return {"status": status, "drift_share": share, "threshold": thr, "drifted_columns": r.get("drifted_columns"),
            "current_accuracy": r.get("current_accuracy"), "evaluated_at": r.get("timestamp")}
