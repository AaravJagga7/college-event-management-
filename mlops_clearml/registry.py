"""
ClearML Model Registry: champion/challenger lookup, registration with lakeFS lineage,
promotion after human approval, rollback, and serving reload.

Tag scheme (per model name, in the project):
  staging              every registered model
  challenger           newest retrained candidate (scored in shadow by the API, compared offline)
  comparison-passed /  result of the champion-vs-challenger comparison (mlops_clearml/compare.py)
  comparison-failed
  pending-approval     passed the comparison, waiting for a human
  approved             a human approved it (approve.py or the tag added in the ClearML UI)
  production           the current champion (exactly one per model name)
  archived             a former champion (rollback target). This is a normal tag, not ClearML's
                       system "archive", so the model stays visible and loadable.
  lakefs:<commit12>    lakeFS data commit the model was trained on (full id in metadata)
"""

import json
import os
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

PRODUCTION, STAGING, APPROVED, PENDING = "production", "staging", "approved", "pending-approval"
ARCHIVED = PREVIOUS = "archived"
CHALLENGER = "challenger"
COMPARISON_PASSED, COMPARISON_FAILED = "comparison-passed", "comparison-failed"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _query(project: str, model_name: str, tags: List[str], model_cls: Any = None, max_results: int = 20) -> List[Any]:
    if model_cls is None:
        from clearml import Model as model_cls
    models = model_cls.query_models(project_name=project, model_name=model_name, tags=tags, max_results=max_results)
    return [m for m in models if m.name == model_name]  # query_models matches the name as a pattern


def production_models(project: str, model_name: str, model_cls: Any = None) -> List[Any]:
    """All models of ``model_name`` tagged production, newest first."""
    return _query(project, model_name, [PRODUCTION], model_cls)


def find_champion(project: str, model_name: str, model_cls: Any = None):
    models = production_models(project, model_name, model_cls)
    return models[0] if models else None


def challenger_models(project: str, model_name: str, model_cls: Any = None) -> List[Any]:
    """Models tagged challenger that are not production, newest first."""
    return [m for m in _query(project, model_name, [CHALLENGER], model_cls) if PRODUCTION not in (m.tags or [])]


def find_challenger(project: str, model_name: str, model_cls: Any = None):
    """Newest challenger that is not (yet) production."""
    models = challenger_models(project, model_name, model_cls)
    return models[0] if models else None


def find_archived(project: str, model_name: str, model_cls: Any = None):
    """Most recently archived former champion (rollback target)."""
    models = [m for m in _query(project, model_name, [ARCHIVED], model_cls) if PRODUCTION not in (m.tags or [])]
    models.sort(key=lambda m: m.get_metadata("archived_at") or "", reverse=True)
    return models[0] if models else None


def assign_project(model: Any, project: str) -> None:
    """OutputModels created inside pipeline steps belong to no project; pin them to the registry project."""
    from clearml import Task
    from clearml.backend_api.session.client import APIClient
    project_id = Task.get_project_id(project)
    if project_id:
        APIClient().models.edit(model=model.id, project=project_id)


def champion_metrics(model: Any) -> Optional[Dict[str, float]]:
    raw = model.get_metadata("metrics") if model is not None else None
    return json.loads(raw) if raw else None


def load_weights(model: Any):
    import joblib
    return joblib.load(model.get_local_copy())


def set_tags(model: Any, add: List[str] = (), remove: List[str] = ()) -> List[str]:
    tags = [t for t in (model.tags or []) if t not in set(remove)]
    tags += [t for t in add if t not in tags]
    model.tags = tags
    return tags


def register_model(task: Any, model_obj: Any, *, model_name: str, metrics: Dict[str, float], lakefs_commit: str,
                   lakefs_repository: str, params: Dict[str, Any], tags: List[str], comment: str,
                   project: Optional[str] = None, output_model_cls: Any = None, project_assigner: Any = None) -> Any:
    """Create an OutputModel on ``task`` with weights, metrics and lakeFS lineage metadata; publish it."""
    import joblib
    if output_model_cls is None:
        from clearml import OutputModel as output_model_cls
    out = output_model_cls(task=task, name=model_name, framework="ScikitLearn", tags=list(tags), comment=comment)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, f"{model_name}.pkl")
        joblib.dump(model_obj, path)
        out.update_weights(weights_filename=path, async_enable=False)
    for key, value in {
        "metrics": json.dumps(metrics), "lakefs_commit": lakefs_commit, "lakefs_repository": lakefs_repository,
        "params": json.dumps(params, default=str), "registered_at": _now(), "clearml_task_id": getattr(task, "id", ""),
    }.items():
        out.set_metadata(key, str(value))
    out.publish()
    if project:
        (project_assigner or assign_project)(out, project)
    return out


def mark_challenger(new_model: Any, older: List[Any] = ()) -> None:
    """Only the newest candidate carries the `challenger` tag (it is what the API shadow-scores)."""
    for m in older:
        if m.id != new_model.id:
            set_tags(m, remove=[CHALLENGER])
    set_tags(new_model, add=[CHALLENGER])


def promote(new_model: Any, champion: Any, *, reason: str, approver: str = "pipeline",
            other_production: List[Any] = ()) -> Dict[str, Any]:
    """
    Move `production` to ``new_model``. The replaced champion is tagged `archived` (rollback target);
    any other model still tagged production is archived too, so exactly one champion remains.
    """
    for old in [champion, *other_production]:
        if old is not None and old.id != new_model.id:
            set_tags(old, add=[ARCHIVED], remove=[PRODUCTION])
            old.set_metadata("archived_at", _now())
            old.set_metadata("archived_reason", f"replaced by {new_model.id}")
    set_tags(new_model, add=[PRODUCTION], remove=[PENDING, CHALLENGER, ARCHIVED])
    new_model.set_metadata("promoted_at", _now())
    new_model.set_metadata("promotion_reason", reason)
    new_model.set_metadata("promoted_by", approver)
    return {"promoted": new_model.id, "replaced": champion.id if champion is not None else None, "reason": reason}


def approve(model: Any, *, approver: str, reason: str) -> Dict[str, Any]:
    if not approver or not reason:
        raise ValueError("approval requires an approver and a reason")
    set_tags(model, add=[APPROVED])
    model.set_metadata("approved_by", approver)
    model.set_metadata("approval_reason", reason)
    model.set_metadata("approved_at", _now())
    return {"approved": model.id, "approver": approver}


def rollback(project: str, model_name: str, *, approver: str, reason: str, model_cls: Any = None) -> Dict[str, Any]:
    """Restore the most recently archived champion; the current champion becomes archived."""
    if not approver or not reason:
        raise ValueError("rollback requires an approver and a reason")
    target = find_archived(project, model_name, model_cls)
    if target is None:
        raise RuntimeError(f"no archived model of {model_name} to roll back to")
    current = production_models(project, model_name, model_cls)
    res = promote(target, current[0] if current else None, reason=f"rollback by {approver}: {reason}",
                  approver=approver, other_production=current[1:])
    return {**res, "rollback": True}


def notify_serving(url: Optional[str], api_key: Optional[str] = None, timeout: float = 30.0) -> Dict[str, Any]:
    """POST the FastAPI /reload endpoint so the new production model (and challenger shadow) is served."""
    if not url:
        return {"status": "skipped", "detail": "no reload url configured"}
    api_key = api_key or os.getenv("INFERENCE_API_KEY") or _key_from_env_file()
    try:
        import requests
        r = requests.post(url, headers={"X-API-Key": api_key} if api_key else {}, timeout=timeout)
        return {"status": "ok" if r.ok else "error", "http_status": r.status_code,
                "loaded": (r.json() or {}).get("loaded") if r.ok else r.text[:200]}
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


def _key_from_env_file() -> Optional[str]:
    from mlops_clearml.config import PROJECT_ROOT
    try:
        with open(os.path.join(PROJECT_ROOT, ".env.inference")) as f:
            for line in f:
                if line.startswith("INFERENCE_API_KEYS="):
                    return json.loads(line.split("=", 1)[1])[0]
    except (OSError, ValueError, IndexError):
        return None
    return None
