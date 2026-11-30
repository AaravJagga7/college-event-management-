"""
Blue-green deployments on the dashboard: see both colours, try a release in rehearsal, and roll back.

It drives release_pipeline.deploy (the same code as the Dagster release pipeline). Rules:
  * only from this machine, and only for requests made by this dashboard (no cross-site calls)
  * every action needs the operator's name and a reason, and is written to the audit log
  * a new release can be started here only in REHEARSAL; production releases go through the approval pipeline
  * rollback is allowed wherever there is a previous version
"""

import os
import threading
import uuid
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

import requests
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.models_hub import local_only
from mlops_lifecycle.governance import append_audit_event
from release_pipeline import deploy
from release_pipeline.common import load_config

DEPLOYABLE = {"rehearsal"}


def controls_enabled() -> None:
    if os.getenv("DEPLOYMENT_CONTROLS", "on") == "off":
        raise HTTPException(status_code=403, detail="Deployment controls are only in the dashboard run directly on this Mac.")


router = APIRouter(prefix="/api/deployments", tags=["Deployments"],
                   dependencies=[Depends(local_only), Depends(controls_enabled)])
_lock = threading.Lock()
_job: Dict[str, Any] = {}


class Action(BaseModel):
    operator: str = Field(..., min_length=2, max_length=60)
    reason: str = Field(..., min_length=5, max_length=300)


def same_origin(request: Request) -> None:
    """The API allows any origin for predictions, so actions must check that the page calling them is this one."""
    origin = request.headers.get("origin")
    if origin and urlparse(origin).netloc != request.headers.get("host"):
        raise HTTPException(status_code=403, detail="Deployment actions are only accepted from this dashboard.")


def _short(image: Optional[str]) -> Optional[str]:
    return image.split("@sha256:")[-1][:12] if image else None


def _health(port: int) -> Optional[Dict[str, Any]]:
    try:
        r = requests.get(f"http://127.0.0.1:{port}/health", timeout=1.5)
        return r.json() if r.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


def environment_view(env: str, health: Callable[[int], Optional[Dict[str, Any]]] = None) -> Dict[str, Any]:
    cfg = load_config()["environments"][env]
    state = deploy.read_state(env)
    previous = state.get("previous") or {}
    candidate = state.get("candidate") or {}
    images = {state.get("live"): state.get("image"), previous.get("slot"): previous.get("image"),
              candidate.get("slot"): candidate.get("image")}
    slots = []
    for slot, port in cfg["ports"].items():
        info = (health or _health)(port)
        role = ("live" if slot == state.get("live") else "candidate" if slot == candidate.get("slot")
                else "previous" if slot == previous.get("slot") else "idle")
        slots.append({"slot": slot, "port": port, "role": role, "image": _short(images.get(slot)),
                      "running": info is not None, "git_sha": (info or {}).get("git_sha")})
    return {"name": env, "live": state.get("live"), "slots": slots, "updated_at": state.get("updated_at"),
            "last_rollback": state.get("last_rollback"), "can_rollback": bool(previous or (candidate and state.get("live"))),
            "can_deploy": env in DEPLOYABLE and release_image() is not None,
            "router_port": cfg.get("router_port")}


def release_image() -> Optional[str]:
    """The image the release pipeline last put on staging."""
    return deploy.read_state("staging").get("image")


@router.get("")
def overview() -> Dict[str, Any]:
    names = load_config()["environments"]
    return {"environments": [environment_view(e) for e in names], "job": dict(_job), "release_image": _short(release_image())}


def _start(kind: str, env: str, action: Action, work: Callable[[Callable[[str], None]], Any]) -> Dict[str, Any]:
    with _lock:
        if _job.get("status") == "running":
            raise HTTPException(status_code=409, detail=f"A {_job['kind']} of {_job['environment']} is still running.")
        _job.clear()
        _job.update(id=uuid.uuid4().hex[:8], kind=kind, environment=env, status="running", log=[], operator=action.operator)

    def audit(outcome: str) -> None:
        append_audit_event({"source": "dashboard", "action": f"{kind}_{outcome}", "model_name": f"inference ({env})",
                            "actor": action.operator, "reason": action.reason})

    def log(line: str) -> None:
        lines: List[str] = _job["log"]
        lines.append(line)

    def run() -> None:
        try:
            result = work(log)
            log(f"done: {kind} of {env}; {result.get('serving') or result.get('live')} is serving")
            outcome = "succeeded"
        except Exception as exc:                      # shown to the operator and audited; the server keeps running
            log(f"failed: {exc}")
            outcome = "failed"
        audit(outcome)
        _job["status"] = outcome

    audit("requested")
    threading.Thread(target=run, daemon=True).start()
    return dict(_job)


def _known(env: str) -> None:
    if env not in load_config()["environments"]:
        raise HTTPException(status_code=404, detail="unknown environment")


@router.post("/{env}/rollback", status_code=202, dependencies=[Depends(same_origin)])
def rollback(env: str, action: Action) -> Dict[str, Any]:
    _known(env)
    if not environment_view(env, health=lambda port: None)["can_rollback"]:
        raise HTTPException(status_code=409, detail=f"{env} has no previous version to roll back to.")

    def work(log: Callable[[str], None]) -> Dict[str, Any]:
        log(f"rolling back {env}: starting the previous colour and moving traffic to it")
        return deploy.rollback(env, f"{action.operator}: {action.reason}")

    return _start("rollback", env, action, work)


@router.post("/{env}/deploy", status_code=202, dependencies=[Depends(same_origin)])
def blue_green(env: str, action: Action) -> Dict[str, Any]:
    _known(env)
    if env not in DEPLOYABLE:
        raise HTTPException(status_code=403, detail=f"{env} releases go through the approval pipeline, not this button.")
    image = release_image()
    if not image:
        raise HTTPException(status_code=409, detail="No release image yet: run the release pipeline to staging first.")
    return _start("deploy", env, action, lambda log: deploy.blue_green_canary(env, image, log=log))
