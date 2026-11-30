"""Endpoints of the dashboard's Live tab. Local machine only; changes also require the calling page to be this one."""

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app import live_activity, live_drift, live_models, live_release
from app.deployments import Action, same_origin
from app.models_hub import local_only

router = APIRouter(prefix="/api/live", tags=["Live"], dependencies=[Depends(local_only)])
changes = [Depends(same_origin)]


class Batch(BaseModel):
    scenario: str = "Normal"
    size: int = Field(60, ge=10, le=200)
    severity: float = Field(0.5, ge=0, le=1)


@router.get("")
def overview() -> Dict[str, Any]:
    return {"drift": live_drift.status(), "models": live_models.read(), "job": live_release.job(),
            "scenarios": live_drift.SCENARIOS, "activity": live_activity.snapshot()}


@router.get("/activity")
def activity() -> Dict[str, Any]:
    """Cheap enough for every tab to poll."""
    drift = live_drift.window_size()
    return {**live_activity.snapshot(), "window": drift, "needed": live_drift.MIN_ROWS}


@router.post("/batch", dependencies=changes)
def batch(body: Batch) -> Dict[str, int]:
    if body.scenario not in live_drift.SCENARIOS:
        raise HTTPException(status_code=422, detail="unknown scenario")
    return {"added": live_drift.add_batch(body.scenario, body.size, body.severity)}


@router.post("/reset", dependencies=changes)
def reset() -> Dict[str, bool]:
    live_drift.reset()
    live_activity.reset()
    return {"cleared": True}


def _guard(call) -> Dict[str, Any]:
    try:
        return call()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.post("/release", status_code=202, dependencies=changes)
def release(action: Action) -> Dict[str, Any]:
    return _guard(lambda: live_release.start(action.operator, action.reason))


@router.post("/rollback", dependencies=changes)
def rollback(action: Action) -> Dict[str, Any]:
    return _guard(lambda: live_release.rollback(action.operator, action.reason))
