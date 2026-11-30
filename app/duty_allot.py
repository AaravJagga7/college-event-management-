"""
Allot a teacher to a duty. The ranking and the clash / monthly-limit rules are the real model's; an allotment is
saved locally and changes later suggestions. No notification is queued or sent.
"""

import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app import live_activity, live_state
from app.deployments import same_origin
from app.models_hub import (EVENT_INPUTS, PAST_EVENTS, RANKER_PATH, DutyRequest, _model, _service, local_only,
                            rank_candidates)
from faculty_allocation import core

router = APIRouter(prefix="/api/duty", tags=["Teacher duty"], dependencies=[Depends(local_only)])
_lock = threading.Lock()
FILE = "duty_allotments.json"


class EventDuty(DutyRequest):
    event_name: str = Field(..., min_length=2, max_length=300)
    allotted_by: str = Field(..., min_length=2, max_length=60)


class Allotment(EventDuty):
    faculty_id: int
    duty: str = Field(..., min_length=2, max_length=60)


class Member(BaseModel):
    faculty_id: int
    duty: str = Field(..., min_length=2, max_length=60)


class TeamAllotment(EventDuty):
    members: List[Member] = Field(..., min_length=1, max_length=60)


def saved() -> List[Dict[str, Any]]:
    return live_state.read_json(FILE, [])


def _features(request: DutyRequest, faculty_id: int) -> Dict[str, Any]:
    """The inputs the ranker saw for this teacher, before the new duty is counted."""
    service = _service()
    start = core.time_minutes(request.start_time)
    event = {"department": request.department, "category": request.category.value, "event_type": request.event_type.value,
             "day": request.event_date, "start": start, "end": start + request.duration_min,
             "duration_min": request.duration_min, "expected_attendance": request.expected_attendance}
    row = service.state.features(event, [faculty_id]).iloc[0]
    return {"interest in this category": round(float(row["interest"]), 2), "years of experience": float(row["years_experience"]),
            "duties in last 30 days": int(row["load_30d"]), "past events of this category": int(row["past_category_count"]),
            "days since last duty": int(row["days_since_last"]), "duties left this month": int(row["capacity_left"])}


def _allot(request: EventDuty, members: List[Member]) -> List[Dict[str, Any]]:
    """All of the members, or none: each must still be free and belong to the event's department."""
    if len({m.faculty_id for m in members}) != len(members):
        raise HTTPException(status_code=422, detail="A teacher can have only one duty per event.")
    with _lock:
        ranked = rank_candidates(request, _model(RANKER_PATH), top_k=1000)["ranking"]
        free = {r["faculty_id"]: r for r in ranked}
        if any(m.faculty_id not in free for m in members):
            raise HTTPException(status_code=409, detail="A chosen teacher is not available: clash, monthly limit or "
                                                        "another department. Ask for suggestions again.")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        records = [{"id": uuid.uuid4().hex[:10], "faculty_id": m.faculty_id, "name": free[m.faculty_id]["name"],
                    "department": request.department, "duty": m.duty, "event_name": request.event_name,
                    "category": request.category.value, "event_date": request.event_date.isoformat(),
                    "start_time": request.start_time, "duration_min": request.duration_min,
                    "allotted_by": request.allotted_by, "allotted_at": now, "rank": free[m.faculty_id]["rank"],
                    "score": free[m.faculty_id]["score"], "features": _features(request, m.faculty_id)}
                   for m in members]
        live_state.write_json(FILE, records + saved())
        _service.cache_clear()                                      # reload history including these duties
    return records


@router.get("/assignments")
def assignments() -> List[Dict[str, Any]]:
    return saved()


@router.post("/allot", dependencies=[Depends(same_origin)])
def allot(request: Allotment) -> Dict[str, Any]:
    record = _allot(request, [Member(faculty_id=request.faculty_id, duty=request.duty)])[0]
    live_activity.record("duty allotted", f"{request.duty} for {request.event_name}",
                         f"{record['name']}, ranked {record['rank']}, {request.event_date.isoformat()}",
                         live_activity.compare(request.dict(), PAST_EVENTS["duty"], EVENT_INPUTS))
    return record


@router.post("/allot-team", dependencies=[Depends(same_origin)])
def allot_team(request: TeamAllotment) -> List[Dict[str, Any]]:
    records = _allot(request, request.members)
    live_activity.record("duty allotted", f"{len(records)} teachers for {request.event_name}",
                         f"{request.department}, {request.event_date.isoformat()}",
                         live_activity.compare(request.dict(), PAST_EVENTS["duty"], EVENT_INPUTS))
    return records


@router.delete("/assignments/{allotment_id}", dependencies=[Depends(same_origin)])
def release_duty(allotment_id: str) -> Dict[str, str]:
    with _lock:
        records = saved()
        remaining = [r for r in records if r["id"] != allotment_id]
        if len(remaining) == len(records):
            raise HTTPException(status_code=404, detail="unknown allotment")
        live_state.write_json(FILE, remaining)
        _service.cache_clear()
    gone = next(r for r in records if r["id"] == allotment_id)
    live_activity.record("duty released", f"{gone['duty']} for {gone['event_name']}", gone["name"])
    return {"released": allotment_id}
