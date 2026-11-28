"""
Department-only faculty allocation at serving time.

State = real roster + synthetic profiles/history (data/faculty, same files as lakeFS) + every allocation the
API has made (SQLite faculty_assignments), so workload and clash checks reflect live assignments.
The chosen coordinator gets a notification queued in the outbox (never sent by the API itself).
"""

import os
import threading
from datetime import date, datetime, timezone
from typing import Any, Dict, Optional

import pandas as pd

from faculty_allocation import core


class FacultyService:
    def __init__(self, data_dir: str, store):
        self.data_dir, self.store = data_dir, store
        self._lock = threading.Lock()
        self.roster = core.load_roster(os.path.join(data_dir, "faculty_roster.csv"))
        self.profiles = pd.read_csv(os.path.join(data_dir, "faculty_profiles_synthetic.csv"))
        events = pd.read_csv(os.path.join(data_dir, "department_events_synthetic.csv"))
        self.state = core.AllocationState(self.roster, self.profiles)
        for r in events.to_dict("records"):
            ev = core.event_from_row(r)
            self.state.add(r["assigned_faculty_id"], ev["day"], ev["start"], ev["end"], ev["category"])
        for a in store.assignments():  # allocations made through the API
            self.state.add(a["faculty_id"], date.fromisoformat(a["event_date"]), a["start_min"], a["end_min"], a["category"])
        self.history_events = len(events)

    @property
    def departments(self):
        return self.state.departments()

    def allocate(self, req, model: Any, model_info: Dict[str, Any], request_id: str) -> Dict[str, Any]:
        if req.department not in self.state.by_dept:
            raise KeyError(req.department)
        ev = core.event_from_row({"department": req.department, "category": req.category.value,
                                  "event_type": req.event_type.value, "event_date": req.event_date.isoformat(),
                                  "start_time": req.start_time, "duration_min": req.duration_min,
                                  "expected_attendance": req.expected_attendance})
        with self._lock:  # check + assign atomically so two requests cannot double-book a faculty
            cands, excluded = self.state.candidates(ev["department"], ev["day"], ev["start"], ev["end"])
            ranked = []
            if cands:
                feats = self.state.features(ev, cands)
                feats["score"] = model.predict_proba(feats[list(model.feature_names_in_)])[:, 1]
                ranked = feats.sort_values("score", ascending=False).to_dict("records")
            chosen = ranked[0] if ranked and req.assign else None
            notification_id = None
            if chosen:
                fid = int(chosen["faculty_id"])
                self.state.add(fid, ev["day"], ev["start"], ev["end"], ev["category"])
                self.store.add_assignment({"request_id": request_id, "ts": _now(), "event_name": req.event_name,
                                           "department": req.department, "category": ev["category"],
                                           "event_date": ev["day"].isoformat(), "start_min": ev["start"],
                                           "end_min": ev["end"], "faculty_id": fid, "model_id": model_info["model_id"],
                                           "score": float(chosen["score"])})
                person = self.roster.set_index("faculty_id").loc[fid]
                notification_id = self.store.queue_notification({
                    "ts": _now(), "request_id": request_id, "faculty_id": fid, "recipient": person["email"],
                    "subject": f"Event coordination: {req.event_name} on {ev['day'].isoformat()}",
                    "body": (f"Dear {person['name']},\n\nYou have been allocated as faculty coordinator for "
                             f"'{req.event_name}' ({req.category.value}, {req.event_type.value}) organised by "
                             f"{req.department} on {ev['day'].isoformat()} at {req.start_time} for "
                             f"{req.duration_min} minutes (expected attendance {req.expected_attendance}).\n\n"
                             f"Please confirm with the department office.\n")})
        people = self.roster.set_index("faculty_id")
        top = [{"rank": i + 1, "faculty_id": int(r["faculty_id"]), "name": people.loc[int(r["faculty_id"]), "name"],
                "title": people.loc[int(r["faculty_id"]), "title"], "score": round(float(r["score"]), 4),
                "load_30d": int(r["load_30d"]), "category_interest": round(float(r["interest"]), 3),
                "past_category_events": int(r["past_category_count"])}
               for i, r in enumerate(ranked[: req.top_k])]
        return {"department": req.department, "candidates_considered": len(cands),
                "assigned": top[0] if chosen else None, "ranking": top,
                "excluded": [{"faculty_id": f, "name": people.loc[f, "name"], "reason": why} for f, why in excluded.items()],
                "notification": {"id": notification_id, "status": "queued", "channel": "email"} if notification_id else None}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def assign_team(svc: "FacultyService", req, ranker, ranker_info, department: str, request_id: str) -> Dict[str, Any]:
    from faculty_allocation import team as T
    start = core.time_minutes(req.start_time)
    event = {"department": department, "day": req.event_date, "start": start, "end": start + req.duration_min,
             "duration_min": req.duration_min, "expected_attendance": req.expected_attendance}
    with svc._lock:
        plan = T.plan_team(svc.state, ranker, event, req.format.value)
        notes = []
        if req.assign:
            people = svc.roster.set_index("faculty_id")
            for i, m in enumerate(plan["team"]):
                svc.state.add(m["faculty_id"], req.event_date, event["start"], event["end"], plan["category"])
                svc.store.add_assignment({"request_id": f"{request_id}:{m['role']}:{i}", "ts": _now(), "event_name": req.title,
                                          "department": department, "category": plan["category"],
                                          "event_date": req.event_date.isoformat(), "start_min": event["start"],
                                          "end_min": event["end"], "faculty_id": m["faculty_id"],
                                          "model_id": ranker_info["model_id"], "score": m["score"]})
                msg = T.notification(people.loc[m["faculty_id"]], m["role"], req.title, department, req.event_date,
                                     req.start_time, req.duration_min)
                nid = svc.store.queue_notification({"ts": _now(), "request_id": request_id, "faculty_id": m["faculty_id"],
                                                    "recipient": people.loc[m["faculty_id"], "email"], **msg})
                notes.append({"id": nid, "faculty_id": m["faculty_id"], "role": m["role"], "status": "queued"})
    people = svc.roster.set_index("faculty_id")
    return {**plan, "notifications": notes,
            "excluded": [{"faculty_id": f, "name": people.loc[f, "name"], "reason": why} for f, why in plan["excluded"].items()]}
