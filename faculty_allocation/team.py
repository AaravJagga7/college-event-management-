"""
Assign a team of teachers to a college event or conference, from ONE department (the router's or the caller's).

Roles per format (filled in this order):
  international/national conference : general_chair (Dr., most experienced available), program_chair (Dr.),
                                      2 session_chairs, 1 coordinator
  workshop / FDP / symposium        : coordinator, co_coordinator
  hackathon / project expo          : coordinator, 2 judges
  guest lecture                     : coordinator
Candidates are ranked by the faculty-allocation ranker (interest, history, workload); clash and monthly-capacity
rules from AllocationState apply to every role, and a teacher gets at most one role per event.
"""

from typing import Any, Dict, List

import pandas as pd

from faculty_allocation import core

ROLES = {
    "international_conference": [("general_chair", 1, True), ("program_chair", 1, True), ("session_chair", 2, False), ("coordinator", 1, False)],
    "national_conference": [("general_chair", 1, True), ("program_chair", 1, True), ("session_chair", 2, False), ("coordinator", 1, False)],
    "workshop": [("coordinator", 1, False), ("co_coordinator", 1, False)],
    "faculty_development_programme": [("coordinator", 1, False), ("co_coordinator", 1, False)],
    "symposium": [("coordinator", 1, False), ("co_coordinator", 1, False)],
    "hackathon": [("coordinator", 1, False), ("judge", 2, False)],
    "student_project_expo": [("coordinator", 1, False), ("judge", 2, False)],
    "guest_lecture": [("coordinator", 1, False)],
}
CATEGORY = {"hackathon": "technical", "student_project_expo": "technical"}           # others: academic
EVENT_TYPE = {"international_conference": "Very important", "national_conference": "Important",
              "faculty_development_programme": "Important"}                        # others: Normal


def plan_team(state: core.AllocationState, ranker: Any, event: Dict[str, Any], fmt: str) -> Dict[str, Any]:
    """event: department, day, start, end, duration_min, expected_attendance. Returns team + unfilled roles (no side effects)."""
    ev = {**event, "category": CATEGORY.get(fmt, "academic"), "event_type": EVENT_TYPE.get(fmt, "Normal")}
    cands, excluded = state.candidates(ev["department"], ev["day"], ev["start"], ev["end"])
    if not cands:
        return {"team": [], "unfilled": [r for r, n, _ in ROLES[fmt] for _ in range(n)], "excluded": excluded,
                "category": ev["category"], "event_type": ev["event_type"]}
    feats = state.features(ev, cands)
    feats["score"] = ranker.predict_proba(feats[list(ranker.feature_names_in_)])[:, 1]
    feats["title"] = feats["faculty_id"].map(state.roster["title"])
    feats = feats.sort_values("score", ascending=False)
    used, team, unfilled = set(), [], []
    for role, count, needs_doctorate in ROLES[fmt]:
        for _ in range(count):
            pool = feats[~feats["faculty_id"].isin(used)]
            if needs_doctorate:
                pool = pool[pool["title"] == "Dr."]
            if role == "general_chair":  # seniority first for the general chair
                pool = pool.sort_values(["years_experience", "score"], ascending=False)
            if pool.empty:
                unfilled.append(role)
                continue
            r = pool.iloc[0]
            used.add(int(r["faculty_id"]))
            team.append({"role": role, "faculty_id": int(r["faculty_id"]), "name": state.roster.loc[int(r["faculty_id"]), "name"],
                         "title": r["title"], "score": round(float(r["score"]), 4), "years_experience": float(r["years_experience"]),
                         "load_30d": int(r["load_30d"])})
    return {"team": team, "unfilled": unfilled, "excluded": excluded, "category": ev["category"], "event_type": ev["event_type"]}


def notification(person: pd.Series, role: str, title: str, department: str, day, start_time: str, duration_min: int) -> Dict[str, str]:
    pretty = role.replace("_", " ").title()
    return {"subject": f"{pretty}: {title} on {day.isoformat()}",
            "body": (f"Dear {person['name']},\n\nYou have been assigned as {pretty} for '{title}', organised by {department}, "
                     f"on {day.isoformat()} at {start_time} ({duration_min} minutes).\n\nPlease confirm with the department office.\n")}
