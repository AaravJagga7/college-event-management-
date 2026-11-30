"""
"All Models" section of the dashboard: model catalogue plus teacher duty assignment previews.

Previews are read-only: nothing is stored and nobody is notified. The roster holds real teacher names, so the
duty endpoints answer only to requests from this machine (never on a public deployment). E-mails are not returned.
"""

import json
import os
from datetime import date
from functools import lru_cache
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

from app import live_activity, live_state
from app.config import settings
from app.registry import registry

from faculty_allocation import core, event_router
from faculty_allocation import team as team_planner
from faculty_allocation.demo_data import has_real_names, is_demo_data, shareable
from inference_service.faculty import FacultyService
from inference_service.schemas import Category, EventFormat, EventType
from mlops_clearml.config import load_config
from mlops_lifecycle.drift_analysis import SUMMARY_PATH

DATA_DIR = os.path.join("data", "faculty")
RANKER_PATH = os.path.join("reports", "models", "faculty_ranker.joblib")
ROUTER_PATH = os.path.join("reports", "models", "event_router.joblib")
PAST_EVENTS = {"duty": os.path.join(DATA_DIR, "department_events_synthetic.csv"),
               "conference": os.path.join(DATA_DIR, "college_events_synthetic.csv")}
EVENT_INPUTS = {"duration_min": "duration (minutes)", "expected_attendance": "expected people"}
CANDIDATES_PATH = os.path.join("reports", "candidates", "comparison.json")
ZOO_PATH = os.path.join("reports", "model_zoo", "algorithm_comparison.csv")
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}
TIME_PATTERN = r"^(1[0-2]|0?[1-9]):[0-5][0-9]\s?(am|pm|AM|PM)$"

router = APIRouter(tags=["All Models"])


def local_only(request: Request) -> None:
    forwarded = request.headers.get("x-forwarded-for")
    if shareable(DATA_DIR):                     # placeholder teachers, or real names on a private preview
        return
    # TRUSTED_LOCAL_CLIENTS: exact addresses of a local reverse proxy (the dashboard frontend container)
    trusted = LOCAL_HOSTS | {a.strip() for a in os.getenv("TRUSTED_LOCAL_CLIENTS", "").split(",") if a.strip()}
    if os.getenv("VERCEL") or forwarded or not request.client or request.client.host not in trusted:
        raise HTTPException(status_code=403, detail="Teacher data is only available from the machine running the app.")


class _SavedDuties:
    """Duties allotted from the dashboard, replayed so they count towards clashes and workload."""
    def assignments(self) -> list:
        out = []
        for r in live_state.read_json("duty_allotments.json", []):
            start = core.time_minutes(r["start_time"])
            out.append({"faculty_id": r["faculty_id"], "event_date": r["event_date"], "start_min": start,
                        "end_min": start + r["duration_min"], "category": r["category"]})
        return out


@lru_cache(maxsize=1)
def _service() -> FacultyService:
    return FacultyService(DATA_DIR, _SavedDuties())


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> Any:
    import joblib
    return joblib.load(path)


def _model(path: str) -> Any:
    if not os.path.isfile(path):
        raise HTTPException(status_code=503, detail=f"{os.path.basename(path)} is not trained yet: materialize it in Dagster.")
    return _load(path, os.path.getmtime(path))


class DutyRequest(BaseModel):
    department: str
    category: Category
    event_type: EventType
    event_date: date
    start_time: str = Field(..., pattern=TIME_PATTERN)
    duration_min: int = Field(..., ge=15, le=1440)
    expected_attendance: int = Field(..., ge=1, le=20000)
    top_k: int = Field(5, ge=1, le=100)


class ConferenceRequest(BaseModel):
    title: str = Field(..., min_length=5, max_length=300)
    description: str = Field("", max_length=2000)
    format: EventFormat
    sponsor: str = Field("", max_length=100)
    department: Optional[str] = None
    event_date: date
    start_time: str = Field(..., pattern=TIME_PATTERN)
    duration_min: int = Field(..., ge=15, le=1440)
    expected_attendance: int = Field(..., ge=1, le=20000)
    team_size: Optional[int] = Field(None, ge=1, le=60)   # larger than the roles: the rest join the committee


@router.get("/api/duty/departments", dependencies=[Depends(local_only)])
def departments() -> List[str]:
    return _service().departments


class _Preview:
    """DutyRequest in the shape FacultyService.allocate expects, with assignment switched off."""
    assign = False
    event_name = "preview"

    def __init__(self, req: DutyRequest):
        self.__dict__.update({k: getattr(req, k) for k in ("department", "category", "event_type", "event_date",
                                                           "start_time", "duration_min", "expected_attendance", "top_k")})


def rank_candidates(req: DutyRequest, ranker: Any, top_k: int = None) -> Dict[str, Any]:
    preview = _Preview(req)
    preview.top_k = top_k or req.top_k
    return _service().allocate(preview, ranker, {"model_id": "local"}, "preview")


@router.post("/api/duty/rank", dependencies=[Depends(local_only)])
def rank_teachers(req: DutyRequest) -> Dict[str, Any]:
    """Teachers of the event's own department, ranked; clashing or fully loaded teachers are excluded."""
    ranker = _model(RANKER_PATH)
    try:
        res = rank_candidates(req, ranker)
    except KeyError:
        raise HTTPException(status_code=404, detail="unknown department")
    best = res["ranking"][0]["name"] if res["ranking"] else "nobody available"
    live_activity.record("teacher suggestion", f"{req.category.value.replace('_', ' ')} event, {res['department']}",
                         f"{res['candidates_considered']} teachers considered, first: {best}",
                         live_activity.compare(req.dict(), PAST_EVENTS["duty"], EVENT_INPUTS))
    return {"department": res["department"], "candidates_considered": res["candidates_considered"],
            "ranking": res["ranking"], "excluded_count": len(res["excluded"])}


@router.post("/api/duty/conference", dependencies=[Depends(local_only)])
def plan_conference(req: ConferenceRequest) -> Dict[str, Any]:
    """Event -> department (router model, unless given) -> team of that department's teachers by role."""
    svc = _service()
    top = event_router.predict_top(_model(ROUTER_PATH), pd.DataFrame([{
        "title": req.title, "description": req.description, "format": req.format.value, "sponsor": req.sponsor}]))[0]
    threshold = load_config()["event_router"]["min_confidence"]
    department = req.department or (top[0]["department"] if top[0]["probability"] >= threshold else None)
    seen = live_activity.compare(req.dict(), PAST_EVENTS["conference"], EVENT_INPUTS)
    if department is None:
        live_activity.record("conference team", req.title,
                             f"department unclear (best guess {top[0]['probability']:.0%}), a person must choose", seen)
        return {"department": None, "routing": top, "min_confidence": threshold, "team": [], "unfilled": []}
    if department not in svc.departments:
        raise HTTPException(status_code=404, detail="unknown department")
    start = core.time_minutes(req.start_time)
    event = {"department": department, "day": req.event_date, "start": start, "end": start + req.duration_min,
             "duration_min": req.duration_min, "expected_attendance": req.expected_attendance}
    plan = team_planner.plan_team(svc.state, _model(RANKER_PATH), event, req.format.value)
    if req.team_size:
        plan["team"] += _committee(svc, event, plan, req.team_size - len(plan["team"]))
    available = len(svc.state.candidates(department, req.event_date, start, start + req.duration_min)[0])
    chosen = "chosen by you" if req.department else f"router {top[0]['probability']:.0%} sure"
    live_activity.record("conference team", req.title,
                         f"{department} ({chosen}), {len(plan['team'])} in the team, {len(plan['unfilled'])} roles unfilled",
                         seen)
    return {"department": department, "routing": top, "min_confidence": threshold,
            "team": plan["team"], "unfilled": plan["unfilled"], "available": available,
            "category": plan["category"], "event_type": plan["event_type"]}


def _committee(svc: FacultyService, event: Dict[str, Any], plan: Dict[str, Any], places: int) -> List[Dict[str, Any]]:
    """More teachers of the same department, best ranked first, under the same clash and monthly-limit rules."""
    taken = {m["faculty_id"] for m in plan["team"]}
    free = [f for f in svc.state.candidates(event["department"], event["day"], event["start"], event["end"])[0]
            if f not in taken]
    if places <= 0 or not free:
        return []
    ranker = _model(RANKER_PATH)
    rows = svc.state.features({**event, "category": plan["category"], "event_type": plan["event_type"]}, free)
    rows["score"] = ranker.predict_proba(rows[list(ranker.feature_names_in_)])[:, 1]
    return [{"role": "organising_committee", "faculty_id": int(r["faculty_id"]),
             "name": svc.state.roster.loc[int(r["faculty_id"]), "name"], "score": round(float(r["score"]), 4),
             "years_experience": float(r["years_experience"]), "load_30d": int(r["load_30d"])}
            for _, r in rows.sort_values("score", ascending=False).head(places).iterrows()]


# ------------------------------------------------------------------------------ catalogue
@lru_cache(maxsize=1)
def _booking_models() -> List[Dict[str, Any]]:
    """The models the booking form actually uses, scored on the held-out 20% of the feature table."""
    if not os.path.isfile(settings.feature_store_path):
        return []
    table = pd.read_csv(settings.feature_store_path)
    out = []
    for key, name, question, target, scorer in (
            ("approval", "Event booking approval", "Will the room booking be accepted?", "TARGET_accept", _classifier_scores),
            ("attendance", "Attendance forecast", "How many students will register?", "TARGET_registers", _attendance_scores),
            ("budget", "Budget estimate", "How much should be allocated?", "TARGET_budget", _budget_scores)):
        model = registry.load_model(key)
        # same split as training (dagster_orchestration/assets.py): the approval model's is stratified
        _, test = train_test_split(table, test_size=0.2, random_state=42,
                                   stratify=table[target] if key == "approval" else None)
        columns = list(getattr(model, "feature_names_in_", registry.get_metadata(key)["features"]))
        out.append({"name": name, "task": question, "algorithm": type(model).__name__,
                    "metrics": scorer(model, test[columns], test[target])})
    out[2]["note"] = "R² is near 1 because the sample budget follows a formula."
    _add_candidates(out)
    return out


def _add_candidates(models: List[Dict[str, Any]]) -> None:
    """Mention retrained candidates (scripts/improve_models.py) that score better than the served model."""
    if not os.path.isfile(CANDIDATES_PATH):
        return
    with open(CANDIDATES_PATH) as f:
        candidates = json.load(f)["models"]
    for model, key in zip(models, ("approval", "attendance", "budget")):
        metric, value = next(iter(candidates[key]["candidate"].items()))
        if value > model["metrics"].get(metric, value):        # first metric is ROC-AUC or R²: higher is better
            text = f"Retrained candidate: {metric} {value}. Awaiting approval; not served."
            model["note"] = f"{model.get('note', '')} {text}".strip()


def _classifier_scores(model: Any, x: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    predicted = model.predict(x)
    return {"ROC-AUC": round(float(roc_auc_score(y, model.predict_proba(x)[:, 1])), 4),
            "F1": round(float(f1_score(y, predicted)), 4), "Accuracy": round(float(accuracy_score(y, predicted)), 4)}


def _regression_scores(model: Any, x: pd.DataFrame, y: pd.Series, unit: str) -> Dict[str, float]:
    predicted = model.predict(x)
    return {"R²": round(float(r2_score(y, predicted)), 4),
            f"Mean error ({unit})": round(float(mean_absolute_error(y, predicted)), 2)}


def _attendance_scores(model: Any, x: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    return _regression_scores(model, x, y, "students")


def _budget_scores(model: Any, x: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    return _regression_scores(model, x, y, "₹")


@lru_cache(maxsize=4)
def _ranker_metrics(mtime: float) -> Dict[str, float]:
    cfg = load_config()["faculty"]
    svc = _service()
    pairs = core.build_training_pairs(svc.roster, svc.profiles,
                                      pd.read_csv(os.path.join(DATA_DIR, "department_events_synthetic.csv")))
    result = core.evaluate(_load(RANKER_PATH, mtime), core.time_split(pairs, cfg["test_fraction"])[1])
    return {"Top-1": result["model"]["top1"], "Top-3": result["model"]["top3"], "MRR": result["model"]["mrr"],
            "Least-loaded rule Top-1": result["least_loaded_baseline"]["top1"]}


@lru_cache(maxsize=4)
def _router_metrics(mtime: float) -> Dict[str, float]:
    cfg = load_config()["event_router"]
    events = pd.read_csv(os.path.join(DATA_DIR, "college_events_synthetic.csv"))
    result = event_router.evaluate(_load(ROUTER_PATH, mtime), event_router.time_split(events, cfg["test_fraction"])[1])
    return {"Accuracy": result["accuracy"], "Macro F1": result["macro_f1"], "Top-2": result["top2_accuracy"]}


def _duty_models() -> List[Dict[str, Any]]:
    specs = [("Teacher duty assignment", "Which teacher of the department should coordinate?", "HistGradientBoosting",
              RANKER_PATH, _ranker_metrics),
             ("Conference / event router", "Which department organises this event?", "TF-IDF + Logistic Regression",
              ROUTER_PATH, _router_metrics)]
    out = []
    for name, task, algorithm, path, metrics in specs:
        trained = os.path.isfile(path) and os.path.isfile(os.path.join(DATA_DIR, "faculty_roster.csv"))
        out.append({"name": name, "task": task, "algorithm": algorithm,
                    "metrics": {k: round(v, 4) for k, v in metrics(os.path.getmtime(path)).items()} if trained else {},
                    "note": "Trained on generated sample event history." if trained else "Not trained yet."})
    return out


def _comparison() -> List[Dict[str, Any]]:
    if not os.path.isfile(ZOO_PATH):
        return []
    columns = ["model", "holdout_roc_auc", "holdout_f1", "holdout_accuracy", "significantly_better"]
    return pd.read_csv(ZOO_PATH)[columns].round(4).to_dict("records")


@router.get("/api/duty/source")
def duty_source() -> Dict[str, bool]:
    return {"placeholder_teachers": is_demo_data(DATA_DIR), "private_preview_names": has_real_names(DATA_DIR)}


@router.get("/api/drift/summary")
def drift_summary() -> Dict[str, Any]:
    """Everything the Drift tab shows: the saved analysis plus the latest check on logged live requests."""
    out: Dict[str, Any] = {"analysis": None, "live": []}
    if os.path.isfile(SUMMARY_PATH):
        with open(SUMMARY_PATH) as f:
            out["analysis"] = json.load(f)
    for task in ("approval", "attendance"):
        path = os.path.join("reports", "monitoring", f"{task}_history.jsonl")
        if os.path.isfile(path):
            with open(path) as f:
                lines = [line for line in f if line.strip()]
            if lines:
                out["live"].append(json.loads(lines[-1]))
    return out


@router.get("/api/models/catalog")
def catalog() -> Dict[str, Any]:
    return {"models": _booking_models() + _duty_models(), "booking_comparison": _comparison()}
