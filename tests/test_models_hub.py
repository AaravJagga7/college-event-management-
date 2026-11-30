"""Dashboard "All Models" section: catalogue, read-only duty previews, local-only access."""

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import models_hub as hub
from app.main import app
from faculty_allocation import core, event_router

DEPT = "Electronics & Communication Engineering"


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("duty")
    svc = hub._service()
    history = pd.read_csv("data/faculty/department_events_synthetic.csv").head(600)
    ranker = core.train(core.build_training_pairs(svc.roster, svc.profiles, history), {"max_iter": 20, "random_state": 1})
    router = event_router.train(pd.read_csv("data/faculty/college_events_synthetic.csv"), {"max_iter": 300})
    joblib.dump(ranker, out / "ranker.joblib")
    joblib.dump(router, out / "router.joblib")
    return str(out / "ranker.joblib"), str(out / "router.joblib")


@pytest.fixture
def client(trained, monkeypatch):
    monkeypatch.setattr(hub, "RANKER_PATH", trained[0])
    monkeypatch.setattr(hub, "ROUTER_PATH", trained[1])
    return TestClient(app)


def test_catalog_lists_every_model(client):
    body = client.get("/api/models/catalog").json()
    names = [m["name"] for m in body["models"]]
    assert names == ["Event booking approval", "Attendance forecast", "Budget estimate",
                     "Teacher duty assignment", "Conference / event router"]
    assert all(m["metrics"] for m in body["models"])


def test_rank_is_department_only_read_only_and_has_no_email(client):
    svc = hub._service()
    before = sum(len(v) for v in svc.state.assignments.values())
    r = client.post("/api/duty/rank", json={"department": DEPT, "category": "technical", "event_type": "Important",
                                            "event_date": "2026-01-14", "start_time": "2:00pm", "duration_min": 120,
                                            "expected_attendance": 150})
    assert r.status_code == 200 and r.json()["ranking"]
    assert {t["faculty_id"] for t in r.json()["ranking"]} <= set(svc.state.by_dept[DEPT])
    assert "@" not in r.text
    assert sum(len(v) for v in svc.state.assignments.values()) == before


def test_conference_team(client):
    r = client.post("/api/duty/conference", json={
        "title": "IEEE International Conference on VLSI Design", "format": "international_conference", "department": DEPT,
        "event_date": "2026-03-12", "start_time": "9:00am", "duration_min": 480, "expected_attendance": 400})
    assert r.status_code == 200 and r.json()["team"] and "@" not in r.text
    bad = client.post("/api/duty/conference", json={
        "title": "Some conference", "format": "workshop", "department": "Nope", "event_date": "2026-03-12",
        "start_time": "9:00am", "duration_min": 60, "expected_attendance": 40})
    assert bad.status_code == 404


def test_teacher_data_is_refused_off_this_machine(client, monkeypatch):
    assert client.get("/api/duty/departments", headers={"x-forwarded-for": "203.0.113.9"}).status_code == 403
    assert TestClient(app, client=("203.0.113.9", 1)).get("/api/duty/departments").status_code == 403
    monkeypatch.setenv("VERCEL", "1")
    assert client.get("/api/duty/departments").status_code == 403


def test_untrained_model_says_so(client, monkeypatch):
    monkeypatch.setattr(hub, "RANKER_PATH", "reports/models/missing.joblib")
    assert client.post("/api/duty/rank", json={"department": DEPT, "category": "technical", "event_type": "Normal",
                                               "event_date": "2026-01-14", "start_time": "2:00pm", "duration_min": 60,
                                               "expected_attendance": 30}).status_code == 503


def test_dashboard_booking_form_matches_the_prediction_api(client):
    html = client.get("/ui").text
    for tab in ("overview", "book", "duty", "models", "mlops"):
        assert f'id="tab-{tab}"' in html
    # exactly the fields the booking form posts
    r = client.post("/predict/all", json={
        "event_name": "RVCE Tech Symposium", "request_date": "2026-12-13", "submitted_date": "2026-11-29",
        "requested_time": "14:00", "duration_min": 120, "room_no": 101, "room_capacity": 350, "category": "technical",
        "event_type": "Important", "faculty_designation": "Associate Professor", "earlier_clash_count": 0})
    assert r.status_code == 200
    body = r.json()
    for path in ("approval_evaluation.decision", "attendance_forecast.predicted_attendance",
                 "budget_allocation.estimated_budget_inr", "capacity_analysis.fill_ratio"):
        section, key = path.split(".")
        assert key in body[section] and key.split("_")[0] in html
