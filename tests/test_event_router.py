"""Event -> department router, team assignment by role (department only), /assign/event endpoint."""

from datetime import date

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from faculty_allocation import core, event_router as er, team as T
from mlops_clearml.config import load_config

RCFG = load_config()["event_router"]
D = "data/faculty"


@pytest.fixture(scope="module")
def events():
    return pd.read_csv(f"{D}/college_events_synthetic.csv")


@pytest.fixture(scope="module")
def router(events):
    tr, te = er.time_split(events, RCFG["test_fraction"])
    return er.train(tr, RCFG["params"]), tr, te


@pytest.fixture(scope="module")
def ranker():
    roster = core.load_roster(f"{D}/faculty_roster.csv")
    profiles = pd.read_csv(f"{D}/faculty_profiles_synthetic.csv")
    pairs = core.build_training_pairs(roster, profiles, pd.read_csv(f"{D}/department_events_synthetic.csv"))
    return core.train(core.time_split(pairs)[0], {"max_iter": 80, "random_state": 0}), roster, profiles


def test_synthetic_events_cover_every_roster_department(events, ranker):
    roster = ranker[1]
    assert set(events["department"]) == set(roster["department"])
    assert {"international_conference", "hackathon", "guest_lecture"} <= set(events["format"])
    assert events["synthetic"].eq(1).all() and events["title"].str.contains("IEEE").any()


def test_router_quality_and_time_split(router):
    model, tr, te = router
    assert tr["event_date"].max() <= te["event_date"].min()
    r = er.evaluate(model, te)
    assert r["accuracy"] > 0.8 and r["top2_accuracy"] > 0.95 and r["macro_f1"] > 0.8


@pytest.mark.parametrize("title,dept", [
    ("IEEE International Conference on VLSI Design and Embedded Systems", "Electronics & Communication Engineering"),
    ("Workshop on CRISPR gene editing and genomics", "Biotechnology"),
    ("Hackathon on ethical hacking and malware analysis", "CSE - Cyber Security"),
    ("National Conference on propulsion systems and UAVs", "Aerospace Engineering"),
])
def test_router_routes_clear_events(router, title, dept):
    top = er.predict_top(router[0], pd.DataFrame([{"title": title, "description": "", "format": "", "sponsor": ""}]))[0]
    assert top[0]["department"] == dept and top[0]["probability"] > 0.6


def test_router_comparison_gates(router):
    model, tr, te = router
    same = er.compare(model, model, te, RCFG)
    gates = {g["gate"]: g["passed"] for g in same["gates"]}
    assert not same["passed"] and not gates["primary_metric"] and gates["slices"]
    weak = er.train(tr.sample(150, random_state=0), {"C": 0.05, "max_iter": 500})
    better = er.compare(weak, model, te, RCFG)
    assert {g["gate"]: g["passed"] for g in better["gates"]}["primary_metric"]


def test_conference_team_roles_department_only(ranker):
    model, roster, profiles = ranker
    state = core.AllocationState(roster, profiles)
    dept = "Electronics & Communication Engineering"
    ev = {"department": dept, "day": date(2026, 3, 12), "start": 540, "end": 1020, "duration_min": 480, "expected_attendance": 450}
    plan = T.plan_team(state, model, ev, "international_conference")
    roles = [m["role"] for m in plan["team"]]
    assert roles == ["general_chair", "program_chair", "session_chair", "session_chair", "coordinator"]
    ids = [m["faculty_id"] for m in plan["team"]]
    assert len(set(ids)) == len(ids)
    assert set(roster.set_index("faculty_id").loc[ids, "department"]) == {dept}
    chairs = {m["role"]: m for m in plan["team"]}
    assert chairs["general_chair"]["title"] == "Dr." and chairs["program_chair"]["title"] == "Dr."
    assert plan["category"] == "academic" and plan["event_type"] == "Very important"


def test_small_department_leaves_roles_unfilled(ranker):
    model, roster, profiles = ranker
    state = core.AllocationState(roster, profiles)
    ev = {"department": "M.Tech Computer Networks & Engineering", "day": date(2026, 3, 12), "start": 540, "end": 1020,
          "duration_min": 480, "expected_attendance": 300}
    plan = T.plan_team(state, model, ev, "international_conference")
    assert len(plan["team"]) == 3 and len(plan["unfilled"]) == 2  # only 3 teachers in this programme


# ------------------------------------------------------------------------------ API
@pytest.fixture
def api(tmp_path, router, ranker):
    from inference_service.main import create_app
    from inference_service.model_store import ModelStore
    from inference_service.settings import Settings
    joblib.dump(router[0], tmp_path / "router.pkl")
    joblib.dump(ranker[0], tmp_path / "ranker.pkl")
    paths = {"router": tmp_path / "router.pkl", "faculty": tmp_path / "ranker.pkl"}
    fetch = lambda k, n, p: {"path": str(paths[k]), "model_id": f"{k}-1", "name": n}  # noqa: E731
    settings = Settings(api_keys=["k"], model_cache_dir=str(tmp_path / "c"), prediction_db=str(tmp_path / "p.sqlite"),
                        drift_status_file=str(tmp_path / "d.json"), faculty_data_dir=D)
    store = ModelStore({"router": "event-department-router", "faculty": "faculty-allocation-ranker"}, settings.model_cache_dir,
                       "p", fetcher=fetch, shadow_fetcher=lambda *a: None)
    with TestClient(create_app(settings, store)) as c:
        yield c


H = {"X-API-Key": "k"}
CONF = {"title": "IEEE International Conference on VLSI Design and Embedded Systems",
        "description": "Keynotes on low-power VLSI and SoC design.", "format": "international_conference", "sponsor": "IEEE",
        "event_date": "2026-03-12", "start_time": "9:00am", "duration_min": 480, "expected_attendance": 450}


def test_assign_conference_end_to_end(api):
    r = api.post("/assign/event", json=CONF, headers=H)
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["department"] == "Electronics & Communication Engineering" and b["routing"]["source"] == "router"
    assert [m["role"] for m in b["team"]][:2] == ["general_chair", "program_chair"]
    assert len(b["notifications"]) == len(b["team"]) == 5
    outbox = api.get("/allocate/notifications", headers=H).json()["notifications"]
    assert {n["subject"].split(":")[0] for n in outbox} >= {"General Chair", "Program Chair", "Session Chair"}
    assert all(n["status"] == "queued" for n in outbox)
    # same day + time again: the first team is busy, a different set of ECE teachers is chosen
    b2 = api.post("/assign/event", json={**CONF, "title": "IEEE Workshop on VLSI testing", "format": "workshop"}, headers=H).json()
    assert not {m["faculty_id"] for m in b["team"]} & {m["faculty_id"] for m in b2["team"]}


def test_ambiguous_event_needs_department(api):
    amb = {**CONF, "title": "National conference on machine learning", "description": "", "sponsor": "", "format": "national_conference"}
    r = api.post("/assign/event", json=amb, headers=H)
    assert r.status_code == 422 and "not confident" in r.text
    ok = api.post("/assign/event", json={**amb, "department": "CSE - Data Science"}, headers=H).json()
    assert ok["department"] == "CSE - Data Science" and ok["routing"]["source"] == "override"
    assert api.post("/assign/event", json={**amb, "department": "Physics"}, headers=H).status_code == 422


def test_rank_only_no_notifications(api):
    b = api.post("/assign/event", json={**CONF, "assign": False, "event_date": "2026-04-01"}, headers=H).json()
    assert b["team"] and b["notifications"] == []
