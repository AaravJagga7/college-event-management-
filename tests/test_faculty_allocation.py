"""Faculty allocation: department-only rule, clash/capacity exclusions, ranker vs baselines, comparison gates,
API endpoint, notification outbox (no real emails)."""

from datetime import date

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from faculty_allocation import compare as fcompare
from faculty_allocation import core
from mlops_clearml.config import load_config

FCFG = load_config()["faculty"]
D = "data/faculty"


@pytest.fixture(scope="module")
def data():
    roster = core.load_roster(f"{D}/faculty_roster.csv")
    profiles = pd.read_csv(f"{D}/faculty_profiles_synthetic.csv")
    events = pd.read_csv(f"{D}/department_events_synthetic.csv")
    return roster, profiles, events


@pytest.fixture(scope="module")
def trained(data):
    roster, profiles, events = data
    pairs = core.build_training_pairs(roster, profiles, events)
    tr, te = core.time_split(pairs, FCFG["test_fraction"])
    return core.train(tr, {**FCFG["params"], "max_iter": 120}), tr, te


def test_roster_is_the_real_file(data):
    roster, profiles, events = data
    assert len(roster) == 183 and roster["department"].nunique() == 13
    assert roster.loc[roster["faculty_id"] == 41, "email"].item() == "mamathags@rvce.edu.in"
    assert core.title_of("Dr. G S Mamatha") == "Dr." and core.title_of("Prof. Rajatha") == "Prof."
    assert core.title_of("Chethana R") == "none" and core.title_of("Ms Sindhu Rajendran") == "Ms./Mr."
    assert set(profiles["synthetic"]) == {1} and set(events["synthetic"]) == {1}


def test_history_respects_department_rule(data):
    roster, _, events = data
    dept = roster.set_index("faculty_id")["department"]
    assert (events["assigned_faculty_id"].map(dept) == events["department"]).all()


def test_candidates_department_only_clash_and_capacity(data):
    roster, profiles, _ = data
    st = core.AllocationState(roster, profiles)
    ise = set(roster.loc[roster["department"] == "Information Science & Engineering", "faculty_id"])
    day = date(2026, 1, 14)
    cands, excluded = st.candidates("Information Science & Engineering", day, 840, 960)
    assert set(cands) == ise and not excluded
    st.add(41, day, 840, 960, "technical")                       # 41 busy 2:00-4:00pm
    cands, excluded = st.candidates("Information Science & Engineering", day, 900, 960)
    assert 41 not in cands and "overlapping" in excluded[41]
    assert 41 in st.candidates("Information Science & Engineering", day, 960, 1020)[0]  # back-to-back is fine
    cap = int(profiles.set_index("faculty_id").loc[42, "max_events_per_month"])
    for i in range(cap):
        st.add(42, date(2026, 1, 1 + i), 540, 600, "academic")
    assert "capacity" in st.candidates("Information Science & Engineering", day, 600, 660)[1][42]


def test_time_split_has_no_future_leakage(trained):
    _, tr, te = trained
    assert tr["event_date"].max() <= te["event_date"].min()
    assert not set(tr["event_id"]) & set(te["event_id"])


def test_ranker_beats_baselines(trained):
    model, _, te = trained
    res = core.evaluate(model, te)
    assert res["model"]["top1"] > 2 * res["least_loaded_baseline"]["top1"]
    assert res["model"]["mrr"] > res["least_loaded_baseline"]["mrr"] > res["random_baseline"]["mrr"] - 0.05
    assert type(model).__name__ == "HistGradientBoostingClassifier"


def test_comparison_gates(trained, data):
    model, tr, te = trained
    roster = data[0]
    same = fcompare.compare_rankers(model, model, te, roster, FCFG,
                                    latency={"champion": {"p95_ms": 2, "p50_ms": 1, "size_kb": 1},
                                             "challenger": {"p95_ms": 2, "p50_ms": 1, "size_kb": 1}})
    gates = {g["gate"]: g["passed"] for g in same["gates"]}
    assert not same["passed"] and not gates["primary_metric"] and not gates["significance"] and gates["fairness"]
    weak = core.train(tr, {"max_iter": 5, "max_depth": 2, "learning_rate": 0.05, "random_state": 0})
    better = fcompare.compare_rankers(weak, model, te, roster, FCFG,
                                      latency={"champion": {"p95_ms": 2, "p50_ms": 1, "size_kb": 1},
                                               "challenger": {"p95_ms": 2, "p50_ms": 1, "size_kb": 1}})
    assert {g["gate"]: g["passed"] for g in better["gates"]}["primary_metric"] and better["bootstrap"]["significant"]


# ------------------------------------------------------------------------------ API
@pytest.fixture
def api(tmp_path, trained):
    from inference_service.main import create_app
    from inference_service.model_store import ModelStore
    from inference_service.settings import Settings
    model = trained[0]
    joblib.dump(model, tmp_path / "faculty.pkl")
    fetch = lambda k, n, p: {"path": str(tmp_path / "faculty.pkl"), "model_id": "fac-1", "name": n}  # noqa: E731
    settings = Settings(api_keys=["k"], model_cache_dir=str(tmp_path / "c"), prediction_db=str(tmp_path / "p.sqlite"),
                        drift_status_file=str(tmp_path / "d.json"), faculty_data_dir=D)
    store = ModelStore({"faculty": "faculty-allocation-ranker"}, settings.model_cache_dir, "p", fetcher=fetch,
                       shadow_fetcher=lambda *a: None)
    with TestClient(create_app(settings, store)) as c:
        yield c, settings


H = {"X-API-Key": "k"}
REQ = {"event_name": "ISE Tech Talk", "department": "Information Science & Engineering", "category": "technical",
       "event_type": "Important", "event_date": "2026-01-14", "start_time": "2:00pm", "duration_min": 120,
       "expected_attendance": 180, "top_k": 5}


def test_allocate_department_only_and_notification(api, data):
    c, _ = api
    roster = data[0]
    r = c.post("/allocate/faculty", json=REQ, headers=H)
    assert r.status_code == 200, r.text
    body = r.json()
    ise = set(roster.loc[roster["department"] == REQ["department"], "faculty_id"])
    assert body["assigned"]["faculty_id"] in ise and all(x["faculty_id"] in ise for x in body["ranking"])
    assert body["notification"]["status"] == "queued" and len(body["ranking"]) == 5
    outbox = c.get("/allocate/notifications", headers=H).json()["notifications"]
    first = body["assigned"]["faculty_id"]
    assert outbox[0]["faculty_id"] == first and outbox[0]["recipient"].endswith("@rvce.edu.in")
    assert outbox[0]["status"] == "queued" and "ISE Tech Talk" in outbox[0]["subject"]

    # same slot again: the first coordinator is now busy -> excluded, someone else from ISE is assigned
    r2 = c.post("/allocate/faculty", json={**REQ, "event_name": "ISE Workshop"}, headers=H).json()
    assert r2["assigned"]["faculty_id"] != first and r2["assigned"]["faculty_id"] in ise
    assert any(x["faculty_id"] == first and "overlapping" in x["reason"] for x in r2["excluded"])


def test_rank_only_does_not_assign_or_notify(api):
    c, _ = api
    r = c.post("/allocate/faculty", json={**REQ, "assign": False}, headers=H).json()
    assert r["assigned"] is None and r["notification"] is None and r["ranking"]
    assert c.get("/allocate/notifications", headers=H).json()["notifications"] == []


def test_unknown_department_and_auth(api):
    c, _ = api
    r = c.post("/allocate/faculty", json={**REQ, "department": "Mechanical Engineering"}, headers=H)
    assert r.status_code == 422 and "unknown department" in r.json()["error"]
    assert c.post("/allocate/faculty", json=REQ).status_code == 401
    deps = c.get("/allocate/departments", headers=H).json()["departments"]
    assert deps["Computer Science & Engineering"] == 36


def test_department_exhausted_returns_409(api):
    c, _ = api
    small = {**REQ, "department": "M.Tech Computer Networks & Engineering", "event_date": "2026-02-10"}
    for i in range(3):  # 3 faculty in this programme
        assert c.post("/allocate/faculty", json={**small, "event_name": f"E{i}"}, headers=H).status_code == 200
    r = c.post("/allocate/faculty", json={**small, "event_name": "E4"}, headers=H)
    assert r.status_code == 409


def test_dispatch_not_configured_then_redirected(api, monkeypatch):
    c, settings = api
    c.post("/allocate/faculty", json=REQ, headers=H)
    for k in ("NOTIFY_SMTP_HOST", "NOTIFY_REDIRECT_TO"):
        monkeypatch.delenv(k, raising=False)
    assert c.post("/allocate/notifications/dispatch", headers=H).json()["status"] == "not_configured"
    assert c.get("/allocate/notifications", headers=H, params={"status": "queued"}).json()["notifications"]

    from inference_service.notify import dispatch
    from inference_service.store import PredictionStore
    sent = []

    class FakeSMTP:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def send_message(self, msg): sent.append(msg)
    res = dispatch(PredictionStore(settings.prediction_db), cfg={"host": "smtp.test", "port": 25, "from": "office@test",
                                                                  "redirect_to": "inbox@test"}, smtp_factory=FakeSMTP)
    assert res == {"status": "ok", "sent": 1, "failed": 0, "redirected": True}
    assert sent[0]["To"] == "inbox@test" and "originally for" in sent[0].get_content()


def test_pipeline_has_faculty_branch(monkeypatch):
    calls = []

    class FakePipe:
        def __init__(self, **kw): pass
        def add_parameter(self, *a, **k): pass
        def set_default_execution_queue(self, q): pass
        def add_function_step(self, name, function, **kw): calls.append((name, kw))
    import clearml
    monkeypatch.setattr(clearml, "PipelineController", FakePipe)
    from mlops_clearml.pipeline import build_pipeline
    build_pipeline(load_config())
    names = {n: kw for n, kw in calls}
    assert ["load_faculty_data", "train_faculty", "evaluate_faculty", "register_faculty", "compare_faculty"] == \
        [n for n, _ in calls if "faculty" in n]
    assert ["load_router_data", "train_router", "evaluate_router", "register_router", "compare_router"] == \
        [n for n, _ in calls if "router" in n]
    assert names["register_faculty"]["function_kwargs"]["promotion_mode"] == "${pipeline.promotion_mode}"
