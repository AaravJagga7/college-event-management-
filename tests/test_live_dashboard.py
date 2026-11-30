"""Live drift, blue-green release with gates and rollback, and duty allotment, on temporary state."""

import time
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from app import duty_allot, duty_mail, live_activity, live_drift, live_models, live_release, models_hub
from app.main import app

BODY = {"operator": "Tester", "reason": "checking the live tab"}
DEPT = "Electronics & Communication Engineering"


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("DASHBOARD_STATE_DIR", str(tmp_path / "state"))
    audit = []
    monkeypatch.setattr(live_release, "append_audit_event", audit.append)
    live_drift.reset()
    live_activity.reset()
    live_release._job.clear()
    models_hub._service.cache_clear()
    c = TestClient(app)
    c.audit = audit
    yield c
    live_drift.reset()
    models_hub._service.cache_clear()


def wait_for_job():
    for _ in range(600):
        if live_release.job().get("status") != "running":
            return live_release.job()
        time.sleep(0.2)
    raise AssertionError("release did not finish")


def test_drift_is_computed_from_what_passes_through(client):
    assert client.get("/api/live").json()["drift"]["drift"] == []              # nothing yet: nothing claimed
    for _ in range(3):
        live_drift.add_batch("Normal", 60, seed=1)
    calm = client.get("/api/live").json()["drift"]
    live_drift.reset()
    for seed in range(3):
        live_drift.add_batch("Cost inflation", 60, severity=0.8, seed=seed)
    costs = client.get("/api/live").json()["drift"]
    assert costs["quality"]["budget"] > 2 * calm["quality"]["budget"]           # model drift, measured
    assert costs["drift"][0]["psi"] < 0.25                                      # inputs unchanged: only error shows it
    assert any("budget" in r for r in costs["retrain_reasons"])
    live_drift.reset()
    for seed in range(3):
        live_drift.add_batch("Longer events", 60, severity=0.8, seed=seed)
    longer = client.get("/api/live").json()["drift"]
    assert longer["drift"][0]["feature"] == "duration_min" and longer["drift"][0]["psi"] > 0.25      # data drift, measured


def test_booking_form_feeds_the_window(client):
    body = {"request_date": "2026-12-13", "requested_time": "14:00", "duration_min": 120, "room_no": 101,
            "room_capacity": 350, "category": "technical"}
    assert client.post("/predict/all", json=body).status_code == 200
    assert client.get("/api/live").json()["drift"]["bookings"] == 1


def test_release_gates_blue_green_and_rollback(client):
    served = {t: live_models.registry.load_model(t) for t in live_models.TASKS}
    assert client.post("/api/live/rollback", json=BODY).status_code == 409      # nothing to return to
    for seed in range(4):
        live_drift.add_batch("Bigger turnout", 60, severity=0.8, seed=seed)
    live_release.start("Tester", "checking the live tab", pause=0)
    job = wait_for_job()
    assert job["status"] == "succeeded", job["log"]
    state = live_models.read()
    assert state["live"] == "green" and state["previous"] == "blue" and state["traffic"] == {"green": 100, "blue": 0}
    assert "attendance" in state["slots"]["green"]["files"]
    assert live_models.slot_model(state, "green", "attendance") is not served["attendance"]
    assert live_models.slot_model(state, "blue", "attendance") is served["attendance"]
    assert any("smoke test" in line for line in job["log"])
    assert client.post("/api/live/rollback", json=BODY).status_code == 200
    assert live_models.read()["live"] == "blue"
    assert [e["action"] for e in client.audit][-1] == "model_rollback"


def test_unhealthy_canary_rolls_back_automatically(client, monkeypatch):
    for seed in range(4):
        live_drift.add_batch("Bigger turnout", 60, severity=0.8, seed=seed)
    monkeypatch.setattr(live_release, "canary_step", lambda state, rows: {"errors": 3, "requests": 40, "p95_ms": 10.0})
    live_release.start("Tester", "checking the live tab", pause=0)
    assert wait_for_job()["status"] == "rolled_back"
    assert live_models.read()["live"] == "blue" and live_models.read()["traffic"]["blue"] == 100


def test_changes_are_refused_from_elsewhere(client):
    assert client.post("/api/live/release", json=BODY, headers={"origin": "https://evil.example"}).status_code == 403
    assert TestClient(app, client=("203.0.113.9", 1)).get("/api/live").status_code == 403


@pytest.mark.skipif(not __import__("os").path.isfile(models_hub.RANKER_PATH), reason="teacher ranker not trained here")
def test_allot_and_release_a_duty(client):
    request = {"department": DEPT, "category": "technical", "event_type": "Important", "event_date": "2026-12-14",
               "start_time": "2:00pm", "duration_min": 120, "expected_attendance": 150}
    first = client.post("/api/duty/rank", json=request).json()["ranking"][0]
    body = {**request, "faculty_id": first["faculty_id"], "event_name": "VLSI day", "duty": "Judge", "allotted_by": "Tester"}
    record = client.post("/api/duty/allot", json=body).json()
    assert record["name"] == first["name"] and "years of experience" in record["features"] and "email" not in str(record)
    assert len(duty_allot.saved()) == 1
    again = client.post("/api/duty/rank", json=request).json()["ranking"]
    assert first["faculty_id"] not in [t["faculty_id"] for t in again]           # same slot: now a clash
    assert client.post("/api/duty/allot", json=body).status_code == 409
    assert client.delete(f"/api/duty/assignments/{record['id']}").status_code == 200
    assert duty_allot.saved() == []


def test_scoring_rows_never_reach_training_or_batches():
    table = live_drift.reference()
    pool = set(live_drift.batch_pool(table).index)
    for task in ("approval", "attendance", "budget"):
        scoring = set(live_drift.reserved(table, task).index)
        train = set(live_drift.holdout(table, task)[0].index)
        assert scoring and not scoring & pool and not scoring & train


def test_every_request_shows_up_in_live_at_once(client):
    assert client.get("/api/live/activity").json()["total"] == 0
    booking = {"request_date": "2026-12-13", "requested_time": "14:00", "duration_min": 720, "room_no": 101,
               "room_capacity": 350, "category": "technical"}
    assert client.post("/predict/all", json=booking).status_code == 200
    duty = {"department": DEPT, "category": "technical", "event_type": "Important", "event_date": "2026-12-14",
            "start_time": "2:00pm", "duration_min": 120, "expected_attendance": 9000}
    ranked = client.post("/api/duty/rank", json=duty).json()["ranking"]
    allotted = client.post("/api/duty/allot", json={**duty, "faculty_id": ranked[0]["faculty_id"],
                                                   "event_name": "Symposium", "duty": "Judge", "allotted_by": "Tester"})
    assert client.delete(f"/api/duty/assignments/{allotted.json()['id']}").status_code == 200
    seen = client.get("/api/live/activity").json()
    assert [r["kind"] for r in seen["recent"]] == ["duty released", "duty allotted", "teacher suggestion", "booking"]
    assert seen["total"] == 4 and seen["window"] == 1                        # only the booking feeds booking drift
    odd = {i["input"] for i in seen["recent"][2]["inputs"] if i["unusual"]}
    assert odd == {"expected people"}                                        # 9000 is far outside past events
    assert client.get("/api/live").json()["activity"]["total"] == 4
    client.post("/api/live/reset")
    assert client.get("/api/live/activity").json()["total"] == 0


def test_conference_request_is_recorded(client):
    body = {"title": "IEEE International Conference on VLSI Design", "format": "international_conference",
            "sponsor": "IEEE", "event_date": "2026-12-14", "start_time": "9:00am", "duration_min": 480,
            "expected_attendance": 450}
    assert client.post("/api/duty/conference", json=body).status_code == 200
    assert client.get("/api/live/activity").json()["counts"]["conference team"] == 1


def test_drift_history_grows_only_with_new_data(client):
    for seed in range(2):
        live_drift.add_batch("Normal", 60, seed=seed)
    for _ in range(4):
        history = client.get("/api/live").json()["drift"]["history"]
    assert len(history) == 1
    live_drift.add_batch("Normal", 60, seed=5)
    assert len(client.get("/api/live").json()["drift"]["history"]) == 2


def conference(**changes):
    return {"title": "IEEE International Conference on VLSI Design", "format": "international_conference",
            "sponsor": "IEEE", "department": DEPT, "event_date": "2026-12-14", "start_time": "9:00am",
            "duration_min": 480, "expected_attendance": 450, **changes}


def allot_conference_team(client, size):
    plan = client.post("/api/duty/conference", json=conference(team_size=size)).json()
    body = {"department": DEPT, "category": plan["category"], "event_type": plan["event_type"], "event_date": "2026-12-14",
            "start_time": "9:00am", "duration_min": 480, "expected_attendance": 450, "event_name": "VLSI Conference",
            "allotted_by": "Tester",
            "members": [{"faculty_id": m["faculty_id"], "duty": m["role"]} for m in plan["team"]]}
    return plan, body, client.post("/api/duty/allot-team", json=body)


def test_large_team_and_whole_department(client):
    ranked = client.post("/api/duty/rank", json={"department": DEPT, "category": "technical", "event_type": "Important",
                                                 "event_date": "2026-12-20", "start_time": "2:00pm", "duration_min": 120,
                                                 "expected_attendance": 150, "top_k": 100}).json()
    assert len(ranked["ranking"]) == ranked["candidates_considered"] > 20          # everyone available is listed
    plan, body, response = allot_conference_team(client, 20)
    assert response.status_code == 200 and len(response.json()) == len(plan["team"]) == 20
    assert len({m["faculty_id"] for m in plan["team"]}) == 20
    roster = models_hub._service().state.roster
    assert set(roster.loc[[r["faculty_id"] for r in response.json()], "department"]) == {DEPT}
    assert "years of experience" in response.json()[0]["features"]
    again = client.post("/api/duty/allot-team", json=body)                          # now busy at that time
    assert again.status_code == 409 and len(client.get("/api/duty/assignments").json()) == 20


class FakeSmtp:
    sent = []

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def starttls(self, context=None):
        assert context is not None                          # the server's certificate is checked

    def login(self, user, password):
        if password == "wrongwrongwrong":
            raise duty_mail.smtplib.SMTPAuthenticationError(535, b"refused")

    def send_message(self, message):
        FakeSmtp.sent.append(message)


@pytest.fixture
def mailbox(monkeypatch, tmp_path):
    """No test ever reaches a mail server: smtplib is replaced and the settings file is a temporary one."""
    for name in duty_mail.SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(duty_mail.smtplib, "SMTP", FakeSmtp)
    audit = []
    monkeypatch.setattr(duty_mail, "append_audit_event", audit.append)
    FakeSmtp.sent = []
    settings_file = tmp_path / "mail.env"
    monkeypatch.setenv("NOTIFY_ENV_FILE", str(settings_file))
    return settings_file


def test_mail_needs_setup_then_goes_to_test_inbox_then_to_teachers(client, mailbox):
    ids = [r["id"] for r in allot_conference_team(client, 6)[2].json()]
    assert FakeSmtp.sent == []                                                     # allotting alone sends nothing
    preview = client.post("/api/duty/mail/preview", json={"ids": ids})
    assert preview.json()["mode"] == "not_configured" and "@rvce" not in preview.text
    send = {"ids": ids, "sent_by": "Tester", "mode": "real"}
    assert client.post("/api/duty/mail", json=send).status_code == 409

    mailbox.write_text("NOTIFY_SMTP_HOST=mail.test\nNOTIFY_REDIRECT_TO=me@test.invalid\n")
    assert client.post("/api/duty/mail", json=send).status_code == 409              # confirmed "real", now "test"
    result = client.post("/api/duty/mail", json={**send, "mode": "test"}).json()
    assert result == {"sent": 6, "failed": 0, "mode": "test"}
    assert {m["To"] for m in FakeSmtp.sent} == {"me@test.invalid"}
    assert "VLSI Conference" in FakeSmtp.sent[0]["Subject"]

    FakeSmtp.sent = []
    mailbox.write_text("NOTIFY_SMTP_HOST=mail.test\n")
    assert client.post("/api/duty/mail", json=send).json()["sent"] == 6
    assert all(m["To"].endswith("@rvce.edu.in") for m in FakeSmtp.sent) and len({m["To"] for m in FakeSmtp.sent}) == 6
    saved = client.get("/api/duty/assignments")
    assert all("real" in r["mail"] for r in saved.json()) and "@rvce" not in saved.text
    assert len(client.post("/api/duty/mail/preview", json={"ids": ids}).json()["already_sent"]) == 6


def test_mail_is_refused_from_another_website(client, mailbox):
    body = {"ids": ["x"], "sent_by": "Tester", "mode": "real"}
    refused = client.post("/api/duty/mail", json=body, headers={"origin": "https://elsewhere.example"})
    assert refused.status_code == 403 and FakeSmtp.sent == []


def test_gmail_draft_and_password_setup(client, mailbox):
    ids = [r["id"] for r in allot_conference_team(client, 6)[2].json()]
    mailbox.write_text("NOTIFY_SMTP_HOST=mail.test\nNOTIFY_SMTP_USER=me@test.invalid\nNOTIFY_SMTP_PASSWORD=\n"
                       "NOTIFY_REDIRECT_TO=me@test.invalid\n")
    preview = client.post("/api/duty/mail/preview", json={"ids": ids}).json()
    assert preview["mode"] == "not_configured" and preview["can_set_password"]
    query = parse_qs(urlsplit(preview["draft"]).query)
    assert query["to"] == ["me@test.invalid"] and query["body"][0].count("VLSI Conference") == 6
    assert "rvce.edu" not in preview["draft"] and "cc" not in query and "bcc" not in query

    wrong = client.post("/api/duty/mail/password", json={"password": "wrong wrong wrong"})
    assert wrong.status_code == 409 and "wrongwrong" not in mailbox.read_text()
    saved = client.post("/api/duty/mail/password", json={"password": "abcd efgh ijkl mnop"})
    assert saved.status_code == 200 and "abcdefgh" not in saved.text and FakeSmtp.sent == []
    assert mailbox.read_text().count("NOTIFY_SMTP_PASSWORD=") == 1 and "abcdefghijklmnop" in mailbox.read_text()
    assert client.post("/api/duty/mail/preview", json={"ids": ids}).json()["mode"] == "test"


def test_no_gmail_draft_without_a_test_inbox(client, mailbox):
    ids = [r["id"] for r in allot_conference_team(client, 6)[2].json()]
    assert client.post("/api/duty/mail/preview", json={"ids": ids}).json()["draft"] is None
