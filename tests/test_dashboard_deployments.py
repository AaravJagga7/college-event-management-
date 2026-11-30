"""Dashboard blue-green controls: local and same-origin only, named and audited, no production deploy button."""

import time

import pytest
from fastapi.testclient import TestClient

from app import deployments as d
from app.main import app

BODY = {"operator": "Tester", "reason": "checking the button"}
STATES = {"staging": {"live": "blue", "image": "reg/img@sha256:" + "a" * 64},
          "rehearsal": {"live": "green", "image": "reg/img@sha256:" + "b" * 64,
                        "previous": {"slot": "blue", "image": "reg/img@sha256:" + "c" * 64}},
          "production": {"live": None, "image": None, "previous": None}}


@pytest.fixture
def client(monkeypatch):
    events, calls = [], []
    monkeypatch.setattr(d.deploy, "read_state", lambda env: dict(STATES[env]))
    monkeypatch.setattr(d.deploy, "rollback", lambda env, reason: calls.append(("rollback", env, reason)) or {"serving": "blue"})
    monkeypatch.setattr(d.deploy, "blue_green_canary",
                        lambda env, image, log: calls.append(("deploy", env, image)) or {"live": "blue"})
    monkeypatch.setattr(d, "append_audit_event", events.append)
    monkeypatch.setattr(d, "_health", lambda port: None)
    d._job.clear()
    c = TestClient(app)
    c.events, c.calls = events, calls
    return c


def finish():
    for _ in range(200):
        if d._job.get("status") != "running":
            return d._job
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_overview_shows_colours_and_what_is_allowed(client):
    envs = {e["name"]: e for e in client.get("/api/deployments").json()["environments"]}
    assert [s["role"] for s in envs["rehearsal"]["slots"]] == ["previous", "live"]
    assert envs["rehearsal"]["can_rollback"] and envs["rehearsal"]["can_deploy"]
    assert not envs["production"]["can_rollback"] and not envs["production"]["can_deploy"]


def test_rollback_runs_and_is_audited(client):
    assert client.post("/api/deployments/rehearsal/rollback", json=BODY).status_code == 202
    assert finish()["status"] == "succeeded"
    assert client.calls == [("rollback", "rehearsal", "Tester: checking the button")]
    assert [e["action"] for e in client.events] == ["rollback_requested", "rollback_succeeded"]
    assert all(e["actor"] == "Tester" for e in client.events)


def test_deploy_only_in_rehearsal(client):
    assert client.post("/api/deployments/production/deploy", json=BODY).status_code == 403
    assert client.post("/api/deployments/staging/deploy", json=BODY).status_code == 403
    assert client.post("/api/deployments/rehearsal/deploy", json=BODY).status_code == 202
    finish()
    assert client.calls == [("deploy", "rehearsal", STATES["staging"]["image"])]


def test_refusals(client):
    assert client.post("/api/deployments/rehearsal/rollback", json={"operator": "", "reason": ""}).status_code == 422
    assert client.post("/api/deployments/production/rollback", json=BODY).status_code == 409
    assert client.post("/api/deployments/nowhere/rollback", json=BODY).status_code == 404
    evil = {"origin": "https://evil.example"}
    assert client.post("/api/deployments/rehearsal/rollback", json=BODY, headers=evil).status_code == 403
    outside = TestClient(app, client=("203.0.113.9", 1))
    assert outside.post("/api/deployments/rehearsal/rollback", json=BODY).status_code == 403
    assert client.calls == []


def test_one_action_at_a_time_and_failures_are_reported(client, monkeypatch):
    d._job.update(status="running", kind="deploy", environment="rehearsal")
    assert client.post("/api/deployments/rehearsal/rollback", json=BODY).status_code == 409
    d._job.clear()

    def boom(env, reason):
        raise RuntimeError("docker is not running")

    monkeypatch.setattr(d.deploy, "rollback", boom)
    client.post("/api/deployments/rehearsal/rollback", json=BODY)
    job = finish()
    assert job["status"] == "failed" and "docker is not running" in job["log"][-1]
    assert client.events[-1]["action"] == "rollback_failed"


def test_containerised_dashboard_trusts_only_its_frontend_and_has_no_controls(client, monkeypatch):
    frontend = TestClient(app, client=("172.31.250.10", 1))
    other = TestClient(app, client=("172.31.250.99", 1))
    assert frontend.get("/api/duty/departments").status_code == 403           # not trusted unless configured
    monkeypatch.setenv("TRUSTED_LOCAL_CLIENTS", "172.31.250.10")
    assert frontend.get("/api/duty/departments").status_code == 200
    assert other.get("/api/duty/departments").status_code == 403
    monkeypatch.setenv("DEPLOYMENT_CONTROLS", "off")
    assert frontend.get("/api/deployments").status_code == 403
    assert frontend.post("/api/deployments/rehearsal/rollback", json=BODY).status_code == 403
