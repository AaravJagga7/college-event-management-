"""The simulator page is clearly labelled as simulated and uses no project data or model."""

from fastapi.testclient import TestClient

from app.main import app


def test_simulator_is_labelled_and_self_contained(monkeypatch):
    monkeypatch.setenv("PUBLIC_DEMO", "1")
    page = TestClient(app).get("/demo")
    assert page.status_code == 200
    assert "SIMULATED DEMO" in page.text and "not model results" in page.text
    assert '"SIMULATED · " + title' in page.text
    assert "fetch(" not in page.text and "@rvce" not in page.text
