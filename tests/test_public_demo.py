"""The public demo allows looking and predicting only, and the upload bundle holds no personal data."""

import importlib.util
import os

import pandas as pd
from fastapi.testclient import TestClient

from app import models_hub
from app.main import app
from app.public_demo import allowed
from faculty_allocation.demo_data import anonymise, is_demo_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_allow_list():
    assert allowed("GET", "/ui") and allowed("POST", "/predict/all")
    for method, path in (("POST", "/reload"), ("POST", "/registry/promote"), ("POST", "/feedback"), ("DELETE", "/ui"),
                         ("GET", "/artifacts/x"), ("GET", "/api/duty/departments"), ("GET", "/api/deployments")):
        assert not allowed(method, path), path


def test_public_mode_blocks_changes_but_local_mode_is_unchanged(monkeypatch):
    client = TestClient(app)
    assert client.get("/api/duty/departments").status_code == 200
    monkeypatch.setenv("PUBLIC_DEMO", "1")
    assert client.post("/reload").status_code == 403
    assert client.get("/api/duty/departments").status_code == 403
    assert client.get("/ui").status_code == 200


def test_bundle_has_no_teacher_data(tmp_path):
    spec = importlib.util.spec_from_file_location("bundle", os.path.join(ROOT, "deployment/vercel/build_bundle.py"))
    bundle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bundle)
    out = tmp_path / "bundle"
    assert bundle.build(str(out)) == []
    assert not (out / ".env.inference").exists()
    demo = pd.read_csv(out / "data/faculty/faculty_roster.csv")
    real = pd.read_csv(os.path.join(ROOT, "data/faculty/faculty_roster.csv"))
    assert is_demo_data(str(out / "data/faculty")) and not is_demo_data(os.path.join(ROOT, "data/faculty"))
    assert not set(demo["Faculty Name"]) & set(real["Faculty Name"]) and demo["Faculty Name"].is_unique
    assert demo.groupby("Department / Programme").size().to_dict() == real.groupby("Department / Programme").size().to_dict()
    assert "Faculty_name" not in (out / "rvce_8th_mile_data.csv").read_text().splitlines()[0]
    (out / "leak.txt").write_text("someone@rvce.edu.in")
    assert bundle.check(str(out)) == [("leak.txt", ["college e-mail"])]


def test_duty_forms_work_publicly_only_with_placeholder_teachers(monkeypatch, tmp_path):
    anonymise(os.path.join(ROOT, "data/faculty"), str(tmp_path))
    monkeypatch.setenv("PUBLIC_DEMO", "1")
    monkeypatch.setenv("VERCEL", "1")
    client = TestClient(app, client=("203.0.113.9", 1))
    assert client.get("/api/duty/departments").status_code == 403            # real roster stays closed
    monkeypatch.setattr(models_hub, "DATA_DIR", str(tmp_path))
    models_hub._service.cache_clear()
    try:
        departments = client.get("/api/duty/departments").json()
        assert len(departments) == 13
        assert client.get("/api/duty/source").json() == {"placeholder_teachers": True, "private_preview_names": False}
        assert client.post("/api/duty/other", json={}).status_code == 403
    finally:
        models_hub._service.cache_clear()


def test_real_names_are_served_only_on_a_private_preview(monkeypatch, tmp_path):
    anonymise(os.path.join(ROOT, "data/faculty"), str(tmp_path), real_names=True)
    roster = pd.read_csv(tmp_path / "faculty_roster.csv")
    real = pd.read_csv(os.path.join(ROOT, "data/faculty/faculty_roster.csv"))
    assert set(roster["Faculty Name"]) == set(real["Faculty Name"])
    assert roster["Email Address"].str.endswith("@example.com").all()          # addresses never leave the machine
    monkeypatch.setattr(models_hub, "DATA_DIR", str(tmp_path))
    monkeypatch.setenv("VERCEL", "1")
    client = TestClient(app, client=("203.0.113.9", 1))
    for environment, expected in (("production", 403), (None, 403), ("preview", 200)):
        if environment is None:
            monkeypatch.delenv("VERCEL_ENV", raising=False)
        else:
            monkeypatch.setenv("VERCEL_ENV", environment)
        assert client.get("/api/duty/departments").status_code == expected, environment
