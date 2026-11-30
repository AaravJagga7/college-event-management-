"""
Pytest Test Fixtures and Setup
"""

import os
import subprocess
import tempfile

# Hermetic test environment (must be set before app / lakefs_versioning imports):
#  * prediction log + audit log go to temp dirs, never the production ones
#  * lakeFS: tests use the offline store and never write to a running lakeFS server,
#    unless LAKEFS_TEST_LIVE=1 is set explicitly
os.environ.setdefault("INFERENCE_CREATE_APP", "0")
os.environ.setdefault("AIM_REPO", tempfile.mkdtemp(prefix="rvce-test-aim-"))  # never write test runs into the project .aim  # tests build their own app (never the real prediction store)
os.environ.setdefault("PREDICTION_LOG_DIR", tempfile.mkdtemp(prefix="rvce-test-predlogs-"))
os.environ.setdefault("AUDIT_LOG_PATH", os.path.join(tempfile.mkdtemp(prefix="rvce-test-audit-"), "audit_log.jsonl"))
if os.environ.get("LAKEFS_TEST_LIVE") != "1":
    os.environ["LAKEFS_ENDPOINT"] = "http://127.0.0.1:9/api/v1"  # closed port -> offline fallback
    os.environ["LAKEFS_LOCAL_STORE"] = tempfile.mkdtemp(prefix="rvce-test-lakefs-store-")

import pytest
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.registry import registry


@pytest.fixture(scope="session")
def client():
    """FastAPI Test Client with lifespan initialization."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def test_dataset():
    """Loads features_ready.csv for testing, generating it from raw data if absent."""
    csv_path = "features_ready.csv"
    if not os.path.exists(csv_path):
        import sys
        subprocess.run([sys.executable, "eda_and_feature_extraction.py"], check=True)
    df = pd.read_csv(csv_path)
    return df


@pytest.fixture(scope="session")
def champion_models():
    """Pre-loaded champion models."""
    return {
        "attendance": registry.load_model("attendance"),
        "approval": registry.load_model("approval"),
        "budget": registry.load_model("budget"),
    }


@pytest.fixture
def sample_proposal_payload():
    """Valid event booking proposal payload."""
    return {
        "event_name": "Ashtrang Cultural Night",
        "request_date": "2026-11-20",
        "submitted_date": "2026-11-10",
        "requested_time": "15:00",
        "duration_min": 120,
        "room_no": 101,
        "room_capacity": 350,
        "category": "cultural",
        "event_type": "Important",
        "faculty_designation": "Associate Professor",
        "faculty_event_count": 45,
        "room_usage_count": 80,
        "earlier_clash_count": 0
    }



# ------------------------------------------------------------------------------
# Some tests materialise training assets, which write into the project folder. Put the served models and the
# published results back afterwards, so running tests (pytest, CI, Jenkins) never changes what the app serves.
# ------------------------------------------------------------------------------
PROTECTED = ["reports/models", "reports/holdout", "reports/governance", "reports/champion_metrics.json",
             "reports/kubeflow_model_registry.json", "reports/evidently_drift_report.json",
             "reports/evidently_drift_report.html", "reports/optuna_best_params.json", "features_ready.csv",
             ".lakefs/ledger.json"]
_saved = {}


def _protected_files():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for entry in PROTECTED:
        path = os.path.join(root, entry)
        if os.path.isfile(path):
            yield path
        for folder, _, names in os.walk(path):
            yield from (os.path.join(folder, name) for name in names)


def pytest_sessionstart(session):
    for path in _protected_files():
        with open(path, "rb") as f:
            _saved[path] = f.read()


def pytest_sessionfinish(session, exitstatus):
    for path, content in _saved.items():
        if os.path.isfile(path):
            with open(path, "rb") as f:
                if f.read() == content:
                    continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(content)
