#!/usr/bin/env python
"""
Builds the folder that is uploaded to Vercel. Only listed files go in; the real teacher roster, secrets, logs and
history stay on this machine (teachers are replaced by placeholders). Aborts if a teacher name, college e-mail address or private key is found in the result.

  python deployment/vercel/build_bundle.py <output folder> [--real-names]

--real-names puts the teachers' names (never their e-mails) into the roster, for a PREVIEW behind your Vercel login.
Such a bundle must never be deployed to production.
"""
import json
import os
import re
import shutil
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from faculty_allocation.demo_data import anonymise  # noqa: E402

PACKAGES = ["app", "faculty_allocation", "inference_service", "mlops_clearml", "mlops_lifecycle", "release_pipeline"]
FILES = ["lakefs_versioning.py", "feature_engineering.py", "config.yaml", "features_ready.csv",
         "configs/release.yaml", "configs/clearml/pipeline.yaml",
         "reports/models/reg_random_forest.joblib", "reports/models/cls_random_forest.joblib",
         "reports/models/champion_budget_model.joblib", "reports/champion_metrics.json",
         "reports/kubeflow_model_registry.json", "reports/drift_analysis/drift_summary.json",
         "reports/model_zoo/algorithm_comparison.csv", "reports/candidates/comparison.json",
         "reports/models/faculty_ranker.joblib", "reports/models/event_router.joblib",      # numbers and event text only
         "data/faculty/college_events_synthetic.csv"]
REQUIREMENTS = ["numpy==2.0.2", "pandas==2.3.3", "scikit-learn==1.6.1", "scipy==1.13.1", "joblib==1.5.3", "PyYAML==6.0.1",
                "fastapi==0.128.8", "pydantic==2.13.5", "pydantic-settings==2.11.0", "requests==2.32.5",
                "python-dateutil==2.9.0.post0"]
ENTRY = '''import os
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # data files are opened by relative path
sys.path.insert(0, os.getcwd())
os.environ.setdefault("PUBLIC_DEMO", "1")
os.environ.setdefault("PREDICTION_LOG_DIR", "/tmp/prediction_logs")           # only /tmp is writable
os.environ.setdefault("KUBEFLOW_REGISTRY_FILE", "/tmp/kubeflow_model_registry.json")
os.environ.setdefault("LAKEFS_LOCAL_STORE", "/tmp/lakefs-store")
os.environ.setdefault("LAKEFS_LEDGER_DIR", "/tmp/lakefs-ledger")

from app.main import app  # noqa: E402,F401
'''
SECRET = re.compile(rb"BEGIN [A-Z ]*PRIVATE KEY|hvs\.[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}")
LOCAL_PATH = re.compile(rb"/Users/[A-Za-z0-9._-]+|[A-Za-z0-9._%+-]+@gmail\.com")
EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@rvce\.edu\.in")


def roster_names() -> list:
    roster = pd.read_csv(os.path.join(ROOT, "data", "faculty", "faculty_roster.csv"))
    booking = pd.read_csv(os.path.join(ROOT, "rvce_8th_mile_data.csv"))
    names = set(roster["Faculty Name"].dropna()) | set(booking["Faculty_name"].dropna())
    return [n.strip().encode() for n in names if len(n.strip()) > 6]


def copy(relative: str, out: str) -> None:
    target = os.path.join(out, relative)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copy2(os.path.join(ROOT, relative), target)


def write(out: str, relative: str, text: str) -> None:
    target = os.path.join(out, relative)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w") as f:
        f.write(text)


def build(out: str, real_names: bool = False) -> list:
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"{out} is not empty")
    for package in PACKAGES:
        shutil.copytree(os.path.join(ROOT, package), os.path.join(out, package),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for relative in FILES:
        if os.path.isfile(os.path.join(ROOT, relative)):
            copy(relative, out)
    booking = pd.read_csv(os.path.join(ROOT, "rvce_8th_mile_data.csv")).drop(columns=["Faculty_name"])
    booking.to_csv(os.path.join(out, "rvce_8th_mile_data.csv"), index=False)
    registry = os.path.join(out, "reports", "kubeflow_model_registry.json")
    if os.path.isfile(registry):                                       # no paths from this computer
        with open(registry) as f:
            text = f.read().replace(ROOT + os.sep, "")
        write(out, "reports/kubeflow_model_registry.json", text)
    write(out, "generate_rvce_data.py", "# placeholder: tells the dashboard that the booking data is synthetic\n")
    anonymise(os.path.join(ROOT, "data", "faculty"), os.path.join(out, "data", "faculty"), real_names)
    write(out, "api/index.py", ENTRY)
    write(out, "requirements.txt", "\n".join(REQUIREMENTS) + "\n")
    write(out, ".python-version", "3.12\n")
    write(out, "vercel.json", json.dumps({"rewrites": [{"source": "/(.*)", "destination": "/api/index"}],
                                          "functions": {"api/index.py": {"maxDuration": 60}}}, indent=2))
    if os.path.isfile(os.path.join(ROOT, ".vercel", "project.json")):
        copy(".vercel/project.json", out)
    return check(out, real_names)


def check(out: str, real_names: bool = False) -> list:
    """Files in the bundle that contain a teacher name, a college address or a key. With ``real_names`` the names
    are expected in the roster file only; addresses and keys are never allowed."""
    names, found = roster_names(), []
    for folder, _, files in os.walk(out):
        for name in files:
            path = os.path.join(folder, name)
            with open(path, "rb") as f:
                content = f.read()
            hits = [kind for kind, hit in (("teacher name", any(n in content for n in names)),
                                           ("college e-mail", bool(EMAIL.search(content))),
                                           ("key", bool(SECRET.search(content))),
                                           ("local path or personal address", bool(LOCAL_PATH.search(content)))) if hit]
            relative = os.path.relpath(path, out)
            if real_names and relative == os.path.join("data", "faculty", "faculty_roster.csv"):
                hits = [h for h in hits if h != "teacher name"]
            if hits:
                found.append((relative, hits))
    return found


if __name__ == "__main__":
    destination = os.path.abspath(sys.argv[1])
    with_names = "--real-names" in sys.argv[2:]
    os.chdir(ROOT)
    problems = build(destination, with_names)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(destination) for f in fs)
    print(f"bundle: {size / 1e6:.1f} MB in {destination}")
    if problems:
        for path, hits in problems:
            print("BLOCKED", path, hits)
        raise SystemExit("bundle contains data that must not be uploaded")
    print("no college addresses or keys found; REAL NAMES in the roster file: deploy as a preview only"
          if with_names else "no teacher names, college addresses or keys found")
