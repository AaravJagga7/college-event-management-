"""
Local CI runner for the RVCE MLOps project (Jenkins-style UI in ci/server.py).

Every build runs REAL commands against the working tree; results are never faked.
Builds are stored in ci/builds/<job>/<number>.json (+ .log console output).

  python -m ci.runner                      # run all jobs once (trigger: manual)
  python -m ci.runner --job unit-tests     # one job
  python -m ci.runner --watch              # rebuild on file changes (debounced)
  python -m ci.runner --trigger commit     # used by the git post-commit hook
"""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILDS = os.path.join(ROOT, "ci", "builds")
PY = os.path.join(ROOT, ".venv", "bin", "python")
STATE = os.path.join(BUILDS, "_state.json")

# ------------------------------------------------------------------------------ job definitions
JOBS: List[Dict[str, Any]] = [
    {"name": "rvce-unit-tests", "description": "Full pytest suite (data, models, lakeFS, ClearML, serving, monitoring)",
     "stages": [
         {"name": "Checkout", "cmd": ["git", "log", "-1", "--format=%H %an: %s"]},
         {"name": "Environment", "cmd": [PY, "-c", "import sklearn, pandas, clearml, fastapi; print('python', __import__('sys').version.split()[0], '| sklearn', sklearn.__version__, '| clearml', clearml.__version__)"]},
         {"name": "Test", "cmd": [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore", "--junitxml={junit}"],
          "junit": True, "timeout": 900},
     ]},
    {"name": "inference-service", "description": "FastAPI inference service tests (auth, schemas, cache fallback, metrics)",
     "stages": [
         {"name": "Test", "cmd": [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore",
                                  "tests/test_inference_service.py", "--junitxml={junit}"], "junit": True},
     ]},
    {"name": "code-quality", "description": "Byte-compile all project packages and scripts",
     "stages": [
         {"name": "Compile", "cmd": [PY, "-m", "compileall", "-q", "app", "inference_service", "mlops_clearml",
                                     "mlops_lifecycle", "dagster_orchestration", "scripts", "ci", "faculty_allocation", "feature_engineering.py",
                                     "lakefs_versioning.py"]},
     ]},
    {"name": "clearml-pipeline", "description": "ClearML PipelineController DAG + config validation (no training)",
     "stages": [
         {"name": "Config", "cmd": [PY, "-c", "from mlops_clearml.config import load_config; c=load_config(); print('models:', list(c['models']))"]},
         {"name": "DAG", "cmd": [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore",
                                 "tests/test_clearml_pipeline.py", "--junitxml={junit}"], "junit": True},
     ]},
    {"name": "grafana-dashboard", "description": "Regenerate and validate the provisioned Grafana dashboard JSON",
     "stages": [
         {"name": "Build", "cmd": [PY, "infra/monitoring/grafana/build_dashboard.py"]},
         {"name": "Validate", "cmd": [PY, "-c", "import json; d=json.load(open('infra/monitoring/grafana/dashboards/rvce-inference.json')); assert d['uid']=='rvce-inference' and d['panels']; print(len(d['panels']), 'panels OK')"]},
     ]},
    {"name": "docker-inference-image", "description": "Build the inference service Docker image (Dockerfile.inference)",
     "requires": "docker",
     "stages": [
         {"name": "Docker build", "cmd": ["docker", "build", "-f", "Dockerfile.inference", "-t", "rvce-inference:ci", "."],
          "timeout": 900},
     ]},
]
JOB_NAMES = [j["name"] for j in JOBS]


# ------------------------------------------------------------------------------ helpers
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def _read_json(path: str, default: Any) -> Any:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def job_dir(job: str) -> str:
    return os.path.join(BUILDS, job)


def list_builds(job: str) -> List[Dict[str, Any]]:
    d = job_dir(job)
    if not os.path.isdir(d):
        return []
    builds = [_read_json(os.path.join(d, f), None) for f in os.listdir(d) if f.endswith(".json")]
    return sorted([b for b in builds if b], key=lambda b: b["number"], reverse=True)


def next_number(job: str) -> int:
    builds = list_builds(job)
    return (builds[0]["number"] + 1) if builds else 1


def parse_junit(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    root = ET.parse(path).getroot()  # nosec B314 - junit XML written by our own pytest run
    suites = [root] if root.tag == "testsuite" else list(root)
    total = sum(int(s.get("tests", 0)) for s in suites)
    failures = sum(int(s.get("failures", 0)) + int(s.get("errors", 0)) for s in suites)
    skipped = sum(int(s.get("skipped", 0)) for s in suites)
    failed_cases = [f"{c.get('classname')}::{c.get('name')}" for s in suites for c in s.iter("testcase")
                    if c.find("failure") is not None or c.find("error") is not None]
    return {"total": total, "failed": failures, "skipped": skipped, "passed": total - failures - skipped,
            "duration": round(sum(float(s.get("time", 0)) for s in suites), 2), "failed_cases": failed_cases[:50]}


# ------------------------------------------------------------------------------ build execution
def run_job(job: Dict[str, Any], trigger: str, changed: Optional[List[str]] = None) -> Dict[str, Any]:
    name = job["name"]
    number = next_number(name)
    d = job_dir(name)
    os.makedirs(d, exist_ok=True)
    log_path = os.path.join(d, f"{number}.log")
    junit_path = os.path.join(d, f"{number}.junit.xml")
    build = {"job": name, "number": number, "result": None, "building": True, "trigger": trigger,
             "changed_files": (changed or [])[:30], "started_at": _now(), "duration_s": None,
             "git": {"sha": _git("rev-parse", "--short", "HEAD"), "branch": _git("branch", "--show-current"),
                     "message": _git("log", "-1", "--format=%s"), "author": _git("log", "-1", "--format=%an"),
                     "dirty_files": len([l for l in _git("status", "--porcelain").splitlines() if l.strip()])},
             "stages": [{"name": s["name"], "status": "PENDING", "duration_s": None} for s in job["stages"]],
             "tests": None}
    json_path = os.path.join(d, f"{number}.json")
    _write_json(json_path, build)
    t_job = time.time()
    result = "SUCCESS"

    with open(log_path, "w") as log:
        log.write(f"Started by {trigger}{' (' + ', '.join(build['changed_files'][:5]) + ')' if changed else ''}\n")
        log.write(f"Running in {ROOT}\nRevision: {build['git']['sha']} ({build['git']['branch']}) — "
                  f"{build['git']['message']}\n")
        if job.get("requires") and not shutil.which(job["requires"]):
            log.write(f"[Pipeline] {job['requires']} not available on this machine — job NOT_BUILT\n")
            result = "NOT_BUILT"
        for i, stage in enumerate(job["stages"]):
            if result != "SUCCESS":
                build["stages"][i]["status"] = "SKIPPED"
                continue
            build["stages"][i]["status"] = "RUNNING"
            _write_json(json_path, build)
            cmd = [c.replace("{junit}", junit_path) for c in stage["cmd"]]
            log.write(f"\n[Pipeline] {{ ({stage['name']})\n[Pipeline] sh\n+ {' '.join(cmd)}\n")
            log.flush()
            t0 = time.time()
            try:
                proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=stage.get("timeout", 300), env={**os.environ, "PYTHONUNBUFFERED": "1"})
                ok = proc.returncode == 0
                if not ok:
                    log.write(f"script returned exit code {proc.returncode}\n")
            except subprocess.TimeoutExpired:
                ok = False
                log.write(f"Timeout after {stage.get('timeout', 300)}s\n")
            build["stages"][i].update(status="SUCCESS" if ok else "FAILED", duration_s=round(time.time() - t0, 2))
            log.write("[Pipeline] }\n")
            if stage.get("junit"):
                build["tests"] = parse_junit(junit_path)
            if not ok:
                result = "FAILURE"
        log.write(f"\nFinished: {result}\n")

    build.update(result=result, building=False, duration_s=round(time.time() - t_job, 2), finished_at=_now())
    _write_json(json_path, build)
    return build


def run_all(trigger: str, jobs: Optional[List[str]] = None, changed: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    os.makedirs(BUILDS, exist_ok=True)
    lock = open(os.path.join(BUILDS, ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        state = _read_json(STATE, {})
        state["queued"] = {"trigger": trigger, "at": _now(), "jobs": jobs or JOB_NAMES}
        _write_json(STATE, state)
        print("another build is running; queued")
        return []
    results = []
    try:
        selected = [j for j in JOBS if not jobs or j["name"] in jobs]
        state = _read_json(STATE, {})
        state.update(running={"trigger": trigger, "since": _now(), "jobs": [j["name"] for j in selected]})
        state.pop("queued", None)
        _write_json(STATE, state)
        for job in selected:
            b = run_job(job, trigger, changed)
            print(f"{job['name']:<24} #{b['number']:<4} {b['result']:<9} {b['duration_s']}s")
            results.append(b)
    finally:
        state = _read_json(STATE, {})
        queued = state.pop("queued", None)
        state.pop("running", None)
        _write_json(STATE, state)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    if queued:  # changes arrived while building: run once more
        return results + run_all(queued["trigger"], queued.get("jobs"))
    return results


# ------------------------------------------------------------------------------ watch mode
IGNORE_DIRS = {".git", ".venv", ".venv-clearml-agent", "__pycache__", ".pytest_cache", "reports", "ci/builds", "mlruns",
               "wandb", ".aim", ".lakefs", ".dagster_home", "model_cache", ".clearml-agent", "runs", "all_images",
               "evidently_workspace", "neptune-r", ".neptune", "campus", ".tmp_dagster_home_1n2oy4w4", "node_modules"}
WATCH_EXT = (".py", ".yaml", ".yml", ".toml", ".txt", ".cfg", ".ini", ".json", ".j2", ".sh", "Dockerfile.inference")


def snapshot() -> Dict[str, float]:
    out = {}
    for dirpath, dirnames, filenames in os.walk(ROOT):
        rel = os.path.relpath(dirpath, ROOT)
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS and os.path.join(rel, d).lstrip("./") not in IGNORE_DIRS
                       and not d.startswith(".tmp_dagster_home")]
        for f in filenames:
            if f.endswith(WATCH_EXT) and not f.endswith((".sqlite", ".log")):
                p = os.path.join(dirpath, f)
                try:
                    out[os.path.relpath(p, ROOT)] = os.path.getmtime(p)
                except OSError:
                    pass
    return out


def watch(interval: float = 3.0, debounce: float = 5.0) -> None:
    print(f"watching {ROOT} for changes (Ctrl+C to stop)")
    prev = snapshot()
    while True:
        time.sleep(interval)
        cur = snapshot()
        changed = sorted({p for p in set(cur) | set(prev) if cur.get(p) != prev.get(p)})
        if not changed:
            continue
        time.sleep(debounce)  # let editors finish saving a batch of files
        cur = snapshot()
        changed = sorted({p for p in set(cur) | set(prev) if cur.get(p) != prev.get(p)})
        prev = cur
        print(f"[{_now()}] {len(changed)} changed: {changed[:5]}")
        trigger_jenkins("file-change")
        run_all("SCM change (file watcher)", changed=changed)


def trigger_jenkins(cause: str) -> None:
    """Queue the real Jenkins pipeline too (no-op if Jenkins is not set up / not running)."""
    script = os.path.join(ROOT, "scripts", "jenkins", "trigger.sh")
    if os.path.isfile(os.path.join(ROOT, "infra", "jenkins", ".env")) and os.path.isfile(script):
        out = subprocess.run([script, cause], cwd=ROOT, capture_output=True, text=True, timeout=60)
        print(out.stdout.strip() or out.stderr.strip())


def main(argv=None):
    p = argparse.ArgumentParser(description="RVCE local CI runner")
    p.add_argument("--job", action="append", choices=JOB_NAMES)
    p.add_argument("--trigger", default="user (manual)")
    p.add_argument("--watch", action="store_true")
    args = p.parse_args(argv)
    if args.watch:
        watch()
    else:
        trigger = "SCM commit (git post-commit hook)" if args.trigger == "commit" else args.trigger
        changed = _git("diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").splitlines() if args.trigger == "commit" else None
        results = run_all(trigger, args.job, changed)
        sys.exit(1 if any(r["result"] == "FAILURE" for r in results) else 0)


if __name__ == "__main__":
    main()
