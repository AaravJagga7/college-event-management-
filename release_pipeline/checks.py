"""
CI gates, used identically by GitHub Actions (release_pipeline.cli) and the Dagster release pipeline:
lint (ruff) -> unit tests + coverage (pytest) -> quality gate (bandit, radon, coverage; SonarQube-style)
-> secrets + dependency scan (Trivy) -> image build -> image scan (Trivy) -> push.
"""

import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

from release_pipeline.common import ROOT, TMP, GateFailed, load_config, run

SOURCE_DIRS = ["app", "inference_service", "mlops_clearml", "mlops_lifecycle", "faculty_allocation",
               "dagster_orchestration", "release_pipeline", "monitoring_ui", "ci"]
EXTRA_FILES = ["feature_engineering.py", "lakefs_versioning.py"]
COVERAGE_XML = os.path.join(TMP, "coverage.xml")
RANKS = "ABCDEF"


def _py(*args: str) -> List[str]:
    return [sys.executable, "-m", *args]


def lint() -> Dict[str, Any]:
    run(_py("ruff", "check", "."))
    return {"tool": "ruff", "findings": 0}


def unit_tests() -> Dict[str, Any]:
    os.makedirs(TMP, exist_ok=True)
    junit = os.path.join(TMP, "junit.xml")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DAGSTER_", "CLEARML_TASK", "CLEARML_PROC"))}
    env["COVERAGE_FILE"] = os.path.join(TMP, ".coverage")
    cmd = _py("pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore", f"--junitxml={junit}",
              *[f"--cov={d}" for d in SOURCE_DIRS], f"--cov-report=xml:{COVERAGE_XML}", "--cov-report=term")
    proc = run(cmd, check=False, env=env)
    suite = ET.parse(junit).getroot()  # nosec B314 - written by our own pytest run
    suite = suite if suite.tag == "testsuite" else suite[0]
    result = {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    result["coverage"] = coverage_percent()
    if proc.returncode != 0:
        if os.getenv("GITHUB_ACTIONS"):
            for line in failure_annotations(junit, proc.stdout):
                print(line)
        raise GateFailed(f"unit tests failed: {result}\n{proc.stdout[-2500:]}")
    return result


def failure_annotations(junit: str, output: str = "", limit: int = 9) -> List[str]:
    """GitHub `::error::` lines naming each failing test, so the reason shows on the PR itself."""
    def clean(text: str) -> str:
        return text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")

    cases = []
    if os.path.isfile(junit):
        for case in ET.parse(junit).getroot().iter("testcase"):  # nosec B314 - our own pytest run
            for bad in [c for c in case if c.tag in ("failure", "error")]:
                detail = (bad.get("message") or "") + "\n" + (bad.text or "")[-700:]
                cases.append(f"::error title={case.get('classname')}.{case.get('name')}::{clean(detail[:1100])}")
    if not cases:
        return [f"::error title=pytest::{clean(output[-1500:])}"]
    names = [c.split("::")[1].replace("error title=", "") for c in cases]
    summary = [f"::error title={len(cases)} failing tests::{clean(chr(10).join(names)[:3000])}"]
    return summary + cases[:limit]


def coverage_percent(path: str = COVERAGE_XML) -> float:
    if not os.path.isfile(path):
        raise GateFailed(f"no coverage report at {path}: run the unit tests first")
    return round(float(ET.parse(path).getroot().get("line-rate")) * 100, 2)  # nosec B314


def quality_gate(coverage_xml: str = COVERAGE_XML) -> Dict[str, Any]:
    """SonarQube-style gate: security findings, over-complex functions and coverage must all pass."""
    cfg = load_config()["quality_gate"]
    targets = [d for d in SOURCE_DIRS if os.path.isdir(os.path.join(ROOT, d))] + EXTRA_FILES
    level = {"low": "-l", "medium": "-ll", "high": "-lll"}[cfg["bandit_min_severity"]]
    bandit = run(_py("bandit", "-q", "-r", *targets, level, "-f", "json"), check=False)
    report = json.loads(bandit.stdout[bandit.stdout.index("{"):])
    security = [f"{r['filename']}:{r['line_number']} {r['test_id']} {r['issue_text']}" for r in report["results"]]
    cc = json.loads(run(_py("radon", "cc", "-j", *targets)).stdout)
    limit = RANKS.index(cfg["max_complexity_rank"])
    complex_functions = [f"{path}:{b['lineno']} {b['name']} rank {b['rank']} ({b['complexity']})"
                         for path, blocks in cc.items() if isinstance(blocks, list)
                         for b in blocks if RANKS.index(b["rank"]) > limit]
    mi = json.loads(run(_py("radon", "mi", "-j", *targets)).stdout)
    unmaintainable = [p for p, m in mi.items() if m.get("rank") == "C"]
    cov = coverage_percent(coverage_xml)
    conditions = {
        "no_security_findings": not security,
        "no_over_complex_functions": not complex_functions,
        "no_unmaintainable_files": not unmaintainable,
        f"coverage>={cfg['min_coverage']}": cov >= cfg["min_coverage"],
    }
    result = {"passed": all(conditions.values()), "conditions": conditions, "coverage": cov, "security": security,
              "complex_functions": complex_functions, "unmaintainable_files": unmaintainable}
    if not result["passed"]:
        raise GateFailed("quality gate failed: " + json.dumps(result, indent=1)[:3000])
    return result


# ------------------------------------------------------------------------------ Trivy
def _export_source() -> str:
    """Copy tracked + unignored files (what a clean checkout contains) to a folder Docker can mount."""
    dest = os.path.join(TMP, "src")
    shutil.rmtree(dest, ignore_errors=True)
    files = run(["git", "ls-files", "-co", "--exclude-standard", "-z"]).stdout.split("\0")
    for rel in files:
        src = os.path.join(ROOT, rel)
        if rel and not rel.startswith(".ci-tmp/") and os.path.isfile(src):
            os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
            shutil.copy2(src, os.path.join(dest, rel))
    return dest


def evaluate_trivy(report: Dict[str, Any], report_only: List[str]) -> Dict[str, Any]:
    """Block on every secret, and on CRITICAL or fixable HIGH vulnerabilities outside the report-only targets."""
    blocking, informational, secrets = [], [], []
    for res in report.get("Results") or []:
        target = res.get("Target", "")
        secrets += [f"{target}:{s.get('StartLine')} {s['RuleID']} {s['Severity']}" for s in res.get("Secrets") or []]
        for v in res.get("Vulnerabilities") or []:
            line = f"{target}: {v['Severity']} {v['PkgName']} {v['InstalledVersion']} -> {v.get('FixedVersion') or 'no fix'} {v['VulnerabilityID']}"
            blocks = v["Severity"] == "CRITICAL" or (v["Severity"] == "HIGH" and v.get("FixedVersion"))
            (blocking if blocks and target not in report_only else informational).append(line)
    return {"passed": not blocking and not secrets, "secrets": secrets, "blocking": blocking,
            "informational_count": len(informational)}


def _gate(report: Dict[str, Any], what: str) -> Dict[str, Any]:
    result = evaluate_trivy(report, load_config()["security"]["report_only_targets"])
    if not result["passed"]:
        raise GateFailed(f"Trivy {what} failed: " + json.dumps(result, indent=1)[:3000])
    return result


def trivy_source() -> Dict[str, Any]:
    """Secrets + dependency vulnerabilities in the source tree."""
    src = _export_source()
    cfg = load_config()["security"]
    os.makedirs(TMP, exist_ok=True)
    cmd = ["docker", "run", "--rm", "-v", "rvce-trivy-cache:/root/.cache/", "-v", f"{src}:/src:ro", cfg["trivy_image"], "fs",
           "--scanners", "secret,vuln", "--severity", "HIGH,CRITICAL", "--format", "json", "--quiet", "/src"]
    report = json.loads(run(cmd).stdout)
    targets = [r.get("Target") for r in report.get("Results") or []]
    missing = [t for t in cfg["blocking_targets"] if t not in targets and not os.path.isfile(os.path.join(src, t))]
    if missing:  # an empty scan must never count as a pass
        raise GateFailed(f"Trivy did not see {missing}: the source mount is empty or the lock file is missing")
    with open(os.path.join(TMP, "trivy_source.json"), "w") as f:
        json.dump(report, f)
    return _gate(report, "source scan")


def build_image(tag: str, sha: str) -> str:
    ref = f"{load_config()['registry']['image']}:{tag}"
    run(["docker", "build", "-q", "-f", "Dockerfile.inference", "--build-arg", f"GIT_SHA={sha}", "-t", ref, "."])
    return ref


def trivy_image(ref: str) -> Dict[str, Any]:
    cfg = load_config()["security"]
    cmd = ["docker", "run", "--rm", "-v", "rvce-trivy-cache:/root/.cache/", "-v", "/var/run/docker.sock:/var/run/docker.sock",
           cfg["trivy_image"], "image", "--scanners", "vuln,secret", "--severity", "HIGH,CRITICAL", "--format", "json", "--quiet", ref]
    report = json.loads(run(cmd).stdout)
    os.makedirs(TMP, exist_ok=True)
    with open(os.path.join(TMP, "trivy_image.json"), "w") as f:
        json.dump(report, f)
    return _gate(report, "image scan")


def push_image(ref: str, registry: Optional[str] = None) -> str:
    """Tag and push to the registry; returns the immutable digest reference that gets deployed."""
    registry = registry or load_config()["registry"]["local"]
    remote = f"{registry}/{ref}"
    run(["docker", "tag", ref, remote])
    run(["docker", "push", "-q", remote])
    digests = json.loads(run(["docker", "image", "inspect", remote, "--format", "{{json .RepoDigests}}"]).stdout)
    repo = remote.rsplit(":", 1)[0]
    match = [d for d in digests if d.startswith(repo + "@")]
    if not match:
        raise GateFailed(f"no registry digest for {remote} after push")
    return match[0]
