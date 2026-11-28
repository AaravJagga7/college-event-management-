"""Release pipeline: gates, Trivy policy, Vault client, router, smoke, canary analysis, rollback and approval (mocked)."""

import json
import threading

import pytest

from release_pipeline import approval, checks, deploy, vault
from release_pipeline.common import GateFailed, load_config

CFG = load_config()


# ------------------------------------------------------------------------------ gates
def finding(sev, fixed="2.0"):
    return {"Severity": sev, "PkgName": "p", "InstalledVersion": "1", "FixedVersion": fixed, "VulnerabilityID": "CVE-1"}


@pytest.mark.parametrize("vulns,secrets,passed", [
    ([], [], True),
    ([finding("HIGH", "")], [], True),                 # unfixable HIGH: reported only
    ([finding("HIGH")], [], False),                    # fixable HIGH blocks
    ([finding("CRITICAL", "")], [], False),            # CRITICAL always blocks
    ([], [{"RuleID": "aws", "Severity": "CRITICAL", "StartLine": 1}], False),
])
def test_trivy_policy(vulns, secrets, passed):
    report = {"Results": [{"Target": "inference_service/requirements.txt", "Vulnerabilities": vulns, "Secrets": secrets}]}
    assert checks.evaluate_trivy(report, ["ci/lock/requirements.txt"])["passed"] is passed


def test_trivy_report_only_targets_do_not_block():
    report = {"Results": [{"Target": "ci/lock/requirements.txt", "Vulnerabilities": [finding("CRITICAL")]}]}
    res = checks.evaluate_trivy(report, CFG["security"]["report_only_targets"])
    assert res["passed"] and res["informational_count"] == 1


def test_coverage_report_required(tmp_path):
    with pytest.raises(GateFailed):
        checks.coverage_percent(str(tmp_path / "none.xml"))
    (tmp_path / "c.xml").write_text('<coverage line-rate="0.6712"></coverage>')
    assert checks.coverage_percent(str(tmp_path / "c.xml")) == 67.12


# ------------------------------------------------------------------------------ vault
class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._body = status, body or {}
        self.content, self.text = b"x", json.dumps(self._body)

    def json(self):
        return self._body


class VaultHttp:
    def __init__(self):
        self.calls = []

    def request(self, method, url, headers=None, timeout=None, **kw):
        self.calls.append((method, url, headers, kw))
        if url.endswith("auth/approle/login"):
            return Resp(body={"auth": {"client_token": "short-lived"}})
        if url.endswith("secret/data/rvce/staging"):
            return Resp(body={"data": {"data": {"INFERENCE_API_KEY": "k"}}})
        return Resp(403, {"errors": ["denied"]})


def test_vault_approle_read_and_denied():
    http = VaultHttp()
    v = vault.Vault(addr="http://vault", session=http).login_approle("r", "s")
    assert v.read("staging") == {"INFERENCE_API_KEY": "k"}
    assert http.calls[-1][2] == {"X-Vault-Token": "short-lived"}
    with pytest.raises(GateFailed):
        v.read("production")


def test_environment_secrets_require_all_keys(tmp_path, monkeypatch):
    creds = tmp_path / "approle.json"
    creds.write_text('{"role_id": "r", "secret_id": "s"}')
    monkeypatch.setattr(vault, "APPROLE_FILE", str(creds))
    monkeypatch.setattr(vault.Vault, "login_approle", lambda self, r, s: self)
    monkeypatch.setattr(vault.Vault, "read", lambda self, env: {"INFERENCE_API_KEY": "k"})
    with pytest.raises(GateFailed, match="CLEARML_API_ACCESS_KEY"):
        vault.environment_secrets("staging")


# ------------------------------------------------------------------------------ router + canary judgement
def test_nginx_weights():
    conf = deploy.nginx_config("production", {"blue": 90, "green": 10})
    assert "server rvce-production-blue:8000 weight=90;" in conf and "weight=10" in conf
    assert "green" not in deploy.nginx_config("production", {"blue": 100, "green": 0})
    with pytest.raises(ValueError):
        deploy.nginx_config("production", {"blue": 0})


@pytest.mark.parametrize("metrics,healthy", [
    ({"requests": 50, "errors": 0, "p95_ms": 20}, True),
    ({"requests": 50, "errors": 5, "p95_ms": 20}, False),
    ({"requests": 50, "errors": 0, "p95_ms": 900}, False),
    ({"requests": 1, "errors": 0, "p95_ms": 20}, False),       # too little data is never a pass
    ({"requests": None, "errors": None, "p95_ms": None}, False),
    ({"requests": 50, "errors": 0, "p95_ms": None}, False),
])
def test_canary_judgement(metrics, healthy):
    assert (deploy.judge(metrics, CFG["canary"]) == []) is healthy


def test_analyse_step_fails_on_client_errors():
    res = deploy.analyse_step("production", "green", "u", "k", CFG["canary"], traffic=lambda *a: {"200": 40, "502": 20},
                              metrics_fn=lambda *a: pytest.fail("should not need metrics"))
    assert not res["healthy"] and "failed requests" in res["reasons"][0]


# ------------------------------------------------------------------------------ blue/green + rollback
@pytest.fixture
def fake_infra(tmp_path, monkeypatch):
    log = []
    monkeypatch.setattr(deploy, "RELEASES", str(tmp_path))
    monkeypatch.setattr(deploy, "start_slot", lambda env, slot, image, secrets=None: log.append(("start", slot, image)) or f"http://{slot}")
    monkeypatch.setattr(deploy, "stop_slot", lambda env, slot: log.append(("stop", slot)))
    monkeypatch.setattr(deploy, "set_traffic", lambda env, w: log.append(("traffic", w)) or "http://router")
    monkeypatch.setattr(deploy, "wait_ready", lambda *a, **k: {})
    monkeypatch.setattr(deploy, "smoke_test", lambda *a, **k: {"passed": 9})
    return log


def secrets_fn(env):
    return {"INFERENCE_API_KEY": "k", "CLEARML_API_ACCESS_KEY": "a", "CLEARML_API_SECRET_KEY": "b"}


def healthy(*a, **k):
    return {"healthy": True, "reasons": [], "metrics": {}}


def test_first_release_then_canary_steps(fake_infra):
    r1 = deploy.blue_green_canary("production", "img:1", log=lambda m: None, secrets_fn=secrets_fn, analyse=healthy)
    assert r1["live"] == "blue" and r1["previous"] is None and [s["weight"] for s in r1["canary"]] == [100]
    r2 = deploy.blue_green_canary("production", "img:2", log=lambda m: None, secrets_fn=secrets_fn, analyse=healthy)
    assert r2["live"] == "green" and [s["weight"] for s in r2["canary"]] == [10, 50, 100]
    assert ("traffic", {"green": 10, "blue": 90}) in fake_infra
    state = deploy.read_state("production")
    assert state["previous"] == {"slot": "blue", "image": "img:1"}


def test_unhealthy_canary_rolls_back_to_live(fake_infra):
    deploy.blue_green_canary("production", "img:1", log=lambda m: None, secrets_fn=secrets_fn, analyse=healthy)
    fake_infra.clear()
    calls = iter([True, False])
    analyse = lambda *a, **k: {"healthy": next(calls), "reasons": ["5xx error rate 30%"]}  # noqa: E731
    with pytest.raises(GateFailed, match="rolled back"):
        deploy.blue_green_canary("production", "img:bad", log=lambda m: None, secrets_fn=secrets_fn, analyse=analyse)
    assert fake_infra[-2:] == [("traffic", {"blue": 100}), ("stop", "green")]
    state = deploy.read_state("production")
    assert state["live"] == "blue" and state["image"] == "img:1" and state["candidate"] is None
    assert "5xx" in state["last_rollback"]["reason"]


def test_smoke_failure_rolls_back(fake_infra, monkeypatch):
    deploy.blue_green_canary("production", "img:1", log=lambda m: None, secrets_fn=secrets_fn, analyse=healthy)
    monkeypatch.setattr(deploy, "smoke_test", lambda *a: (_ for _ in ()).throw(GateFailed("smoke test failed")))
    with pytest.raises(GateFailed):
        deploy.blue_green_canary("production", "img:2", log=lambda m: None, secrets_fn=secrets_fn, analyse=healthy)
    assert deploy.read_state("production")["live"] == "blue" and ("stop", "green") in fake_infra
    assert not any(c == ("traffic", {"green": 10, "blue": 90}) for c in fake_infra)


def test_smoke_test_reports_failed_checks():
    class Http:
        def get(self, url, **kw):
            raise ConnectionError()

        def post(self, url, **kw):
            raise ConnectionError()

    with pytest.raises(GateFailed, match="health"):
        deploy.smoke_test("http://x", "k", http=Http())


# ------------------------------------------------------------------------------ approval
def test_approval_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(approval, "RELEASES", str(tmp_path))
    with pytest.raises(ValueError):
        approval.decide("rel-1", True, "a", "b")          # nothing pending
    approval.request_approval("rel-1", {"image": "i"})
    assert [p["release_id"] for p in approval.pending()] == ["rel-1"]
    with pytest.raises(ValueError):
        approval.decide("rel-1", True, "", "reason")
    threading.Timer(0.1, lambda: approval.decide("rel-1", True, "dr.rao", "ok")).start()
    assert approval.wait_for_decision("rel-1", 5, poll_s=0.02)["approver"] == "dr.rao"
    with pytest.raises(ValueError):
        approval.decide("rel-1", False, "x", "too late")


def test_approval_rejected_and_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(approval, "RELEASES", str(tmp_path))
    approval.request_approval("rel-2", {})
    approval.decide("rel-2", False, "lead", "not now")
    with pytest.raises(GateFailed, match="rejected by lead"):
        approval.wait_for_decision("rel-2", 1)
    approval.request_approval("rel-3", {})
    with pytest.raises(GateFailed, match="expired"):
        approval.wait_for_decision("rel-3", 0)
    assert approval.pending() == []
    with pytest.raises(ValueError):
        approval.decide("../etc", True, "a", "b")


def test_dagster_job_order():
    from release_pipeline.job import release_pipeline_job as job
    structure = job.graph.dependency_structure
    deps = {n.name: {out.node_name for outs in structure.input_to_upstream_outputs_for_node(n.name).values() for out in outs}
            for n in job.graph.nodes}
    assert deps["build_image"] >= {"release_context", "quality_gate", "lint", "scan_source"}
    order = ["scan_image", "push_image", "deploy_staging", "smoke_staging", "approval_gate", "canary_blue_green", "monitor_release",
             "release_summary"]
    for before, after in zip(order, order[1:]):
        assert deps[after] == {before}


# ------------------------------------------------------------------------------ containers, router, Prometheus (docker mocked)
class Proc:
    def __init__(self, stdout=""):
        self.stdout, self.returncode = stdout, 0


def test_start_slot_passes_vault_secrets_and_removes_env_file(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        if cmd[:2] == ["docker", "create"]:
            path = cmd[cmd.index("--env-file") + 1]
            seen["env"], seen["path"], seen["cmd"] = open(path).read(), path, cmd
        return Proc()

    monkeypatch.setattr(deploy, "run", fake_run)
    url = deploy.start_slot("production", "green", "img@sha256:1", secrets_fn("production"))
    assert url == "http://127.0.0.1:8073" and 'INFERENCE_API_KEYS=["k"]' in seen["env"]
    assert "RELEASE_SLOT=green" in seen["env"] and not __import__("os").path.exists(seen["path"])
    assert "k" not in " ".join(seen["cmd"][:-1]).split()      # secrets are not on the command line


def test_set_traffic_creates_then_reloads_router(monkeypatch, tmp_path):
    calls, running = [], iter(["", "rvce-rehearsal-router"])
    monkeypatch.setattr(deploy, "ROOT", str(tmp_path))
    monkeypatch.setattr(deploy, "router_wait", lambda url: None)
    monkeypatch.setattr(deploy, "run", lambda cmd, **kw: calls.append(cmd) or Proc(next(running) if cmd[1] == "ps" else ""))
    deploy.set_traffic("rehearsal", {"blue": 100})
    deploy.set_traffic("rehearsal", {"blue": 50, "green": 50})
    assert any(c[:3] == ["docker", "run", "-d"] for c in calls)
    assert ["docker", "exec", "rvce-rehearsal-router", "nginx", "-s", "reload"] in calls
    assert "weight=50" in (tmp_path / "infra/release/nginx/rehearsal/default.conf").read_text()


def test_prometheus_metrics_and_traffic():
    class Http:
        def get(self, url, params=None, timeout=None):
            value = "NaN" if "histogram_quantile" in params["query"] else "42"
            r = Resp(body={"data": {"result": [{"value": [0, value]}]}})
            r.raise_for_status = lambda: None
            return r

        def post(self, url, **kw):
            return Resp(200)

    m = deploy.canary_metrics("production", "green", 60, Http())
    assert m == {"requests": 42.0, "errors": 42.0, "p95_ms": None}
    assert deploy.send_traffic("http://r", "k", 6, 0, http=Http(), sleep=lambda s: None) == {"200": 6}


def test_wait_ready_timeout():
    class Http:
        def get(self, url, timeout=None):
            return Resp(503, {"error": "loading"})

    with pytest.raises(GateFailed, match="not ready"):
        deploy.wait_ready("http://x", 0.01, http=Http(), sleep=lambda s: None)


def test_rollback_after_promotion_switches_to_previous(fake_infra, monkeypatch):
    deploy.write_state("production", {"live": "green", "image": "img:2", "previous": {"slot": "blue", "image": "img:1"}})
    monkeypatch.setattr(deploy, "run", lambda cmd, **kw: Proc("abc"))
    res = deploy.rollback("production", "latency")
    assert res == {"rolled_back": "green", "serving": "blue", "reason": "latency"}
    assert ("traffic", {"blue": 100}) in fake_infra and deploy.read_state("production")["image"] == "img:1"
    deploy.write_state("rehearsal", {"live": "blue", "image": "x", "previous": None})
    with pytest.raises(GateFailed, match="nothing to roll back"):
        deploy.rollback("rehearsal", "x")


def test_build_and_push(monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return Proc('["localhost:5001/rvce-inference@sha256:abc"]' if "inspect" in cmd else "")

    monkeypatch.setattr(checks, "run", fake_run)
    ref = checks.build_image("t1", "sha1")
    assert ref == "rvce-inference:t1" and "GIT_SHA=sha1" in calls[0]
    assert checks.push_image(ref) == "localhost:5001/rvce-inference@sha256:abc"
    monkeypatch.setattr(checks, "run", lambda cmd, **kw: Proc("[]" if "inspect" in cmd else ""))
    with pytest.raises(GateFailed, match="digest"):
        checks.push_image(ref)


def test_cli(monkeypatch, capsys):
    from release_pipeline import cli
    monkeypatch.setattr(cli.checks, "lint", lambda: {"findings": 0})
    assert cli.main(["lint"]) == 0 and "findings" in capsys.readouterr().out
    monkeypatch.setattr(cli.checks, "lint", lambda: (_ for _ in ()).throw(GateFailed("ruff failed")))
    assert cli.main(["lint"]) == 1
    assert cli.main(["status"]) == 0


# ------------------------------------------------------------------------------ the whole Dagster job, infrastructure mocked
def _mock_job(monkeypatch, approve: bool, canary_ok: bool):
    from release_pipeline import job as J
    events = []
    rec = lambda name, value: (lambda *a, **k: events.append(name) or value)  # noqa: E731
    monkeypatch.setattr(J.checks, "lint", rec("lint", {"findings": 0}))
    monkeypatch.setattr(J.checks, "unit_tests", rec("test", {"tests": 1, "coverage": 70.0}))
    monkeypatch.setattr(J.checks, "quality_gate", rec("quality", {"coverage": 70.0, "conditions": {"a": True}}))
    monkeypatch.setattr(J.checks, "trivy_source", rec("scan", {"secrets": [], "blocking": [], "informational_count": 0}))
    monkeypatch.setattr(J.checks, "build_image", rec("build", "rvce-inference:x"))
    monkeypatch.setattr(J.checks, "trivy_image", rec("image_scan", {"blocking": [], "informational_count": 0}))
    monkeypatch.setattr(J.checks, "push_image", rec("push", "reg/rvce-inference@sha256:1"))
    monkeypatch.setattr(J.vault, "environment_secrets", lambda env: secrets_fn(env))
    monkeypatch.setattr(J.deploy, "start_slot", rec("staging", "http://staging"))
    monkeypatch.setattr(J.deploy, "wait_ready", lambda *a: {})
    monkeypatch.setattr(J.deploy, "write_state", lambda *a: None)
    monkeypatch.setattr(J.deploy, "smoke_test", rec("smoke", {"passed": 9, "checks": {}}))
    monkeypatch.setattr(J.approval, "request_approval", rec("approval_requested", None))

    def wait(rid, timeout):
        if not approve:
            raise GateFailed("release rejected by lead: no")
        return {"approver": "tester", "reason": "ok"}

    monkeypatch.setattr(J.approval, "wait_for_decision", wait)

    def canary(env, image, log=None):
        events.append("canary")
        if not canary_ok:
            raise GateFailed("rolled back")
        return {"live": "green", "previous": "blue", "canary": [{"weight": 100, "healthy": True}]}

    monkeypatch.setattr(J.deploy, "blue_green_canary", canary)
    monkeypatch.setattr(J.deploy, "analyse_step", rec("monitor", {"healthy": True, "metrics": {}}))
    return J, events


@pytest.mark.parametrize("approve,canary_ok,succeeds,last", [
    (True, True, True, "monitor"), (False, True, False, "approval_requested"), (True, False, False, "canary"),
])
def test_dagster_release_job_runs_and_stops_at_failed_gate(monkeypatch, approve, canary_ok, succeeds, last):
    J, events = _mock_job(monkeypatch, approve, canary_ok)
    result = J.release_pipeline_job.execute_in_process(raise_on_error=False)
    assert result.success is succeeds and events[-1] == last
    if not approve:
        assert "canary" not in events                       # production is never touched without approval
    assert events.index("smoke") < events.index("approval_requested")


def test_router_wait():
    class Http:
        def __init__(self, codes):
            self.codes = iter(codes)

        def get(self, url, timeout=None):
            return Resp(next(self.codes))

    deploy.router_wait("http://r", http=Http([502, 200]), sleep=lambda s: None)
    with pytest.raises(GateFailed, match="router"):
        deploy.router_wait("http://r", timeout_s=0, http=Http([502]), sleep=lambda s: None)


def test_failure_annotations(tmp_path):
    junit = tmp_path / "j.xml"
    junit.write_text('<testsuites><testsuite><testcase classname="t" name="a"><failure message="boom 50%">trace</failure>'
                     '</testcase><testcase classname="t" name="ok"/></testsuite></testsuites>')
    lines = checks.failure_annotations(str(junit))
    assert lines[0].startswith("::error title=1 failing tests::") and "boom 50%25" in lines[1] and "\n" not in lines[1]
    assert checks.failure_annotations(str(tmp_path / "missing.xml"), "log tail")[0].endswith("log tail")
