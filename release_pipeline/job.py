"""
Dagster release pipeline (job `release_pipeline_job`):

  lint ─┐
  unit_tests ─ quality_gate ─┼─ build_image ─ scan_image ─ push_image ─ deploy_staging ─ smoke_staging
  scan_source (Trivy) ───────┘                                                              │
          release_summary ─ monitor_release ─ canary_blue_green ─ approval_gate ────────────┘

Secrets for staging/production come from Vault. The approval gate waits for a person
(`python -m release_pipeline.cli approve <release_id> ...` or `approve_release_job`). Canary and monitoring
are judged from Prometheus; any failure after traffic moved rolls back to the previous colour.
"""

from dagster import Config, In, Nothing, OpExecutionContext, Out, job, op
from pydantic import Field

from release_pipeline import approval, checks, deploy, vault
from release_pipeline.common import GateFailed, git_sha, load_config


class ReleaseConfig(Config):
    target: str = Field(default="production", description="production, or rehearsal (try canary/rollback safely)")
    approval_timeout_s: int = Field(default=0, description="0 = value from configs/release.yaml")


@op(description="Release id, git revision and target environment.")
def release_context(context: OpExecutionContext, config: ReleaseConfig) -> dict:
    if config.target not in ("production", "rehearsal"):
        raise GateFailed("target must be production or rehearsal")
    rel = {"release_id": f"rel-{context.run_id[:8]}", "sha": git_sha(), "target": config.target,
           "approval_timeout_s": config.approval_timeout_s or load_config()["approval"]["timeout_s"]}
    context.add_output_metadata({k: str(v) for k, v in rel.items()})
    return rel


@op(ins={"start": In(Nothing)}, out=Out(Nothing), description="ruff")
def lint(context: OpExecutionContext):
    context.add_output_metadata(checks.lint())


@op(ins={"start": In(Nothing)}, out=Out(dict), description="pytest with line coverage")
def unit_tests(context: OpExecutionContext) -> dict:
    result = checks.unit_tests()
    context.add_output_metadata(result)
    return result


@op(description="SonarQube-style gate: bandit security, radon complexity/maintainability, coverage threshold")
def quality_gate(context: OpExecutionContext, test_result: dict) -> dict:
    result = checks.quality_gate()
    context.add_output_metadata({"coverage": result["coverage"], "conditions": {k: bool(v) for k, v in result["conditions"].items()}})
    return result


@op(ins={"start": In(Nothing)}, out=Out(Nothing), description="Trivy: secrets + dependency vulnerabilities in the source")
def scan_source(context: OpExecutionContext):
    result = checks.trivy_source()
    context.add_output_metadata({"secrets": len(result["secrets"]), "blocking": len(result["blocking"]),
                                 "report_only_findings": result["informational_count"]})


@op(ins={"rel": In(dict), "quality": In(dict), "lint_ok": In(Nothing), "source_ok": In(Nothing)})
def build_image(context: OpExecutionContext, rel: dict, quality: dict) -> dict:
    ref = checks.build_image(f"{rel['sha'].replace('-dirty', '')}-{rel['release_id']}", rel["sha"])
    context.add_output_metadata({"image": ref})
    return {**rel, "image": ref}


@op(description="Trivy image scan (blocks on secrets, CRITICAL, or fixable HIGH)")
def scan_image(context: OpExecutionContext, rel: dict) -> dict:
    result = checks.trivy_image(rel["image"])
    context.add_output_metadata({"blocking": len(result["blocking"]), "unfixable_high_reported": result["informational_count"]})
    return rel


@op(description="Push to the container registry; everything after this deploys the immutable digest")
def push_image(context: OpExecutionContext, rel: dict) -> dict:
    digest = checks.push_image(rel["image"])
    context.add_output_metadata({"digest": digest})
    return {**rel, "digest": digest}


@op(description="Deploy the digest to staging with secrets from Vault")
def deploy_staging(context: OpExecutionContext, rel: dict) -> dict:
    url = deploy.start_slot("staging", "blue", rel["digest"], vault.environment_secrets("staging"))
    deploy.wait_ready(url, load_config()["smoke"]["ready_timeout_s"])
    deploy.write_state("staging", {"live": "blue", "image": rel["digest"], "previous": None})
    context.add_output_metadata({"url": url, "secrets_from": "vault:secret/rvce/staging"})
    return {**rel, "staging_url": url}


@op(description="Smoke tests against staging")
def smoke_staging(context: OpExecutionContext, rel: dict) -> dict:
    result = deploy.smoke_test(rel["staging_url"], vault.environment_secrets("staging")["INFERENCE_API_KEY"])
    context.add_output_metadata({"checks_passed": result["passed"], "checks": result["checks"]})
    return rel


@op(description="Waits for a human decision before production")
def approval_gate(context: OpExecutionContext, rel: dict) -> dict:
    rid = rel["release_id"]
    approval.request_approval(rid, {"image": rel["digest"], "git_sha": rel["sha"], "target": rel["target"],
                                    "dagster_run_id": context.run_id})
    context.log.warning(f"WAITING FOR APPROVAL of {rid} ({rel['digest']}). Approve:  python -m release_pipeline.cli approve {rid} "
                        f"--approver <you> --reason '<why>'   (reject: ... reject {rid} ...)")
    decision = approval.wait_for_decision(rid, rel["approval_timeout_s"])
    context.add_output_metadata({"approver": decision["approver"], "reason": decision["reason"]})
    return {**rel, "approval": decision}


@op(description="Blue-green deployment with a weighted canary judged from Prometheus; rolls back on failure")
def canary_blue_green(context: OpExecutionContext, rel: dict) -> dict:
    result = deploy.blue_green_canary(rel["target"], rel["digest"], log=context.log.info)
    context.add_output_metadata({"live": result["live"], "previous": str(result["previous"]),
                                 "steps": [{"weight": s["weight"], "healthy": s["healthy"]} for s in result["canary"]]})
    return {**rel, "live": result["live"]}


@op(description="Watch the promoted version in Prometheus; roll back to the previous colour if it degrades")
def monitor_release(context: OpExecutionContext, rel: dict) -> dict:
    cfg = load_config()
    env, slot = rel["target"], rel["live"]
    key = vault.environment_secrets(env)["INFERENCE_API_KEY"]
    router = f"http://127.0.0.1:{cfg['environments'][env]['router_port']}"
    verdict = deploy.analyse_step(env, slot, router, key, cfg["canary"], step_traffic_s=60)
    context.add_output_metadata({"healthy": verdict["healthy"], "metrics": verdict.get("metrics", {})})
    if not verdict["healthy"]:
        if deploy.read_state(env).get("previous"):
            context.log.error(f"post-release monitoring failed: {deploy.rollback(env, str(verdict['reasons']))}")
        raise GateFailed(f"post-release monitoring failed: {verdict['reasons']}")
    return rel


@op
def release_summary(context: OpExecutionContext, rel: dict):
    context.add_output_metadata({"release_id": rel["release_id"], "image": rel["digest"], "target": rel["target"],
                                 "live_colour": rel["live"], "approved_by": rel["approval"]["approver"]})


@job(description="CI gates -> image -> registry -> staging -> smoke -> approval -> blue-green canary -> monitor (with rollback)")
def release_pipeline_job():
    rel = release_context()
    tests = unit_tests(start=rel)
    built = build_image(rel=rel, quality=quality_gate(tests), lint_ok=lint(start=rel), source_ok=scan_source(start=rel))
    staged = smoke_staging(deploy_staging(push_image(scan_image(built))))
    release_summary(monitor_release(canary_blue_green(approval_gate(staged))))


# ------------------------------------------------------------------------------ approval / rollback from the Dagster UI
class DecisionConfig(Config):
    release_id: str
    approver: str
    reason: str
    approved: bool = True


class RollbackReleaseConfig(Config):
    environment: str = "production"
    reason: str


@op
def record_release_decision(context: OpExecutionContext, config: DecisionConfig):
    context.add_output_metadata(approval.decide(config.release_id, config.approved, config.approver, config.reason))


@op
def rollback_release_op(context: OpExecutionContext, config: RollbackReleaseConfig):
    context.add_output_metadata({k: str(v) for k, v in deploy.rollback(config.environment, config.reason).items()})


@job(description="Approve or reject a waiting release")
def approve_release_job():
    record_release_decision()


@job(description="Send traffic back to the previous colour")
def rollback_release_job():
    rollback_release_op()
