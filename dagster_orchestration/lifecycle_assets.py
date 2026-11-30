"""
================================================================================
Dagster Model-Lifecycle Assets (champion/challenger, governance, monitoring)
================================================================================
approval_model ─► model_card ─► register_challenger ──[beats_champion, blocking]──► promote_model ─► audit_log
        └──────► risk_checklist ───────────────────────────────────────────────────────┘

approval_production_monitoring / attendance_production_monitoring
    Scheduled Evidently drift + performance monitoring on logged production
    predictions against lakeFS reference data (delayed labels supported).
================================================================================
"""

import json
import os
from datetime import datetime, timedelta, timezone

import joblib
import pandas as pd
from dagster import AssetExecutionContext, Config, MaterializeResult, MetadataValue, asset
from pydantic import Field as PydanticField

from dagster_orchestration.assets import (
    APPROVAL_ARTIFACT,
    APPROVAL_HOLDOUT,
    APPROVAL_TRAINING_SUMMARY,
    MODELS_DIR,
    REPORTS_DIR,
    approval_model,
    evidently_drift_report,
)
from dagster_orchestration.resources import ModelRegistryResource
from mlops_lifecycle.governance import (
    append_audit_event,
    build_risk_checklist,
    checklist_markdown,
    load_drift_status,
    notify_serving_reload,
    read_audit_log,
    registry_event_to_audit,
)
from mlops_lifecycle.lifecycle_config import load_lifecycle_config
from mlops_lifecycle.model_card import (
    build_model_card_context,
    fairness_report,
    render_model_card,
    segment_metrics,
    segment_series,
)
from mlops_lifecycle.monitoring import (
    append_history,
    join_delayed_labels,
    load_reference_from_lakefs,
    run_monitoring,
    save_to_workspace,
    snapshot_html,
    task_specs,
)
from mlops_lifecycle.prediction_logger import DEFAULT_LOG_DIR, load_labels, load_predictions
from mlops_lifecycle.tracking import AimRunLogger

MODEL_NAME = "approval"
MODEL_CARD_PATH = os.path.join(MODELS_DIR, "model_card_approval.md")
CARD_CONTEXT_PATH = os.path.join(MODELS_DIR, "model_card_approval_context.json")
GOVERNANCE_DIR = os.path.join(REPORTS_DIR, "governance")
RISK_CHECKLIST_PATH = os.path.join(GOVERNANCE_DIR, "risk_checklist.json")
COMPARISON_DIR = os.path.join(REPORTS_DIR, "comparison")
COMPARISON_LATEST = os.path.join(COMPARISON_DIR, "beats_champion_latest.json")
MONITORING_DIR = os.path.join(REPORTS_DIR, "monitoring")
DRIFT_JSON = os.path.join(REPORTS_DIR, "evidently_drift_report.json")


def _load_summary() -> dict:
    with open(APPROVAL_TRAINING_SUMMARY) as f:
        return json.load(f)


def _num(value, digits: int = 4):
    return MetadataValue.float(round(float(value), digits)) if isinstance(value, (int, float)) else MetadataValue.text("n/a")


# ==============================================================================
# MODEL CARD
# ==============================================================================
@asset(
    deps=[approval_model],
    group_name="model_governance",
    description="Renders model_card.md (Jinja2) for the freshly trained approval model; committed next to the model in lakeFS.",
)
def model_card(context: AssetExecutionContext, model_registry: ModelRegistryResource) -> MaterializeResult:
    cfg = load_lifecycle_config()
    gov, retrain = cfg["governance"], cfg["monitoring"]["retraining"]
    summary = _load_summary()
    model = joblib.load(APPROVAL_ARTIFACT)

    holdout = pd.read_parquet(APPROVAL_HOLDOUT)
    X, y = holdout[summary["features"]], holdout["TARGET_accept"]
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)

    column = gov["fairness_column"]
    segments = segment_metrics(y, pred, proba, segment_series(holdout, column))
    fairness = fairness_report(segments, column, gov["fairness"]["min_disparate_impact"])
    drift = load_drift_status(DRIFT_JSON, retrain["drift_share_threshold"])

    registry = model_registry.get_registry()
    version = registry.next_version(MODEL_NAME)
    history = [v.to_dict() for v in registry.list_versions(MODEL_NAME)]
    lakefs = model_registry.lakefs
    card_ctx = build_model_card_context(
        model_name=MODEL_NAME,
        display_name="Venue Booking Approval Classifier",
        version=version,
        algorithm="RandomForestClassifier (scikit-learn)",
        params=summary["params"],
        target="TARGET_accept",
        feature_count=len(summary["features"]),
        metrics=summary["metrics"],
        segments=segments,
        segment_column=column,
        fairness=fairness,
        training_data={
            "data_commit": summary["lakefs_data_commit"] or "n/a",
            "uri": f"lakefs://{lakefs.repository}/{summary['lakefs_data_commit'] or lakefs.branch}/processed/features_ready.csv",
            "n_train": summary["n_train"], "n_test": summary["n_test"],
            "positive_rate": summary["positive_rate"],
            "split": "stratified 80/20, random_state=42",
        },
        drift=drift,
        retraining=retrain,
        comparison=gov["comparison"],
        lineage={"git_sha": summary["git_sha"], "aim_run_hash": summary["aim_run_hash"],
                 "dagster_run_id": summary["dagster_run_id"]},
        owner=gov["owner"],
        version_history=history,
    )
    markdown = render_model_card(card_ctx)
    with open(MODEL_CARD_PATH, "w") as f:
        f.write(markdown)
    with open(CARD_CONTEXT_PATH, "w") as f:
        json.dump({"version": version, "fairness": fairness, "segments": segments, "drift": drift}, f, indent=2, default=str)

    context.log.info(f"Rendered model card for {MODEL_NAME} {version} -> {MODEL_CARD_PATH}")
    return MaterializeResult(metadata={
        "version": MetadataValue.text(version),
        "model_card_path": MetadataValue.path(MODEL_CARD_PATH),
        "fairness_column": MetadataValue.text(column),
        "disparate_impact": _num(fairness["disparate_impact"], 3),
        "equal_opportunity_gap": _num(fairness["equal_opportunity_gap"], 3),
        "drift_status": MetadataValue.text(drift["status"]),
        "segments": MetadataValue.int(len(segments)),
        "preview": MetadataValue.md(markdown),
    })


# ==============================================================================
# CHALLENGER REGISTRATION
# ==============================================================================
@asset(
    deps=[model_card],
    group_name="model_registry",
    description="Commits model.pkl + metrics.json + model_card.md + data commit ref to lakeFS and tags it the challenger.",
)
def register_challenger(context: AssetExecutionContext, model_registry: ModelRegistryResource) -> MaterializeResult:
    summary = _load_summary()
    with open(MODEL_CARD_PATH) as f:
        card = f.read()
    registry = model_registry.get_registry()
    lakefs = model_registry.lakefs
    version = registry.register_model(
        MODEL_NAME,
        APPROVAL_ARTIFACT,
        metrics=summary["metrics"],
        model_card=card,
        data_commit=summary["lakefs_data_commit"],
        params=summary["params"],
        git_sha=summary["git_sha"],
        aim_run_hash=summary["aim_run_hash"],
        dagster_run_id=summary["dagster_run_id"],
        data_repository=lakefs.repository,
        data_branch=lakefs.branch,
        extra_metadata={"trigger_reason": summary.get("trigger_reason", "manual"), "features": summary["features"]},
    )
    context.log.info(f"Registered challenger {MODEL_NAME} {version.version} at lakeFS commit {version.commit_id[:12]}")
    return MaterializeResult(metadata={
        "challenger_commit": MetadataValue.text(version.commit_id),
        "version": MetadataValue.text(version.version),
        "model_uri": MetadataValue.text(version.uri),
        "data_commit": MetadataValue.text(version.data_commit),
        "size_kb": MetadataValue.float(round(version.size_bytes / 1024, 1)),
        "roc_auc": _num(version.metrics.get("roc_auc")),
    })


# ==============================================================================
# RISK CHECKLIST
# ==============================================================================
@asset(
    deps=[model_card, evidently_drift_report],
    group_name="model_governance",
    description="Pre-promotion risk checklist: data quality, bias (four-fifths rule, equal opportunity) and drift status.",
)
def risk_checklist(context: AssetExecutionContext) -> MaterializeResult:
    with open(CARD_CONTEXT_PATH) as f:
        card_ctx = json.load(f)
    summary = _load_summary()
    df = pd.read_csv("features_ready.csv")
    fair_cfg = load_lifecycle_config()["governance"]["fairness"]
    checklist = build_risk_checklist(df, fairness=card_ctx["fairness"], drift=card_ctx["drift"],
                                     required_columns=summary["features"] + ["TARGET_accept"],
                                     min_disparate_impact=fair_cfg["min_disparate_impact"],
                                     max_equal_opportunity_gap=fair_cfg["max_equal_opportunity_gap"])
    checklist.update({"model_name": MODEL_NAME, "version": card_ctx["version"], "dagster_run_id": context.run_id,
                      "evaluated_at": datetime.now(timezone.utc).isoformat()})
    os.makedirs(GOVERNANCE_DIR, exist_ok=True)
    with open(RISK_CHECKLIST_PATH, "w") as f:
        json.dump(checklist, f, indent=2, default=str)

    level = context.log.info if checklist["passed"] else context.log.warning
    level(f"Risk checklist {'PASSED' if checklist['passed'] else 'FAILED'}: {checklist['summary']}")
    return MaterializeResult(metadata={
        "passed": MetadataValue.bool(checklist["passed"]),
        "summary": MetadataValue.json(checklist["summary"]),
        "checklist": MetadataValue.md(checklist_markdown(checklist)),
    })


# ==============================================================================
# PROMOTION
# ==============================================================================
class PromotionConfig(Config):
    approver: str = PydanticField(default="automated-gate", description="Identity recorded in the lakeFS promotion commit")
    reason: str = PydanticField(default="passed beats_champion gate and risk checklist")


@asset(
    deps=[register_challenger, risk_checklist],
    group_name="model_registry",
    description="Promotes the challenger to champion (lakeFS tags champion / previous-champion). Runs only if beats_champion passes.",
)
def promote_model(context: AssetExecutionContext, config: PromotionConfig, model_registry: ModelRegistryResource) -> MaterializeResult:
    registry = model_registry.get_registry()
    challenger = registry.get_challenger(MODEL_NAME)
    if challenger is None:
        return MaterializeResult(metadata={"status": MetadataValue.text("NO_CHALLENGER")})

    def outcome(status: str, **extra) -> MaterializeResult:
        append_audit_event({"source": "dagster", "action": status.lower(), "model_name": MODEL_NAME,
                            "version": challenger.version, "lakefs_commit": challenger.commit_id,
                            "actor": config.approver, "reason": extra.pop("why", ""), "dagster_run_id": context.run_id})
        return MaterializeResult(metadata={"status": MetadataValue.text(status),
                                           "challenger_commit": MetadataValue.text(challenger.commit_id), **extra})

    # Defense in depth: the blocking check already gates this asset inside a run, but a
    # direct materialization must still see a passing comparison for *this* challenger.
    comparison = json.load(open(COMPARISON_LATEST)) if os.path.isfile(COMPARISON_LATEST) else {}
    if comparison.get("challenger_commit") != challenger.commit_id or not comparison.get("passed"):
        context.log.warning("No passing beats_champion result for the current challenger; not promoting.")
        return outcome("BLOCKED_BY_GATE", why="beats_champion has not passed for this challenger")

    risk = json.load(open(RISK_CHECKLIST_PATH)) if os.path.isfile(RISK_CHECKLIST_PATH) else {"passed": False}
    if not risk.get("passed"):
        failed = [i["check"] for i in risk.get("items", []) if i["status"] == "FAIL"]
        context.log.warning(f"Risk checklist failed ({failed}); not promoting.")
        return outcome("BLOCKED_BY_RISK_CHECKLIST", why=f"risk checklist failed: {failed}")

    if load_lifecycle_config()["governance"]["require_manual_approval"]:
        context.log.info("governance.require_manual_approval=true: waiting for manual_approval_job.")
        return outcome("PENDING_APPROVAL", why="manual approval required by governance policy")

    result = registry.promote(MODEL_NAME, challenger.commit_id, approver=config.approver, reason=config.reason,
                              extra_metadata={"approval_type": "automated", "gate": "beats_champion",
                                              "dagster_run_id": context.run_id})
    reload = notify_serving_reload()
    context.log.info(f"Promoted {MODEL_NAME} {challenger.version} to champion (serving reload: {reload['status']})")
    return MaterializeResult(metadata={
        "status": MetadataValue.text("PROMOTED"),
        "champion_commit": MetadataValue.text(result["champion"]),
        "champion_version": MetadataValue.text(result["champion_version"]),
        "previous_champion": MetadataValue.text(result["previous_champion"] or "none"),
        "promotion_commit": MetadataValue.text(result["event_commit"]),
        "approver": MetadataValue.text(config.approver),
        "serving_reload": MetadataValue.text(reload["status"]),
    })


# ==============================================================================
# AUDIT LOG
# ==============================================================================
@asset(
    deps=[promote_model],
    group_name="model_governance",
    description="Append-only audit log of registrations, promotions, rollbacks and approvals (synced from lakeFS history).",
)
def audit_log(context: AssetExecutionContext, model_registry: ModelRegistryResource) -> MaterializeResult:
    registry = model_registry.get_registry()
    new = 0
    for entry in reversed(registry.list_history(MODEL_NAME, limit=500)):
        if not append_audit_event(registry_event_to_audit(MODEL_NAME, entry)).get("duplicate"):
            new += 1
    events = read_audit_log(limit=25)
    rows = ["| Time | Action | Version | Actor | Reason |", "|---|---|---|---|---|"]
    rows += [f"| {e.get('timestamp', '')[:19]} | {e.get('action')} | {e.get('version', '')} | {e.get('actor', '')} | "
             f"{str(e.get('reason', ''))[:60]} |" for e in events]
    context.log.info(f"Audit log synced: {new} new events")
    return MaterializeResult(metadata={
        "new_events": MetadataValue.int(new),
        "total_events": MetadataValue.int(len(read_audit_log())),
        "recent_events": MetadataValue.md("\n".join(rows)),
    })


# ==============================================================================
# PRODUCTION MONITORING (scheduled)
# ==============================================================================
def _load_serving_model(task: str, registry):
    champion = registry.get_champion(task)
    if champion is not None:
        return registry.load_model(task, champion.commit_id), champion
    from app.registry import registry as kf_registry
    return joblib.load(kf_registry.get_metadata(task)["artifact_path"]), None


def commit_reports(store, branch: str, report_path: str, message: str, metadata: dict) -> dict:
    """
    Commit this task's reports. The monitoring assets run in parallel on one branch, so the other task's commit can
    already contain them; lakeFS then answers "no changes". Use that commit only if it really holds the report.
    """
    try:
        return store.commit(branch, message, metadata)
    except Exception as exc:
        if "no changes" not in str(exc).lower():
            raise
        head = store.log(branch, 1)[0]
        store.get_object(head["id"], report_path)          # raises if the report is not in that commit
        return head


def build_monitoring_asset(task: str):
    @asset(
        name=f"{task}_production_monitoring",
        group_name="model_monitoring",
        description=(f"Evidently DataDrift + target/prediction drift + "
                     f"{'Classification' if task == 'approval' else 'Regression'} preset on logged '{task}' "
                     "predictions vs. lakeFS reference data. Handles delayed labels."),
    )
    def _monitor(context: AssetExecutionContext, model_registry: ModelRegistryResource) -> MaterializeResult:
        cfg = load_lifecycle_config()["monitoring"]
        spec = task_specs()[task]
        registry = model_registry.get_registry()
        store = registry.store
        model, champion = _load_serving_model(task, registry)
        if getattr(model, "feature_names_in_", None) is not None:
            spec.features = list(model.feature_names_in_)

        ref = load_reference_from_lakefs(store, champion.data_commit if champion else "")
        ref_df = ref["df"]
        log_dir = os.getenv("PREDICTION_LOG_DIR", DEFAULT_LOG_DIR)
        since = datetime.now(timezone.utc) - timedelta(days=cfg["lookback_days"])
        current = join_delayed_labels(load_predictions(log_dir, task, since), load_labels(log_dir, task))

        out = run_monitoring(spec, ref_df, current, reference_predictions=model.predict(ref_df[spec.features]),
                             min_labelled_rows=cfg["min_labelled_rows"])
        r = out["result"]
        run_tag = context.run_id[:8]
        meta = {
            "status": MetadataValue.text(r.status),
            "drift_share": _num(r.drift_share),
            "drifted_columns": MetadataValue.int(r.drifted_columns) if r.drifted_columns is not None else MetadataValue.text("n/a"),
            "n_columns": MetadataValue.int(r.n_columns),
            "drifted_features": MetadataValue.json(r.drifted_features),
            "prediction_drift_score": _num(r.prediction_drift_score),
            "target_drift_score": _num(r.target_drift_score),
            "performance_status": MetadataValue.text(r.performance_status),
            "n_current": MetadataValue.int(r.n_current),
            "n_labelled": MetadataValue.int(r.n_labelled),
            "label_coverage": _num(r.label_coverage),
            "reference_source": MetadataValue.text(ref["source"]),
            "champion_commit": MetadataValue.text(champion.commit_id if champion else "local-artifact"),
        }
        if spec.kind == "classification":
            meta["current_accuracy"] = _num(r.current_accuracy)
            meta["current_f1"] = _num(r.current_f1)
        else:
            meta["current_mae"] = _num(r.current_mae, 2)
            meta["current_r2"] = _num(r.current_r2)

        if out["snapshots"]:
            # Evidently workspace snapshots
            try:
                ws = save_to_workspace(cfg["evidently_workspace"], f"rvce-{task}-production", out["snapshots"], run_tag)
                meta["evidently_project_id"] = MetadataValue.text(ws["project_id"])
            except Exception as e:
                context.log.warning(f"Evidently workspace notice: {e}")
            # HTML reports -> lakeFS
            branch = model_registry.monitoring_branch
            store.ensure_branch(branch, model_registry.lakefs.branch)
            day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            for name, snap in out["snapshots"].items():
                store.upload_object(branch, f"monitoring/{task}/{day}/{run_tag}/{name}_report.html", snapshot_html(snap))
            commit = commit_reports(store, branch, f"monitoring/{task}/{day}/{run_tag}/drift_report.html",
                                    f"monitoring {task} {day} run {run_tag}",
                                    {"task": task, "dagster_run_id": context.run_id,
                                     **{k: v for k, v in r.to_dict().items() if k != "drifted_features"}})
            meta["lakefs_report_uri"] = MetadataValue.text(store.uri(commit["id"], f"monitoring/{task}/{day}/{run_tag}/drift_report.html"))

        with AimRunLogger(name=f"monitoring_{task}", experiment="production_monitoring", logger=context.log) as aim_run:
            aim_run.set("monitoring", {"task": task, "dagster_run_id": context.run_id})
            aim_run.track_metrics({k: v for k, v in r.to_dict().items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
                                  context={"task": task})
            meta["aim_run_hash"] = MetadataValue.text(aim_run.hash)

        append_history(os.path.join(MONITORING_DIR, f"{task}_history.jsonl"),
                       {"timestamp": datetime.now(timezone.utc).isoformat(), "dagster_run_id": context.run_id, **r.to_dict()})
        context.log.info(f"[{task}] drift_share={r.drift_share} drifted={r.drifted_columns}/{r.n_columns} "
                         f"labelled={r.n_labelled}/{r.n_current} perf={r.performance_status}")
        return MaterializeResult(metadata=meta)

    return _monitor


approval_production_monitoring = build_monitoring_asset("approval")
attendance_production_monitoring = build_monitoring_asset("attendance")

lifecycle_assets = [
    model_card,
    register_challenger,
    risk_checklist,
    promote_model,
    audit_log,
    approval_production_monitoring,
    attendance_production_monitoring,
]
