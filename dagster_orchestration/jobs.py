"""
================================================================================
Dagster lifecycle jobs
================================================================================
optuna_sweep_job          Optuna hyper-parameter sweep for the approval model; every
                          trial is its own Aim run. Best params feed approval_model.
manual_approval_job       Human approval: promotes a registered version to champion,
                          approver + reason written to lakeFS commit metadata.
rollback_job              Restores previous-champion (approver + reason recorded).
approval_retraining_job   approval_model -> model_card -> register_challenger
                          -> [beats_champion] -> promote_model -> audit_log.
                          Launched by retraining_trigger_sensor.
production_monitoring_job Scheduled Evidently monitoring assets.
================================================================================
"""

import json
import os

import numpy as np
import pandas as pd
from dagster import AssetSelection, Config, OpExecutionContext, define_asset_job, job, op
from pydantic import Field as PydanticField
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score

from dagster_orchestration.assets import APPROVAL_DEFAULT_PARAMS, OPTUNA_BEST_PARAMS, _approval_feature_columns, approval_model
from dagster_orchestration.lifecycle_assets import (
    approval_production_monitoring,
    attendance_production_monitoring,
    audit_log,
    model_card,
    promote_model,
    register_challenger,
    risk_checklist,
)
from dagster_orchestration.resources import ModelRegistryResource
from mlops_lifecycle.governance import append_audit_event, notify_serving_reload
from mlops_lifecycle.registry import RegistryError
from mlops_lifecycle.tracking import AimRunLogger, get_git_sha


# ==============================================================================
# OPTUNA SWEEP
# ==============================================================================
class OptunaSweepConfig(Config):
    n_trials: int = PydanticField(default=25, ge=1)
    cv_folds: int = PydanticField(default=3, ge=2)
    seed: int = 42
    aim_experiment: str = "optuna_approval_sweep"


def suggest_params(trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=25),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "class_weight": trial.suggest_categorical("class_weight", ["balanced", None]),
    }


def run_optuna_sweep(X: pd.DataFrame, y: pd.Series, n_trials: int, cv_folds: int = 3, seed: int = 42,
                     aim_experiment: str = "optuna_approval_sweep", log=None, run_factory=None) -> dict:
    """Tune on the *training* split only (CV), so the held-out set used by beats_champion stays untouched."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    git_sha = get_git_sha()
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    folds = list(skf.split(X, y))
    trial_hashes = []

    def objective(trial):
        params = suggest_params(trial)
        with AimRunLogger(name=f"optuna_trial_{trial.number:03d}", experiment=aim_experiment,
                          logger=log, run_factory=run_factory) as aim_run:
            aim_run.log_params({**params, "trial": trial.number, "cv_folds": cv_folds})
            aim_run.set("lineage", {"git_sha": git_sha, "study": aim_experiment})
            scores = []
            for step, (tr, va) in enumerate(folds):
                model = RandomForestClassifier(**params, random_state=seed, n_jobs=-1)
                model.fit(X.iloc[tr], y.iloc[tr])
                score = roc_auc_score(y.iloc[va], model.predict_proba(X.iloc[va])[:, 1])
                scores.append(score)
                aim_run.track(score, name="cv_roc_auc", step=step, context={"subset": "val"})
                trial.report(float(np.mean(scores)), step)
                if trial.should_prune():
                    aim_run.set("status", "pruned")
                    raise optuna.TrialPruned()
            mean = float(np.mean(scores))
            aim_run.track(mean, name="cv_roc_auc_mean")
            aim_run.track(float(np.std(scores)), name="cv_roc_auc_std")
            aim_run.set("status", "complete")
            trial.set_user_attr("aim_run_hash", aim_run.hash)
            trial_hashes.append(aim_run.hash)
        return mean

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_warmup_steps=1), study_name=aim_experiment)
    study.optimize(objective, n_trials=n_trials)
    best = study.best_trial
    return {
        "best_params": best.params,
        "best_cv_roc_auc": best.value,
        "best_trial": best.number,
        "best_aim_run_hash": best.user_attrs.get("aim_run_hash", ""),
        "n_trials": len(study.trials),
        "n_pruned": sum(t.state.name == "PRUNED" for t in study.trials),
        "aim_run_hashes": trial_hashes,
        "git_sha": git_sha,
    }


@op(description="Optuna TPE sweep over RandomForest hyper-parameters; each trial logged to Aim.")
def optuna_sweep(context: OpExecutionContext, config: OptunaSweepConfig) -> dict:
    df = pd.read_csv("features_ready.csv")
    cols = _approval_feature_columns(df)
    # same split as approval_model: tune only on the training part
    X_tr, _, y_tr, _ = train_test_split(df[cols], df["TARGET_accept"], test_size=0.20, random_state=42,
                                        stratify=df["TARGET_accept"])
    result = run_optuna_sweep(X_tr.reset_index(drop=True), y_tr.reset_index(drop=True), config.n_trials,
                              config.cv_folds, config.seed, config.aim_experiment, log=context.log)
    result["best_params"] = {**{k: v for k, v in APPROVAL_DEFAULT_PARAMS.items() if k == "random_state"},
                             **result["best_params"]}
    with open(OPTUNA_BEST_PARAMS, "w") as f:
        json.dump(result, f, indent=2, default=str)
    context.log.info(f"Best CV ROC-AUC {result['best_cv_roc_auc']:.4f} (trial {result['best_trial']}): {result['best_params']}")
    context.add_output_metadata({"best_cv_roc_auc": round(result["best_cv_roc_auc"], 4),
                                 "best_params": result["best_params"], "n_trials": result["n_trials"],
                                 "n_pruned": result["n_pruned"], "best_aim_run_hash": result["best_aim_run_hash"],
                                 "params_file": OPTUNA_BEST_PARAMS})
    return result


@job(description="Optuna hyper-parameter sweep for the approval classifier with per-trial Aim runs.")
def optuna_sweep_job():
    optuna_sweep()


# ==============================================================================
# GOVERNANCE: MANUAL APPROVAL & ROLLBACK
# ==============================================================================
class ManualApprovalConfig(Config):
    approver: str = PydanticField(description="Who approves (recorded in lakeFS commit metadata)")
    reason: str = PydanticField(description="Why this version is approved")
    model_name: str = "approval"
    commit_id: str = PydanticField(default="", description="Version commit to promote; empty = current challenger")


class RollbackConfig(Config):
    approver: str = PydanticField(description="Who authorises the rollback")
    reason: str = PydanticField(description="Why the champion is rolled back")
    model_name: str = "approval"


def _audit(action: str, model_name: str, result: dict, config, run_id: str) -> None:
    append_audit_event({"source": "dagster", "action": action, "model_name": model_name,
                        "version": result.get("champion_version", ""), "lakefs_commit": result.get("event_commit", ""),
                        "actor": config.approver, "reason": config.reason, "dagster_run_id": run_id,
                        "details": {k: v for k, v in result.items() if k not in ("approver", "reason")}})


@op(description="Promote a registered model version after human approval.")
def approve_and_promote(context: OpExecutionContext, config: ManualApprovalConfig, model_registry: ModelRegistryResource) -> dict:
    registry = model_registry.get_registry()
    try:
        result = registry.promote(config.model_name, config.commit_id or None, approver=config.approver,
                                  reason=config.reason, extra_metadata={"approval_type": "manual",
                                                                        "dagster_run_id": context.run_id})
    except RegistryError as e:
        raise Exception(f"Manual approval failed: {e}") from e
    _audit("manual_approval", config.model_name, result, config, context.run_id)
    result["serving_reload"] = notify_serving_reload()["status"]
    context.log.info(f"{config.approver} approved {config.model_name} {result['champion_version']}: {config.reason}")
    context.add_output_metadata({k: str(v) for k, v in result.items()})
    return result


@op(description="Roll the champion back to previous-champion.")
def rollback_champion(context: OpExecutionContext, config: RollbackConfig, model_registry: ModelRegistryResource) -> dict:
    registry = model_registry.get_registry()
    try:
        result = registry.rollback(config.model_name, approver=config.approver, reason=config.reason)
    except RegistryError as e:
        raise Exception(f"Rollback failed: {e}") from e
    _audit("rollback", config.model_name, result, config, context.run_id)
    result["serving_reload"] = notify_serving_reload()["status"]
    context.log.info(f"Rolled back {config.model_name} to {result['champion_version']} ({config.reason})")
    context.add_output_metadata({k: str(v) for k, v in result.items()})
    return result


@job(description="Manual approval gate: approver + reason stored in the lakeFS promotion commit.")
def manual_approval_job():
    approve_and_promote()


@job(description="Rollback champion -> previous-champion (approver + reason stored in lakeFS).")
def rollback_job():
    rollback_champion()


# ==============================================================================
# ASSET JOBS
# ==============================================================================
retraining_selection = AssetSelection.assets(approval_model, model_card, register_challenger, risk_checklist,
                                             promote_model, audit_log)

approval_retraining_job = define_asset_job(
    name="approval_retraining_job",
    selection=retraining_selection,
    description="Retrain approval model, then run the champion/challenger gate (beats_champion) and governance automatically.",
)

production_monitoring_job = define_asset_job(
    name="production_monitoring_job",
    selection=AssetSelection.assets(approval_production_monitoring, attendance_production_monitoring),
    description="Evidently drift & performance monitoring on production prediction logs.",
)
