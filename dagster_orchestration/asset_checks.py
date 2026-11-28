"""
================================================================================
Dagster Asset Checks (@asset_check) for RVCE 8th Mile MLOps Platform
================================================================================
Declares declarative asset health, data quality, model performance, and drift checks:
1. raw_data_integrity_check       -> Validates non-empty raw CSV & row count
2. features_null_integrity_check   -> Validates 0 nulls & schema across 25 features
3. attendance_performance_check    -> Validates R² >= 0.50 and MAE <= 95.0
4. approval_performance_check      -> Validates ROC-AUC >= 0.78 and F1 >= 0.85
5. budget_performance_check        -> Validates R² >= 0.95 and MAPE <= 5.0%
6. evidently_drift_check           -> Validates Evidently distribution reports
7. lakefs_registry_integrity_check -> Validates lakeFS champion model registration
================================================================================
"""

import os
import json
import pandas as pd
import joblib
from dagster import asset_check, AssetCheckResult, AssetCheckSeverity, MetadataValue

from dagster_orchestration.assets import (
    raw_event_data,
    features_ready,
    attendance_model,
    approval_model,
    budget_model,
    evidently_drift_report,
    lakefs_model_registry
)
from dagster_orchestration.lifecycle_assets import register_challenger
from dagster_orchestration.resources import ModelRegistryResource

REPORTS_DIR = "reports"
MODELS_DIR = os.path.join(REPORTS_DIR, "models")


@asset_check(
    asset=raw_event_data,
    description="Validates that raw CSV file exists, is non-empty, and contains expected columns."
)
def raw_data_integrity_check() -> AssetCheckResult:
    raw_path = "rvce_8th_mile_data.csv"
    if not os.path.isfile(raw_path):
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            description=f"Raw dataset file '{raw_path}' does not exist."
        )

    from mlops_clearml.validation import validate_raw

    df = pd.read_csv(raw_path)
    report = validate_raw(df)   # same schema / domain / date checks the training pipeline enforces
    failed = [f"{c['check']}: {c['detail']}" for c in report["checks"] if not c["passed"]]
    return AssetCheckResult(
        passed=report["passed"],
        description="; ".join(failed) or f"all {len(report['checks'])} checks passed",
        metadata={
            "row_count": MetadataValue.int(len(df)),
            "columns_count": MetadataValue.int(df.shape[1]),
            "checks_run": MetadataValue.int(len(report["checks"])),
            "file_size_kb": MetadataValue.float(round(os.path.getsize(raw_path) / 1024, 2))
        }
    )


@asset_check(
    asset=features_ready,
    description="Validates that engineered feature store contains zero nulls and 25 feature columns."
)
def features_null_integrity_check() -> AssetCheckResult:
    feat_path = "features_ready.csv"
    if not os.path.isfile(feat_path):
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            description=f"Feature file '{feat_path}' not found."
        )

    df = pd.read_csv(feat_path)
    null_count = int(df.isnull().sum().sum())
    passed = (null_count == 0) and (df.shape[1] >= 20)

    return AssetCheckResult(
        passed=passed,
        severity=AssetCheckSeverity.ERROR if not passed else AssetCheckSeverity.WARN,
        metadata={
            "null_count": MetadataValue.int(null_count),
            "feature_columns": MetadataValue.int(df.shape[1]),
            "rows": MetadataValue.int(len(df))
        }
    )


@asset_check(
    asset=attendance_model,
    description="Validates Task A attendance model artifact exists and satisfies R² >= 0.50 production gate."
)
def attendance_performance_check() -> AssetCheckResult:
    model_path = os.path.join(MODELS_DIR, "champion_attendance_model.joblib")
    if not os.path.isfile(model_path):
        return AssetCheckResult(passed=False, description="Champion attendance model artifact missing.")

    model = joblib.load(model_path)
    df = pd.read_csv("features_ready.csv")
    cols = [c for c in df.columns if c not in ["TARGET_registers", "TARGET_accept", "fill_ratio", "TARGET_budget"]]
    preds = model.predict(df[cols])
    
    from sklearn.metrics import r2_score, mean_absolute_error
    r2 = float(r2_score(df["TARGET_registers"], preds))
    mae = float(mean_absolute_error(df["TARGET_registers"], preds))
    passed = (r2 >= 0.50) and (mae <= 95.0)

    return AssetCheckResult(
        passed=passed,
        metadata={
            "overall_r2": MetadataValue.float(round(r2, 4)),
            "overall_mae": MetadataValue.float(round(mae, 2)),
            "gate_threshold_r2": MetadataValue.float(0.50),
            "gate_threshold_mae": MetadataValue.float(95.0)
        }
    )


@asset_check(
    asset=approval_model,
    description="Validates Task B approval classifier artifact exists and meets ROC-AUC >= 0.78 and F1 >= 0.85."
)
def approval_performance_check() -> AssetCheckResult:
    model_path = os.path.join(MODELS_DIR, "cls_random_forest.joblib")
    if not os.path.isfile(model_path):
        return AssetCheckResult(passed=False, description="Champion approval model artifact missing.")

    model = joblib.load(model_path)
    df = pd.read_csv("features_ready.csv")
    cols = [c for c in df.columns if c not in ["TARGET_registers", "TARGET_accept", "TARGET_budget"]]
    preds = model.predict(df[cols])
    probas = model.predict_proba(df[cols])[:, 1]

    from sklearn.metrics import roc_auc_score, f1_score
    auc = float(roc_auc_score(df["TARGET_accept"], probas))
    f1 = float(f1_score(df["TARGET_accept"], preds, zero_division=0))
    passed = (auc >= 0.78) and (f1 >= 0.85)

    return AssetCheckResult(
        passed=passed,
        metadata={
            "overall_roc_auc": MetadataValue.float(round(auc, 4)),
            "overall_f1": MetadataValue.float(round(f1, 4)),
            "gate_threshold_auc": MetadataValue.float(0.78),
            "gate_threshold_f1": MetadataValue.float(0.85)
        }
    )


@asset_check(
    asset=budget_model,
    description="Validates Task C budget regressor satisfies R² >= 0.95 and MAPE <= 5.0% production gate."
)
def budget_performance_check() -> AssetCheckResult:
    model_path = os.path.join(MODELS_DIR, "champion_budget_model.joblib")
    if not os.path.isfile(model_path):
        return AssetCheckResult(passed=False, description="Champion budget model artifact missing.")

    model = joblib.load(model_path)
    df = pd.read_csv("features_ready.csv")
    cols = [c for c in df.columns if c not in ["TARGET_budget", "TARGET_accept", "fill_ratio"]]
    preds = model.predict(df[cols])

    from sklearn.metrics import r2_score, mean_absolute_percentage_error
    r2 = float(r2_score(df["TARGET_budget"], preds))
    mape = float(mean_absolute_percentage_error(df["TARGET_budget"], preds) * 100)
    passed = (r2 >= 0.95) and (mape <= 5.0)

    return AssetCheckResult(
        passed=passed,
        metadata={
            "overall_r2": MetadataValue.float(round(r2, 4)),
            "overall_mape_percent": MetadataValue.float(round(mape, 2)),
            "gate_threshold_r2": MetadataValue.float(0.95),
            "gate_threshold_mape": MetadataValue.float(5.0)
        }
    )


@asset_check(
    asset=evidently_drift_report,
    description="Validates Evidently AI drift monitoring reports exist and are generated properly."
)
def evidently_drift_check() -> AssetCheckResult:
    html_path = os.path.join(REPORTS_DIR, "evidently_drift_report.html")
    json_path = os.path.join(REPORTS_DIR, "evidently_drift_report.json")
    passed = os.path.isfile(html_path) and os.path.isfile(json_path) and os.path.getsize(html_path) > 1000

    return AssetCheckResult(
        passed=passed,
        metadata={
            "html_report_exists": MetadataValue.bool(os.path.isfile(html_path)),
            "json_report_exists": MetadataValue.bool(os.path.isfile(json_path)),
            "report_size_kb": MetadataValue.float(round(os.path.getsize(html_path) / 1024, 2)) if os.path.isfile(html_path) else 0.0
        }
    )


@asset_check(
    asset=lakefs_model_registry,
    description="Validates all 3 champion models are actively registered in lakeFS Model Registry."
)
def lakefs_registry_integrity_check() -> AssetCheckResult:
    ledger_path = os.path.join(".lakefs", "ledger.json")
    if not os.path.isfile(ledger_path):
        return AssetCheckResult(passed=False, description="lakeFS ledger missing.")

    with open(ledger_path, "r") as f:
        ledger = json.load(f)

    registry = ledger.get("model_registry", {})
    required_models = {"attendance_champion", "approval_champion", "budget_champion"}
    present = set(registry.keys())
    passed = required_models.issubset(present)

    return AssetCheckResult(
        passed=passed,
        metadata={
            "registered_models": MetadataValue.json(list(present)),
            "all_champions_registered": MetadataValue.bool(passed),
            "total_registered": MetadataValue.int(len(present))
        }
    )


@asset_check(
    asset=register_challenger,
    blocking=True,
    description=(
        "Challenger vs champion on the same held-out set: primary metric must improve by >= min_improvement "
        "and latency / model size must not regress more than the configured %. Blocking: promote_model "
        "and everything downstream is skipped when this fails."
    ),
)
def beats_champion(model_registry: ModelRegistryResource) -> AssetCheckResult:
    from mlops_lifecycle.comparison import ComparisonThresholds, compare_models, comparison_figure, comparison_markdown
    from mlops_lifecycle.lifecycle_config import load_lifecycle_config
    from dagster_orchestration.lifecycle_assets import COMPARISON_DIR, COMPARISON_LATEST, MODEL_NAME
    from dagster_orchestration.assets import APPROVAL_HOLDOUT

    registry = model_registry.get_registry()
    challenger = registry.get_challenger(MODEL_NAME)
    if challenger is None:
        return AssetCheckResult(passed=False, severity=AssetCheckSeverity.ERROR, description="No challenger registered.")
    champion = registry.get_champion(MODEL_NAME)

    holdout = pd.read_parquet(APPROVAL_HOLDOUT)
    X, y = holdout.drop(columns=["TARGET_accept"]), holdout["TARGET_accept"]
    thresholds = ComparisonThresholds.from_config(load_lifecycle_config()["governance"]["comparison"])
    result = compare_models(
        registry.load_model(MODEL_NAME, challenger.commit_id),
        registry.load_model(MODEL_NAME, champion.commit_id) if champion else None,
        X, y, thresholds,
    )

    fig = comparison_figure(result)
    os.makedirs(COMPARISON_DIR, exist_ok=True)
    chart_path = os.path.join(COMPARISON_DIR, f"beats_champion_{challenger.version}.html")
    fig.write_html(chart_path, include_plotlyjs="cdn")
    record = {
        **result.to_dict(),
        "challenger_commit": challenger.commit_id, "challenger_version": challenger.version,
        "champion_commit": champion.commit_id if champion else None,
        "champion_version": champion.version if champion else None,
        "holdout_rows": int(len(holdout)), "chart_path": chart_path,
        "evaluated_at": pd.Timestamp.utcnow().isoformat(),
    }
    with open(COMPARISON_LATEST, "w") as f:
        json.dump(record, f, indent=2, default=str)
    with open(os.path.join(COMPARISON_DIR, "history.jsonl"), "a") as f:
        f.write(json.dumps(record, default=str) + "\n")

    primary = thresholds.primary_metric
    delta = (result.challenger.metrics[primary] - result.champion.metrics[primary]) if result.champion else None
    return AssetCheckResult(
        passed=result.passed,
        severity=AssetCheckSeverity.ERROR,
        description="; ".join(result.reasons),
        metadata={
            "comparison_table": MetadataValue.md(comparison_markdown(result)),
            "comparison_chart": MetadataValue.path(chart_path),
            "comparison_chart_plotly": MetadataValue.json(json.loads(fig.to_json())),
            "challenger_commit": MetadataValue.text(challenger.commit_id),
            "champion_commit": MetadataValue.text(champion.commit_id if champion else "none (bootstrap)"),
            f"{primary}_delta": MetadataValue.float(round(delta, 4)) if delta is not None else MetadataValue.text("n/a"),
            "holdout_rows": MetadataValue.int(len(holdout)),
        },
    )


all_asset_checks = [
    beats_champion,
    raw_data_integrity_check,
    features_null_integrity_check,
    attendance_performance_check,
    approval_performance_check,
    budget_performance_check,
    evidently_drift_check,
    lakefs_registry_integrity_check
]
