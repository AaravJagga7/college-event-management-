"""
================================================================================
Dagster Definitions: RVCE 8th Mile MLOps Platform
================================================================================
Binds Software-Defined Assets, LakeFS resource, and pipeline orchestration jobs.
================================================================================
"""

from dagster import (
    Definitions,
    define_asset_job,
    AssetSelection,
    ScheduleDefinition
)

from dagster_orchestration.resources import LakeFSResource, ModelRegistryResource
from dagster_orchestration.assets import (
    raw_event_data,
    features_ready,
    attendance_model,
    approval_model,
    budget_model,
    model_quality_gate,
    evidently_drift_report,
    drift_visualization_artifacts,
    lakefs_model_registry,
    kubeflow_model_registry,
    lakefs_pipeline_commit
)
from dagster_orchestration.lifecycle_assets import lifecycle_assets
from dagster_orchestration.asset_checks import all_asset_checks
from dagster_orchestration.faculty_assets import faculty_assets, faculty_checks
from release_pipeline.job import approve_release_job, release_pipeline_job, rollback_release_job
from dagster_orchestration.sensors import make_raw_data_update_sensor, make_retraining_trigger_sensor
from dagster_orchestration.jobs import (
    approval_retraining_job,
    manual_approval_job,
    optuna_sweep_job,
    production_monitoring_job,
    rollback_job,
)

# Define asset list
all_mlops_assets = [
    raw_event_data,
    features_ready,
    attendance_model,
    approval_model,
    budget_model,
    model_quality_gate,
    evidently_drift_report,
    drift_visualization_artifacts,
    lakefs_model_registry,
    kubeflow_model_registry,
    lakefs_pipeline_commit
]

# Pipeline Job executing the full data-to-model-to-registry-to-lakefs lifecycle
rvce_mlops_job = define_asset_job(
    name="rvce_event_intelligence_dagster_pipeline",
    selection=AssetSelection.all(),
    description="End-to-end Dagster orchestration with lakeFS data lake & model registry, Aim experiments, and Evidently monitoring."
)

# File sensor detecting changes in raw data
raw_data_sensor = make_raw_data_update_sensor(rvce_mlops_job)

# Drift / degradation / new-data retraining trigger -> retraining job (ends in beats_champion gate)
retraining_sensor = make_retraining_trigger_sensor(approval_retraining_job)

# Daily Schedule Definition (matches festival daily operational cycle)
daily_mlops_schedule = ScheduleDefinition(
    job=rvce_mlops_job,
    cron_schedule="0 2 * * *",  # Daily at 02:00 UTC
    execution_timezone="UTC"
)

# Production monitoring every 6 hours
monitoring_schedule = ScheduleDefinition(
    name="production_monitoring_schedule",
    job=production_monitoring_job,
    cron_schedule="0 */6 * * *",
    execution_timezone="UTC"
)

lakefs_resource = LakeFSResource()

# Export Dagster Definitions object (standard entrypoint for dagster-webserver and dagster CLI)
defs = Definitions(
    assets=all_mlops_assets + lifecycle_assets + faculty_assets,
    asset_checks=all_asset_checks + faculty_checks,
    jobs=[rvce_mlops_job, approval_retraining_job, production_monitoring_job,
          optuna_sweep_job, manual_approval_job, rollback_job,
          release_pipeline_job, approve_release_job, rollback_release_job],
    schedules=[daily_mlops_schedule, monitoring_schedule],
    sensors=[raw_data_sensor, retraining_sensor],
    resources={
        "lakefs": lakefs_resource,
        "model_registry": ModelRegistryResource(lakefs=lakefs_resource),
    }
)
