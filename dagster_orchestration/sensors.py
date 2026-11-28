"""
================================================================================
Dagster Sensors (@sensor) for RVCE 8th Mile MLOps Platform
================================================================================
Monitors incoming campus event booking data files and triggers automated
Dagster materialization when new records or file updates are detected.
================================================================================
"""

import os
import time
from typing import Optional

from dagster import AssetKey, sensor, SensorEvaluationContext, RunRequest, SkipReason

from dagster_orchestration.resources import ModelRegistryResource
from mlops_lifecycle.triggers import RetrainingThresholds, TriggerState, evaluate_retraining


def make_raw_data_update_sensor(job):
    """
    Factory creating a file-watcher sensor on raw dataset changes.
    """
    @sensor(
        name="raw_data_update_sensor",
        job=job,
        minimum_interval_seconds=30,
        description="Watches rvce_8th_mile_data.csv for modifications and triggers automated retraining & lakeFS commits."
    )
    def raw_data_update_sensor(context: SensorEvaluationContext):
        data_path = "rvce_8th_mile_data.csv"
        if not os.path.isfile(data_path):
            yield SkipReason(f"Dataset file '{data_path}' does not exist.")
            return

        last_mtime = float(context.cursor) if context.cursor else 0.0
        current_mtime = os.path.getmtime(data_path)

        if current_mtime > last_mtime:
            context.update_cursor(str(current_mtime))
            yield RunRequest(
                run_key=f"data_update_{int(current_mtime)}",
                tags={"trigger": "data_file_sensor", "dataset": data_path}
            )
        else:
            yield SkipReason(f"No changes detected in '{data_path}' since last check.")

    return raw_data_update_sensor


MONITORING_ASSET_KEY = AssetKey("approval_production_monitoring")
RAW_DATA_PATH = "rvce_8th_mile_data.csv"


def count_raw_rows(path: str = RAW_DATA_PATH) -> Optional[int]:
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return max(0, sum(1 for _ in f) - 1)  # minus header


def _metadata_number(metadata: dict, key: str) -> Optional[float]:
    value = metadata.get(key)
    raw = getattr(value, "value", value)
    return float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else None


def latest_monitoring_evidence(instance) -> dict:
    """drift_share / current_accuracy from the latest approval_production_monitoring materialization."""
    records = instance.fetch_materializations(MONITORING_ASSET_KEY, limit=1).records
    if not records or records[0].asset_materialization is None:
        return {"event_id": None, "drift_share": None, "current_accuracy": None}
    record = records[0]
    md = record.asset_materialization.metadata
    return {
        "event_id": record.storage_id,
        "drift_share": _metadata_number(md, "drift_share"),
        "current_accuracy": _metadata_number(md, "current_accuracy"),
    }


def make_retraining_trigger_sensor(job, model_name: str = "approval", row_counter=count_raw_rows):
    """
    Triggers ``job`` (approval_retraining_job, which ends in the beats_champion
    gate) when drift_share > threshold OR accuracy drops > threshold OR enough
    new raw rows arrive, with cooldown + run_key dedupe (see mlops_lifecycle.triggers).
    """
    @sensor(
        name="retraining_trigger_sensor",
        job=job,
        minimum_interval_seconds=300,
        description="Retrains on drift / accuracy degradation / new data, with cooldown and run_key dedupe; "
                    "the champion/challenger gate runs automatically in the triggered job.",
    )
    def retraining_trigger_sensor(context: SensorEvaluationContext, model_registry: ModelRegistryResource):
        thresholds = RetrainingThresholds.from_config()
        state = TriggerState.from_json(context.cursor)
        evidence = latest_monitoring_evidence(context.instance)

        champion_accuracy = None
        try:
            champion = model_registry.get_registry().get_champion(model_name)
            champion_accuracy = (champion.metrics or {}).get("accuracy") if champion else None
        except Exception as e:
            context.log.warning(f"Champion lookup failed: {e}")

        decision = evaluate_retraining(
            state, time.time(), thresholds,
            drift_share=evidence["drift_share"],
            current_accuracy=evidence["current_accuracy"],
            champion_accuracy=champion_accuracy,
            monitoring_event_id=evidence["event_id"],
            current_rows=row_counter(),
        )
        context.update_cursor(decision.new_state.to_json())
        if not decision.should_trigger:
            yield SkipReason(decision.skip_reason)
            return
        context.log.info(f"Retraining triggered: {decision.reasons} {decision.details}")
        yield RunRequest(run_key=decision.run_key, run_config=decision.run_config("approval_model"), tags=decision.tags)

    return retraining_trigger_sensor
