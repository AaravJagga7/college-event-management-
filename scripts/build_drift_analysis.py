#!/usr/bin/env python
"""Compute every drift result, save it for the dashboard and publish the reports to the Evidently workspace."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mlops_lifecycle import drift_analysis as drift  # noqa: E402
from mlops_lifecycle import drift_teachers as teachers  # noqa: E402
from mlops_lifecycle import evidently_datasets  # noqa: E402
from mlops_lifecycle.lifecycle_config import load_lifecycle_config  # noqa: E402


def main() -> None:
    os.chdir(ROOT)
    features, years = drift.load_data()
    models = drift.load_models()
    summary = drift.summarise(features, years, models)
    published = drift.publish(load_lifecycle_config()["monitoring"]["evidently_workspace"], features, years, models)
    summary["evidently"] = published
    workspace = load_lifecycle_config()["monitoring"]["evidently_workspace"]
    datasets = {}
    if all(os.path.isfile(os.path.join(teachers.MODELS_DIR, f)) for f in ("faculty_ranker.joblib", "event_router.joblib")):
        datasets = {"teacher-duty": teachers.teacher_duty_data(), "event-router": teachers.router_data()}
        summary["teacher_models"] = teachers.summarise(datasets["teacher-duty"], datasets["event-router"])
        print(f"{teachers.publish(workspace, datasets)} Evidently reports for the two teacher models")
    else:
        print("Teacher models are not trained yet (materialize them in Dagster); skipped.")
    print("Charts added to monitoring projects:", teachers.add_monitoring_panels(workspace) or "none needed")
    print("Datasets added:", evidently_datasets.publish(workspace, datasets) or "none needed")
    os.makedirs(os.path.dirname(drift.SUMMARY_PATH), exist_ok=True)
    with open(drift.SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"{published['runs']} Evidently reports in project {drift.PROJECT}; dashboard summary: {drift.SUMMARY_PATH}")


if __name__ == "__main__":
    main()
