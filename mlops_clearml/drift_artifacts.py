"""
Uploads Data Drift, Model Drift, Evidently, and comparison dataset artifacts
into ClearML (project: "RVCE Event Intelligence").

Usage:
  python -m mlops_clearml.drift_artifacts
  python -m mlops_clearml.drift_artifacts --offline
"""

import argparse
import os
from typing import Dict

from mlops_clearml.config import PROJECT_ROOT, load_config


def collect_artifacts() -> Dict[str, str]:
    candidates = {
        "data_drift_image": os.path.join(PROJECT_ROOT, "all_images", "data_drift.png"),
        "model_drift_image": os.path.join(PROJECT_ROOT, "all_images", "model_drift.png"),
        "evidently_drift_html": os.path.join(PROJECT_ROOT, "reports", "evidently_drift_report.html"),
        "evidently_drift_json": os.path.join(PROJECT_ROOT, "reports", "evidently_drift_report.json"),
        "other_semester_dataset": os.path.join(PROJECT_ROOT, "other_semester_event_data.csv"),
        "champion_metrics": os.path.join(PROJECT_ROOT, "reports", "champion_metrics.json"),
    }
    return {k: v for k, v in candidates.items() if os.path.isfile(v)}


def upload_to_clearml(offline: bool = False) -> Dict[str, str]:
    cfg = load_config()
    project = cfg["clearml"]["project"]
    artifacts = collect_artifacts()

    if not artifacts:
        from generate_drift_images import main as generate_drift_main
        generate_drift_main()
        artifacts = collect_artifacts()

    from clearml import Task
    if offline:
        Task.set_offline(True)

    task = Task.init(
        project_name=project,
        task_name="drift-artifacts-upload",
        task_type=Task.TaskTypes.monitor,
        reuse_last_task_id=False,
    )
    task.add_tags(["data-drift", "model-drift", "artifacts"])
    logger = task.get_logger()

    for name, path in artifacts.items():
        task.upload_artifact(name=name, artifact_object=path)
        if path.endswith(".png"):
            logger.report_image(
                title="Drift Visual Artifacts",
                series=name,
                iteration=0,
                local_path=path,
            )

    task.flush(wait_for_uploads=True)
    task_id = task.id
    task.close()
    return {"task_id": task_id, "project": project, "uploaded_count": str(len(artifacts))}


def main():
    parser = argparse.ArgumentParser(description="Upload drift artifacts to ClearML")
    parser.add_argument("--offline", action="store_true", help="Run ClearML in offline mode")
    args = parser.parse_args()
    try:
        res = upload_to_clearml(offline=args.offline)
        print("ClearML artifact upload succeeded:", res)
    except Exception as exc:
        print(f"Live ClearML upload unavailable ({exc}); retrying in offline mode...")
        res = upload_to_clearml(offline=True)
        print("ClearML offline artifact upload succeeded:", res)


if __name__ == "__main__":
    main()
