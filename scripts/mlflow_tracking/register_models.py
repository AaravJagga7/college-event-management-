#!/usr/bin/env python
"""
List the project's models in the MLflow Model Registry (the top "Models" tab), one entry per task.

Registering is cataloguing, not promotion: the alias says whether a version is the one the app serves or only a
candidate. No "champion" alias is set and nothing the app serves changes. Safe to run again.
"""
import os

EXPERIMENT = "rvce-event-models"
NAMES = {"approval": "rvce-event-booking-approval", "attendance": "rvce-event-attendance", "budget": "rvce-event-budget",
         "teacher_duty": "rvce-event-teacher-duty", "event_router": "rvce-event-router"}
ABOUT = {"approval": "Will a venue booking request be accepted? Fails the fairness limit; no recorded approval.",
         "attendance": "Expected registrations for an event. The served version is weak on the current data.",
         "budget": "Budget estimate in rupees. Trained on synthetic budgets.",
         "teacher_duty": "Ranks a department's teachers for event duty (demonstration, synthetic history).",
         "event_router": "Chooses the organising department from an event's title (demonstration, synthetic events)."}
HEADLINE = ("roc_auc", "accuracy", "mae", "r2", "top1", "macro_f1")


def register_run(mlflow, client, experiment_id: str, run) -> str:
    task = run.data.tags.get("task")
    logged = mlflow.search_logged_models(experiment_ids=[experiment_id], filter_string=f"source_run_id='{run.info.run_id}'",
                                         output_format="list")
    if task not in NAMES or not logged:
        return ""
    name, role = NAMES[task], run.data.tags.get("role", "demonstration")
    if not client.search_registered_models(filter_string=f"name = '{name}'"):
        client.create_registered_model(name, description=ABOUT[task])
    existing = {v.run_id: v for v in client.search_model_versions(f"name = '{name}'")}
    if run.info.run_id in existing:
        return ""
    version = mlflow.register_model(f"models:/{logged[0].model_id}", name).version
    scores = ", ".join(f"{k} {run.data.metrics[k]:.3f}" for k in HEADLINE if k in run.data.metrics)
    client.update_model_version(name, version, description=f"{run.data.tags.get('algorithm')} ({role}). {scores}. "
                                "Scored on held-out synthetic data.")
    client.set_model_version_tag(name, version, "role", role)
    client.set_model_version_tag(name, version, "source_run", run.info.run_id)
    client.set_registered_model_alias(name, role, version)
    return f"{name} v{version} ({role})"


def main() -> None:
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5055")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    runs = client.search_runs([experiment.experiment_id], order_by=["attributes.start_time ASC"])
    added = [line for run in runs if (line := register_run(mlflow, client, experiment.experiment_id, run))]
    print("\n".join(added) if added else "nothing new to register")


if __name__ == "__main__":
    main()
