#!/usr/bin/env python
"""Attach (or refresh) the theory note on every run of the experiment. Nothing else in the runs is changed."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import theory  # noqa: E402

EXPERIMENT = "rvce-event-models"


def attach(client, run) -> bool:
    task = run.data.tags.get("task")
    if task == "monitoring":
        text = theory.DRIFT
    elif task in theory.TASK and run.data.metrics:
        text = theory.note(task, run.data.tags["algorithm"], run.data.tags.get("role", ""), run.data.metrics)
    else:
        return False
    client.log_text(run.info.run_id, text, "theory/theory.md")
    client.set_tag(run.info.run_id, "mlflow.note.content", text)        # also shown as the run's description
    return True


def main() -> None:
    from mlflow.tracking import MlflowClient

    client = MlflowClient(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5055"))
    experiment = client.get_experiment_by_name(EXPERIMENT)
    done = [r.info.run_name for r in client.search_runs([experiment.experiment_id]) if attach(client, r)]
    print(f"theory attached to {len(done)} runs: {', '.join(sorted(done))}")


if __name__ == "__main__":
    main()
