#!/usr/bin/env python
"""
Copy the MLflow model reports into ClearML: parameters, metrics and curves, plots, tables, theory, files and models.

  python scripts/clearml/mirror_mlflow.py        (run scripts/mlflow_tracking/log_models.py first)

They go to their own project, "RVCE Model Reports", tagged report-only, so the training pipeline and the inference
service (which look in "RVCE Event Intelligence" for production models) never pick them up. Safe to run again.
"""
import os
import re

import pandas as pd

PROJECT = "RVCE Model Reports"
EXPERIMENT = "rvce-event-models"
MODEL_NAMES = {"approval": "rvce-event-booking-approval", "attendance": "rvce-event-attendance",
               "budget": "rvce-event-budget", "teacher_duty": "rvce-event-teacher-duty", "event_router": "rvce-event-router"}


def files_under(folder: str) -> list:
    return sorted(os.path.relpath(os.path.join(d, f), folder) for d, _, names in os.walk(folder) for f in names)


def report_metrics(logger, mlflow_client, run) -> None:
    for key, value in sorted(run.data.metrics.items()):
        history = mlflow_client.get_metric_history(run.info.run_id, key)
        if len(history) > 1:
            for point in sorted(history, key=lambda p: p.step):
                logger.report_scalar(title=key, series=key, value=point.value, iteration=point.step)
        else:
            logger.report_single_value(key, value)


def show_on_plots_tab(logger, title: str, path: str) -> None:
    """Debug Samples shows one image at a time; the Plots tab shows all of them on one page."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    image = plt.imread(path)
    height, width = image.shape[:2]
    figure = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    axes = figure.add_axes([0, 0, 1, 1])
    axes.imshow(image)
    axes.axis("off")
    logger.report_matplotlib_figure(title=title, series="image", iteration=0, figure=figure,
                                    report_image=False, report_interactive=False)
    plt.close(figure)


def report_files(task, logger, folder: str) -> None:
    for relative in files_under(folder):
        path = os.path.join(folder, relative)
        title = os.path.splitext(os.path.basename(relative))[0]
        if relative.endswith(".png"):
            logger.report_image(title=title, series=os.path.dirname(relative) or "plots", iteration=0, local_path=path)
            show_on_plots_tab(logger, title, path)
        elif relative.endswith(".csv"):
            logger.report_table(title=title, series="table", iteration=0, table_plot=pd.read_csv(path))
        if not relative.startswith("model" + os.sep):                    # the model file is attached as a model
            task.upload_artifact(relative.replace(os.sep, " - "), artifact_object=path, wait_on_upload=True)


def mirror(mlflow_client, run, folder: str) -> str:
    from clearml import OutputModel, Task

    tags = run.data.tags
    task_name, kind = run.info.run_name, tags.get("task", "report")
    role = tags.get("role", "report")
    task = Task.init(project_name=PROJECT, task_name=task_name, reuse_last_task_id=False,
                     task_type=Task.TaskTypes.qc, auto_connect_frameworks=False, auto_connect_arg_parser=False)
    task.add_tags(["report-only", role, "synthetic-data"])
    task.connect({k: v for k, v in run.data.params.items()}, name="model parameters")
    task.connect({"mlflow_run_id": run.info.run_id, **{k: v for k, v in tags.items() if not k.startswith("mlflow.")}},
                 name="info")
    theory = os.path.join(folder, "theory", "theory.md")
    if os.path.isfile(theory):
        with open(theory) as f:
            task.set_comment(f.read())                                     # shown as the description
    logger = task.get_logger()
    report_metrics(logger, mlflow_client, run)
    report_files(task, logger, folder)
    weights = [os.path.join(folder, f) for f in files_under(folder) if f.startswith("model" + os.sep) and f.endswith(".joblib")]
    if weights and kind in MODEL_NAMES:
        model = OutputModel(task=task, name=MODEL_NAMES[kind], framework="ScikitLearn",
                            tags=["report-only", role], comment=f"{tags.get('algorithm')} ({role}); synthetic data")
        model.update_weights(weights_filename=weights[0], auto_delete_file=False)
        for key, value in run.data.metrics.items():
            model.set_metadata(key, str(round(value, 6)), "float")
    task.flush(wait_for_uploads=True)
    url = task.get_output_log_web_page()
    task.close()
    return url


def main() -> None:
    import mlflow
    from clearml import Task
    from mlflow.tracking import MlflowClient

    uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5055")
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    done = {t.name for t in Task.get_tasks(project_name=re.escape(PROJECT))}
    for run in client.search_runs([experiment.experiment_id], order_by=["attributes.start_time ASC"]):
        if run.info.run_name in done:
            print(f"already in ClearML: {run.info.run_name}")
            continue
        folder = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="")
        print(f"{run.info.run_name}: {mirror(client, run, folder)}", flush=True)


if __name__ == "__main__":
    main()
