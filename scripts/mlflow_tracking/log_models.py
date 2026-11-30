#!/usr/bin/env python
"""
Logs every model to MLflow with parameters, metrics, metric curves, plots and the model file.

  python scripts/mlflow_tracking/log_models.py          (MLflow server: python start_mlflow.py 5055)

Read-only for the project: nothing is retrained over a served file or promoted.
"""
import json
import os
import sys
import tempfile

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, accuracy_score, brier_score_loss, f1_score,
    mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, median_absolute_error, precision_score,
    r2_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.registry import registry  # noqa: E402
from faculty_allocation import core, event_router  # noqa: E402
from mlops_clearml.config import load_config  # noqa: E402
from mlops_lifecycle import drift_analysis as drift  # noqa: E402

EXPERIMENT = "rvce-event-models"
URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5055")
TARGETS = {"approval": "TARGET_accept", "attendance": "TARGET_registers", "budget": "TARGET_budget"}


def classification_metrics(y, predicted, probability) -> dict:
    return {"roc_auc": roc_auc_score(y, probability), "accuracy": accuracy_score(y, predicted),
            "precision": precision_score(y, predicted), "recall": recall_score(y, predicted),
            "f1": f1_score(y, predicted), "brier": brier_score_loss(y, probability), "baseline_accuracy": float(np.mean(y))}


def regression_metrics(y, predicted) -> dict:
    return {"r2": r2_score(y, predicted), "mae": mean_absolute_error(y, predicted),
            "rmse": float(np.sqrt(mean_squared_error(y, predicted))), "median_abs_error": median_absolute_error(y, predicted),
            "mape_pct": 100 * mean_absolute_percentage_error(y, predicted)}


def save(figure, folder: str, name: str) -> None:
    figure.tight_layout()
    figure.savefig(os.path.join(folder, name), dpi=130)
    plt.close(figure)


def classification_plots(model, x, y, folder: str) -> None:
    for name, display in (("confusion_matrix.png", ConfusionMatrixDisplay), ("roc_curve.png", RocCurveDisplay),
                          ("precision_recall.png", PrecisionRecallDisplay)):
        figure, axis = plt.subplots(figsize=(5, 4))
        display.from_estimator(model, x, y, ax=axis)
        save(figure, folder, name)


def regression_plots(y, predicted, folder: str) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(y, predicted, s=12, alpha=.6)
    axes[0].plot([y.min(), y.max()], [y.min(), y.max()], "k--")
    axes[0].set(xlabel="actual", ylabel="predicted", title="Predicted vs actual")
    axes[1].hist(y - predicted, bins=30, color="#0d9488")
    axes[1].set(xlabel="actual - predicted", title="Errors")
    save(figure, folder, "predictions_and_errors.png")


def importance_plot(model, x, y, folder: str) -> None:
    result = permutation_importance(model, x, y, n_repeats=5, random_state=42)
    table = pd.Series(result.importances_mean, index=x.columns).sort_values().tail(12)
    figure, axis = plt.subplots(figsize=(7, 5))
    table.plot.barh(ax=axis, color="#0d9488", title="Permutation importance (held-out rows)")
    save(figure, folder, "feature_importance.png")
    table[::-1].to_csv(os.path.join(folder, "feature_importance.csv"), header=["importance"])


def tree_curve(mlflow, model, x, y, classification: bool) -> None:
    """Held-out score as trees are added: shows as a line chart in the MLflow UI."""
    for n in range(10, model.n_estimators + 1, max(model.n_estimators // 15, 1)):
        smaller = clone(model).set_params(n_estimators=n).fit(*tree_curve.train)
        if classification:
            mlflow.log_metric("curve_roc_auc", roc_auc_score(y, smaller.predict_proba(x)[:, 1]), step=n)
        else:
            mlflow.log_metric("curve_mae", mean_absolute_error(y, smaller.predict(x)), step=n)


def add_logged_model(mlflow, run_name: str, model) -> None:
    """Makes the model show in the experiment's Models tab."""
    import mlflow.sklearn

    slug = "".join(c if c.isalnum() else "_" for c in run_name).strip("_")
    mlflow.sklearn.log_model(model, name=slug)


def log_run(mlflow, name: str, tags: dict, params: dict, metrics: dict, folder: str, model, model_path: str) -> None:
    mlflow.set_tags(tags)
    mlflow.log_params({k: v for k, v in params.items() if isinstance(v, (int, float, str, bool, type(None)))})
    mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    with open(os.path.join(folder, "metrics.json"), "w") as f:
        json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2)
    mlflow.log_artifacts(folder, artifact_path="evaluation")
    mlflow.log_artifact(model_path, artifact_path="model")
    add_logged_model(mlflow, name, model)
    print(f"{name}: {len(metrics)} metrics, {len(os.listdir(folder))} files", flush=True)


def booking_runs(mlflow) -> None:
    table = pd.read_csv("features_ready.csv")
    for task, target in TARGETS.items():
        train, test = train_test_split(table, test_size=.2, random_state=42,
                                       stratify=table[target] if task == "approval" else None)
        paths = {"served": registry.get_metadata(task)["artifact_path"],
                 "candidate": os.path.join("reports", "candidates", f"{task}.joblib")}
        for role, path in paths.items():
            if not os.path.isfile(path):
                continue
            model = joblib.load(path)
            columns = list(model.feature_names_in_)
            x, y = test[columns], test[target]
            predicted = model.predict(x)
            with mlflow.start_run(run_name=f"{task} ({role})"), tempfile.TemporaryDirectory() as folder:
                if task == "approval":
                    metrics = classification_metrics(y, predicted, model.predict_proba(x)[:, 1])
                    classification_plots(model, x, y, folder)
                else:
                    metrics = regression_metrics(y, predicted)
                    regression_plots(y, predicted, folder)
                importance_plot(model, x, y, folder)
                tree_curve.train = (train[columns], train[target])
                tree_curve(mlflow, model, x, y, task == "approval")
                log_run(mlflow, f"{task} ({role})",
                        {"task": task, "role": role, "algorithm": type(model).__name__,
                         "note": "scored on the current held-out rows; synthetic data"},
                        {**model.get_params(), "train_rows": len(train), "test_rows": len(test), "features": len(columns)},
                        metrics, folder, model, path)


def teacher_runs(mlflow) -> None:
    config = load_config()
    path = os.path.join("reports", "models", "faculty_ranker.joblib")
    if os.path.isfile(path):
        roster = core.load_roster("data/faculty/faculty_roster.csv")
        pairs = core.build_training_pairs(roster, pd.read_csv("data/faculty/faculty_profiles_synthetic.csv"),
                                          pd.read_csv("data/faculty/department_events_synthetic.csv"))
        model = joblib.load(path)
        result = core.evaluate(model, core.time_split(pairs, config["faculty"]["test_fraction"])[1])
        with mlflow.start_run(run_name="teacher duty ranker"), tempfile.TemporaryDirectory() as folder:
            metrics = {f"{prefix}{k}": result[key][k] for key, prefix in
                       (("model", ""), ("least_loaded_baseline", "baseline_"), ("random_baseline", "random_"))
                       for k in ("top1", "top3", "mrr")}
            figure, axis = plt.subplots(figsize=(6, 4))
            pd.DataFrame({n: result[n] for n in ("model", "least_loaded_baseline", "random_baseline")}).loc[
                ["top1", "top3", "mrr"]].astype(float).plot.bar(ax=axis, rot=0, title="Ranker against simple rules")
            save(figure, folder, "ranker_vs_baselines.png")
            result["by_department"].to_csv(os.path.join(folder, "by_department.csv"), index=False)   # no teacher names
            log_run(mlflow, "teacher duty ranker", {"task": "teacher_duty", "role": "demonstration",
                    "algorithm": type(model).__name__}, model.get_params(), metrics, folder, model, path)
    path = os.path.join("reports", "models", "event_router.joblib")
    if os.path.isfile(path):
        events = event_router.time_split(pd.read_csv("data/faculty/college_events_synthetic.csv"),
                                         config["event_router"]["test_fraction"])[1]
        model = joblib.load(path)
        result = event_router.evaluate(model, events)
        with mlflow.start_run(run_name="event router"), tempfile.TemporaryDirectory() as folder:
            figure, axis = plt.subplots(figsize=(12, 11))
            ConfusionMatrixDisplay.from_predictions(events["department"], model.predict(event_router.event_text(events)),
                                                    ax=axis, xticks_rotation=90, colorbar=False)
            save(figure, folder, "confusion_matrix.png")
            pd.DataFrame(result["per_department"]).to_csv(os.path.join(folder, "per_department.csv"), index=False)
            log_run(mlflow, "event router", {"task": "event_router", "role": "demonstration",
                    "algorithm": "TF-IDF + LogisticRegression"}, config["event_router"]["params"],
                    {k: result[k] for k in ("accuracy", "macro_f1", "top2_accuracy", "mean_confidence")},
                    folder, model, path)


def drift_run(mlflow) -> None:
    if not os.path.isfile(drift.SUMMARY_PATH):
        return
    with open(drift.SUMMARY_PATH) as f:
        summary = json.load(f)
    with mlflow.start_run(run_name="drift and governance"):
        mlflow.set_tags({"task": "monitoring", "note": "scenarios are SIMULATED; booking data is synthetic"})
        for task, entry in summary["model_drift_editions"].items():
            for year, value in zip(summary["years"], entry["values"]):
                mlflow.log_metric(f"{task}_by_edition", value, step=year)
        for year, values in summary["data_drift_editions"].items():
            mlflow.log_metric("max_psi_by_edition", max(values), step=int(year))
        for curve in summary["model_drift_simulated"]:
            for severity, value in zip(curve["severity"], curve["mae"]):
                mlflow.log_metric(f"simulated_{curve['task']}_mae", value, step=int(severity * 100))
        mlflow.log_artifacts("reports/drift_analysis", artifact_path="drift")
        for path in ("docs/MODEL_CARD.md", "docs/GOVERNANCE.md", "reports/candidates/comparison.json"):
            if os.path.isfile(path):
                mlflow.log_artifact(path, artifact_path="documents")
        print("drift and governance: logged", flush=True)


def main() -> None:
    import mlflow

    os.chdir(ROOT)
    mlflow.set_tracking_uri(URI)
    mlflow.set_experiment(EXPERIMENT)
    booking_runs(mlflow)
    teacher_runs(mlflow)
    drift_run(mlflow)
    import add_theory
    add_theory.main()
    import register_models
    register_models.main()
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    print(f"{URI}/#/experiments/{experiment.experiment_id}")


if __name__ == "__main__":
    main()
