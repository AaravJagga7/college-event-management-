"""
Drift for the two teacher models (synthetic event history, no names), plus charts for older Evidently projects.

Models are re-fitted in memory on 2023 and compared with 2024 and 2025. No model file is written.
"""
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, roc_auc_score

from faculty_allocation import core, event_router

DATA_DIR = os.path.join("data", "faculty")
MODELS_DIR = os.path.join("reports", "models")
YEARS = (2023, 2024, 2025)
PROJECTS = {"teacher-duty": "rvce-drift-teacher-duty", "event-router": "rvce-drift-event-router"}
ROUTER_COLUMNS = {"numerical": ["duration_min", "expected_attendance"], "categorical": ["format", "scope", "sponsor", "department"]}


def _split_by_year(frame: pd.DataFrame) -> Dict[int, pd.DataFrame]:
    year = pd.to_datetime(frame["event_date"]).dt.year
    return {y: frame[year == y] for y in YEARS}


def teacher_duty_data(model: Any = None) -> Dict[str, Any]:
    """(event, candidate) pairs per year with the score of a ranker fitted on the first year."""
    roster = core.load_roster(os.path.join(DATA_DIR, "faculty_roster.csv"))
    pairs = core.build_training_pairs(roster, pd.read_csv(os.path.join(DATA_DIR, "faculty_profiles_synthetic.csv")),
                                      pd.read_csv(os.path.join(DATA_DIR, "department_events_synthetic.csv")))
    model = model if model is not None else joblib.load(os.path.join(MODELS_DIR, "faculty_ranker.joblib"))
    years = _split_by_year(pairs)
    columns = list(core.FEATURES)
    fitted = clone(model).fit(years[YEARS[0]][columns], years[YEARS[0]]["label"])
    later = {y: years[y].assign(probability=fitted.predict_proba(years[y][columns])[:, 1]) for y in YEARS}
    scores = [float(roc_auc_score(later[y]["label"], later[y]["probability"])) for y in YEARS[1:]]
    return {"frames": later, "numerical": columns, "categorical": [], "metric": "ROC-AUC on candidate pairs",
            "values": scores, "years": list(YEARS[1:])}


def router_data(model: Any = None) -> Dict[str, Any]:
    events = pd.read_csv(os.path.join(DATA_DIR, "college_events_synthetic.csv"))
    events["sponsor"] = events["sponsor"].fillna("none")
    years = _split_by_year(events)
    model = model if model is not None else joblib.load(os.path.join(MODELS_DIR, "event_router.joblib"))
    fitted = clone(model).fit(event_router.event_text(years[YEARS[0]]), years[YEARS[0]]["department"])
    later = {y: years[y].assign(prediction=fitted.predict(event_router.event_text(years[y]))) for y in YEARS}
    scores = [float(accuracy_score(later[y]["department"], later[y]["prediction"])) for y in YEARS[1:]]
    return {"frames": later, **ROUTER_COLUMNS, "metric": "Accuracy", "values": scores, "years": list(YEARS[1:])}


def summarise(duty: Dict[str, Any], router: Dict[str, Any]) -> Dict[str, Any]:
    return {name: {k: data[k] for k in ("metric", "values", "years")}
            for name, data in (("teacher-duty", duty), ("event-router", router))}


def _new_project(ws: Any, name: str) -> Any:
    """Recreate a generated project (exact name only)."""
    for old in ws.search_project(name):
        if old.name == name:
            ws.delete_project(old.id)
    return ws.create_project(name, description="Drift of a teacher model, 2024 and 2025 against 2023. Synthetic events.")


def _runs(task: str, data: Dict[str, Any], year: int) -> List[Any]:
    """Data drift and model performance snapshots for one year against the first."""
    from evidently import BinaryClassification, DataDefinition, Dataset, MulticlassClassification, Report
    from evidently.presets import ClassificationPreset, DataDriftPreset

    reference, current = data["frames"][YEARS[0]], data["frames"][year]
    when = datetime(year, 12, 31, tzinfo=timezone.utc)
    columns = data["numerical"] + data["categorical"]
    definition = DataDefinition(numerical_columns=data["numerical"], categorical_columns=data["categorical"])
    drift = Report([DataDriftPreset(columns=columns, method="psi", threshold=0.25)], tags=["data-drift"]).run(
        Dataset.from_pandas(current[columns], data_definition=definition),
        Dataset.from_pandas(reference[columns], data_definition=definition), timestamp=when)
    if task == "teacher-duty":
        used = ["label", "prediction", "probability"]
        frames = [f.assign(prediction=(f["probability"] > 0.5).astype(int))[used] for f in (current, reference)]
        perf_definition = DataDefinition(
            numerical_columns=["probability"], categorical_columns=["label", "prediction"],
            classification=[BinaryClassification(target="label", prediction_labels="prediction",
                                                 prediction_probas="probability")])
    else:
        used = ["department", "prediction"]
        frames = [f[used] for f in (current, reference)]
        perf_definition = DataDefinition(
            categorical_columns=used,
            classification=[MulticlassClassification(target="department", prediction_labels="prediction",
                                                     labels=dict(zip(*[np.unique(reference["department"])] * 2)))])
    performance = Report([ClassificationPreset()], tags=["model-drift"]).run(
        Dataset.from_pandas(frames[0], data_definition=perf_definition),
        Dataset.from_pandas(frames[1], data_definition=perf_definition), timestamp=when)
    return [(f"Data drift {year} vs {YEARS[0]}", drift), (f"Model drift {year} vs {YEARS[0]}", performance)]


def _panel(title: str, metrics: List[Any], tags: List[str] = None, size: str = "half") -> Any:
    """metrics: (Evidently metric type, legend, labels)."""
    from evidently.sdk.models import PanelMetric
    from evidently.sdk.panels import line_plot_panel

    values = [PanelMetric(metric=f"evidently:metric_v2:{m}", legend=legend, metric_labels=labels, tags=tags or [])
              for m, legend, labels in metrics]
    return line_plot_panel(title, values=values, size=size)


def publish(workspace_path: str, datasets: Dict[str, Dict[str, Any]]) -> int:
    from evidently.ui.workspace import Workspace

    ws = Workspace.create(workspace_path)
    count = 0
    for task, data in datasets.items():
        project = _new_project(ws, PROJECTS[task])
        for year in YEARS[1:]:
            for name, snapshot in _runs(task, data, year):
                ws.add_run(project.id, snapshot, include_data=False, name=name)
                count += 1
        project.dashboard.add_panel(_panel("Share of drifted inputs (vs 2023)",
                                           [("DriftedColumnsCount", "share", {"value_type": "share"})]), tab="Drift")
        score = ("RocAuc", "ROC-AUC", {}) if task == "teacher-duty" else ("Accuracy", "accuracy", {})
        project.dashboard.add_panel(_panel(data["metric"], [score], ["model-drift"]), tab="Drift")
    return count


def _monitoring_panels(metric_types: set) -> List[Any]:
    """Charts that match what a monitoring project's reports contain."""
    wanted = [
        ("DriftedColumnsCount", "Share of drifted inputs", [("DriftedColumnsCount", "share", {"value_type": "share"})]),
        ("Accuracy", "Accuracy and F1", [("Accuracy", "accuracy", {}), ("F1Score", "F1", {})]),
        ("MAE", "Mean absolute error", [("MAE", "MAE", {"value_type": "mean"})]),
        ("R2Score", "R²", [("R2Score", "R²", {})]),
    ]
    return [_panel(title, metrics) for needs, title, metrics in wanted if needs in metric_types]


def add_monitoring_panels(workspace_path: str) -> Dict[str, int]:
    """Give monitoring projects that have reports but an empty dashboard some charts. Reports are not touched."""
    from evidently.ui.workspace import Workspace

    ws = Workspace.create(workspace_path)
    added = {}
    for project in ws.list_projects():
        if not project.name.startswith(("rvce-serving-", "rvce-approval-", "rvce-attendance-")):
            continue
        if project.dashboard.model().panels:
            continue
        types = set()
        for run_id in ws.list_runs(project.id):
            for metric in ws.get_run(project.id, run_id).dict()["metric_results"].values():
                types.add(metric["metric_value_location"]["metric"]["params"]["type"].split(":")[-1])
        panels = _monitoring_panels(types)
        for panel in panels:
            project.dashboard.add_panel(panel, tab="Monitoring")
        added[project.name] = len(panels)
    return added
