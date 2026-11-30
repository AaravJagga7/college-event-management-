"""
Fills the Datasets tab of every Evidently project with the data its reports are about: reference rows and the rows
compared with them. Stored in the local workspace only. No teacher names, e-mails or teacher ids are included.
"""

import json
import os
import sqlite3
from typing import Any, Dict, List, Tuple

import pandas as pd

from mlops_lifecycle import drift_analysis, drift_teachers
from mlops_lifecycle.prediction_logger import DEFAULT_LOG_DIR, load_predictions

SERVING_DB = os.path.join("reports", "serving", "predictions.sqlite")
MAX_ROWS = 2000
Frames = List[Tuple[str, str, pd.DataFrame]]          # (dataset name, description, rows)


def _booking_editions() -> Frames:
    features, years = drift_analysis.load_data()
    return [(f"Bookings {y}{' (reference)' if y == drift_analysis.YEARS[0] else ''}",
             "Synthetic booking features and outcomes for one fest edition", features[years == y])
            for y in drift_analysis.YEARS]


def _teacher_frames(data: Dict[str, Any], columns: List[str], what: str) -> Frames:
    return [(f"{what} {y}{' (reference)' if y == drift_teachers.YEARS[0] else ''}", "Synthetic events", frame[columns])
            for y, frame in data["frames"].items()]


def serving_requests(db_path: str, model: str) -> pd.DataFrame:
    """Latest requests the inference service logged for one model, opened read-only."""
    if not os.path.isfile(db_path):
        return pd.DataFrame()
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = pd.read_sql_query("SELECT ts, features, prediction FROM predictions WHERE model = ? AND endpoint = ? "
                                 "ORDER BY ts DESC LIMIT ?", connection, params=(model, f"/predict/{model}", MAX_ROWS))
    finally:
        connection.close()
    if rows.empty:
        return rows
    features = pd.DataFrame([json.loads(f) for f in rows["features"]])
    return pd.concat([features, rows[["ts", "prediction"]]], axis=1)


def _monitoring_frames(project: str, db_path: str = SERVING_DB, log_dir: str = DEFAULT_LOG_DIR) -> Frames:
    features, _ = drift_analysis.load_data()
    out: Frames = [("Reference bookings", "Synthetic booking features (current data)", features)]
    if project.startswith("rvce-serving-"):
        current = serving_requests(db_path, project.rsplit("-", 1)[1])
        source = "inference service"
    else:
        current = load_predictions(log_dir, project.split("-")[1]).tail(MAX_ROWS)
        source = "booking dashboard"
    if not current.empty:
        out.append(("Logged requests (latest)", f"Requests logged by the {source}; includes test traffic", current))
    return out


def frames_for(project: str, teachers: Dict[str, Dict[str, Any]]) -> Frames:
    if project == drift_analysis.PROJECT:
        return _booking_editions()
    if project == drift_teachers.PROJECTS["teacher-duty"] and "teacher-duty" in teachers:
        data = teachers["teacher-duty"]
        return _teacher_frames(data, data["numerical"] + ["label", "probability"], "Candidate pairs")
    if project == drift_teachers.PROJECTS["event-router"] and "event-router" in teachers:
        columns = ["event_date", "title", "format", "sponsor", "duration_min", "expected_attendance", "department",
                   "prediction"]
        return _teacher_frames(teachers["event-router"], columns, "College events")
    if project.startswith(("rvce-serving-", "rvce-approval-", "rvce-attendance-")):
        return _monitoring_frames(project)
    return []


def publish(workspace_path: str, teachers: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    """Add the datasets a project does not have yet (matched by name); nothing is deleted."""
    from evidently import Dataset
    from evidently.ui.workspace import Workspace

    ws = Workspace.create(workspace_path)
    added = {}
    for project in ws.list_projects():
        existing = {d.name for d in ws.list_datasets(project.id).datasets}
        count = 0
        for name, description, frame in frames_for(project.name, teachers):
            if name in existing or frame.empty:
                continue
            ws.add_dataset(project.id, Dataset.from_pandas(frame.reset_index(drop=True)), name=name,
                           description=description)
            count += 1
        if count:
            added[project.name] = count
    return added
