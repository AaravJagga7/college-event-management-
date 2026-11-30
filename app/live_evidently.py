"""
Publishes the Live tab's drift to the Evidently project "rvce-drift-live" while bookings arrive.

Switched on by EVIDENTLY_LIVE_WORKSPACE=<workspace folder>. A new report is added only when the window has changed
and holds enough bookings, at most once per interval.
"""

import asyncio
import logging
import os
import threading
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from app import live_drift, live_models
from mlops_lifecycle import drift_analysis as drift

PROJECT = "rvce-drift-live"
INTERVAL = 20.0
logger = logging.getLogger("uvicorn.error")
_published: Dict[str, Any] = {}


def _project(workspace: Any, columns: List[str]) -> Any:
    found = [p for p in workspace.search_project(PROJECT) if p.name == PROJECT]
    if found:
        return found[0]
    project = workspace.create_project(PROJECT, description="Drift of the bookings passing through the dashboard "
                                                           "right now. Generated sample bookings included.")
    _add_panels(project, columns)
    return project


def _add_panels(project: Any, columns: List[str]) -> None:
    from evidently.sdk.models import PanelMetric
    from evidently.sdk.panels import line_plot_panel

    def series(metric: str, tags: List[str], legend: str, labels: Optional[Dict[str, str]] = None) -> Any:
        return PanelMetric(metric=f"evidently:metric_v2:{metric}", tags=tags, metric_labels=labels or {}, legend=legend)

    panels = [("Data drift", line_plot_panel("Share of drifted inputs", size="full",
               values=[series("DriftedColumnsCount", ["live", "data-drift"], "share", {"value_type": "share"})])),
              ("Data drift", line_plot_panel("Drift (PSI) of each input", size="full",
               values=[series("ValueDrift", ["live", "data-drift"], c.replace("_", " "), {"column": c}) for c in columns])),
              ("Model drift", line_plot_panel("Approval accuracy", size="full",
               values=[series("Accuracy", ["live", "approval"], "approval")])),
              ("Model drift", line_plot_panel("Attendance mean error", size="half",
               values=[series("MAE", ["live", "attendance"], "students", {"value_type": "mean"})])),
              ("Model drift", line_plot_panel("Budget mean error", size="half",
               values=[series("MAE", ["live", "budget"], "rupees", {"value_type": "mean"})]))]
    for tab, panel in panels:
        project.dashboard.add_panel(panel, tab=tab)


def _scored(table: pd.DataFrame, task: str, model: Any, mix: Dict[Any, int]) -> Dict[str, pd.DataFrame]:
    """Scoring rows under the window's conditions (in proportion), and the same rows unchanged."""
    rows, total = live_drift.reserved(table, task), sum(mix.values())

    def predict(frame: pd.DataFrame) -> pd.DataFrame:
        x = frame[list(model.feature_names_in_)]
        return frame.assign(prediction=model.predict_proba(x)[:, 1] if task == "approval" else model.predict(x))

    now = []
    for (scenario, severity), count in mix.items():
        changed = live_drift.changed(rows, scenario, severity)
        now.append(changed.sample(n=max(1, round(len(changed) * count / total)), random_state=42))
    return {"current": predict(pd.concat(now, ignore_index=True)), "reference": predict(rows)}


def publish(path: str) -> bool:
    """Add one report for the window as it is now. False if there is nothing new or not enough to measure."""
    from evidently.ui.workspace import Workspace

    window, mix, counts = live_drift.frames()
    state = live_models.read()
    key = (path, counts["bookings"], counts["generated"], state["live"])
    if len(window) < live_drift.MIN_ROWS or _published.get("key") == key:
        return False
    table = live_drift.reference()
    # a stable order: Evidently starts a new chart line whenever the column list differs
    columns = sorted(d["feature"] for d in live_drift.input_drift(window, table))
    workspace = Workspace.create(path)
    project = _project(workspace, columns)
    now = datetime.now(timezone.utc)
    name = f"live window of {len(window)} bookings"
    drift._drift_run(workspace, project.id, window, table, columns, name, ["live", "data-drift"], now)
    if sum(mix.values()) >= live_drift.MIN_ROWS:
        for task in drift.TARGETS:
            frames = _scored(table, task, live_models.slot_model(state, state["live"], task), mix)
            drift._performance_run(workspace, project.id, task, frames["current"], frames["reference"],
                                   f"{name}: {task}", ["live", task], now)
    _published["key"] = key
    return True


def start() -> Callable[[], None]:
    """Publish in the background until the returned function is called."""
    path, stop = os.getenv("EVIDENTLY_LIVE_WORKSPACE"), threading.Event()

    def run() -> None:
        asyncio.set_event_loop(asyncio.new_event_loop())     # Evidently's storage needs one in this thread
        while not stop.wait(INTERVAL):
            try:
                publish(path)
            except Exception as exc:                          # monitoring must never take the app down
                logger.warning(f"Live Evidently report failed: {exc}")

    if path:
        threading.Thread(target=run, daemon=True, name="live-evidently").start()
    return stop.set
