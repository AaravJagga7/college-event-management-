"""Teacher-model drift and charts for older Evidently projects."""

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from faculty_allocation import event_router
from mlops_lifecycle import drift_teachers as teachers


@pytest.fixture(scope="module")
def datasets():
    ranker = LogisticRegression(max_iter=200)
    router = event_router.build_model({"max_iter": 200})
    return {"teacher-duty": teachers.teacher_duty_data(ranker), "event-router": teachers.router_data(router)}


def test_publish_has_no_teacher_names_and_is_repeatable(datasets, tmp_path):
    from evidently.ui.workspace import Workspace

    path = str(tmp_path / "ws")
    assert teachers.publish(path, datasets) == teachers.publish(path, datasets) == 8
    ws = Workspace.create(path)
    assert sorted(p.name for p in ws.list_projects()) == sorted(teachers.PROJECTS.values())
    assert all(len(p.dashboard.model().panels) == 2 for p in ws.list_projects())
    stored = "".join(f.read_text(errors="ignore") for f in (tmp_path / "ws").rglob("*") if f.is_file())
    assert "@rvce.edu.in" not in stored
    summary = teachers.summarise(datasets["teacher-duty"], datasets["event-router"])
    assert all(len(v["values"]) == 2 for v in summary.values())


def test_monitoring_projects_get_charts_once_and_keep_their_reports(tmp_path):
    from evidently import Report
    from evidently.presets import DataDriftPreset
    from evidently.ui.workspace import Workspace

    path = str(tmp_path / "ws")
    ws = Workspace.create(path)
    project = ws.create_project("rvce-serving-room")
    ws.create_project("someone-elses-project")
    frame = pd.DataFrame({"a": range(60), "b": range(60)})
    ws.add_run(project.id, Report([DataDriftPreset()]).run(frame, frame))
    assert teachers.add_monitoring_panels(path) == {"rvce-serving-room": 1}
    assert teachers.add_monitoring_panels(path) == {}
    ws = Workspace.create(path)
    assert len(ws.list_runs(project.id)) == 1
    assert ws.search_project("someone-elses-project")[0].dashboard.model().panels == []
