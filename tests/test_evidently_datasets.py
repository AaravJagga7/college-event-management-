"""Every Evidently project gets its data once, without teacher identities."""

import sqlite3

from mlops_lifecycle import evidently_datasets as ds


def test_adds_once_and_keeps_existing(tmp_path):
    from evidently.ui.workspace import Workspace

    path = str(tmp_path / "ws")
    ws = Workspace.create(path)
    project = ws.create_project("rvce-drift-analysis")
    ws.create_project("someone-elses-project")
    assert ds.publish(path, {}) == {"rvce-drift-analysis": 3}
    assert ds.publish(path, {}) == {}
    assert len(Workspace.create(path).list_datasets(project.id).datasets) == 3


def test_serving_requests_are_read_only_and_per_model(tmp_path):
    db = tmp_path / "p.sqlite"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE predictions (model TEXT, endpoint TEXT, ts TEXT, features TEXT, prediction REAL)")
        c.executemany("INSERT INTO predictions VALUES (?,?,?,?,?)",
                      [("room", "/predict/room", "1", '{"hour": 9}', 0.5), ("budget", "/predict/budget", "2", '{"hour": 1}', 9)])
    frame = ds.serving_requests(str(db), "room")
    assert frame[["hour", "prediction"]].values.tolist() == [[9, 0.5]]
    assert ds.serving_requests(str(tmp_path / "missing.sqlite"), "room").empty


def test_teacher_datasets_hold_no_identity():
    import pandas as pd

    frame = pd.DataFrame({"faculty_id": [1], "load_30d": [0], "label": [1], "probability": [0.4]})
    teachers = {"teacher-duty": {"frames": {2023: frame}, "numerical": ["load_30d"]}}
    columns = list(ds.frames_for("rvce-drift-teacher-duty", teachers)[0][2].columns)
    assert columns == ["load_30d", "label", "probability"]
