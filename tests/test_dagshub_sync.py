"""DagsHub mirror: privacy guard + idempotent registry sync (no network, local MLflow store)."""
import importlib.util
import os

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("sync_registry", os.path.join(ROOT, "scripts/dagshub/sync_registry.py"))
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)


@pytest.fixture
def guard(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "ROOT", str(tmp_path))
    os.makedirs(tmp_path / "data/faculty")
    pd.DataFrame({"Name": ["Dr. Example Person"], "Email Address": ["example.person@rvce.edu.in"]}).to_csv(
        tmp_path / "data/faculty/faculty_roster.csv", index=False)
    monkeypatch.setattr(sync, "_NEEDLES", None)
    return tmp_path


def test_guard_blocks_roster_data_and_raw_stores(guard):
    ok = guard / "metrics.json"; ok.write_text('{"auc": 0.89, "author": "jake@alogicalparadox.com"}')
    name = guard / "report.md"; name.write_text("Coordinator: Dr. Example Person")
    domain = guard / "x.pkl"; domain.write_bytes(b"\x00someone@rvce.edu.in\x00")
    assert sync.safe_file(str(ok))
    assert not sync.safe_file(str(name))
    assert not sync.safe_file(str(domain))
    assert not sync.safe_file(str(guard / "data/faculty/faculty_roster.csv"))


class FakeModel:
    def __init__(self, mid, name, tags, ts, weights):
        self.id, self.name, self.tags, self.comment, self._w = mid, name, tags, "", weights
        self._meta = {"metrics": '{"roc_auc": 0.89}', "params": '{"n_estimators": 100}', "lakefs_commit": "abc123",
                      "registered_at": ts, "clearml_task_id": "t1", "lakefs_repository": "rvce"}

    def get_metadata(self, k):
        return self._meta.get(k)

    def get_local_copy(self):
        return self._w


def test_registry_sync_is_idempotent_and_sets_aliases(guard, tmp_path, monkeypatch):
    import clearml
    from mlflow.tracking import MlflowClient
    w = guard / "w.pkl"; w.write_bytes(b"weights")
    models = [FakeModel("m1", "room-booking-classifier", ["production", "staging"], "2026-11-01", str(w)),
              FakeModel("m2", "room-booking-classifier", ["challenger", "comparison-failed"], "2026-11-02", str(w))]
    monkeypatch.setattr(clearml.Model, "query_models", staticmethod(lambda **kw: list(models)))
    sync.configure("local", str(tmp_path / "store"))
    client = MlflowClient()
    first = sync.sync_registry(client, "p", 10)
    second = sync.sync_registry(client, "p", 10)
    assert [str(s[3]) for s in first] == [str(s[3]) for s in second] == ["1", "2"]
    assert len(client.search_model_versions("name = 'room-booking-classifier'")) == 2
    assert str(client.get_model_version_by_alias("room-booking-classifier", "champion").version) == "1"
    assert str(client.get_model_version_by_alias("room-booking-classifier", "challenger").version) == "2"
