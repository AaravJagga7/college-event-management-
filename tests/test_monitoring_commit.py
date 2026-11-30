"""Parallel monitoring assets share one lakeFS branch: "no changes" is accepted only if the report was committed."""

import pytest

from dagster_orchestration.lifecycle_assets import commit_reports


class Store:
    def __init__(self, error=None, objects=()):
        self.error, self.objects = error, set(objects)

    def commit(self, branch, message, metadata):
        if self.error:
            raise RuntimeError(self.error)
        return {"id": "new"}

    def log(self, ref, amount):
        return [{"id": "head"}]

    def get_object(self, ref, path):
        if path not in self.objects:
            raise KeyError(path)
        return b"report"


def test_normal_commit():
    assert commit_reports(Store(), "monitoring", "a.html", "m", {})["id"] == "new"


def test_sibling_already_committed_the_report():
    store = Store(error='{"message":"no changes"}', objects={"a.html"})
    assert commit_reports(store, "monitoring", "a.html", "m", {})["id"] == "head"


def test_missing_report_still_fails():
    with pytest.raises(KeyError):
        commit_reports(Store(error="no changes"), "monitoring", "a.html", "m", {})


def test_other_errors_are_not_swallowed():
    with pytest.raises(RuntimeError, match="forbidden"):
        commit_reports(Store(error="forbidden"), "monitoring", "a.html", "m", {})
