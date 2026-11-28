"""
lakeFS ModelRegistry tests: champion/challenger tags, promotion metadata,
rollback, history, and the live lakeFS SDK adapter against a mocked client.
"""

import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from mlops_lifecycle.lakefs_store import LakeFSClientStore, LocalLakeFSStore, RefNotFound, make_store
from mlops_lifecycle.registry import ModelRegistry, RegistryError


def _model(seed: int):
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(60, 3)), rng.integers(0, 2, 60)
    return LogisticRegression().fit(X, y)


@pytest.fixture
def registry(tmp_path):
    return ModelRegistry(LocalLakeFSStore(root=str(tmp_path / "store"), repository="college-event-data"))


def _register(reg, seed, auc, data_commit="c_data1"):
    return reg.register_model("approval", _model(seed), metrics={"roc_auc": auc, "accuracy": 0.8},
                              model_card=f"# card {seed}", data_commit=data_commit, params={"C": 1.0},
                              git_sha="abc123", aim_run_hash=f"aim{seed}", dagster_run_id=f"run{seed}")


class TestLocalStore:
    def test_commits_are_immutable_snapshots(self, tmp_path):
        store = LocalLakeFSStore(root=str(tmp_path))
        store.ensure_branch("b")
        store.upload_object("b", "x.txt", b"v1")
        c1 = store.commit("b", "one", {"n": 1})
        store.upload_object("b", "x.txt", b"v2")
        c2 = store.commit("b", "two")
        assert store.get_object(c1["id"], "x.txt") == b"v1"
        assert store.get_object("b", "x.txt") == b"v2"
        assert [c["id"] for c in store.log("b")] == [c2["id"], c1["id"]]
        assert c1["metadata"] == {"n": "1"}  # lakeFS metadata is str -> str

    def test_empty_commit_and_missing_refs(self, tmp_path):
        store = LocalLakeFSStore(root=str(tmp_path))
        store.ensure_branch("b")
        with pytest.raises(ValueError):
            store.commit("b", "nothing staged")
        with pytest.raises(RefNotFound):
            store.get_object("nope", "x")
        assert store.get_tag("missing") is None


class TestModelRegistry:
    def test_register_commit_holds_all_artifacts(self, registry):
        v = _register(registry, 1, 0.80)
        assert v.version == "v1" and v.tags == ["challenger"]
        files = {f: registry.read_artifact("approval", v.commit_id, f) for f in
                 ("model.pkl", "metrics.json", "model_card.md", "data_commit.json")}
        assert json.loads(files["metrics.json"])["metrics"]["roc_auc"] == 0.80
        assert files["model_card.md"] == b"# card 1"
        assert json.loads(files["data_commit.json"])["commit_id"] == "c_data1"
        assert v.data_commit == "c_data1" and v.git_sha == "abc123" and v.aim_run_hash == "aim1"
        assert registry.load_model("approval", v.commit_id).predict(np.zeros((1, 3))).shape == (1,)

    def test_promote_sets_champion_and_previous_champion(self, registry):
        v1 = _register(registry, 1, 0.80)
        r1 = registry.promote("approval", approver="alice", reason="first model")
        assert r1["previous_champion"] is None
        assert registry.get_champion("approval").commit_id == v1.commit_id
        assert registry.get_challenger("approval") is None  # challenger tag consumed

        v2 = _register(registry, 2, 0.85)
        assert registry.get_challenger("approval").commit_id == v2.commit_id
        registry.promote("approval", approver="bob", reason="better auc")
        assert registry.get_champion("approval").commit_id == v2.commit_id
        assert registry.get_previous_champion("approval").commit_id == v1.commit_id

        promo = registry.store.get_commit(registry.list_history("approval")[0]["commit_id"])
        assert promo["metadata"]["approver"] == "bob"
        assert promo["metadata"]["reason"] == "better auc"
        assert promo["metadata"]["promoted_commit"] == v2.commit_id

    def test_promote_requires_approver_and_reason(self, registry):
        _register(registry, 1, 0.8)
        with pytest.raises(RegistryError):
            registry.promote("approval", approver="", reason="x")
        with pytest.raises(RegistryError):
            registry.promote("approval", approver="a", reason="")

    def test_promote_rejects_unknown_or_current_champion(self, registry):
        v1 = _register(registry, 1, 0.8)
        registry.promote("approval", approver="a", reason="r")
        with pytest.raises(RegistryError):
            registry.promote("approval", v1.commit_id, approver="a", reason="again")
        with pytest.raises(RegistryError):
            registry.promote("approval", "deadbeef" * 8, approver="a", reason="r")
        with pytest.raises(RegistryError):
            registry.promote("approval", approver="a", reason="no challenger left")

    def test_rollback_swaps_and_is_reversible(self, registry):
        v1 = _register(registry, 1, 0.80)
        registry.promote("approval", approver="a", reason="r1")
        v2 = _register(registry, 2, 0.85)
        registry.promote("approval", approver="a", reason="r2")

        res = registry.rollback("approval", approver="oncall", reason="v2 latency spike")
        assert res["champion"] == v1.commit_id and res["demoted"] == v2.commit_id
        assert registry.get_champion("approval").commit_id == v1.commit_id
        assert registry.get_previous_champion("approval").commit_id == v2.commit_id
        rb = registry.store.get_commit(res["event_commit"])
        assert rb["metadata"]["approver"] == "oncall" and rb["metadata"]["event"] == "rollback"

        registry.rollback("approval", approver="oncall", reason="undo")
        assert registry.get_champion("approval").commit_id == v2.commit_id

    def test_rollback_without_previous_champion_fails(self, registry):
        _register(registry, 1, 0.8)
        registry.promote("approval", approver="a", reason="r")
        with pytest.raises(RegistryError):
            registry.rollback("approval", approver="a", reason="r")

    def test_list_history_and_versions(self, registry):
        _register(registry, 1, 0.8)
        registry.promote("approval", approver="a", reason="r")
        _register(registry, 2, 0.9)
        events = [e["event"] for e in registry.list_history("approval")]
        assert events == ["register", "promote", "register"]
        versions = registry.list_versions("approval")
        assert [v.version for v in versions] == ["v2", "v1"]
        assert versions[0].tags == ["challenger"] and versions[1].tags == ["champion"]
        assert registry.list_history("other-model") == []


class TestLakeFSClientStore:
    def _client(self):
        client = MagicMock()
        client.commits_api.commit.return_value = SimpleNamespace(id="c1", parents=["c0"], message="m",
                                                                  metadata={"a": "1"}, creation_date=1, committer="x")
        return client

    def test_upload_commit_and_tag_calls(self):
        client = self._client()
        store = LakeFSClientStore(client, "repo")
        store.upload_object("model-registry", "/models/a/model.pkl", b"bytes")
        kwargs = client.objects_api.upload_object.call_args.kwargs
        assert kwargs["repository"] == "repo" and kwargs["branch"] == "model-registry"
        assert kwargs["path"] == "models/a/model.pkl" and kwargs["content"] == b"bytes"

        commit = store.commit("model-registry", "msg", {"metrics": {"auc": 0.9}, "n": 3, "skip": None})
        sent = client.commits_api.commit.call_args.kwargs["commit_creation"]
        metadata = sent["metadata"] if isinstance(sent, dict) else sent.metadata
        assert metadata == {"metrics": '{"auc": 0.9}', "n": "3"}
        assert commit["id"] == "c1"

        store.create_tag("a-champion", "c1", force=True)
        client.tags_api.delete_tag.assert_called_once_with(repository="repo", tag="a-champion")
        assert client.tags_api.create_tag.called

    def test_not_found_maps_to_none_or_ref_not_found(self):
        client = self._client()
        not_found = Exception("404")
        not_found.status = 404
        client.tags_api.get_tag.side_effect = not_found
        client.objects_api.get_object.side_effect = not_found
        store = LakeFSClientStore(client, "repo")
        assert store.get_tag("x") is None
        with pytest.raises(RefNotFound):
            store.get_object("main", "missing.csv")

    def test_ensure_branch_creates_when_missing(self):
        client = self._client()
        not_found = Exception("404")
        not_found.status = 404
        client.branches_api.get_branch.side_effect = not_found
        LakeFSClientStore(client, "repo").ensure_branch("model-registry", "main")
        assert client.branches_api.create_branch.called

    def test_registry_works_over_mocked_client(self):
        """End-to-end registry flow over the SDK adapter with an in-memory fake lakeFS."""
        commits, tags, staged = {}, {}, {}

        def commit(repository, branch, commit_creation):
            md = commit_creation["metadata"] if isinstance(commit_creation, dict) else commit_creation.metadata
            cid = f"c{len(commits) + 1}"
            commits[cid] = SimpleNamespace(id=cid, parents=[], message="m", metadata=md, creation_date=1, committer="t")
            staged.clear()
            return commits[cid]

        client = MagicMock()
        client.objects_api.upload_object.side_effect = lambda **kw: staged.__setitem__(kw["path"], kw["content"])
        client.commits_api.commit.side_effect = commit
        client.commits_api.get_commit.side_effect = lambda repository, commit_id: commits[commit_id]
        client.refs_api.log_commits.side_effect = lambda **kw: SimpleNamespace(results=list(reversed(commits.values())))
        client.tags_api.create_tag.side_effect = lambda repository, tag_creation: tags.__setitem__(
            *(tag_creation.values() if isinstance(tag_creation, dict) else (tag_creation.id, tag_creation.ref)))
        client.tags_api.delete_tag.side_effect = lambda repository, tag: tags.pop(tag, None)
        client.tags_api.get_tag.side_effect = lambda repository, tag: SimpleNamespace(commit_id=tags[tag]) if tag in tags else (_ for _ in ()).throw(
            type("NF", (Exception,), {"status": 404})())

        reg = ModelRegistry(LakeFSClientStore(client, "repo"))
        v1 = reg.register_model("approval", _model(1), {"roc_auc": 0.8}, "# card", "data-c1")
        reg.promote("approval", approver="alice", reason="ok")
        assert reg.get_champion("approval").commit_id == v1.commit_id
        assert tags["approval-champion"] == v1.commit_id


def test_make_store_picks_backend():
    connected = SimpleNamespace(is_connected=True, client=MagicMock(), repository="repo")
    assert isinstance(make_store(connected), LakeFSClientStore)
    offline = SimpleNamespace(is_connected=False, client=None, repository="repo")
    import tempfile
    assert isinstance(make_store(offline, local_root=tempfile.mkdtemp()), LocalLakeFSStore)
