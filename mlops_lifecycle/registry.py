"""
Champion / challenger Model Registry on lakeFS.

Layout on the registry branch (default ``model-registry``)::

    models/<name>/model.pkl         pickled estimator
    models/<name>/metrics.json      evaluation metrics + params
    models/<name>/model_card.md     rendered model card
    models/<name>/data_commit.json  lakeFS data commit the model was trained on
    models/<name>/events/<ts>.json  promotion / rollback / approval records

* A model *version* is the lakeFS commit that wrote those objects. Reading any
  file "at a version" means reading it at that commit id, so versions are
  immutable snapshots.
* Roles are lakeFS tags: ``<name>-champion``, ``<name>-previous-champion`` and
  ``<name>-challenger``. (lakeFS tags are repository-wide, so they are
  namespaced by model name.)
* Promotions and rollbacks are commits too, so approver and reason live in
  lakeFS commit metadata and ``list_history`` is just the branch log.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from mlops_lifecycle.lakefs_store import RefNotFound

CHAMPION = "champion"
PREVIOUS_CHAMPION = "previous-champion"
CHALLENGER = "challenger"
ROLES = (CHAMPION, PREVIOUS_CHAMPION, CHALLENGER)

EVENT_REGISTER = "register"
EVENT_PROMOTE = "promote"
EVENT_ROLLBACK = "rollback"


class RegistryError(RuntimeError):
    """Invalid registry operation (unknown version, nothing to roll back to, ...)."""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _loads(value: Any, default: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return default if value is None else value


@dataclass
class ModelVersion:
    commit_id: str
    model_name: str
    version: str
    metrics: Dict[str, Any]
    params: Dict[str, Any]
    data_commit: str
    git_sha: str
    aim_run_hash: str
    dagster_run_id: str
    sha256: str
    size_bytes: int
    created_at: str
    message: str
    tags: List[str] = field(default_factory=list)
    uri: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class ModelRegistry:
    """lakeFS-backed champion/challenger registry."""

    def __init__(self, store: Any, branch: str = "model-registry", source_branch: str = "main"):
        self.store = store
        self.branch = branch
        self.source_branch = source_branch
        self.store.ensure_branch(branch, source_branch)

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def tag_name(model_name: str, role: str) -> str:
        if role not in ROLES:
            raise ValueError(f"unknown role '{role}'")
        return f"{model_name}-{role}"

    @staticmethod
    def _prefix(model_name: str) -> str:
        return f"models/{model_name}"

    def _role_commits(self, model_name: str) -> Dict[str, Optional[str]]:
        return {role: self.store.get_tag(self.tag_name(model_name, role)) for role in ROLES}

    def _to_version(self, commit: Dict[str, Any], roles: Optional[Dict[str, Optional[str]]] = None) -> ModelVersion:
        md = commit.get("metadata", {})
        name = md.get("model_name", "")
        roles = roles if roles is not None else self._role_commits(name)
        created = commit.get("creation_date")
        created_at = (
            datetime.fromtimestamp(created, timezone.utc).isoformat().replace("+00:00", "Z")
            if isinstance(created, (int, float)) else str(created or md.get("registered_at", ""))
        )
        return ModelVersion(
            commit_id=commit["id"],
            model_name=name,
            version=md.get("version", ""),
            metrics=_loads(md.get("metrics"), {}),
            params=_loads(md.get("params"), {}),
            data_commit=md.get("data_commit", ""),
            git_sha=md.get("git_sha", ""),
            aim_run_hash=md.get("aim_run_hash", ""),
            dagster_run_id=md.get("dagster_run_id", ""),
            sha256=md.get("sha256", ""),
            size_bytes=int(md.get("size_bytes", 0) or 0),
            created_at=created_at,
            message=commit.get("message", ""),
            tags=[role for role, cid in roles.items() if cid == commit["id"]],
            uri=self.store.uri(commit["id"], f"{self._prefix(name)}/model.pkl"),
        )

    def _model_commits(self, model_name: str, event: Optional[str] = None, amount: int = 1000) -> List[Dict[str, Any]]:
        try:
            commits = self.store.log(self.branch, amount=amount)
        except RefNotFound:
            return []
        out = []
        for c in commits:
            md = c.get("metadata", {})
            if md.get("model_name") != model_name:
                continue
            if event and md.get("event") != event:
                continue
            out.append(c)
        return out

    def next_version(self, model_name: str) -> str:
        return f"v{len(self._model_commits(model_name, EVENT_REGISTER)) + 1}"

    # -- registration ---------------------------------------------------------
    def register_model(
        self,
        model_name: str,
        model: Any,
        metrics: Dict[str, Any],
        model_card: str,
        data_commit: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        git_sha: str = "",
        aim_run_hash: str = "",
        dagster_run_id: str = "",
        data_repository: str = "",
        data_branch: str = "main",
        extra_metadata: Optional[Dict[str, Any]] = None,
        tag_as_challenger: bool = True,
    ) -> ModelVersion:
        """
        Commit model.pkl + metrics.json + model_card.md + data commit reference
        as one lakeFS commit and (by default) tag it as the challenger.
        ``model`` may be an estimator object or a path to a joblib/pickle file.
        """
        if isinstance(model, (str, os.PathLike)):
            import joblib
            model = joblib.load(model)
        model_bytes = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
        sha256 = hashlib.sha256(model_bytes).hexdigest()
        version = self.next_version(model_name)
        prefix = self._prefix(model_name)
        data_ref = {
            "commit_id": data_commit,
            "repository": data_repository or getattr(self.store, "repository", ""),
            "branch": data_branch,
            "uri": f"lakefs://{data_repository or getattr(self.store, 'repository', '')}/{data_commit}/processed/features_ready.csv",
        }
        metrics_doc = {"model_name": model_name, "version": version, "metrics": metrics, "params": params or {}}

        self.store.upload_object(self.branch, f"{prefix}/model.pkl", model_bytes)
        self.store.upload_object(self.branch, f"{prefix}/metrics.json", json.dumps(metrics_doc, indent=2, default=str).encode())
        self.store.upload_object(self.branch, f"{prefix}/model_card.md", model_card.encode())
        self.store.upload_object(self.branch, f"{prefix}/data_commit.json", json.dumps(data_ref, indent=2).encode())

        metadata = {
            "event": EVENT_REGISTER,
            "model_name": model_name,
            "version": version,
            "data_commit": data_commit,
            "git_sha": git_sha,
            "aim_run_hash": aim_run_hash,
            "dagster_run_id": dagster_run_id,
            "sha256": sha256,
            "size_bytes": str(len(model_bytes)),
            "metrics": metrics,
            "params": params or {},
            "registered_at": _utcnow(),
            **(extra_metadata or {}),
        }
        commit = self.store.commit(self.branch, f"register {model_name} {version}", metadata)
        if tag_as_challenger:
            self.store.create_tag(self.tag_name(model_name, CHALLENGER), commit["id"], force=True)
        return self._to_version(commit)

    # -- lookups ------------------------------------------------------------------
    def get_version(self, model_name: str, commit_id: str) -> ModelVersion:
        try:
            commit = self.store.get_commit(commit_id)
        except RefNotFound as exc:
            raise RegistryError(f"unknown version {commit_id}") from exc
        md = commit.get("metadata", {})
        if md.get("model_name") != model_name or md.get("event") != EVENT_REGISTER:
            raise RegistryError(f"commit {commit_id} is not a registered version of '{model_name}'")
        return self._to_version(commit)

    def _get_role(self, model_name: str, role: str) -> Optional[ModelVersion]:
        cid = self.store.get_tag(self.tag_name(model_name, role))
        return self.get_version(model_name, cid) if cid else None

    def get_champion(self, model_name: str) -> Optional[ModelVersion]:
        return self._get_role(model_name, CHAMPION)

    def get_challenger(self, model_name: str) -> Optional[ModelVersion]:
        return self._get_role(model_name, CHALLENGER)

    def get_previous_champion(self, model_name: str) -> Optional[ModelVersion]:
        return self._get_role(model_name, PREVIOUS_CHAMPION)

    def read_artifact(self, model_name: str, commit_id: str, filename: str) -> bytes:
        return self.store.get_object(commit_id, f"{self._prefix(model_name)}/{filename}")

    def load_model(self, model_name: str, commit_id: str) -> Any:
        # Only unpickle artifacts written by this registry (trusted lakeFS branch).
        return pickle.loads(self.read_artifact(model_name, commit_id, "model.pkl"))  # nosec B301 - own registry branch

    def read_model_card(self, model_name: str, commit_id: str) -> str:
        return self.read_artifact(model_name, commit_id, "model_card.md").decode()

    # -- lifecycle transitions ----------------------------------------------------
    def _record_event(self, model_name: str, event: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        ts = _utcnow()
        record = {"event": event, "model_name": model_name, "timestamp": ts, **payload}
        safe_ts = ts.replace(":", "").replace(".", "")
        self.store.upload_object(self.branch, f"{self._prefix(model_name)}/events/{safe_ts}-{event}.json",
                                 json.dumps(record, indent=2, default=str).encode())
        return self.store.commit(self.branch, f"{event} {model_name}: {payload.get('reason', '')}".strip(), {
            "model_name": model_name, **{k: v for k, v in record.items() if k != "model_name"},
        })

    def promote(
        self,
        model_name: str,
        commit_id: Optional[str] = None,
        *,
        approver: str,
        reason: str,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Make ``commit_id`` (default: current challenger) the champion. The old
        champion is re-tagged ``previous-champion``. Approver and reason are
        written to the promotion commit's lakeFS metadata.
        """
        if not approver or not reason:
            raise RegistryError("promotion requires an approver and a reason")
        if commit_id is None:
            challenger = self.get_challenger(model_name)
            if challenger is None:
                raise RegistryError(f"no challenger registered for '{model_name}'")
            commit_id = challenger.commit_id
        target = self.get_version(model_name, commit_id)
        current = self.get_champion(model_name)
        if current and current.commit_id == target.commit_id:
            raise RegistryError(f"{target.version} is already the champion of '{model_name}'")

        event_commit = self._record_event(model_name, EVENT_PROMOTE, {
            "promoted_commit": target.commit_id,
            "promoted_version": target.version,
            "previous_champion": current.commit_id if current else "",
            "previous_version": current.version if current else "",
            "approver": approver,
            "reason": reason,
            **(extra_metadata or {}),
        })
        if current:
            self.store.create_tag(self.tag_name(model_name, PREVIOUS_CHAMPION), current.commit_id, force=True)
        self.store.create_tag(self.tag_name(model_name, CHAMPION), target.commit_id, force=True)
        if self.store.get_tag(self.tag_name(model_name, CHALLENGER)) == target.commit_id:
            self.store.delete_tag(self.tag_name(model_name, CHALLENGER))
        return {
            "event": EVENT_PROMOTE,
            "event_commit": event_commit["id"],
            "champion": target.commit_id,
            "champion_version": target.version,
            "previous_champion": current.commit_id if current else None,
            "approver": approver,
            "reason": reason,
        }

    def rollback(self, model_name: str, *, approver: str, reason: str) -> Dict[str, Any]:
        """
        Swap champion and previous-champion. The demoted model stays tagged as
        previous-champion, so a rollback can itself be rolled back.
        """
        if not approver or not reason:
            raise RegistryError("rollback requires an approver and a reason")
        current = self.get_champion(model_name)
        previous = self.get_previous_champion(model_name)
        if previous is None:
            raise RegistryError(f"no previous champion to roll back to for '{model_name}'")
        event_commit = self._record_event(model_name, EVENT_ROLLBACK, {
            "restored_commit": previous.commit_id,
            "restored_version": previous.version,
            "demoted_commit": current.commit_id if current else "",
            "demoted_version": current.version if current else "",
            "approver": approver,
            "reason": reason,
        })
        self.store.create_tag(self.tag_name(model_name, CHAMPION), previous.commit_id, force=True)
        if current:
            self.store.create_tag(self.tag_name(model_name, PREVIOUS_CHAMPION), current.commit_id, force=True)
        else:
            self.store.delete_tag(self.tag_name(model_name, PREVIOUS_CHAMPION))
        return {
            "event": EVENT_ROLLBACK,
            "event_commit": event_commit["id"],
            "champion": previous.commit_id,
            "champion_version": previous.version,
            "demoted": current.commit_id if current else None,
            "approver": approver,
            "reason": reason,
        }

    # -- history --------------------------------------------------------------------
    def list_versions(self, model_name: str) -> List[ModelVersion]:
        roles = self._role_commits(model_name)
        return [self._to_version(c, roles) for c in self._model_commits(model_name, EVENT_REGISTER)]

    def list_history(self, model_name: str, limit: int = 100) -> List[Dict[str, Any]]:
        """All registry events for ``model_name`` (register/promote/rollback), newest first."""
        roles = self._role_commits(model_name)
        events = []
        for c in self._model_commits(model_name)[:limit]:
            md = c.get("metadata", {})
            entry = {
                "commit_id": c["id"],
                "event": md.get("event", ""),
                "message": c.get("message", ""),
                "creation_date": c.get("creation_date"),
                "metadata": {k: _loads(v, v) for k, v in md.items()},
            }
            if entry["event"] == EVENT_REGISTER:
                entry["version"] = md.get("version", "")
                entry["tags"] = [role for role, cid in roles.items() if cid == c["id"]]
            events.append(entry)
        return events
