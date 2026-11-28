"""
lakeFS object store abstraction.

Two interchangeable backends expose the same small surface used by the model
registry and monitoring (upload -> commit -> tag, read by any ref):

* ``LakeFSClientStore``  wraps the live ``lakefs_client`` SDK (the same SDK
  ``lakefs_versioning.LakeFSManager`` connects with).
* ``LocalLakeFSStore``   an offline emulation with the same semantics
  (branches with staging areas, immutable commit snapshots, tags, refs that
  resolve from branch / tag / commit id). It mirrors the existing offline
  ledger fallback so the platform keeps working without a lakeFS server.

``make_store`` picks the live backend when ``LakeFSManager`` reports a live
connection, otherwise the local one.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional


class RefNotFound(KeyError):
    """Raised when a branch, tag, commit or object path does not exist."""


def _stringify_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """lakeFS commit metadata is a flat str -> str map; JSON-encode anything else."""
    out: Dict[str, str] = {}
    for key, value in (metadata or {}).items():
        if value is None:
            continue
        out[str(key)] = value if isinstance(value, str) else json.dumps(value, default=str, sort_keys=True)
    return out


class LocalLakeFSStore:
    """Filesystem emulation of lakeFS branches, commits and tags."""

    def __init__(self, root: str = os.path.join(".lakefs", "store"), repository: str = "college-event-data"):
        self.root = root
        self.repository = repository
        self._blobs = os.path.join(root, "blobs")
        self._state_path = os.path.join(root, "state.json")
        self._lock = threading.RLock()
        os.makedirs(self._blobs, exist_ok=True)
        if not os.path.isfile(self._state_path):
            self._write_state({"branches": {}, "commits": {}, "tags": {}})

    # -- state persistence -------------------------------------------------
    def _read_state(self) -> Dict[str, Any]:
        with open(self._state_path, "r") as f:
            return json.load(f)

    def _write_state(self, state: Dict[str, Any]) -> None:
        tmp = self._state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp, self._state_path)

    def _resolve(self, state: Dict[str, Any], ref: str) -> Optional[str]:
        """Resolve a branch name, tag or commit id (or unique prefix) to a commit id."""
        if ref in state["branches"]:
            return state["branches"][ref]["head"]
        if ref in state["tags"]:
            return state["tags"][ref]
        if ref in state["commits"]:
            return ref
        matches = [cid for cid in state["commits"] if cid.startswith(ref)] if len(ref) >= 6 else []
        return matches[0] if len(matches) == 1 else None

    # -- public API ----------------------------------------------------------
    def ensure_branch(self, branch: str, source: Optional[str] = None) -> None:
        with self._lock:
            state = self._read_state()
            if branch not in state["branches"]:
                head = self._resolve(state, source) if source else None
                state["branches"][branch] = {"head": head, "staged": {}}
                self._write_state(state)

    def upload_object(self, branch: str, path: str, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        blob_path = os.path.join(self._blobs, digest)
        if not os.path.isfile(blob_path):
            with open(blob_path, "wb") as f:
                f.write(data)
        with self._lock:
            state = self._read_state()
            state["branches"].setdefault(branch, {"head": None, "staged": {}})
            state["branches"][branch]["staged"][path.lstrip("/")] = digest
            self._write_state(state)
        return digest

    def commit(self, branch: str, message: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._lock:
            state = self._read_state()
            if branch not in state["branches"]:
                raise RefNotFound(f"branch '{branch}' does not exist")
            br = state["branches"][branch]
            if not br["staged"]:
                raise ValueError(f"no changes staged on branch '{branch}'")
            parent = br["head"]
            tree = dict(state["commits"][parent]["tree"]) if parent else {}
            tree.update(br["staged"])
            created = time.time()
            payload = json.dumps([self.repository, branch, parent, message, tree, created], sort_keys=True)
            commit_id = hashlib.sha256(payload.encode()).hexdigest()
            commit = {
                "id": commit_id,
                "parents": [parent] if parent else [],
                "message": message,
                "metadata": _stringify_metadata(metadata),
                "creation_date": int(created),
                "committer": os.getenv("USER", "pipeline-executor"),
                "branch": branch,
                "tree": tree,
            }
            state["commits"][commit_id] = commit
            br["head"] = commit_id
            br["staged"] = {}
            self._write_state(state)
            return {k: v for k, v in commit.items() if k != "tree"}

    def get_commit(self, commit_id: str) -> Dict[str, Any]:
        state = self._read_state()
        cid = self._resolve(state, commit_id)
        if not cid:
            raise RefNotFound(f"commit '{commit_id}' not found")
        return {k: v for k, v in state["commits"][cid].items() if k != "tree"}

    def log(self, ref: str, amount: int = 100) -> List[Dict[str, Any]]:
        """Commits reachable from ``ref``, newest first."""
        state = self._read_state()
        cid = self._resolve(state, ref)
        out: List[Dict[str, Any]] = []
        while cid and len(out) < amount:
            c = state["commits"][cid]
            out.append({k: v for k, v in c.items() if k != "tree"})
            cid = c["parents"][0] if c["parents"] else None
        return out

    def get_object(self, ref: str, path: str) -> bytes:
        state = self._read_state()
        cid = self._resolve(state, ref)
        if not cid:
            raise RefNotFound(f"ref '{ref}' not found")
        digest = state["commits"][cid]["tree"].get(path.lstrip("/"))
        if not digest:
            raise RefNotFound(f"object '{path}' not found at ref '{ref}'")
        with open(os.path.join(self._blobs, digest), "rb") as f:
            return f.read()

    def create_tag(self, tag: str, ref: str, force: bool = False) -> str:
        with self._lock:
            state = self._read_state()
            cid = self._resolve(state, ref)
            if not cid:
                raise RefNotFound(f"ref '{ref}' not found")
            if tag in state["tags"] and not force:
                raise ValueError(f"tag '{tag}' already exists")
            state["tags"][tag] = cid
            self._write_state(state)
            return cid

    def delete_tag(self, tag: str) -> None:
        with self._lock:
            state = self._read_state()
            state["tags"].pop(tag, None)
            self._write_state(state)

    def get_tag(self, tag: str) -> Optional[str]:
        return self._read_state()["tags"].get(tag)

    def uri(self, ref: str, path: str) -> str:
        return f"lakefs://{self.repository}/{ref}/{path.lstrip('/')}"


class LakeFSClientStore:
    """Adapter over the live lakeFS SDK ``LakeFSClient`` (``lakefs_sdk``, or legacy ``lakefs_client``)."""

    def __init__(self, client: Any, repository: str):
        self.client = client
        self.repository = repository

    @staticmethod
    def _is_not_found(exc: Exception) -> bool:
        return getattr(exc, "status", None) == 404

    @staticmethod
    def _model(model_cls_name: str, **kwargs: Any) -> Any:
        """Build an SDK request model when available; plain dicts otherwise."""
        for module in ("lakefs_sdk.models", "lakefs_client.models"):
            try:
                import importlib
                return getattr(importlib.import_module(module), model_cls_name)(**kwargs)
            except (ImportError, AttributeError):
                continue
        return kwargs

    @staticmethod
    def _commit_dict(c: Any) -> Dict[str, Any]:
        return {
            "id": c.id,
            "parents": list(getattr(c, "parents", []) or []),
            "message": c.message,
            "metadata": dict(getattr(c, "metadata", {}) or {}),
            "creation_date": getattr(c, "creation_date", None),
            "committer": getattr(c, "committer", ""),
        }

    def ensure_branch(self, branch: str, source: Optional[str] = "main") -> None:
        try:
            self.client.branches_api.get_branch(repository=self.repository, branch=branch)
        except Exception as exc:
            if not self._is_not_found(exc):
                raise
            self.client.branches_api.create_branch(
                repository=self.repository,
                branch_creation=self._model("BranchCreation", name=branch, source=source or "main"),
            )

    def upload_object(self, branch: str, path: str, data: bytes) -> str:
        self.client.objects_api.upload_object(repository=self.repository, branch=branch, path=path.lstrip("/"),
                                              content=bytes(data))
        return hashlib.sha256(data).hexdigest()

    def commit(self, branch: str, message: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        res = self.client.commits_api.commit(
            repository=self.repository,
            branch=branch,
            commit_creation=self._model("CommitCreation", message=message, metadata=_stringify_metadata(metadata)),
        )
        return self._commit_dict(res)

    def get_commit(self, commit_id: str) -> Dict[str, Any]:
        try:
            return self._commit_dict(self.client.commits_api.get_commit(repository=self.repository, commit_id=commit_id))
        except Exception as exc:
            if self._is_not_found(exc):
                raise RefNotFound(commit_id) from exc
            raise

    def log(self, ref: str, amount: int = 100) -> List[Dict[str, Any]]:
        res = self.client.refs_api.log_commits(repository=self.repository, ref=ref, amount=amount)
        return [self._commit_dict(c) for c in res.results]

    def get_object(self, ref: str, path: str) -> bytes:
        try:
            obj = self.client.objects_api.get_object(repository=self.repository, ref=ref, path=path.lstrip("/"))
        except Exception as exc:
            if self._is_not_found(exc):
                raise RefNotFound(f"{ref}:{path}") from exc
            raise
        return obj.read() if hasattr(obj, "read") else bytes(obj)

    def create_tag(self, tag: str, ref: str, force: bool = False) -> str:
        if force:
            self.delete_tag(tag)
        res = self.client.tags_api.create_tag(
            repository=self.repository, tag_creation=self._model("TagCreation", id=tag, ref=ref)
        )
        return getattr(res, "commit_id", ref)

    def delete_tag(self, tag: str) -> None:
        try:
            self.client.tags_api.delete_tag(repository=self.repository, tag=tag)
        except Exception as exc:
            if not self._is_not_found(exc):
                raise

    def get_tag(self, tag: str) -> Optional[str]:
        try:
            return self.client.tags_api.get_tag(repository=self.repository, tag=tag).commit_id
        except Exception as exc:
            if self._is_not_found(exc):
                return None
            raise

    def uri(self, ref: str, path: str) -> str:
        return f"lakefs://{self.repository}/{ref}/{path.lstrip('/')}"


def make_store(manager: Any = None, local_root: Optional[str] = None):
    """
    Build a store from a ``lakefs_versioning.LakeFSManager``. Uses the live SDK
    client when the manager is connected, else the offline local store.
    """
    if manager is None:
        from lakefs_versioning import LakeFSManager
        manager = LakeFSManager()
    if getattr(manager, "is_connected", False) and getattr(manager, "client", None) is not None:
        return LakeFSClientStore(manager.client, manager.repository)
    root = local_root or os.getenv("LAKEFS_LOCAL_STORE", os.path.join(".lakefs", "store"))
    return LocalLakeFSStore(root=root, repository=manager.repository)
