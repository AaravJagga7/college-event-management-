"""
Loads the `production`-tagged models from the ClearML Model Registry, with a local cache fallback.

Every successful ClearML load writes the weights + a manifest to ``model_cache_dir``; if ClearML is
unreachable at startup or on /reload, the last cached production models are served instead.
Reloads build a complete new set first and then swap it in, so a failed reload never leaves the
service half-updated.
"""

import json
import os
import shutil
import threading
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

import joblib

MANIFEST = "manifest.json"


class ModelNotLoaded(RuntimeError):
    pass


class ModelStore:
    def __init__(self, model_names: Dict[str, str], cache_dir: str, project: str, tag: str = "production",
                 fetcher: Optional[Callable[[str, str, str], Dict[str, Any]]] = None, use_clearml: bool = True,
                 shadow_tag: Optional[str] = "challenger",
                 shadow_fetcher: Optional[Callable[[str, str, str], Optional[Dict[str, Any]]]] = None):
        self.model_names, self.cache_dir, self.project, self.tag = model_names, cache_dir, project, tag
        self.use_clearml = use_clearml
        self.shadow_tag = shadow_tag
        self._fetch = fetcher or self._fetch_from_clearml
        self._fetch_shadow = shadow_fetcher or self._fetch_shadow_from_clearml
        self._lock = threading.Lock()
        self._models: Dict[str, Any] = {}
        self._info: Dict[str, dict] = {}
        self._shadow: Dict[str, Any] = {}
        self._shadow_info: Dict[str, dict] = {}

    # -- sources -------------------------------------------------------------------
    def _fetch_from_clearml(self, key: str, name: str, project: str) -> Dict[str, Any]:
        from clearml import Model
        candidates = [m for m in Model.query_models(project_name=project, model_name=name, tags=[self.tag], max_results=5)
                      if m.name == name]
        if not candidates:
            raise ModelNotLoaded(f"no '{self.tag}' model named {name} in ClearML project {project!r}")
        m = candidates[0]
        return {"path": m.get_local_copy(raise_on_error=True), "model_id": m.id, "name": name,
                "lakefs_commit": m.get_metadata("lakefs_commit"), "metrics": json.loads(m.get_metadata("metrics") or "{}"),
                "tags": list(m.tags or [])}

    def _fetch_shadow_from_clearml(self, key: str, name: str, project: str) -> Optional[Dict[str, Any]]:
        """Newest `challenger` that is not production (shadow-scored, never returned to callers)."""
        from clearml import Model
        candidates = [m for m in Model.query_models(project_name=project, model_name=name, tags=[self.shadow_tag], max_results=5)
                      if m.name == name and self.tag not in (m.tags or [])]
        if not candidates:
            return None
        m = candidates[0]
        return {"path": m.get_local_copy(raise_on_error=True), "model_id": m.id, "name": name,
                "lakefs_commit": m.get_metadata("lakefs_commit"), "tags": list(m.tags or [])}

    def _load_shadows(self) -> Dict[str, str]:
        shadows, info, errors = {}, {}, {}
        if self.use_clearml and self.shadow_tag:
            for key, name in self.model_names.items():
                try:
                    entry = self._fetch_shadow(key, name, self.project)
                except Exception as exc:
                    errors[key] = str(exc)
                    continue
                if entry and entry["model_id"] != self._info.get(key, {}).get("model_id"):
                    shadows[key] = joblib.load(entry["path"])
                    info[key] = {"name": entry["name"], "model_id": entry["model_id"],
                                 "lakefs_commit": entry.get("lakefs_commit"), "loaded_at": _now()}
        with self._lock:
            self._shadow, self._shadow_info = shadows, info
        return errors

    def get_shadow(self, key: str):
        with self._lock:
            return (self._shadow[key], self._shadow_info[key]) if key in self._shadow else (None, None)

    def shadow_info(self) -> Dict[str, dict]:
        with self._lock:
            return {k: dict(v) for k, v in self._shadow_info.items()}

    def _cache_manifest(self) -> Dict[str, dict]:
        path = os.path.join(self.cache_dir, MANIFEST)
        if not os.path.isfile(path):
            return {}
        with open(path) as f:
            return json.load(f)

    def _write_cache(self, entries: Dict[str, dict]) -> None:
        os.makedirs(self.cache_dir, exist_ok=True)
        manifest = self._cache_manifest()
        for key, e in entries.items():
            dest = os.path.join(self.cache_dir, f"{key}-{e['model_id']}.pkl")
            if os.path.abspath(e["path"]) != os.path.abspath(dest):
                shutil.copyfile(e["path"], dest)
            manifest[key] = {k: v for k, v in e.items() if k != "path"} | {"file": os.path.basename(dest),
                                                                            "cached_at": _now()}
        tmp = os.path.join(self.cache_dir, MANIFEST + ".tmp")
        with open(tmp, "w") as f:
            json.dump(manifest, f, indent=2)
        os.replace(tmp, os.path.join(self.cache_dir, MANIFEST))

    # -- public --------------------------------------------------------------------
    def load(self) -> Dict[str, dict]:
        """(Re)load all models; per model ClearML first, else the local cache. Atomic swap."""
        new_models, new_info, fetched, errors = {}, {}, {}, {}
        manifest = self._cache_manifest()
        for key, name in self.model_names.items():
            entry, source = None, None
            if self.use_clearml:
                try:
                    entry, source = self._fetch(key, name, self.project), "clearml"
                    fetched[key] = entry
                except Exception as exc:
                    errors[key] = f"clearml: {exc}"
            if entry is None and key in manifest:
                entry = {**manifest[key], "path": os.path.join(self.cache_dir, manifest[key]["file"])}
                source = "cache"
            if entry is None:
                errors.setdefault(key, "no cached model")
                continue
            new_models[key] = joblib.load(entry["path"])
            new_info[key] = {"name": entry["name"], "model_id": entry["model_id"], "source": source,
                             "lakefs_commit": entry.get("lakefs_commit"), "metrics": entry.get("metrics", {}),
                             "loaded_at": _now()}
        if fetched:
            self._write_cache(fetched)
        with self._lock:
            # keep previously loaded models for keys that failed now (never downgrade to "nothing")
            for key in self.model_names:
                if key not in new_models and key in self._models:
                    new_models[key], new_info[key] = self._models[key], {**self._info[key], "stale": True}
            self._models, self._info = new_models, new_info
        shadow_errors = self._load_shadows()
        return {"loaded": {k: v["source"] for k, v in new_info.items()}, "errors": errors,
                "shadow": {k: v["model_id"] for k, v in self.shadow_info().items()},
                **({"shadow_errors": shadow_errors} if shadow_errors else {})}

    def get(self, key: str):
        with self._lock:
            if key not in self._models:
                raise ModelNotLoaded(f"model '{key}' is not loaded")
            return self._models[key], self._info[key]

    def info(self) -> Dict[str, dict]:
        with self._lock:
            return {k: dict(v) for k, v in self._info.items()}

    @property
    def ready(self) -> bool:
        with self._lock:
            return all(k in self._models for k in self.model_names)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
