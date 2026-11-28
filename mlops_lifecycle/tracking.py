"""
Experiment-tracking helpers: git SHA lookup, a fault-tolerant Aim run wrapper,
and per-step (per-tree / per-boosting-stage) learning curves.
"""

from __future__ import annotations

import os
import subprocess
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

AIM_REPO = os.getenv("AIM_REPO", ".aim")
AIM_EXPERIMENT = os.getenv("AIM_EXPERIMENT", "rvce_8th_mile")


def get_git_sha(short: bool = False) -> str:
    """Current commit SHA (``GIT_SHA`` env wins, for CI/containers). Suffix ``-dirty`` if the tree has changes."""
    env_sha = os.getenv("GIT_SHA")
    if env_sha:
        return env_sha[:12] if short else env_sha
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return "unknown"
    sha = sha[:12] if short else sha
    return f"{sha}-dirty" if dirty else sha


class AimRunLogger:
    """
    Thin wrapper around ``aim.Run``. Tracking failures (locked repo, Aim not
    installed) are logged as warnings and never fail training.
    """

    def __init__(self, name: str, experiment: str = AIM_EXPERIMENT, repo: str = AIM_REPO,
                 run_factory: Any = None, logger: Any = None):
        self.hash = ""
        self.error: Optional[str] = None
        self._logger = logger
        self._run = None
        try:
            if run_factory is None:
                from aim import Run as run_factory  # noqa: N813
            self._run = run_factory(repo=repo, experiment=experiment)
            self._run.name = name
            self.hash = self._run.hash
        except Exception as exc:  # pragma: no cover - exercised via mocks
            self._fail(exc)

    def _fail(self, exc: Exception) -> None:
        self.error = str(exc)
        if self._logger is not None:
            self._logger.warning(f"Aim tracking notice: {exc}")
        self._run = None

    @property
    def active(self) -> bool:
        return self._run is not None

    def set(self, key: str, value: Any) -> None:
        if self._run is None:
            return
        try:
            self._run[key] = value
        except Exception as exc:
            self._fail(exc)

    def log_params(self, params: Dict[str, Any]) -> None:
        self.set("hparams", {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in params.items()})

    def track(self, value: float, name: str, step: Optional[int] = None, context: Optional[Dict[str, Any]] = None) -> None:
        if self._run is None or value is None or (isinstance(value, float) and np.isnan(value)):
            return
        try:
            self._run.track(float(value), name=name, step=step, context=context or {})
        except Exception as exc:
            self._fail(exc)

    def track_series(self, series: Dict[str, Sequence[float]], steps: Sequence[int], context: Optional[Dict[str, Any]] = None) -> None:
        for metric_name, values in series.items():
            for step, value in zip(steps, values):
                self.track(value, name=metric_name, step=int(step), context=context)

    def track_metrics(self, metrics: Dict[str, float], step: Optional[int] = None, context: Optional[Dict[str, Any]] = None) -> None:
        for metric_name, value in metrics.items():
            if isinstance(value, (int, float)):
                self.track(value, name=metric_name, step=step, context=context)

    def close(self) -> None:
        if self._run is None:
            return
        try:
            self._run.close()
        except Exception as exc:
            self._fail(exc)

    def __enter__(self) -> "AimRunLogger":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def forest_checkpoints(n_estimators: int, n_points: int = 15) -> List[int]:
    return sorted({max(1, int(round(x))) for x in np.linspace(1, n_estimators, n_points)})


def staged_classifier_metrics(model: Any, X: Any, y: Iterable[int], checkpoints: Optional[List[int]] = None) -> Dict[str, Any]:
    """
    Per-step learning curve for tree ensembles.

    * Gradient boosting: ``staged_predict_proba`` (one step per boosting stage).
    * Random forest / bagging: averaged ``predict_proba`` of the first k trees,
      which is exactly the forest's prediction if it had k trees.
    Returns {"steps": [...], "accuracy": [...], "f1": [...], "roc_auc": [...]}.
    """
    y = np.asarray(list(y))
    X_arr = X.values if hasattr(X, "values") else np.asarray(X)
    steps: List[int] = []
    probas: List[np.ndarray] = []

    if hasattr(model, "staged_predict_proba"):
        n = getattr(model, "n_estimators_", getattr(model, "n_estimators", 1))
        wanted = set(checkpoints or forest_checkpoints(n))
        for i, p in enumerate(model.staged_predict_proba(X), start=1):
            if i in wanted:
                steps.append(i)
                probas.append(p[:, 1])
    elif hasattr(model, "estimators_"):
        trees = model.estimators_
        cumulative = np.zeros(len(y))
        wanted = set(checkpoints or forest_checkpoints(len(trees)))
        for i, tree in enumerate(trees, start=1):
            cumulative += tree.predict_proba(X_arr)[:, 1]
            if i in wanted:
                steps.append(i)
                probas.append(cumulative / i)
    else:
        steps, probas = [1], [model.predict_proba(X)[:, 1]]

    out: Dict[str, Any] = {"steps": steps, "accuracy": [], "f1": [], "roc_auc": []}
    for p in probas:
        pred = (p >= 0.5).astype(int)
        out["accuracy"].append(float(accuracy_score(y, pred)))
        out["f1"].append(float(f1_score(y, pred, zero_division=0)))
        out["roc_auc"].append(float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"))
    return out
