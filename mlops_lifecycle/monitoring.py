"""
Production monitoring with Evidently 0.7.

For one task the monitor runs, against lakeFS reference data:

1. **Data drift**  ``DataDriftPreset`` on the model's input features (all production rows).
2. **Target drift** ``ValueDrift`` on the prediction column (always) and on the
   ground-truth target (once labels are available). Evidently 0.7 dropped
   ``TargetDriftPreset``; ``ValueDrift`` is its replacement.
3. **Performance** ``ClassificationPreset`` / ``RegressionPreset`` on the
   *labelled* subset only.

Delayed labels: predictions are joined to labels on ``request_id``. If fewer than
``min_labelled_rows`` predictions have labels, the performance report is
skipped and ``performance_status`` is ``pending_labels``. Drift metrics never wait
for labels.
"""

from __future__ import annotations

import io
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from mlops_lifecycle.governance import extract_drift_summary


@dataclass
class TaskSpec:
    task: str
    target: str
    kind: str  # "classification" | "regression"
    features: List[str]


def task_specs() -> Dict[str, TaskSpec]:
    from app.registry import ModelRegistry as KFRegistry
    fs = KFRegistry.FEATURE_SETS
    return {
        "approval": TaskSpec("approval", "TARGET_accept", "classification", fs["approval"]),
        "attendance": TaskSpec("attendance", "TARGET_registers", "regression", fs["attendance"]),
    }


@dataclass
class MonitoringResult:
    task: str
    n_current: int
    n_reference: int
    n_labelled: int
    label_coverage: float
    drift_share: Optional[float]
    drifted_columns: Optional[int]
    n_columns: int
    prediction_drift_score: Optional[float]
    target_drift_score: Optional[float]
    performance_status: str
    current_accuracy: Optional[float] = None
    current_f1: Optional[float] = None
    current_mae: Optional[float] = None
    current_r2: Optional[float] = None
    drifted_features: List[str] = field(default_factory=list)
    status: str = "ok"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def join_delayed_labels(predictions: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Left-join labels onto predictions; unlabelled rows keep ``label = NaN``."""
    if predictions.empty:
        return predictions.assign(label=pd.Series(dtype=float))
    if labels.empty:
        return predictions.assign(label=np.nan)
    return predictions.merge(labels[["request_id", "label"]], on="request_id", how="left")


def _metric(snapshot: Dict[str, Any], prefix: str, contains: str = "") -> Any:
    for m in snapshot.get("metrics", []):
        name = m.get("metric_name") or ""
        if name.startswith(prefix) and contains in name:
            return m.get("value")
    return None


def _drifted_features(snapshot: Dict[str, Any], features: List[str]) -> List[str]:
    out = []
    for m in snapshot.get("metrics", []):
        name = m.get("metric_name") or ""
        if not name.startswith("ValueDrift(column="):
            continue
        col = name[len("ValueDrift(column="):].split(",")[0]
        cfg = m.get("config", {})
        value, thr = m.get("value"), cfg.get("threshold", 0.05)
        method = (cfg.get("method") or name).lower()
        if col in features and value is not None:
            # p-value tests drift when value < threshold; distance metrics when value > threshold
            drifted = value < thr if "p_value" in method or "p_value" in name else value > thr
            if drifted:
                out.append(col)
    return out


def run_monitoring(
    spec: TaskSpec,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    reference_predictions: Optional[np.ndarray] = None,
    min_labelled_rows: int = 30,
) -> Dict[str, Any]:
    """
    ``current`` is the joined production log (features + ``prediction`` +
    ``label``). ``reference`` is the training data from lakeFS; when the champion
    model's predictions on it are supplied, prediction drift and the performance
    preset compare against the champion's own reference behaviour.
    Returns {"result": MonitoringResult, "snapshots": {name: Snapshot}}.
    """
    from evidently import BinaryClassification, DataDefinition, Dataset, Regression, Report
    from evidently.metrics import ValueDrift
    from evidently.presets import ClassificationPreset, DataDriftPreset, RegressionPreset

    features = [f for f in spec.features if f in current.columns and f in reference.columns]
    if current.empty:
        return {"result": MonitoringResult(spec.task, 0, len(reference), 0, 0.0, None, None, len(features), None, None,
                                           "no_data", status="no_data"), "snapshots": {}}

    ref = reference.copy()
    ref["prediction"] = reference_predictions if reference_predictions is not None else ref[spec.target]
    cur = current.copy()

    # -- 1+2: data drift + prediction drift on every production row -------------
    drift_def = DataDefinition(numerical_columns=features + ["prediction"])
    drift_report = Report([DataDriftPreset(columns=features), ValueDrift(column="prediction")])
    drift_snapshot = drift_report.run(Dataset.from_pandas(cur[features + ["prediction"]], data_definition=drift_def),
                                      Dataset.from_pandas(ref[features + ["prediction"]], data_definition=drift_def))
    drift_dict = drift_snapshot.dict()
    summary = extract_drift_summary(drift_dict)
    pred_drift = _metric(drift_dict, "ValueDrift(column=prediction")

    labelled = cur[cur["label"].notna()].copy() if "label" in cur.columns else cur.iloc[0:0]
    n_lab = len(labelled)
    result = MonitoringResult(
        task=spec.task, n_current=len(cur), n_reference=len(ref), n_labelled=n_lab,
        label_coverage=round(n_lab / len(cur), 4), drift_share=summary["drift_share"],
        drifted_columns=summary["drifted_columns"], n_columns=len(features),
        prediction_drift_score=float(pred_drift) if pred_drift is not None else None,
        target_drift_score=None, performance_status="pending_labels",
        drifted_features=_drifted_features(drift_dict, features),
    )
    snapshots = {"drift": drift_snapshot}

    # -- 2b+3: target drift + performance on the labelled subset ----------------
    if n_lab >= min_labelled_rows:
        labelled[spec.target] = labelled["label"]
        cols = features + [spec.target, "prediction"]
        if spec.kind == "classification":
            labelled[spec.target] = labelled[spec.target].astype(int)
            labelled["prediction"] = labelled["prediction"].astype(int)
            ref["prediction"] = ref["prediction"].astype(int)
            perf_def = DataDefinition(numerical_columns=features, categorical_columns=[spec.target, "prediction"],
                                      classification=[BinaryClassification(target=spec.target, prediction_labels="prediction")])
            preset = ClassificationPreset()
        else:
            perf_def = DataDefinition(numerical_columns=features + [spec.target, "prediction"],
                                      regression=[Regression(target=spec.target, prediction="prediction")])
            preset = RegressionPreset()
        perf_report = Report([preset, ValueDrift(column=spec.target)])
        perf_snapshot = perf_report.run(Dataset.from_pandas(labelled[cols], data_definition=perf_def),
                                        Dataset.from_pandas(ref[cols], data_definition=perf_def))
        perf = perf_snapshot.dict()
        snapshots["performance"] = perf_snapshot
        tgt = _metric(perf, f"ValueDrift(column={spec.target}")
        result.target_drift_score = float(tgt) if tgt is not None else None
        result.performance_status = "ok"
        if spec.kind == "classification":
            acc, f1 = _metric(perf, "Accuracy("), _metric(perf, "F1Score(")
            result.current_accuracy = float(acc) if acc is not None else None
            result.current_f1 = float(f1) if f1 is not None else None
        else:
            mae, r2 = _metric(perf, "MAE("), _metric(perf, "R2Score(")
            result.current_mae = float(mae["mean"] if isinstance(mae, dict) else mae) if mae is not None else None
            result.current_r2 = float(r2) if r2 is not None else None
    return {"result": result, "snapshots": snapshots}


def save_to_workspace(workspace_path: str, project_name: str, snapshots: Dict[str, Any], run_name: str) -> Dict[str, str]:
    """Store snapshots in a local Evidently workspace (browse with ``evidently ui --workspace <path>``)."""
    from evidently.ui.workspace import Workspace

    ws = Workspace.create(workspace_path)
    found = ws.search_project(project_name)
    project = found[0] if found else ws.create_project(project_name, description="RVCE production model monitoring")
    refs = {}
    for name, snap in snapshots.items():
        ref = ws.add_run(project.id, snap, include_data=False, name=f"{run_name}-{name}")
        refs[name] = str(getattr(ref, "id", ref))
    return {"project_id": str(project.id), **refs}


def snapshot_html(snapshot: Any) -> bytes:
    """Render a snapshot to standalone HTML bytes (for lakeFS upload)."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp:
        path = tmp.name
    try:
        snapshot.save_html(path)
        with open(path, "rb") as f:
            return f.read()
    finally:
        os.unlink(path)


def load_reference_from_lakefs(store: Any, data_commit: str, path: str = "processed/features_ready.csv",
                               fallback_path: str = "features_ready.csv") -> Dict[str, Any]:
    """Reference = training data at the champion's lakeFS data commit; falls back to the local file."""
    if data_commit:
        try:
            raw = store.get_object(data_commit, path)
            return {"df": pd.read_csv(io.BytesIO(raw)), "source": store.uri(data_commit, path)}
        except Exception as exc:  # offline ledger commits have no stored objects
            reason = f"{type(exc).__name__}: {exc}"
    else:
        reason = "no champion data commit"
    return {"df": pd.read_csv(fallback_path), "source": f"local:{fallback_path} (fallback: {reason})"}


def append_history(path: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")
