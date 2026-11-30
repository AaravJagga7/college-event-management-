"""
Live data drift and model drift, computed from the bookings that actually pass through the dashboard.

* Every prediction made by the app adds its inputs to a rolling window.
* "Generated batches" are test bookings built from the (synthetic) dataset, optionally changed in a named way.
* Rows are kept apart so scores stay honest. For each model, half of the rows it never trained on are reserved for
  scoring only; batches are drawn from other rows and may be used for retraining. Model quality "now" is measured on
  the reserved rows, changed the same way as the bookings currently in the window.
"""

import threading
import time
from collections import Counter, deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import pandas as pd
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split

from app import live_models
from app.config import settings
from mlops_lifecycle import drift_analysis as drift

WINDOW, MIN_ROWS, ERROR_LIMIT = 300, 100, 1.2
SCENARIOS = ["Normal"] + drift.SCENARIOS
FLAGS = ["room_usage_count", "faculty_event_count"]          # filled with fixed defaults by the booking form
_lock = threading.Lock()
_inputs: Deque[Dict[str, Any]] = deque(maxlen=WINDOW)
_conditions: Deque[Tuple[str, float]] = deque(maxlen=WINDOW)   # (scenario, severity) of each generated booking
_all_labelled: Deque[pd.Series] = deque(maxlen=2000)        # kept for retraining
_history: Deque[Dict[str, Any]] = deque(maxlen=60)
_counts = {"bookings": 0, "generated": 0}
_charted: List[Any] = []                                      # what the newest history point was calculated from
_measured: Dict[Any, Tuple] = {}                              # newest measurement, so repeated reads cost nothing


def reference() -> pd.DataFrame:
    return pd.read_csv(settings.feature_store_path)


def holdout(table: pd.DataFrame, task: str):
    return train_test_split(table, test_size=0.2, random_state=42,
                            stratify=table["TARGET_accept"] if task == "approval" else None)


def reset() -> None:
    with _lock:
        for store in (_inputs, _conditions, _all_labelled, _history):
            store.clear()
        _charted.clear()
        _measured.clear()
        _counts.update(bookings=0, generated=0)


def observe(features: Dict[str, Any]) -> None:
    """Called for each booking the app predicts."""
    with _lock:
        _inputs.append(dict(features))
        _counts["bookings"] += 1


def window_size() -> int:
    with _lock:
        return len(_inputs)


def reserved(table: pd.DataFrame, task: str) -> pd.DataFrame:
    """Scoring rows: never used to train the served model, the batches or any candidate."""
    return holdout(table, task)[1].sort_index().iloc[::2]


def batch_pool(table: pd.DataFrame) -> pd.DataFrame:
    unseen = set(holdout(table, "approval")[1].index) | set(holdout(table, "attendance")[1].index)
    scoring = set().union(*(reserved(table, task).index for task in drift.TARGETS))
    return table.loc[sorted(unseen - scoring)]


def changed(frame: pd.DataFrame, scenario: str, severity: float) -> pd.DataFrame:
    return frame if scenario == "Normal" else drift.scenario(frame.reset_index(drop=True), scenario, severity)


def add_batch(scenario: str, size: int = 60, severity: float = 0.5, seed: Optional[int] = None) -> int:
    """Test bookings drawn from the batch pool, changed as the scenario says."""
    rows = changed(batch_pool(reference()).sample(n=size, replace=True, random_state=seed), scenario, severity)
    with _lock:
        for _, row in rows.iterrows():
            _inputs.append(row.to_dict())
            _conditions.append((scenario, severity))
            _all_labelled.append(row)
        _counts["generated"] += len(rows)
    return len(rows)


def labelled_rows() -> pd.DataFrame:
    with _lock:
        return pd.DataFrame(list(_all_labelled))


def conditions_seen() -> List[Tuple[str, float]]:
    """Distinct changed conditions among the bookings kept for retraining."""
    with _lock:
        return sorted(set(_conditions) - {("Normal", s) for _, s in _conditions})


def quality(table: pd.DataFrame, state: Dict[str, Any], slot: str, mix: Dict[Tuple[str, float], int]) -> Dict[str, float]:
    """Score on the reserved rows under each condition, weighted by how many window bookings had it."""
    total = sum(mix.values())
    out: Dict[str, float] = {}
    for task, target in drift.TARGETS.items():
        model = live_models.slot_model(state, slot, task)
        rows = reserved(table, task)
        for (scenario, severity), count in mix.items():
            frame = changed(rows, scenario, severity)
            predicted = model.predict(frame[list(model.feature_names_in_)])
            score = accuracy_score if task == "approval" else mean_absolute_error
            out[task] = out.get(task, 0.0) + float(score(frame[target], predicted)) * count / total
    return out


def baseline(state: Dict[str, Any], slot: str) -> Dict[str, float]:
    return quality(reference(), state, slot, {("Normal", 0.0): 1})


def input_drift(window: pd.DataFrame, table: pd.DataFrame) -> List[Dict[str, Any]]:
    columns = [c for c in drift.feature_columns(table) if c in window.columns]
    if any(window[c].nunique() == 1 for c in FLAGS if c in window.columns):
        columns = [c for c in columns if c not in FLAGS]
    values = [{"feature": c, "psi": drift.psi(table[c], window[c].dropna())} for c in columns]
    return sorted(values, key=lambda v: -v["psi"])


def advice(drifts: List[Dict[str, Any]], now: Dict[str, float], base: Dict[str, float]) -> List[str]:
    reasons = [f"{d['feature'].replace('_', ' ')} drifted (PSI {d['psi']:.2f})" for d in drifts if d["psi"] > drift.PSI_ALERT]
    for task in ("attendance", "budget"):
        if task in now and now[task] > ERROR_LIMIT * base[task]:
            reasons.append(f"{task} error is {now[task] / base[task]:.1f} times its starting error")
    if "approval" in now and now["approval"] < base["approval"] - 0.05:
        reasons.append(f"approval accuracy fell {100 * (base['approval'] - now['approval']):.0f} points")
    return reasons


def _measure(window: pd.DataFrame, mix: Counter, counts: Dict[str, int], state: Dict[str, Any]) -> Tuple:
    """(starting scores, input drift, scores now) for the bookings in the window."""
    slot = state["slots"].get(state["live"]) or {}
    key = (counts["bookings"], counts["generated"], state["live"], slot.get("version"))
    if key not in _measured:
        base = baseline(state, state["live"])
        drifts = input_drift(window, reference()) if len(window) >= MIN_ROWS else []
        now = quality(reference(), state, state["live"], mix) if sum(mix.values()) >= MIN_ROWS else {}
        _measured.clear()
        _measured[key] = (base, drifts, now)
    return _measured[key]


def frames() -> Tuple[pd.DataFrame, Counter, Dict[str, int]]:
    """A copy of the window, the conditions of its generated bookings and the counters."""
    with _lock:
        return pd.DataFrame(list(_inputs)), Counter(_conditions), dict(_counts)


def status() -> Dict[str, Any]:
    window, mix, counts = frames()
    state = live_models.read()
    base, drifts, now = _measure(window, mix, counts, state)
    ready = len(window) >= MIN_ROWS
    labelled = sum(mix.values())
    reasons = advice(drifts, now, base) if ready else []
    if ready:
        with _lock:
            key = [counts["bookings"], counts["generated"], state["live"]]
            if _charted != key:                      # a new point only for new data, however often the page refreshes
                _charted[:] = key
                # ratios are stored against the model that was live then, so a later release does not rewrite them
                _history.append({"time": time.time(), "max_psi": drifts[0]["psi"] if drifts else 0.0,
                                 **{f"{task}_ratio": value / base[task] for task, value in now.items() if base[task]}})
    return {"window": len(window), "labelled": labelled, "needed": MIN_ROWS, **counts, "drift": drifts,
            "quality": now, "baseline": base, "history": list(_history), "retrain_reasons": reasons,
            "psi_alert": drift.PSI_ALERT}
