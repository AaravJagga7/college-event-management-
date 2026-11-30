"""
Every request made through the dashboard, shown on the Live tab as it happens.

A single request is too little to measure drift, so each one is compared with the past data straight away: for every
numeric input, the share of past values below it. Kept in memory only.
"""

import threading
import time
from collections import Counter, deque
from functools import lru_cache
from typing import Any, Deque, Dict, List, Mapping

import pandas as pd

KINDS = ["booking", "teacher suggestion", "conference team", "duty allotted", "duty released", "mail sent"]
RARE = 2.5                       # a value in the lowest or highest 2.5% of past values is called unusual
_lock = threading.Lock()
_recent: Deque[Dict[str, Any]] = deque(maxlen=25)
_counts: Counter = Counter()
_sequence = 0


@lru_cache(maxsize=8)
def _past(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def compare(values: Mapping[str, Any], past_path: str, labels: Mapping[str, str]) -> List[Dict[str, Any]]:
    """Where each of the named inputs falls among past values (empty if there is no past data)."""
    try:
        past = _past(past_path)
    except OSError:
        return []
    out = []
    for column, label in labels.items():
        if column not in past.columns or values.get(column) is None:
            continue
        history, value = past[column].dropna(), float(values[column])
        below, above = 100 * float((history < value).mean()), 100 * float((history > value).mean())
        # nothing (or almost nothing) in the past lies beyond it, and it is not simply the most common edge value
        tied = 100 - below - above
        unusual = (above < RARE and below + tied / 2 > 100 - RARE) or (below < RARE and above + tied / 2 > 100 - RARE)
        out.append({"input": label, "value": round(value, 3), "higher_than_pct": round(below, 1), "unusual": unusual})
    return out


def record(kind: str, title: str, result: str, inputs: List[Dict[str, Any]] = ()) -> None:
    global _sequence
    with _lock:
        _sequence += 1
        _counts[kind] += 1
        _recent.appendleft({"id": _sequence, "time": time.time(), "kind": kind, "title": title, "result": result,
                            "inputs": list(inputs)})


def snapshot() -> Dict[str, Any]:
    with _lock:
        return {"total": sum(_counts.values()), "latest_id": _sequence,
                "counts": {kind: _counts[kind] for kind in KINDS}, "recent": list(_recent)}


def reset() -> None:
    with _lock:
        _recent.clear()
        _counts.clear()
