"""
Request / prediction log for the monitoring job.

Rows are buffered in memory and flushed as Parquet files partitioned by task
and date::

    <log_dir>/predictions/task=<task>/date=YYYY-MM-DD/part-<uuid>.parquet
    <log_dir>/labels/task=<task>/date=YYYY-MM-DD/part-<uuid>.parquet

Labels arrive later through ``POST /feedback`` and are joined to predictions on
``request_id`` by the monitoring asset (delayed labels).
"""

from __future__ import annotations

import glob
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

DEFAULT_LOG_DIR = os.path.join("reports", "prediction_logs")


class PredictionLogger:
    def __init__(self, log_dir: Optional[str] = None, flush_every: Optional[int] = None,
                 flush_interval_s: float = 30.0, enabled: Optional[bool] = None):
        self.log_dir = log_dir or os.getenv("PREDICTION_LOG_DIR", DEFAULT_LOG_DIR)
        self.flush_every = flush_every or int(os.getenv("PREDICTION_LOG_FLUSH_EVERY", "25"))
        self.flush_interval_s = flush_interval_s
        self.enabled = enabled if enabled is not None else os.getenv("PREDICTION_LOGGING", "true").lower() != "false"
        self._buffers: Dict[tuple, List[Dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self._last_flush = time.monotonic()

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def _append(self, kind: str, task: str, row: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._buffers.setdefault((kind, task), []).append(row)
            pending = sum(len(v) for v in self._buffers.values())
            due = pending >= self.flush_every or (time.monotonic() - self._last_flush) >= self.flush_interval_s
        if due:
            self.flush()

    def log_prediction(self, *, request_id: str, task: str, endpoint: str, features: Dict[str, Any],
                       prediction: float, probability: Optional[float], model_version: str,
                       model_commit: str, model_source: str, latency_ms: float) -> None:
        ts = self._now()
        row = {
            "request_id": request_id,
            "timestamp": ts,
            "task": task,
            "endpoint": endpoint,
            "model_version": model_version,
            "model_commit": model_commit,
            "model_source": model_source,
            "prediction": float(prediction),
            "prediction_proba": float(probability) if probability is not None else None,
            "latency_ms": float(latency_ms),
        }
        row.update({k: v for k, v in features.items() if k not in row})
        self._append("predictions", task, row)

    def log_label(self, *, request_id: str, task: str, label: float, label_timestamp: Optional[datetime] = None) -> None:
        self._append("labels", task, {
            "request_id": request_id, "task": task, "label": float(label),
            "label_timestamp": label_timestamp or self._now(),
        })

    def flush(self) -> List[str]:
        with self._lock:
            buffers, self._buffers = self._buffers, {}
            self._last_flush = time.monotonic()
        written = []
        for (kind, task), rows in buffers.items():
            if not rows:
                continue
            df = pd.DataFrame(rows)
            date = rows[0]["timestamp" if kind == "predictions" else "label_timestamp"]
            day = date.strftime("%Y-%m-%d") if hasattr(date, "strftime") else str(date)[:10]
            out_dir = os.path.join(self.log_dir, kind, f"task={task}", f"date={day}")
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"part-{uuid.uuid4().hex[:12]}.parquet")
            df.to_parquet(path, index=False)
            written.append(path)
        return written


def _read_parts(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_predictions(log_dir: str, task: str, since: Optional[datetime] = None) -> pd.DataFrame:
    df = _read_parts(os.path.join(log_dir, "predictions", f"task={task}", "date=*", "*.parquet"))
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    if since is not None:
        df = df[df["timestamp"] >= pd.Timestamp(since)]
    return df.reset_index(drop=True)


def load_labels(log_dir: str, task: str) -> pd.DataFrame:
    df = _read_parts(os.path.join(log_dir, "labels", f"task={task}", "date=*", "*.parquet"))
    if df.empty:
        return pd.DataFrame(columns=["request_id", "label", "label_timestamp"])
    df["label_timestamp"] = pd.to_datetime(df["label_timestamp"], utc=True)
    # latest label wins when feedback is corrected
    return df.sort_values("label_timestamp").drop_duplicates("request_id", keep="last").reset_index(drop=True)


prediction_logger = PredictionLogger()
