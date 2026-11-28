"""SQLite prediction store: every prediction is appended; ground truth arrives later via /feedback and is
joined on request_id for drift / performance analysis (see mlops_clearml.serving_monitor)."""

import json
import sqlite3
import threading
from typing import Any, Dict, List, Optional

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    request_id TEXT NOT NULL, model TEXT NOT NULL, ts TEXT NOT NULL, endpoint TEXT NOT NULL,
    model_name TEXT, model_id TEXT, model_source TEXT, lakefs_commit TEXT, input_hash TEXT NOT NULL,
    features TEXT NOT NULL, prediction REAL, latency_ms REAL, status TEXT NOT NULL,
    PRIMARY KEY (request_id, model)
);
CREATE TABLE IF NOT EXISTS ground_truth (
    request_id TEXT NOT NULL, model TEXT NOT NULL, actual REAL NOT NULL, ts TEXT NOT NULL,
    PRIMARY KEY (request_id, model)
);
CREATE INDEX IF NOT EXISTS ix_pred_model_ts ON predictions(model, ts);
CREATE TABLE IF NOT EXISTS faculty_assignments (
    request_id TEXT PRIMARY KEY, ts TEXT NOT NULL, event_name TEXT, department TEXT NOT NULL, category TEXT NOT NULL,
    event_date TEXT NOT NULL, start_min INTEGER NOT NULL, end_min INTEGER NOT NULL, faculty_id INTEGER NOT NULL,
    model_id TEXT, score REAL
);
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, request_id TEXT NOT NULL, faculty_id INTEGER NOT NULL,
    recipient TEXT NOT NULL, subject TEXT NOT NULL, body TEXT NOT NULL, channel TEXT NOT NULL DEFAULT 'email',
    status TEXT NOT NULL DEFAULT 'queued', sent_at TEXT, error TEXT
);
CREATE TABLE IF NOT EXISTS shadow_predictions (
    request_id TEXT NOT NULL, model TEXT NOT NULL, challenger_id TEXT NOT NULL, ts TEXT NOT NULL,
    prediction REAL, latency_ms REAL, status TEXT NOT NULL,
    PRIMARY KEY (request_id, model, challenger_id)
);
"""


class PredictionStore:
    def __init__(self, path: str, read_only: bool = False):
        """read_only=True for analysis jobs on the host: they must never change the journal mode or write,
        because the file is shared with the API container over a VM bind mount (WAL shared memory does
        not work across that boundary and corrupted the database once)."""
        import os
        self.path = path
        self._lock = threading.Lock()
        if read_only:
            self._conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=30)
        if os.getenv("INFERENCE_SQLITE_WAL", "0") == "1":  # opt-in: only safe when all users share one kernel
            self._conn.execute("PRAGMA journal_mode=WAL")
        else:
            self._conn.execute("PRAGMA journal_mode=DELETE")
        self._conn.executescript(SCHEMA)

    def add_prediction(self, row: Dict[str, Any]) -> None:
        row = {**row, "features": json.dumps(row["features"], default=str, sort_keys=True)}
        cols = ",".join(row)
        with self._lock:
            self._conn.execute(f"INSERT OR REPLACE INTO predictions ({cols}) VALUES ({','.join('?' * len(row))})",
                               list(row.values()))

    def add_ground_truth(self, request_id: str, model: str, actual: float, ts: str) -> bool:
        with self._lock:
            exists = self._conn.execute("SELECT 1 FROM predictions WHERE request_id=? AND model=?",
                                        (request_id, model)).fetchone()
            if not exists:
                return False
            self._conn.execute("INSERT OR REPLACE INTO ground_truth VALUES (?,?,?,?)", (request_id, model, actual, ts))
            return True

    def rolling_mae(self, model: str, window: int) -> Optional[float]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT ABS(p.prediction - g.actual) FROM predictions p JOIN ground_truth g
                   ON p.request_id = g.request_id AND p.model = g.model
                   WHERE p.model = ? AND p.status = 'ok' ORDER BY g.ts DESC LIMIT ?""", (model, window)).fetchall()
        return float(sum(r[0] for r in rows) / len(rows)) if rows else None

    def labelled_count(self, model: str) -> int:
        with self._lock:
            return int(self._conn.execute(
                """SELECT COUNT(*) FROM predictions p JOIN ground_truth g ON p.request_id = g.request_id AND p.model = g.model
                   WHERE p.model = ? AND p.status = 'ok'""", (model,)).fetchone()[0])

    def frame(self, model: str, labelled_only: bool = False) -> pd.DataFrame:
        """Logged predictions (+ ground truth) with the feature JSON expanded into columns."""
        join = "JOIN" if labelled_only else "LEFT JOIN"  # one of two constants, never user input
        query = ("SELECT p.*, g.actual FROM predictions p " + join + " ground_truth g "  # nosec B608
                 "ON p.request_id = g.request_id AND p.model = g.model WHERE p.model = ? AND p.status = 'ok'")
        with self._lock:
            df = pd.read_sql_query(query, self._conn, params=(model,))
        if df.empty:
            return df
        feats = pd.DataFrame([json.loads(f) for f in df.pop("features")])
        return pd.concat([df.reset_index(drop=True), feats], axis=1)

    def counts(self) -> Dict[str, int]:
        with self._lock:
            p = self._conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            g = self._conn.execute("SELECT COUNT(*) FROM ground_truth").fetchone()[0]
        return {"predictions": p, "ground_truth": g}

    def add_shadow(self, row: Dict[str, Any]) -> None:
        cols = ",".join(row)
        with self._lock:
            self._conn.execute(f"INSERT OR REPLACE INTO shadow_predictions ({cols}) VALUES ({','.join('?' * len(row))})",
                               list(row.values()))

    def shadow_comparison(self, model: str, challenger_id: str) -> Dict[str, Any]:
        """Champion vs shadow challenger on the same live requests that have ground truth."""
        with self._lock:
            n = self._conn.execute("SELECT COUNT(*) FROM shadow_predictions WHERE model=? AND challenger_id=? AND status='ok'",
                                   (model, challenger_id)).fetchone()[0]
            rows = self._conn.execute(
                """SELECT p.prediction, s.prediction, g.actual FROM shadow_predictions s
                   JOIN predictions p ON p.request_id = s.request_id AND p.model = s.model
                   JOIN ground_truth g ON g.request_id = s.request_id AND g.model = s.model
                   WHERE s.model = ? AND s.challenger_id = ? AND s.status = 'ok' AND p.status = 'ok'""",
                (model, challenger_id)).fetchall()
        out: Dict[str, Any] = {"shadow_predictions": n, "labelled": len(rows)}
        if rows:
            if model == "room":
                out["champion_accuracy"] = sum((a >= 0.5) == bool(y) for a, _, y in rows) / len(rows)
                out["challenger_accuracy"] = sum((b >= 0.5) == bool(y) for _, b, y in rows) / len(rows)
            else:
                out["champion_mae"] = sum(abs(a - y) for a, _, y in rows) / len(rows)
                out["challenger_mae"] = sum(abs(b - y) for _, b, y in rows) / len(rows)
        return out

    def add_assignment(self, row: Dict[str, Any]) -> None:
        cols = ",".join(row)
        with self._lock:
            self._conn.execute(f"INSERT INTO faculty_assignments ({cols}) VALUES ({','.join('?' * len(row))})", list(row.values()))  # nosec B608 - column names are internal keys

    def assignments(self) -> List[Dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute("SELECT * FROM faculty_assignments ORDER BY ts")
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]

    def queue_notification(self, row: Dict[str, Any]) -> int:
        cols = ",".join(row)
        with self._lock:
            cur = self._conn.execute(f"INSERT INTO notifications ({cols}) VALUES ({','.join('?' * len(row))})", list(row.values()))  # nosec B608 - column names are internal keys
            return int(cur.lastrowid)

    def notifications(self, status: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        q, args = "SELECT * FROM notifications", []
        if status:
            q, args = q + " WHERE status = ?", [status]
        with self._lock:
            cur = self._conn.execute(q + " ORDER BY id DESC LIMIT ?", args + [limit])
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]

    def mark_notification(self, nid: int, status: str, sent_at: Optional[str] = None, error: Optional[str] = None) -> None:
        with self._lock:
            self._conn.execute("UPDATE notifications SET status=?, sent_at=?, error=? WHERE id=?", (status, sent_at, error, nid))
