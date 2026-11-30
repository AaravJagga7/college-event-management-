"""
Retrain on the current data, check the candidates, release them blue-green and roll back.

Gates (all computed): a candidate must not be worse than the live model on held-out rows (old and new data), the
approval model must also meet the fairness limit, and every canary step must answer without errors and quickly.
"""

import os
import threading
import time
from typing import Any, Callable, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, roc_auc_score

from app import live_drift, live_models, live_state
from mlops_lifecycle.drift_analysis import TARGETS
from mlops_lifecycle.governance import append_audit_event

MIN_DISPARATE_IMPACT = 0.80
STEPS = (10, 50, 100)
MAX_P95_MS = 250.0
CLEAN_TOLERANCE = 1.05          # error on unchanged rows may rise by at most 5%
CATEGORIES = ["academic", "cultural", "fun_club", "sports", "technical"]
_lock = threading.Lock()
_job: Dict[str, Any] = {}


def job() -> Dict[str, Any]:
    return dict(_job)


def disparate_impact(frame: pd.DataFrame, predicted: np.ndarray) -> float:
    rates = [predicted[(frame[f"cat_{c}"] == 1).to_numpy()].mean() for c in CATEGORIES if (frame[f"cat_{c}"] == 1).any()]
    return float(min(rates) / max(rates)) if rates and max(rates) else 0.0


def _split(task: str, new_rows: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train: the training rows plus the new bookings. Test: reserved rows, plain and under each condition seen."""
    table = live_drift.reference()
    train = pd.concat([live_drift.holdout(table, task)[0], new_rows.drop_duplicates()])
    scoring = live_drift.reserved(table, task)
    test = pd.concat([scoring] + [live_drift.changed(scoring, name, severity)
                                  for name, severity in live_drift.conditions_seen()])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def evaluate(task: str, current: Any, new_rows: pd.DataFrame) -> Dict[str, Any]:
    """Fit a candidate with the live model's settings and compare both on the same held-out rows."""
    train, test = _split(task, new_rows)
    columns, target = list(current.feature_names_in_), TARGETS[task]
    candidate = clone(current).fit(train[columns], train[target])
    if task == "approval":
        old, new = (roc_auc_score(test[target], m.predict_proba(test[columns])[:, 1]) for m in (current, candidate))
        impact = disparate_impact(test, candidate.predict(test[columns]))
        better, fair = new >= old, impact >= MIN_DISPARATE_IMPACT
        reason = ("passes" if better and fair else
                  f"fairness {impact:.2f} is below {MIN_DISPARATE_IMPACT}" if not fair else "not better than the live model")
        passed = bool(better and fair)
        metric = "ROC-AUC"
    else:
        old, new = (mean_absolute_error(test[target], m.predict(test[columns])) for m in (current, candidate))
        clean = live_drift.reserved(live_drift.reference(), task)
        old_clean, new_clean = (mean_absolute_error(clean[target], m.predict(clean[columns])) for m in (current, candidate))
        better, safe = new <= old, new_clean <= CLEAN_TOLERANCE * old_clean
        passed, metric = bool(better and safe), "mean error"
        reason = ("passes" if passed else "not better than the live model" if not better else
                  f"worse on normal bookings ({new_clean:,.1f} against {old_clean:,.1f})")
    return {"task": task, "metric": metric, "live": float(old), "candidate": float(new), "passed": passed,
            "reason": reason, "model": candidate, "columns": columns}


def canary_step(state: Dict[str, Any], rows: pd.DataFrame) -> Dict[str, float]:
    """Send test bookings through the current traffic split and measure failures and latency."""
    latencies, errors = [], 0
    for i in range(len(rows)):
        slot = live_models.pick_slot(state, draw=(i * 100.0 / len(rows)))
        row = rows.iloc[[i]]
        started = time.perf_counter()
        try:
            for task in live_models.TASKS:
                model = live_models.slot_model(state, slot, task)
                value = float(model.predict(row[list(model.feature_names_in_)])[0])
                if not np.isfinite(value):
                    raise ValueError("model returned a non-number")
        except Exception:
            errors += 1
        latencies.append((time.perf_counter() - started) * 1000)
    return {"errors": errors, "requests": len(rows), "p95_ms": float(np.percentile(latencies, 95))}


def _release(log: Callable[[str], None], pause: float) -> str:
    state = live_models.read()
    old = state["live"]
    new = live_models.OTHER[old]
    new_rows = live_drift.labelled_rows()
    version = 1 + max(s["version"] for s in state["slots"].values() if s)
    log(f"training version {version} on the dataset plus {len(new_rows)} new labelled bookings")
    results = [evaluate(t, live_models.slot_model(state, old, t), new_rows) for t in live_models.TASKS]
    for r in results:
        log(f"{r['task']}: {r['metric']} live {r['live']:,.3f} / candidate {r['candidate']:,.3f} -> "
            f"{'DEPLOY' if r['passed'] else 'KEEP LIVE'} ({r['reason']})")
    winners = [r for r in results if r["passed"]]
    if not winners:
        log("no candidate passed the gates: nothing deployed")
        return "blocked"
    files = dict(state["slots"][old]["files"])
    os.makedirs(live_state.path("models"), exist_ok=True)
    for r in winners:
        files[r["task"]] = os.path.join("models", f"v{version}_{r['task']}.joblib")
        joblib.dump(r["model"], live_state.path(files[r["task"]]))
    state["slots"][new] = {"version": version, "files": files,
                           "scores": {r["task"]: {"metric": r["metric"], "value": r["candidate"]} for r in winners}}
    live_models.write(state)
    rows = live_drift.holdout(live_drift.reference(), "approval")[1].head(40)
    for share in (0,) + STEPS:
        state["traffic"] = {new: share, old: 100 - share} if share else {new: 100, old: 0}
        check = canary_step(state, rows)                      # share 0 = smoke test of the new colour alone
        healthy = check["errors"] == 0 and check["p95_ms"] <= MAX_P95_MS
        name = "smoke test" if share == 0 else f"{share}% of traffic"
        log(f"{name} on {new}: {check['errors']} errors in {check['requests']} requests, p95 {check['p95_ms']:.0f} ms")
        if not healthy:
            state["traffic"] = {old: 100, new: 0}
            live_models.write(state)
            log(f"unhealthy: rolled back automatically, {old} stays live")
            return "rolled_back"
        if share:
            live_models.write(state)
            time.sleep(pause)
    state.update(live=new, previous=old)
    live_models.write(state)
    log(f"{new} is live with version {version}; {old} is kept for rollback")
    return "succeeded"


def start(operator: str, reason: str, pause: float = 2.0) -> Dict[str, Any]:
    with _lock:
        if _job.get("status") == "running":
            raise RuntimeError("a release is already running")
        _job.clear()
        _job.update(status="running", log=[], operator=operator)

    def run() -> None:
        try:
            outcome = _release(_job["log"].append, pause)
        except Exception as exc:                              # reported to the operator and audited
            _job["log"].append(f"failed: {exc}")
            state = live_models.read()
            state["traffic"] = {state["live"]: 100, live_models.OTHER[state["live"]]: 0}
            live_models.write(state)
            outcome = "failed"
        _audit(f"model_release_{outcome}", operator, reason)
        _job["status"] = outcome

    _audit("model_release_requested", operator, reason)
    threading.Thread(target=run, daemon=True).start()
    return job()


def rollback(operator: str, reason: str) -> Dict[str, Any]:
    with _lock:
        if _job.get("status") == "running":
            raise RuntimeError("wait for the running release to finish")
        state = live_models.read()
        previous = state.get("previous")
        if not previous or not state["slots"].get(previous):
            raise RuntimeError("there is no previous version to roll back to")
        current = state["live"]
        state.update(live=previous, previous=current, traffic={previous: 100, current: 0})
        live_models.write(state)
        _job.clear()
        _job.update(status="rolled_back", operator=operator,
                    log=[f"rolled back: {previous} (version {state['slots'][previous]['version']}) is live again"])
    _audit("model_rollback", operator, reason)
    return job()


def _audit(action: str, operator: str, reason: str) -> None:
    append_audit_event({"source": "dashboard", "action": action, "model_name": "booking models",
                        "actor": operator, "reason": reason})


def history() -> List[str]:
    return list(_job.get("log", []))
