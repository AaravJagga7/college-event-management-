"""Model and drift gauges for Prometheus, read from the saved drift summary and the latest monitoring runs."""

import json
import os
from typing import Any, List

from app import live_activity, live_drift, live_models
from mlops_lifecycle.drift_analysis import SUMMARY_PATH

MONITORING_DIR = os.path.join("reports", "monitoring")


def _gauge(name: str, help_text: str, samples: List[tuple]) -> List[str]:
    if not samples:
        return []
    lines = [f"# HELP {name} {help_text}", f"# TYPE {name} gauge"]
    for labels, value in samples:
        text = ",".join(f'{k}="{str(v)}"' for k, v in labels.items())
        lines.append(f"{name}{{{text}}} {float(value)}" if labels else f"{name} {float(value)}")
    return lines


def _json(path: str, last_line: bool = False) -> Any:
    try:
        with open(path) as f:
            text = f.read()
        return json.loads(text.strip().splitlines()[-1] if last_line else text)
    except (OSError, ValueError, IndexError):
        return None


def _analysis_lines() -> List[str]:
    a = _json(SUMMARY_PATH)
    if not a:
        return []
    psi = [({"comparison": f"{year} vs 2024", "feature": feature}, value)
           for year, values in a["data_drift_editions"].items() for feature, value in zip(a["features"], values)]
    simulated = [({"scenario": name}, max(values)) for name, values in a["data_drift_simulated"].items()]
    scores = [({"task": task, "year": year, "metric": m["metric"]}, value)
              for task, m in a["model_drift_editions"].items() for year, value in zip(a["years"], m["values"])]
    return (_gauge("rvce_data_drift_psi", "PSI of each input between fest editions", psi)
            + _gauge("rvce_simulated_drift_max_psi", "Largest input PSI in each SIMULATED scenario", simulated)
            + _gauge("rvce_model_score_by_edition", "Model score per edition (ROC-AUC or mean absolute error)", scores))


def _live_lines() -> List[str]:
    latest = {t: _json(os.path.join(MONITORING_DIR, f"{t}_history.jsonl"), last_line=True) for t in ("approval", "attendance")}
    share = [({"task": t}, r["drift_share"]) for t, r in latest.items() if r and r.get("drift_share") is not None]
    rows = [({"task": t}, r.get("n_current", 0)) for t, r in latest.items() if r]
    return (_gauge("rvce_live_drift_share", "Drifted input share in the latest monitoring run", share)
            + _gauge("rvce_live_drift_requests", "Logged requests used by that run (judge drift only from 200)", rows))


def _window_lines() -> List[str]:
    """The Live tab, as gauges. Drift and scores are left out until enough bookings have arrived to measure them."""
    status, state = live_drift.status(), live_models.read()
    now, base = status["quality"], status["baseline"]
    psi = [({"feature": d["feature"]}, d["psi"]) for d in status["drift"]]
    out = _gauge("rvce_live_window_bookings", "Bookings in the live window", [({}, status["window"])])
    out += _gauge("rvce_live_window_needed", "Bookings needed before drift is measured", [({}, status["needed"])])
    out += _gauge("rvce_live_window_source", "Bookings seen since the window was cleared",
                  [({"source": "booking form"}, status["bookings"]), ({"source": "generated"}, status["generated"])])
    out += _gauge("rvce_live_user_requests", "Requests made through the dashboard",
                  [({"kind": k}, v) for k, v in live_activity.snapshot()["counts"].items()])
    out += _gauge("rvce_live_input_psi", "PSI of each input in the live window", psi)
    out += _gauge("rvce_live_max_psi", "Highest input PSI in the live window", [({}, psi[0][1])] if psi else [])
    out += _gauge("rvce_live_psi_limit", "PSI above which drift is significant", [({}, status["psi_alert"])])
    out += _gauge("rvce_live_model_score", "Approval accuracy or mean absolute error under current conditions",
                  [({"task": t}, v) for t, v in now.items()])
    out += _gauge("rvce_live_model_baseline", "The same score under starting conditions",
                  [({"task": t}, v) for t, v in base.items()])
    out += _gauge("rvce_live_error_ratio", "Error now divided by starting error",
                  [({"task": t}, v / base[t]) for t, v in now.items() if t != "approval" and base[t]])
    out += _gauge("rvce_live_retrain_recommended", "1 when a retraining trigger is met",
                  [({}, 1 if status["retrain_reasons"] else 0)])
    out += _gauge("rvce_live_slot_traffic", "Traffic share of each blue-green slot (percent)",
                  [({"slot": s}, state["traffic"].get(s, 0)) for s in ("blue", "green")])
    return out


def model_metrics_text() -> str:
    return "\n".join(_analysis_lines() + _live_lines() + _window_lines()) + "\n"
