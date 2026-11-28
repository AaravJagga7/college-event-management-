"""
Retraining trigger decision logic, kept pure so it can be unit-tested and the
Dagster sensor stays thin.

Retrain when ANY of:
  * drift_share > drift_share_threshold           (from the latest monitoring run)
  * relative accuracy drop vs champion > accuracy_drop_threshold
  * new rows in the raw dataset >= new_rows_threshold

Guards:
  * cooldown: no trigger within ``cooldown_hours`` of the previous one. Evidence
    is not consumed during cooldown, so it still triggers once cooldown ends.
  * dedupe: drift/accuracy evidence is tied to a monitoring materialization id
    that is consumed once it triggers; the ``run_key`` is a hash of the
    reasons + evidence, so Dagster also refuses duplicate run requests.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

REASON_DRIFT = "drift_share"
REASON_ACCURACY = "accuracy_drop"
REASON_ROWS = "new_rows"


@dataclass
class RetrainingThresholds:
    drift_share_threshold: float = 0.30
    accuracy_drop_threshold: float = 0.05
    new_rows_threshold: int = 500
    cooldown_hours: float = 24.0

    @classmethod
    def from_config(cls, cfg: Optional[Dict[str, Any]] = None) -> "RetrainingThresholds":
        if cfg is None:
            from mlops_lifecycle.lifecycle_config import load_lifecycle_config
            cfg = load_lifecycle_config()["monitoring"]["retraining"]
        return cls(**{k: type(getattr(cls, k))(cfg[k]) for k in ("drift_share_threshold", "accuracy_drop_threshold",
                                                                     "new_rows_threshold", "cooldown_hours") if k in cfg})


@dataclass
class TriggerState:
    """Persisted in the sensor cursor."""
    last_triggered_at: Optional[float] = None
    rows_baseline: Optional[int] = None
    last_monitoring_event: Optional[int] = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, raw: Optional[str]) -> "TriggerState":
        if not raw:
            return cls()
        try:
            data = json.loads(raw)
        except ValueError:
            return cls()
        return cls(**{k: data.get(k) for k in ("last_triggered_at", "rows_baseline", "last_monitoring_event")})


@dataclass
class TriggerDecision:
    should_trigger: bool
    reasons: List[str]
    details: Dict[str, Any]
    new_state: TriggerState
    run_key: Optional[str] = None
    skip_reason: str = ""
    tags: Dict[str, str] = field(default_factory=dict)

    def run_config(self, asset_name: str = "approval_model") -> Dict[str, Any]:
        return {"ops": {asset_name: {"config": {
            "trigger_reason": ",".join(self.reasons),
            "trigger_details": json.dumps(self.details, sort_keys=True, default=str),
        }}}}


def evaluate_retraining(
    state: TriggerState,
    now: float,
    thresholds: RetrainingThresholds,
    *,
    drift_share: Optional[float] = None,
    current_accuracy: Optional[float] = None,
    champion_accuracy: Optional[float] = None,
    monitoring_event_id: Optional[int] = None,
    current_rows: Optional[int] = None,
) -> TriggerDecision:
    reasons: List[str] = []
    details: Dict[str, Any] = {"evaluated_at": datetime.fromtimestamp(now, timezone.utc).isoformat()}
    new_state = replace(state)

    fresh_monitoring = monitoring_event_id is not None and monitoring_event_id != state.last_monitoring_event
    if fresh_monitoring:
        details["monitoring_event_id"] = monitoring_event_id
        if drift_share is not None and drift_share > thresholds.drift_share_threshold:
            reasons.append(REASON_DRIFT)
            details[REASON_DRIFT] = {"value": drift_share, "threshold": thresholds.drift_share_threshold}
        if current_accuracy is not None and champion_accuracy:
            drop = (champion_accuracy - current_accuracy) / champion_accuracy
            details["accuracy"] = {"current": current_accuracy, "champion": champion_accuracy, "relative_drop": round(drop, 4)}
            if drop > thresholds.accuracy_drop_threshold:
                reasons.append(REASON_ACCURACY)
                details[REASON_ACCURACY] = {"relative_drop": round(drop, 4), "threshold": thresholds.accuracy_drop_threshold}

    if current_rows is not None:
        if state.rows_baseline is None:
            new_state.rows_baseline = current_rows  # first observation sets the baseline
        else:
            new_rows = current_rows - state.rows_baseline
            details["rows"] = {"current": current_rows, "baseline": state.rows_baseline, "new": new_rows}
            if new_rows >= thresholds.new_rows_threshold:
                reasons.append(REASON_ROWS)
                details[REASON_ROWS] = {"new_rows": new_rows, "threshold": thresholds.new_rows_threshold}

    if not reasons:
        if fresh_monitoring:
            new_state.last_monitoring_event = monitoring_event_id  # healthy evidence is consumed
        return TriggerDecision(False, [], details, new_state, skip_reason="no retraining condition met")

    if state.last_triggered_at is not None:
        elapsed_h = (now - state.last_triggered_at) / 3600.0
        if elapsed_h < thresholds.cooldown_hours:
            remaining = thresholds.cooldown_hours - elapsed_h
            return TriggerDecision(False, reasons, details, new_state,
                                   skip_reason=f"cooldown: {','.join(reasons)} detected but last retrain was "
                                               f"{elapsed_h:.1f}h ago ({remaining:.1f}h remaining)")

    evidence = {
        "reasons": sorted(reasons),
        "monitoring_event_id": monitoring_event_id if (REASON_DRIFT in reasons or REASON_ACCURACY in reasons) else None,
        "rows": current_rows if REASON_ROWS in reasons else None,
    }
    run_key = "retrain-" + hashlib.sha1(json.dumps(evidence, sort_keys=True).encode(), usedforsecurity=False).hexdigest()[:16]
    new_state.last_triggered_at = now
    if current_rows is not None:
        new_state.rows_baseline = current_rows
    if fresh_monitoring:
        new_state.last_monitoring_event = monitoring_event_id
    tags = {
        "retrain/trigger": "sensor",
        "retrain/reasons": ",".join(reasons),
        "retrain/run_key": run_key,
    }
    return TriggerDecision(True, reasons, details, new_state, run_key=run_key, tags=tags)
