"""Request -> model features using the training feature code (feature_engineering.extract_features)."""

import hashlib
import json
from typing import Any, Dict

import pandas as pd

from feature_engineering import extract_features


def input_hash(payload: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def booking_features(req) -> pd.DataFrame:
    """One raw booking row in the dataset's schema -> engineered feature row (targets dropped)."""
    raw = pd.DataFrame([{
        "Event": "request", "Event_Category": req.category.value, "Faculty_id": "request",
        "Faculty_Designation": req.faculty_designation.value, "Registers": 0, "Type": req.event_type.value,
        "Requested Room No": req.room_no, "Room_Capacity": req.room_capacity,
        "Request Date": req.event_date.strftime("%m/%d/%Y"), "Request Submitted On": req.submitted_date.strftime("%m/%d/%Y"),
        "Requested Time": req.start_time.replace(" ", "").lower(), "Duration": f"{req.duration_min}min",
        "Accept/Reject": "Accept", "Budget": 0,
    }])
    fe = extract_features(raw)
    # history counters cannot be derived from a single row: they come from the booking system
    fe["faculty_event_count"] = req.faculty_event_count
    fe["room_usage_count"] = req.room_usage_count
    fe["earlier_clash_count"] = req.earlier_clash_count
    return fe.drop(columns=[c for c in ("TARGET_registers", "TARGET_accept", "TARGET_budget", "fill_ratio") if c in fe])


def for_model(model: Any, features: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in model.feature_names_in_ if c not in features.columns]
    if missing:
        raise KeyError(f"features missing for model: {missing}")
    return features[list(model.feature_names_in_)]
