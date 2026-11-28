#!/usr/bin/env python
"""
================================================================================
Production traffic replay (real records, real HTTP, real delayed labels)
================================================================================
Sends the held-out booking requests (the 20% test split the models never trained
on) through the running API as raw proposals (/predict/all, so the service's own
feature engineering runs), keeps each X-Request-ID, then posts the recorded
outcomes to /feedback as delayed ground truth:

  * requests are replayed in chronological order of their request date
  * only the oldest --label-fraction of requests get labels (newer ones are
    still "pending", as in production)

Nothing is generated or perturbed: every request and label is a dataset row.

Usage:
    python scripts/replay_production_traffic.py --api http://127.0.0.1:8050
================================================================================
"""

import argparse
import json
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split


def held_out_rows(raw: pd.DataFrame, features: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Same stratified 80/20 split as the approval model -> rows it never saw."""
    _, test_idx = train_test_split(np.arange(len(features)), test_size=0.20, random_state=seed,
                                   stratify=features["TARGET_accept"])
    rows = raw.iloc[test_idx].copy()
    rows["_feat_idx"] = test_idx
    rows["_date"] = pd.to_datetime(rows["Request Date"], format="%m/%d/%Y")
    return rows.sort_values(["_date", "SNO"])


def to_proposal(row: pd.Series, feat: pd.Series) -> Dict:
    return {
        "event_name": row["Event"],
        "request_date": row["Request Date"],
        "submitted_date": row["Request Submitted On"],
        "requested_time": row["Requested Time"].upper(),
        "duration_min": int(str(row["Duration"]).replace("min", "")),
        "room_no": int(row["Requested Room No"]),
        "room_capacity": int(row["Room_Capacity"]),
        "category": row["Event_Category"],
        "event_type": row["Type"],
        "faculty_designation": row["Faculty_Designation"],
        # historical counters come from the feature store (computed from booking history)
        "faculty_event_count": int(feat["faculty_event_count"]),
        "room_usage_count": int(feat["room_usage_count"]),
        "earlier_clash_count": int(feat["earlier_clash_count"]),
    }


def replay(api: str, raw_path: str, features_path: str, label_fraction: float, limit: int = 0) -> Dict:
    raw, features = pd.read_csv(raw_path), pd.read_csv(features_path)
    rows = held_out_rows(raw, features)
    if limit:
        rows = rows.head(limit)
    session = requests.Session()
    sent: List[Dict] = []
    errors = 0
    for _, row in rows.iterrows():
        payload = to_proposal(row, features.iloc[int(row["_feat_idx"])])
        t0 = time.perf_counter()
        resp = session.post(f"{api}/predict/all", json=payload, timeout=30)
        latency = (time.perf_counter() - t0) * 1000
        if resp.status_code != 200:
            errors += 1
            print(f"  ! {resp.status_code} for SNO {row['SNO']}: {resp.text[:120]}", file=sys.stderr)
            continue
        body = resp.json()
        sent.append({
            "request_id": resp.headers["X-Request-ID"], "sno": int(row["SNO"]), "latency_ms": latency,
            "decision": body["approval_evaluation"]["decision_binary"],
            "label_accept": int(row["Accept/Reject"] == "Accept"),
            "label_registers": float(row["Registers"]), "label_budget": float(row["Budget"]),
        })

    n_labelled = int(len(sent) * label_fraction)
    for rec in sent[:n_labelled]:  # oldest requests have their outcome recorded
        for task, key in (("approval", "label_accept"), ("attendance", "label_registers"), ("budget", "label_budget")):
            session.post(f"{api}/feedback", json={"request_id": rec["request_id"], "task": task, "label": rec[key]},
                         timeout=10).raise_for_status()
    session.post(f"{api}/monitoring/flush-logs", timeout=30).raise_for_status()

    lat = np.array([r["latency_ms"] for r in sent]) if sent else np.array([0.0])
    labelled = sent[:n_labelled]
    acc = float(np.mean([r["decision"] == r["label_accept"] for r in labelled])) if labelled else None
    return {
        "requests_sent": len(sent), "errors": errors, "labelled": n_labelled, "pending_labels": len(sent) - n_labelled,
        "date_range": [str(rows["_date"].min().date()), str(rows["_date"].max().date())],
        "client_latency_ms": {"p50": round(float(np.percentile(lat, 50)), 2), "p95": round(float(np.percentile(lat, 95)), 2)},
        "approval_accuracy_on_labelled": round(acc, 4) if acc is not None else None,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Replay held-out booking requests through the live API")
    p.add_argument("--api", default="http://127.0.0.1:8050")
    p.add_argument("--raw", default="rvce_8th_mile_data.csv")
    p.add_argument("--features", default="features_ready.csv")
    p.add_argument("--label-fraction", type=float, default=0.6, help="share of (oldest) requests whose outcome is known")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args(argv)
    summary = replay(args.api, args.raw, args.features, args.label_fraction, args.limit)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
