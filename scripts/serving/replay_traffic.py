#!/usr/bin/env python
"""
Replay the booking rows that NONE of the three models trained on (intersection of their held-out
splits; the room model's split is stratified, attendance/budget are not) through the inference service, then post their recorded outcomes to /feedback as ground truth for the oldest
--label-fraction of requests. Every request and label is a real dataset row.

  python scripts/serving/replay_traffic.py --api http://127.0.0.1:8060
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def api_key() -> str:
    key = os.getenv("INFERENCE_API_KEY")
    if key:
        return key
    with open(os.path.join(ROOT, ".env.inference")) as f:
        for line in f:
            if line.startswith("INFERENCE_API_KEYS="):
                return json.loads(line.split("=", 1)[1])[0]
    raise SystemExit("set INFERENCE_API_KEY or create .env.inference")


def to_request(row: pd.Series, feat: pd.Series) -> dict:
    return {
        "event_date": datetime.strptime(row["Request Date"], "%m/%d/%Y").date().isoformat(),
        "submitted_date": datetime.strptime(row["Request Submitted On"], "%m/%d/%Y").date().isoformat(),
        "start_time": row["Requested Time"], "duration_min": int(str(row["Duration"]).replace("min", "")),
        "room_no": int(row["Requested Room No"]), "room_capacity": int(row["Room_Capacity"]),
        "category": row["Event_Category"], "event_type": row["Type"], "faculty_designation": row["Faculty_Designation"],
        "faculty_event_count": int(feat["faculty_event_count"]), "room_usage_count": int(feat["room_usage_count"]),
        "earlier_clash_count": int(feat["earlier_clash_count"]),
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--api", default="http://127.0.0.1:8060")
    p.add_argument("--label-fraction", type=float, default=0.6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--pace", type=float, default=0.0, help="seconds to wait between bookings (spreads traffic for dashboards)")
    p.add_argument("--known-registrations", action="store_true",
                   help="send the real registration count to /predict/budget and /predict/room")
    args = p.parse_args(argv)

    raw = pd.read_csv(os.path.join(ROOT, "rvce_8th_mile_data.csv"))
    feats = pd.read_csv(os.path.join(ROOT, "features_ready.csv"))
    sys.path.insert(0, ROOT)
    from mlops_clearml import modeling
    from mlops_clearml.config import load_config
    cfg = load_config()
    held_out = [set(modeling.split(feats, spec, cfg["split"]["test_size"], cfg["split"]["random_state"])[1].index)
                for spec in cfg["models"].values()]
    test_idx = np.array(sorted(set.intersection(*held_out)))
    rows = raw.iloc[test_idx].assign(_i=test_idx, _d=pd.to_datetime(raw.iloc[test_idx]["Request Date"], format="%m/%d/%Y"))
    rows = rows.sort_values(["_d", "SNO"])
    if args.limit:
        rows = rows.head(args.limit)

    s = requests.Session()
    s.headers["X-API-Key"] = api_key()
    sent, errors, lat = [], 0, []
    for _, row in rows.iterrows():
        body = to_request(row, feats.iloc[int(row["_i"])])
        ids = {}
        for model in ("attendance", "budget", "room"):
            payload = dict(body)
            if args.known_registrations and model != "attendance":
                payload["expected_registrations"] = int(row["Registers"])
            t0 = time.perf_counter()
            r = s.post(f"{args.api}/predict/{model}", json=payload, timeout=30)
            lat.append((time.perf_counter() - t0) * 1000)
            if r.status_code != 200:
                errors += 1
                print(f"! {model} SNO {row['SNO']}: {r.status_code} {r.text[:150]}", file=sys.stderr)
                continue
            ids[model] = r.json()["request_id"]
        sent.append((row, ids))
        if args.pace:
            time.sleep(args.pace)

    n_lab = int(len(sent) * args.label_fraction)
    actual = {"attendance": "Registers", "budget": "Budget"}
    for row, ids in sent[:n_lab]:
        for model, rid in ids.items():
            value = float(row["Accept/Reject"] == "Accept") if model == "room" else float(row[actual[model]])
            s.post(f"{args.api}/feedback", json={"request_id": rid, "model": model, "actual": value}, timeout=10).raise_for_status()
    print(json.dumps({"bookings": len(sent), "requests": len(sent) * 3, "errors": errors, "labelled_bookings": n_lab,
                      "client_latency_ms": {"p50": round(float(np.percentile(lat, 50)), 2),
                                            "p95": round(float(np.percentile(lat, 95)), 2)}}, indent=1))


if __name__ == "__main__":
    main()
