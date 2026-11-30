#!/usr/bin/env python
"""
TEST traffic so the live graphs move: synthetic dataset bookings sent to the inference service and the booking
dashboard. No outcomes are posted. Requests are stored in the prediction logs like any other request.

  python scripts/monitoring/demo_traffic.py --minutes 60
"""
import argparse
import importlib.util
import os
import time

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("replay", os.path.join(ROOT, "scripts", "serving", "replay_traffic.py"))
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def booking_check(body: dict) -> dict:
    """The same booking in the dashboard API's field names."""
    return {"request_date": body["event_date"], "submitted_date": body["submitted_date"],
            "requested_time": body["start_time"], **{k: body[k] for k in (
                "duration_min", "room_no", "room_capacity", "category", "event_type", "faculty_designation",
                "earlier_clash_count")}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--pace", type=float, default=2.0, help="seconds between bookings")
    parser.add_argument("--inference", default="http://127.0.0.1:8060")
    parser.add_argument("--dashboard", default="http://127.0.0.1:8050")
    args = parser.parse_args()
    raw = pd.read_csv(os.path.join(ROOT, "rvce_8th_mile_data.csv"))
    features = pd.read_csv(os.path.join(ROOT, "features_ready.csv"))
    session = requests.Session()
    session.headers["X-API-Key"] = replay.api_key()
    end, sent, failed = time.time() + args.minutes * 60, 0, 0
    while time.time() < end:
        i = int(pd.Series(range(len(raw))).sample(1).iloc[0])
        body = replay.to_request(raw.iloc[i], features.iloc[i])
        calls = [(f"{args.inference}/predict/{m}", body) for m in ("attendance", "budget", "room")]
        calls.append((f"{args.dashboard}/predict/all", booking_check(body)))
        for url, payload in calls:
            try:
                failed += session.post(url, json=payload, timeout=30).status_code != 200
            except requests.RequestException:
                failed += 1
        sent += 1
        if sent % 30 == 0:
            print(f"{sent} bookings sent, {failed} failed calls", flush=True)
        time.sleep(args.pace)
    print(f"finished: {sent} bookings, {failed} failed calls")


if __name__ == "__main__":
    main()
