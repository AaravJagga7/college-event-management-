#!/usr/bin/env python
"""Show the coordinator-notification outbox, or ask the API to dispatch it (--send).
The API sends only if NOTIFY_SMTP_HOST is configured in its environment; set NOTIFY_REDIRECT_TO to route
everything to a test inbox instead of real faculty addresses."""
import argparse
import json
import os
import sys

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "serving"))
from replay_traffic import api_key  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--api", default="http://127.0.0.1:8060")
p.add_argument("--send", action="store_true")
args = p.parse_args()
h = {"X-API-Key": api_key()}
if args.send:
    print(json.dumps(requests.post(f"{args.api}/allocate/notifications/dispatch", headers=h, timeout=120).json(), indent=1))
else:
    for n in requests.get(f"{args.api}/allocate/notifications", headers=h, params={"limit": 20}, timeout=30).json()["notifications"]:
        print(f"#{n['id']} [{n['status']}] faculty {n['faculty_id']} <{n['recipient']}> {n['subject']}")
