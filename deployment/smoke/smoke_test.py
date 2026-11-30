#!/usr/bin/env python
"""
Smoke test for a running service (standard library only). Used inside both Docker builds and against live containers.

  python smoke_test.py dashboard http://127.0.0.1:8040
  python smoke_test.py inference http://127.0.0.1:8060
  python smoke_test.py dashboard --serve app.main:app          # start the app, test it, stop it (Docker build)
"""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

BOOKING = {"request_date": "2026-12-13", "requested_time": "14:00", "duration_min": 120, "room_no": 101,
           "room_capacity": 350, "category": "technical"}


def call(base: str, path: str, body: dict = None) -> tuple:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(base + path, data=data, headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:      # nosec B310 - local test address
            return response.status, response.read().decode(errors="replace")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode(errors="replace")


def dashboard_checks(base: str) -> dict:
    page = call(base, "/ui")[1]
    status, prediction = call(base, "/predict/all", BOOKING)
    return {
        "health is HEALTHY": '"HEALTHY"' in call(base, "/health")[1],
        "dashboard has every tab": all(f'id="tab-{t}"' in page for t in ("overview", "book", "duty", "live", "drift")),
        "booking prediction works": status == 200 and "approval_evaluation" in prediction,
        "invalid booking is rejected": call(base, "/predict/all", {})[0] == 422,
        "dataset summary loads": call(base, "/api/dataset/summary")[0] == 200,
        "metrics are exposed": "rvce_requests_total" in call(base, "/metrics")[1],
    }


def inference_checks(base: str) -> dict:
    return {
        "health is ok": '"ok"' in call(base, "/health")[1],
        "metrics are exposed": "inference_requests_total" in call(base, "/metrics")[1],
        "prediction without a key is refused": call(base, "/predict/attendance", {})[0] in (401, 503),
        "unknown path is 404": call(base, "/nowhere")[0] == 404,
    }


CHECKS = {"dashboard": dashboard_checks, "inference": inference_checks}


def wait_for(base: str, seconds: int = 90) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            if call(base, "/health")[0] == 200:
                return
        except OSError:
            time.sleep(1)
    raise SystemExit(f"SMOKE FAILED: {base} did not answer within {seconds}s")


def main(argv: list) -> int:
    kind, target = argv[0], argv[1]
    server = None
    if target == "--serve":
        target = "http://127.0.0.1:8099"
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", argv[2], "--host", "127.0.0.1", "--port", "8099"])
    try:
        wait_for(target)
        results = CHECKS[kind](target)
    finally:
        if server:
            server.terminate()
            server.wait(timeout=20)
    for name, passed in results.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    failed = [n for n, passed in results.items() if not passed]
    print(f"SMOKE {'FAILED' if failed else 'PASSED'}: {len(results) - len(failed)}/{len(results)} checks")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
