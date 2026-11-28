"""Manual approval gate: the pipeline waits until a person approves or rejects the release."""

import json
import os
import time
from typing import Any, Callable, Dict, List

from release_pipeline.common import RELEASES, GateFailed
from release_pipeline.deploy import now


def _path(release_id: str, kind: str) -> str:
    if not release_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("invalid release id")
    return os.path.join(RELEASES, release_id, f"{kind}.json")


def request_approval(release_id: str, details: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(_path(release_id, "request")), exist_ok=True)
    with open(_path(release_id, "request"), "w") as f:
        json.dump({"release_id": release_id, "requested_at": now(), **details}, f, indent=2, default=str)


def decide(release_id: str, approved: bool, approver: str, reason: str) -> Dict[str, Any]:
    if not approver.strip() or not reason.strip():
        raise ValueError("approver and reason are required")
    if not os.path.isfile(_path(release_id, "request")):
        raise ValueError(f"no pending approval request for release {release_id}")
    if os.path.isfile(_path(release_id, "decision")):
        raise ValueError(f"release {release_id} already has a decision")
    decision = {"release_id": release_id, "approved": approved, "approver": approver, "reason": reason, "decided_at": now()}
    with open(_path(release_id, "decision"), "w") as f:
        json.dump(decision, f, indent=2)
    return decision


def pending() -> List[Dict[str, Any]]:
    out = []
    for rid in sorted(os.listdir(RELEASES)) if os.path.isdir(RELEASES) else []:
        if os.path.isdir(os.path.join(RELEASES, rid)) and os.path.isfile(_path(rid, "request")) \
                and not os.path.isfile(_path(rid, "decision")) and not os.path.isfile(_path(rid, "expired")):
            with open(_path(rid, "request")) as f:
                out.append(json.load(f))
    return out


def wait_for_decision(release_id: str, timeout_s: float, poll_s: float = 5.0, sleep: Callable = time.sleep) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while True:
        if os.path.isfile(_path(release_id, "decision")):
            with open(_path(release_id, "decision")) as f:
                decision = json.load(f)
            if not decision["approved"]:
                raise GateFailed(f"release rejected by {decision['approver']}: {decision['reason']}")
            return decision
        if time.monotonic() >= deadline:
            with open(_path(release_id, "expired"), "w") as f:
                json.dump({"expired_at": now()}, f)
            raise GateFailed(f"no approval within {timeout_s:.0f}s; release {release_id} expired")
        sleep(poll_s)
