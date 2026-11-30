"""
E-mail allotted teachers about their duty, only when someone presses the button and confirms.

Nothing is sent unless a mail server is configured (environment variables or the git-ignored file .env.notify).
With NOTIFY_REDIRECT_TO set, every message goes to that test inbox instead of the teacher. Addresses come from the
roster and stay on the server: the dashboard shows names only.
"""

import os
import smtplib
import ssl
import threading
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app import live_activity, live_state
from app.deployments import same_origin
from app.models_hub import _service, local_only
from faculty_allocation import team as team_planner
from faculty_allocation.demo_data import DEMO_DOMAIN
from inference_service import notify
from mlops_lifecycle.governance import append_audit_event

router = APIRouter(prefix="/api/duty/mail", tags=["Teacher duty"], dependencies=[Depends(local_only)])
_lock = threading.Lock()
ALLOTMENTS = "duty_allotments.json"
SETTINGS = ("NOTIFY_SMTP_HOST", "NOTIFY_SMTP_PORT", "NOTIFY_SMTP_USER", "NOTIFY_SMTP_PASSWORD", "NOTIFY_FROM",
            "NOTIFY_REDIRECT_TO")


def _file_settings() -> Dict[str, str]:
    """Read at each use, so filling the file in needs no restart. Real environment variables win."""
    values: Dict[str, str] = {}
    try:
        with open(os.getenv("NOTIFY_ENV_FILE", ".env.notify")) as f:
            for line in f:
                key, sep, value = line.strip().partition("=")
                if sep and key in SETTINGS:
                    values[key] = value.strip().strip("'\"")
    except OSError:
        pass
    values.update({k: os.environ[k] for k in SETTINGS if os.getenv(k)})
    return values


def config() -> Optional[Dict[str, Any]]:
    v = _file_settings()
    user = v.get("NOTIFY_SMTP_USER") or None
    if not v.get("NOTIFY_SMTP_HOST") or (user and not v.get("NOTIFY_SMTP_PASSWORD")):
        return None                                      # a sign-in name without its password is not set up yet
    return {"host": v["NOTIFY_SMTP_HOST"], "port": int(v.get("NOTIFY_SMTP_PORT") or 587), "user": user,
            "password": (v.get("NOTIFY_SMTP_PASSWORD") or "").replace(" ", "") or None,
            "from": v.get("NOTIFY_FROM") or user or "events-office@localhost",
            "redirect_to": v.get("NOTIFY_REDIRECT_TO") or None}


def mode(cfg: Optional[Dict[str, Any]]) -> str:
    if not cfg:
        return "not_configured"
    return "test" if cfg["redirect_to"] else "real"


def draft_link(inbox: str, messages: List[Dict[str, Any]], records: Dict[str, Dict[str, Any]]) -> str:
    """A Gmail compose page, filled in and addressed to the test inbox only; the person presses Send there."""
    lines = [f"{n}. {r['name']}: {r['duty']} for {r['event_name']}, {r['event_date']} {r['start_time']} "
             f"({r['duration_min']} minutes), {r['department']}"
             for n, r in enumerate((records[m["id"]] for m in messages), 1)]
    subject = messages[0]["subject"] if len(messages) == 1 else f"Duty allotments: {len(messages)} teachers"
    body = messages[0]["body"] if len(messages) == 1 else "Duty allotments\n\n" + "\n".join(lines) + "\n"
    return "https://mail.google.com/mail/?" + urlencode({"view": "cm", "fs": 1, "to": inbox, "su": subject, "body": body})


class Password(BaseModel):
    password: str = Field(..., min_length=8, max_length=200)


class Selection(BaseModel):
    ids: List[str] = Field(..., min_length=1, max_length=60)


class Send(Selection):
    sent_by: str = Field(..., min_length=2, max_length=60)
    mode: str                                   # what the person saw and confirmed: "test" or "real"


def _messages(ids: List[str]) -> List[Dict[str, Any]]:
    records = {r["id"]: r for r in live_state.read_json(ALLOTMENTS, [])}
    if any(i not in records for i in ids):
        raise HTTPException(status_code=404, detail="An allotment no longer exists. Reload the list.")
    roster = _service().state.roster
    out = []
    for r in (records[i] for i in dict.fromkeys(ids)):
        person = roster.loc[r["faculty_id"]]
        if str(person["email"]).endswith(DEMO_DOMAIN):
            raise HTTPException(status_code=409, detail="These are placeholder teachers; there is no one to e-mail.")
        text = team_planner.notification(person, r["duty"], r["event_name"], r["department"],
                                         date.fromisoformat(r["event_date"]), r["start_time"], r["duration_min"])
        out.append({"id": r["id"], "name": r["name"], "recipient": str(person["email"]), **text,
                    "sent_before": r.get("mail", {}).get("real")})
    return out


@router.post("/preview", dependencies=[Depends(same_origin)])
def preview(selection: Selection) -> Dict[str, Any]:
    messages = _messages(selection.ids)
    cfg = config()
    inbox = _file_settings().get("NOTIFY_REDIRECT_TO")
    records = {r["id"]: r for r in live_state.read_json(ALLOTMENTS, [])}
    return {"draft": draft_link(inbox, messages, records) if inbox else None,
            "can_set_password": bool(_file_settings().get("NOTIFY_SMTP_USER")),
            "mode": mode(cfg), "count": len(messages), "names": [m["name"] for m in messages],
            "already_sent": [m["name"] for m in messages if m["sent_before"]],
            "test_inbox": inbox,
            "subject": messages[0]["subject"], "body": messages[0]["body"]}


@router.post("/password", dependencies=[Depends(same_origin)])
def set_password(request: Password) -> Dict[str, str]:
    """Check an app password by signing in (nothing is sent), then save it in the git-ignored settings file."""
    password = "".join(request.password.split())                 # Google shows it in groups of four
    v = _file_settings()
    host, user = v.get("NOTIFY_SMTP_HOST"), v.get("NOTIFY_SMTP_USER")
    if not host or not user:
        raise HTTPException(status_code=409, detail="Set the mail server and sign-in name in .env.notify first.")
    try:
        with smtplib.SMTP(host, int(v.get("NOTIFY_SMTP_PORT") or 587), timeout=20) as smtp:
            smtp.starttls(context=ssl.create_default_context())
            smtp.login(user, password)
    except smtplib.SMTPAuthenticationError:
        raise HTTPException(status_code=409, detail=f"The mail server refused this password for {user}. Use a "
                                                    "16-letter app password, not your normal password.")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach the mail server: {type(exc).__name__}.")
    _save_setting("NOTIFY_SMTP_PASSWORD", password)
    return {"saved_for": user}


def _save_setting(key: str, value: str) -> None:
    path = os.getenv("NOTIFY_ENV_FILE", ".env.notify")
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except OSError:
        lines = []
    lines = [line for line in lines if not line.strip().startswith(key + "=")] + [f"{key}={value}"]
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.write("\n".join(lines) + "\n")


class _Outbox:
    """The chosen messages, in the shape notify.dispatch reads and reports to."""
    def __init__(self, messages: List[Dict[str, Any]]):
        self.messages, self.results = messages, {}

    def notifications(self, status: str, limit: int) -> List[Dict[str, Any]]:
        return self.messages[:limit]

    def mark_notification(self, message_id: str, status: str, **details: Any) -> None:
        self.results[message_id] = status


@router.post("", dependencies=[Depends(same_origin)])
def send(request: Send) -> Dict[str, Any]:
    with _lock:
        outbox = _Outbox(_messages(request.ids))
        cfg = config()
        if mode(cfg) == "not_configured":
            raise HTTPException(status_code=409, detail="Mail is not set up: fill in .env.notify first.")
        if mode(cfg) != request.mode:
            raise HTTPException(status_code=409, detail="The mail settings changed. Press the button again.")
        try:
            result = notify.dispatch(outbox, limit=len(outbox.messages), cfg=cfg, smtp_factory=smtplib.SMTP)
        except Exception as exc:                       # connection or sign-in failure: nothing was sent
            raise HTTPException(status_code=502, detail=f"Mail server refused: {type(exc).__name__}. "
                                                        "Check .env.notify.")
        _remember(outbox.results, request.mode)
    append_audit_event({"event": "duty_mail", "mode": request.mode, "sent_by": request.sent_by,
                        "sent": result["sent"], "failed": result["failed"], "allotments": list(outbox.results)})
    live_activity.record("mail sent", f"Duty e-mail by {request.sent_by}",
                         f"{result['sent']} sent, {result['failed']} failed"
                         + (" (to the test inbox)" if request.mode == "test" else ""))
    return {"sent": result["sent"], "failed": result["failed"], "mode": request.mode}


def _remember(results: Dict[str, str], sent_mode: str) -> None:
    records = live_state.read_json(ALLOTMENTS, [])
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for r in records:
        if results.get(r["id"]) == "sent":
            r.setdefault("mail", {})[sent_mode] = now
    live_state.write_json(ALLOTMENTS, records)
