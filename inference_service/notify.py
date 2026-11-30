"""
Notification dispatch for the faculty-coordinator outbox.

The API only QUEUES notifications. Dispatch happens on an explicit call (POST /allocate/notifications/dispatch,
or scripts/faculty/send_notifications.py) and only if SMTP is configured with NOTIFY_SMTP_HOST (+ NOTIFY_SMTP_PORT,
NOTIFY_SMTP_USER, NOTIFY_SMTP_PASSWORD, NOTIFY_FROM). NOTIFY_REDIRECT_TO sends every message to one test inbox
instead of the real faculty address (recommended until the workflow is approved).
"""

import os
import smtplib
import ssl
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any, Dict, Optional


def smtp_config() -> Optional[Dict[str, Any]]:
    host = os.getenv("NOTIFY_SMTP_HOST")
    if not host:
        return None
    return {"host": host, "port": int(os.getenv("NOTIFY_SMTP_PORT", "587")), "user": os.getenv("NOTIFY_SMTP_USER"),
            "password": os.getenv("NOTIFY_SMTP_PASSWORD"), "from": os.getenv("NOTIFY_FROM", "events-office@localhost"),
            "redirect_to": os.getenv("NOTIFY_REDIRECT_TO")}


def dispatch(store, limit: int = 50, cfg: Optional[Dict[str, Any]] = None, smtp_factory=smtplib.SMTP) -> Dict[str, Any]:
    cfg = cfg if cfg is not None else smtp_config()
    if not cfg:
        return {"status": "not_configured", "sent": 0,
                "detail": "set NOTIFY_SMTP_HOST (and NOTIFY_REDIRECT_TO for a test inbox) to enable sending"}
    sent = failed = 0
    queued = store.notifications("queued", limit)
    with smtp_factory(cfg["host"], cfg["port"], timeout=20) as smtp:
        if cfg.get("user"):
            smtp.starttls(context=ssl.create_default_context())   # check the server's certificate
            smtp.login(cfg["user"], cfg["password"])
        for n in queued:
            msg = EmailMessage()
            msg["From"], msg["Subject"] = cfg["from"], n["subject"]
            msg["To"] = cfg.get("redirect_to") or n["recipient"]
            msg.set_content(n["body"] + (f"\n[test redirect: originally for {n['recipient']}]" if cfg.get("redirect_to") else ""))
            try:
                smtp.send_message(msg)
                store.mark_notification(n["id"], "sent", sent_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
                sent += 1
            except Exception as exc:
                store.mark_notification(n["id"], "failed", error=str(exc)[:500])
                failed += 1
    return {"status": "ok", "sent": sent, "failed": failed, "redirected": bool(cfg.get("redirect_to"))}
