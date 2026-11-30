"""
Public demo mode (Vercel, or PUBLIC_DEMO=1): anyone with the link can look and run predictions, nothing else.

Allow-list, so a new endpoint is closed on the public site until someone decides otherwise.
"""

import os

from fastapi import Request
from fastapi.responses import JSONResponse

from app import models_hub
from faculty_allocation.demo_data import shareable

READ_BLOCKED = ("/artifacts", "/api/artifacts", "/api/deployments", "/api/live", "/api/duty/assignments", "/api/checks", "/jenkins", "/cicd")
DUTY_PREVIEWS = ("/api/duty/rank", "/api/duty/conference")        # read-only: nothing is saved or sent


def is_public() -> bool:
    return bool(os.getenv("VERCEL") or os.getenv("PUBLIC_DEMO") == "1")


def allowed(method: str, path: str) -> bool:
    if path.startswith(READ_BLOCKED):
        return False
    if path.startswith("/api/duty"):                     # placeholder teachers, or a private preview
        return shareable(models_hub.DATA_DIR) and (method in ("GET", "HEAD") or path in DUTY_PREVIEWS)
    if method in ("GET", "HEAD", "OPTIONS"):
        return True
    return method == "POST" and path.startswith("/predict/")


async def guard_public_demo(request: Request, call_next):
    if is_public() and not allowed(request.method, request.url.path):
        return JSONResponse(status_code=403, content={"detail": "Not available on the public demo."})
    return await call_next(request)
