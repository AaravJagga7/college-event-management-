"""
Run the project's lint and smoke tests from FastAPI (see /docs, section "Checks"). Local machine only.

  GET /api/checks/lint     ruff over the project
  GET /api/checks/smoke    deployment/smoke/smoke_test.py against this running server
"""

import importlib.util
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, Request

from app.models_hub import local_only

SMOKE_SCRIPT = os.path.join("deployment", "smoke", "smoke_test.py")
router = APIRouter(prefix="/api/checks", tags=["Checks"], dependencies=[Depends(local_only)])


def _run(args: List[str]) -> Dict[str, Any]:
    """Run a fixed command with this Python; nothing from the request goes into it except the server's own port."""
    started = time.time()
    try:
        done = subprocess.run([sys.executable, *args], capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="The check took longer than 3 minutes.")
    return {"exit_code": done.returncode, "seconds": round(time.time() - started, 2),
            "stdout": done.stdout, "stderr": done.stderr[-4000:]}


@router.get("/lint")
def lint() -> Dict[str, Any]:
    if importlib.util.find_spec("ruff") is None:
        raise HTTPException(status_code=503, detail="ruff is not installed here; the Docker build runs lint instead.")
    result = _run(["-m", "ruff", "check", ".", "--output-format", "json"])
    try:
        findings = json.loads(result["stdout"])
    except ValueError:
        raise HTTPException(status_code=500, detail=f"ruff did not run: {result['stderr'][-500:]}")
    return {"check": "lint", "tool": "ruff", "command": "python -m ruff check .", "passed": result["exit_code"] == 0,
            "findings": len(findings), "details": findings[:50], "seconds": result["seconds"]}


@router.get("/smoke")
def smoke(request: Request) -> Dict[str, Any]:
    if not os.path.isfile(SMOKE_SCRIPT):
        raise HTTPException(status_code=503, detail="The smoke test script is not in this deployment.")
    port = int(request.scope["server"][1])
    result = _run([SMOKE_SCRIPT, "dashboard", f"http://127.0.0.1:{port}"])
    lines = result["stdout"].splitlines()
    checks = [{"name": line[6:], "passed": line.startswith("PASS")} for line in lines
              if line.startswith(("PASS  ", "FAIL  "))]
    return {"check": "smoke", "command": f"python {SMOKE_SCRIPT} dashboard http://127.0.0.1:{port}",
            "passed": result["exit_code"] == 0, "checks": checks, "output": lines, "seconds": result["seconds"]}
