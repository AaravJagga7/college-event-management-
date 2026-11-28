"""Shared helpers: config, subprocess execution, paths."""

import os
import subprocess
from typing import Any, Dict, List, Optional

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(ROOT, ".ci-tmp")
RELEASES = os.path.join(ROOT, "reports", "releases")


class GateFailed(RuntimeError):
    """A pipeline gate did not pass."""


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    with open(path or os.path.join(ROOT, "configs", "release.yaml")) as f:
        return yaml.safe_load(f)


def run(cmd: List[str], check: bool = True, env: Optional[Dict[str, str]] = None, timeout: int = 1800,
        cwd: str = ROOT) -> subprocess.CompletedProcess:
    """Run a command, capturing output. Raises GateFailed (with the tail of the output) when check=True fails."""
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
    if check and proc.returncode != 0:
        tail = (proc.stdout + "\n" + proc.stderr)[-3000:]
        raise GateFailed(f"command failed ({proc.returncode}): {' '.join(cmd[:6])} ...\n{tail}")
    return proc


def git_sha(short: bool = True) -> str:
    try:
        sha = run(["git", "rev-parse", "HEAD"]).stdout.strip()
        dirty = run(["git", "status", "--porcelain", "--untracked-files=no"]).stdout.strip()
    except Exception:
        return "unknown"
    sha = sha[:12] if short else sha
    return f"{sha}-dirty" if dirty else sha
