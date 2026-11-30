"""Files the live dashboard writes: model slots, retrained models and duty allotments (never the served models)."""

import json
import os
import tempfile
from typing import Any

DEFAULT_DIR = os.path.join("reports", "dashboard_state")


def state_dir() -> str:
    return os.getenv("DASHBOARD_STATE_DIR", DEFAULT_DIR)


def path(*parts: str) -> str:
    return os.path.join(state_dir(), *parts)


def read_json(name: str, default: Any) -> Any:
    try:
        with open(path(name)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(name: str, value: Any) -> None:
    os.makedirs(state_dir(), exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=state_dir(), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(value, f, indent=2)
    os.replace(temporary, path(name))                      # readers never see a half-written file
