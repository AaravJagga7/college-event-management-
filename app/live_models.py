"""
Blue-green model slots inside the dashboard.

A slot is a set of model files. ``None`` means "the served file" (read-only). Traffic is split between the slots
by percentage; each booking request is answered completely by one slot.
"""

import os
import random
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Dict, Optional

import joblib

from app import live_state
from app.registry import registry

TASKS = ("approval", "attendance", "budget")
OTHER = {"blue": "green", "green": "blue"}
_request_slot: ContextVar[Optional[str]] = ContextVar("model_slot", default=None)


def initial() -> Dict[str, Any]:
    return {"live": "blue", "previous": None, "traffic": {"blue": 100, "green": 0},
            "slots": {"blue": {"version": 1, "files": {}, "scores": {}}, "green": None}}


def read() -> Dict[str, Any]:
    return live_state.read_json("slots.json", None) or initial()


def write(state: Dict[str, Any]) -> None:
    live_state.write_json("slots.json", state)


@lru_cache(maxsize=16)
def _load(file: str, mtime: float) -> Any:
    return joblib.load(file)


def slot_model(state: Dict[str, Any], slot: str, task: str, base: Any = registry) -> Any:
    file = ((state["slots"].get(slot) or {}).get("files") or {}).get(task)
    if file:
        full = live_state.path(file)
        if os.path.isfile(full):
            return _load(full, os.path.getmtime(full))
    return base.load_model(task)


def pick_slot(state: Dict[str, Any], draw: float = None) -> str:
    draw = random.uniform(0, 100) if draw is None else draw      # nosec B311 - traffic splitting, not security
    return "green" if draw < state["traffic"].get("green", 0) else "blue"


def start_request() -> str:
    """Choose one slot for the whole booking request."""
    slot = pick_slot(read())
    _request_slot.set(slot)
    return slot


def model_for(task: str, base: Any = registry) -> Any:
    state = read()
    return slot_model(state, _request_slot.get() or pick_slot(state), task, base)
