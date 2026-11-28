"""Per-request context (request id, endpoint) shared by the middleware and the prediction logger."""

import uuid
from contextvars import ContextVar

_request_id: ContextVar[str] = ContextVar("request_id", default="")
_endpoint: ContextVar[str] = ContextVar("endpoint", default="")


def set_request_context(request_id: str, endpoint: str) -> None:
    _request_id.set(request_id)
    _endpoint.set(endpoint)


def current_request_id() -> str:
    """Request id of the current HTTP request (a fresh uuid outside a request, e.g. in scripts)."""
    return _request_id.get() or uuid.uuid4().hex


def current_endpoint() -> str:
    return _endpoint.get() or "internal"
