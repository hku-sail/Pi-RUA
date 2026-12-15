"""Transport-neutral call identity propagated into execution workers."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_call: ContextVar[dict[str, Any] | None] = ContextVar("tool_call_identity", default=None)


def current_call():
    return dict(_call.get() or {})


@contextmanager
def call_context(call_id, batch_id=""):
    token = _call.set({"call_id": call_id, "batch_id": batch_id})
    try:
        yield
    finally:
        _call.reset(token)
