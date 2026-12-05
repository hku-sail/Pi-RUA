"""Event types and EventBus publish/subscribe support.

Provide one live event stream for terminal views and JSONL persistence.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from pi_rua.core.types import is_bool_like

if TYPE_CHECKING:
    from pi_rua.core.tool_contracts import ImageAttachment

logger = logging.getLogger(__name__)


# Event types


@dataclass
class Event:
    timestamp_unix_s: float = field(default_factory=time.time)
    event_seq: int = 0


@dataclass
class SessionOpened(Event):
    integration: str = ""
    instruction: str = ""


@dataclass
class SessionClosed(Event):
    task_success: bool | None = None
    accepted: bool = True
    failure_category: str | None = None


# Agent run events


@dataclass
class AgentRunStarted(Event):
    integration: str = ""
    agent_backend: str = ""
    instruction: str = ""
    model: str = ""
    tool_event_source: Literal["agent", "execution"] = "execution"


@dataclass
class AgentRunFinished(Event):
    # Agent outcome: the agent finished normally rather than crashing.
    success: bool = False
    # Official episode outcome; None means the environment does not provide one.
    task_success: bool | None = None
    turns: int = 0
    steps: int = 0
    tool_calls: int = 0
    message: str = ""
    elapsed_s: float = 0.0


# Content events


@dataclass
class ReasoningSummary(Event):
    """Public model reasoning summary, not the complete hidden reasoning trace."""

    text: str = ""


@dataclass
class AssistantText(Event):
    text: str = ""
    # Agent content-item position, including messages and native tool calls.
    agent_step: int = 0
    turn: int = 0


@dataclass
class ToolCallBatch(Event):
    """Tools emitted by one provider response before individual calls run."""

    batch_id: str = ""
    tool_names: tuple[str, ...] = ()
    tool_calls: tuple[dict[str, Any], ...] = ()


@dataclass
class ToolQueueSnapshot(Event):
    """Runtime's active tasks; trajectory events retain completed history."""

    resources: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentActivity(Event):
    """Normalized agent activity without task-specific semantics."""

    kind: str = ""
    agent_id: str = ""
    parent_agent_id: str = ""
    turn_id: str = ""
    label: str = ""
    item_id: str = ""
    transport_call_id: str = ""
    exchange_id: str = ""
    tool_names: tuple[str, ...] = ()
    tool_calls: tuple[dict[str, Any], ...] = ()
    text: str = ""


@dataclass
class ContextCompacted(Event):
    """Emitted when gateway context selection truncates or compacts history."""

    exchange_index: int = 0
    dropped_blocks: int = 0
    reason: str = ""


@dataclass
class ToolCall(Event):
    call_id: str = ""
    batch_id: str = ""
    execution_id: str = ""
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    # Legacy source-provided position; cannot correlate calls with execution results.
    source_step: int = 0
    turn: int = 0


@dataclass
class ToolResult(Event):
    call_id: str = ""
    batch_id: str = ""
    execution_id: str = ""
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    success: bool = True
    output: Any = None
    images: tuple[ImageAttachment, ...] = field(default_factory=tuple, repr=False)
    tool_execution_seq: int = 0
    turn: int = 0


@dataclass
class ErrorEvent(Event):
    message: str = ""
    # Legacy source-provided position; no cross-source ordering guarantee.
    source_step: int = 0
    turn: int = 0


@dataclass
class ToolExecution(Event):
    """Actual runtime work, distinct from an SDK submission acknowledgement."""

    execution_id: str = ""
    call_id: str = ""
    batch_id: str = ""
    job_id: str = ""
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    resource: str = ""
    phase: str = ""
    success: bool | None = None
    error: str = ""


@dataclass
class ModelRequest(Event):
    """Gateway request wall time includes transport, provider wait and retries."""

    exchange_id: str = ""
    agent_id: str = ""
    phase: str = ""
    success: bool | None = None


# ─── EventBus ─────────────────────────────────────────────────────────────────


class EventBus:
    """Thread-safe publish/subscribe bus with FIFO ordered dispatch, fault isolation, and history control.

    Enqueues events under a short internal lock and drains them in strict FIFO event_seq order
    outside the lock, preserving monotonic delivery order on re-entrant emit() calls while
    preventing deadlocks across subscriber callbacks and external locks.
    Pass ``retain_history=False`` in long-running sessions so binary ToolResult.images are
    never pinned in RAM after delivery.
    """

    def __init__(
        self,
        *,
        retain_history: bool = True,
        max_history: int | None = None,
    ) -> None:
        if max_history is not None and (
            is_bool_like(max_history) or not isinstance(max_history, int) or max_history <= 0
        ):
            raise ValueError("max_history must be a positive integer or None")
        self._lock = threading.Lock()
        self._handlers: list[Callable[[Event], None]] = []
        self._retain_history = bool(retain_history)
        self._history: deque[Event] | None = (
            deque(maxlen=max_history) if self._retain_history else None
        )
        self._next_seq = 1
        self._pending: deque[Event] = deque()
        self._draining = False

    @property
    def history_enabled(self) -> bool:
        return self._retain_history

    def subscribe(self, handler: Callable[[Event], None]) -> None:
        with self._lock:
            if handler not in self._handlers:
                self._handlers.append(handler)

    def unsubscribe(self, handler: Callable[[Event], None]) -> None:
        with self._lock:
            self._handlers = [h for h in self._handlers if h is not handler]

    def emit(self, event: Event) -> None:
        with self._lock:
            event.event_seq = self._next_seq
            self._next_seq += 1
            if self._history is not None:
                self._history.append(event)
            self._pending.append(event)
            if self._draining:
                return
            self._draining = True

        try:
            while True:
                with self._lock:
                    if not self._pending:
                        self._draining = False
                        return
                    next_event = self._pending.popleft()
                    handlers = tuple(self._handlers)
                for handler in handlers:
                    try:
                        handler(next_event)
                    except Exception:
                        logger.exception(
                            "EventBus subscriber %r raised while handling %s (seq=%s)",
                            handler,
                            type(next_event).__name__,
                            next_event.event_seq,
                        )
        except BaseException:
            with self._lock:
                self._draining = False
            raise

    def replay(self) -> list[Event]:
        """Return retained event history; raises RuntimeError when history retention is disabled."""
        with self._lock:
            if self._history is None:
                raise RuntimeError(
                    "EventBus history retention is disabled; initialize with retain_history=True to replay events"
                )
            return list(self._history)

    def clear_history(self) -> None:
        """Drop all retained events (no-op when history retention is disabled)."""
        with self._lock:
            if self._history is not None:
                self._history.clear()


__all__ = [
    "AgentActivity",
    "AgentRunFinished",
    "AgentRunStarted",
    "AssistantText",
    "ContextCompacted",
    "ErrorEvent",
    "Event",
    "EventBus",
    "ModelRequest",
    "ReasoningSummary",
    "SessionClosed",
    "SessionOpened",
    "ToolCall",
    "ToolCallBatch",
    "ToolExecution",
    "ToolQueueSnapshot",
    "ToolResult",
]
