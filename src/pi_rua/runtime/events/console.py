"""Concise line-oriented console renderer for session event logs."""

from __future__ import annotations

import json
import sys
from typing import TextIO

from pi_rua.runtime.events import (
    AgentActivity,
    AgentRunFinished,
    AgentRunStarted,
    AssistantText,
    ErrorEvent,
    Event,
    ReasoningSummary,
    ToolCall,
    ToolCallBatch,
    ToolResult,
)


def _preview(value: object, limit: int = 240) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


class ConsoleRenderer:
    """Emit concise, line-oriented session progress to stdout/stderr."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream or sys.stdout

    def _emit(self, line: str) -> None:
        print(line, file=self._stream, flush=True)

    def render(self, event: Event) -> None:
        if isinstance(event, AgentRunStarted):
            self._emit(
                f"[session] start agent={event.agent_backend} model={event.model} task={_preview(event.instruction, 160)}"
            )
        elif isinstance(event, AgentRunFinished):
            status = "ok" if event.success else "failed"
            self._emit(f"[session] finish status={status} turns={event.turns} {_preview(event.message, 160)}")
        elif isinstance(event, ToolCallBatch):
            names = ",".join(event.tool_names)
            self._emit(f"[batch {event.batch_id}] {names}")
        elif isinstance(event, ToolCall):
            self._emit(f"[tool #{event.source_step}] {event.tool_name}({_preview(event.arguments, 180)})")
        elif isinstance(event, ToolResult):
            status = "ok" if event.success else "err"
            img_note = f" images={len(event.images)}" if event.images else ""
            self._emit(f"[result #{event.tool_execution_seq}] {event.tool_name} {status}{img_note} {_preview(event.output, 180)}")
        elif isinstance(event, AgentActivity):
            if event.kind in {"tool_started", "tool_completed", "tool_failed"}:
                label = ",".join(event.tool_names) or "tool"
                self._emit(f"[agent:{event.kind}] {label}")
            elif event.text:
                self._emit(f"[agent:{event.kind}] {_preview(event.text, 180)}")
        elif isinstance(event, AssistantText):
            self._emit(f"[assistant #{event.agent_step}] {_preview(event.text, 240)}")
        elif isinstance(event, ReasoningSummary):
            self._emit(f"[reasoning] {_preview(event.text, 180)}")
        elif isinstance(event, ErrorEvent):
            self._emit(f"[error #{event.source_step}] {_preview(event.message, 240)}")

    def render_execution_failure(self, event: ToolResult) -> None:
        self._emit(f"[tool-error #{event.tool_execution_seq}] {event.tool_name}: {_preview(event.output, 240)}")

    def close(self) -> None:
        return None
