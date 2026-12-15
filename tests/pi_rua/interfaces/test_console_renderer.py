"""Unit tests for ConsoleRenderer and ConsoleSubscriber event handling."""

from __future__ import annotations

import io
import unittest

from pi_rua.core.events import (
    AgentActivity,
    AgentRunFinished,
    AgentRunStarted,
    AssistantText,
    ContextCompacted,
    ErrorEvent,
    EventBus,
    ModelRequest,
    ReasoningSummary,
    SessionClosed,
    SessionOpened,
    ToolCall,
    ToolCallBatch,
    ToolExecution,
    ToolQueueSnapshot,
    ToolResult,
)
from pi_rua.runtime.events.console import ConsoleRenderer
from pi_rua.runtime.events.subscribers import ConsoleSubscriber, EventSubscriptions
from pi_rua.runtime.tools.toolkit import ImageAttachment


class TestConsoleRenderer(unittest.TestCase):
    def test_console_subscriber_handles_every_event_without_error(self) -> None:
        buf = io.StringIO()
        renderer = ConsoleRenderer(stream=buf)
        bus = EventBus()
        subs = EventSubscriptions(bus)
        subs.add(ConsoleSubscriber(renderer))

        events = [
            SessionOpened(integration="libero_plus", instruction="pick mug"),
            AgentRunStarted(
                integration="libero_plus",
                agent_backend="native",
                instruction="pick mug",
                model="test-model",
                tool_event_source="execution",
            ),
            ReasoningSummary(text="Inspecting workspace."),
            AssistantText(text="Moving to mug.", agent_step=1, turn=1),
            ToolCallBatch(batch_id="b1", tool_names=("move",), tool_calls=({"name": "move"},)),
            ToolCall(call_id="c1", batch_id="b1", tool_name="move", arguments={"x": 0.1}, source_step=1, turn=1),
            ToolExecution(execution_id="e1", call_id="c1", tool_name="move", phase="started"),
            ToolQueueSnapshot(resources={"arm": "busy"}),
            ToolResult(
                call_id="c1",
                batch_id="b1",
                tool_name="move",
                success=True,
                output={"ok": True},
                images=(ImageAttachment(name="view.png", data=b"png", mime_type="image/png"),),
                tool_execution_seq=1,
                turn=1,
            ),
            AgentActivity(kind="tool_completed", tool_names=("move",)),
            AgentActivity(kind="note", text="steady"),
            ContextCompacted(exchange_index=2, dropped_blocks=1, reason="budget"),
            ModelRequest(exchange_id="x1", phase="finished", success=True),
            ErrorEvent(message="minor warning", source_step=2, turn=1),
            AgentRunFinished(
                success=True,
                task_success=True,
                turns=3,
                steps=5,
                tool_calls=2,
                message="completed task",
                elapsed_s=1.2,
            ),
            SessionClosed(task_success=True, accepted=True),
        ]

        for event in events:
            bus.emit(event)

        self.assertEqual(subs.errors, {})
        output = buf.getvalue()
        self.assertIn("[session] start agent=native model=test-model task=pick mug", output)
        self.assertIn("[session] finish status=ok turns=3 completed task", output)
        self.assertIn("[result #1] move ok images=1", output)
        subs.close()

    def test_console_subscriber_agent_source_renders_only_failed_tool_results(self) -> None:
        buf = io.StringIO()
        subscriber = ConsoleSubscriber(ConsoleRenderer(stream=buf))
        subscriber(AgentRunStarted(tool_event_source="agent", agent_backend="codex", model="m", instruction="t"))
        subscriber(ToolCallBatch(batch_id="b1", tool_names=("move",)))
        subscriber(ToolCall(tool_name="move", source_step=1))
        subscriber(ToolResult(tool_name="move", success=True, output={"ok": True}, tool_execution_seq=1))
        subscriber(ToolResult(tool_name="move", success=False, output="boom", tool_execution_seq=2))
        subscriber(AgentRunFinished(success=False, turns=1, message="aborted"))

        output = buf.getvalue()
        self.assertNotIn("[batch", output)
        self.assertNotIn("[tool #1]", output)
        self.assertNotIn("[result #1]", output)
        self.assertIn("[tool-error #2] move: boom", output)
        self.assertIn("[session] finish status=failed turns=1 aborted", output)


if __name__ == "__main__":
    unittest.main()
