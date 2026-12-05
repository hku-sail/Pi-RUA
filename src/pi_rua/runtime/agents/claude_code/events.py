"""Claude SDK messages projected into pi-rua events and terminal state."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from pi_rua.core.constants import MCP_TOOL_PREFIX
from pi_rua.runtime.agents.policy_compiler import get_completion_tool_fallbacks
from pi_rua.runtime.events import AgentActivity, AssistantText, ReasoningSummary, ToolCall


def get(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def kind(value: Any) -> str:
    return str(value.get("type") or value.get("kind") or "") if isinstance(value, dict) else type(value).__name__


def finish_succeeded(block, *, require_ended: bool = False):
    if get(block, "is_error", False):
        return False
    for content in get(block, "content", []) or []:
        if get(content, "type") != "text":
            continue
        try:
            value = json.loads(get(content, "text", ""))
        except ValueError:
            continue
        if isinstance(value, dict) and "call_ok" in value:
            ok = value["call_ok"] is True and not value.get("error")
            if require_ended or "ended" in value:
                return ok and value.get("ended") is True
            return ok
    return False


def _iter_result_dicts(block):
    raw_content = get(block, "content", None)
    items = [raw_content] if isinstance(raw_content, (str, dict)) else (raw_content or [])
    for content in items:
        if isinstance(content, str):
            text = content
        elif get(content, "type") == "text":
            text = get(content, "text", "")
        else:
            continue
        if not isinstance(text, str):
            continue
        stripped = text.strip()
        if not stripped.startswith("{"):
            continue
        try:
            value = json.loads(stripped)
        except ValueError:
            continue
        if not isinstance(value, dict):
            continue
        yield value
        sub_results = value.get("results")
        if isinstance(sub_results, list):
            for entry in sub_results:
                if isinstance(entry, dict) and "output" in entry:
                    sub = entry["output"]
                    if isinstance(sub, dict):
                        yield sub
                    elif isinstance(sub, str) and sub.strip().startswith("{"):
                        try:
                            parsed_sub = json.loads(sub)
                        except ValueError:
                            continue
                        if isinstance(parsed_sub, dict):
                            yield parsed_sub


def tool_result_reports_episode_ended(block):
    if get(block, "is_error", False):
        return False
    for value in _iter_result_dicts(block):
        if value.get("call_ok", True) is not True:
            continue
        if value.get("ended") is True:
            return True
        env_state = value.get("state")
        if isinstance(env_state, dict) and env_state.get("ended") is True:
            return True
        rem = value.get("remaining_steps")
        if isinstance(rem, int) and not isinstance(rem, bool) and rem <= 0:
            return True
        feedback = value.get("feedback")
        if isinstance(feedback, dict) and feedback.get("stop_reason") == "native_end":
            return True
    return False


def _bare_tool_name(name: str) -> str:
    return name[len(MCP_TOOL_PREFIX):] if name.startswith(MCP_TOOL_PREFIX) else name


class ClaudeEvents:
    def __init__(self, bus, binding, *, completion_tools: Iterable[str] | None = None):
        self.bus, self.binding = bus, binding
        self.completion_tools: frozenset[str] | None = (
            frozenset(_bare_tool_name(str(name)) for name in completion_tools)
            if completion_tools is not None
            else None
        )
        self.turns = self.tool_calls = self.steps = 0
        self.texts: list[str] = []
        self.seen_messages: set[Any] = set()
        self.seen_calls: set[Any] = set()
        self.finish_calls: dict[Any, tuple[dict[str, Any], bool]] = {}
        self.finish_request: dict[str, Any] | None = None
        self.episode_ended: bool = False
        self.completed = False
        self.error: str | None = None
        self.stop_reason: str | None = None
        self.session_id: str | None = None

    def _is_completion_tool(self, name: str) -> tuple[bool, bool]:
        bare = _bare_tool_name(name)
        if self.completion_tools is not None:
            return (bare in self.completion_tools, False)
        fallbacks = get_completion_tool_fallbacks()
        lowered = bare.lower()
        if lowered in fallbacks:
            return (True, bool(fallbacks[lowered]))
        return (False, False)

    def emit(self, event):
        if self.bus:
            self.bus.emit(event)

    def consume(self, message):
        message_kind = kind(message)
        parent_call = get(message, "parent_tool_use_id")
        if parent_call:
            self._consume_child_message(message, parent_call)
            return
        # TaskStartedMessage is a SystemMessage subclass with a distinct class name.
        if get(message, "subtype") == "task_started":
            self._consume_task_started(message)
            return
        if message_kind == "SystemMessage":
            self._consume_system_message(message)
            return
        if message_kind == "AssistantMessage":
            self._consume_assistant_message(message)
        elif message_kind == "UserMessage":
            self._consume_user_message(message)
        elif message_kind == "ResultMessage":
            self._consume_result_message(message)

    def _consume_child_message(self, message, parent_call) -> None:
        # Tool hooks carry the authoritative child ID. Keep child prose
        # separate from the main agent's completion and accounting.
        agent_id, parent_agent_id = self.binding.child_identity(parent_call)
        for block in get(message, "content", []) or []:
            block_text = get(block, "text")
            if kind(block) == "TextBlock" and isinstance(block_text, str) and block_text:
                self.emit(
                    AgentActivity(
                        kind="message",
                        item_id=parent_call,
                        agent_id=agent_id,
                        parent_agent_id=parent_agent_id,
                        label="subagent",
                        text=block_text,
                    )
                )

    def _consume_task_started(self, message) -> None:
        data = get(message, "data", {})
        agent_id = get(message, "task_id") or data.get("task_id")
        parent_call = get(message, "tool_use_id") or data.get("tool_use_id")
        if agent_id and parent_call:
            self.binding.register_subagent(agent_id, parent_call)

    def _consume_system_message(self, message) -> None:
        subtype = get(message, "subtype", "")
        if subtype in {"init", "compact_boundary"}:
            self.emit(
                AgentActivity(
                    kind="started" if subtype == "init" else "compacted",
                    agent_id=self.binding.thread_id,
                    label="main",
                    text=json.dumps(get(message, "data", {}).get("compact_metadata", {})),
                )
            )

    def _consume_assistant_message(self, message) -> None:
        identity = get(message, "message_id")
        if identity is None or identity not in self.seen_messages:
            self.turns += 1
            if identity:
                self.seen_messages.add(identity)
        if get(message, "error"):
            self.error = str(get(message, "error"))
        for block in get(message, "content", []) or []:
            self._consume_assistant_block(block)

    def _consume_assistant_block(self, block) -> None:
        block_kind = kind(block)
        if block_kind == "TextBlock":
            block_text = get(block, "text")
            if isinstance(block_text, str) and block_text:
                self.texts.append(block_text)
                self.steps += 1
                self.emit(AssistantText(text=block_text, agent_step=self.steps, turn=self.turns))
        elif block_kind == "ThinkingBlock":
            thinking = get(block, "thinking")
            if isinstance(thinking, str) and thinking:
                self.emit(ReasoningSummary(text=thinking))
        elif block_kind == "ToolUseBlock":
            call_id = get(block, "id")
            if call_id in self.seen_calls:
                return
            self.seen_calls.add(call_id)
            self.tool_calls += 1
            self.steps += 1
            raw_name = get(block, "name", "")
            name = raw_name if isinstance(raw_name, str) else str(raw_name)
            raw_arguments = get(block, "input", {})
            arguments: dict[str, Any] = raw_arguments if isinstance(raw_arguments, dict) else {}
            self.emit(ToolCall(tool_name=name, arguments=arguments, source_step=self.steps, turn=self.turns))
            is_completion, require_ended = self._is_completion_tool(name)
            if is_completion and isinstance(raw_arguments, dict):
                self.finish_calls[call_id] = (raw_arguments, require_ended)

    def _consume_user_message(self, message) -> None:
        for block in get(message, "content", []) or []:
            if kind(block) != "ToolResultBlock":
                continue
            call_id = get(block, "tool_use_id")
            self.binding.tool_result(call_id, failed=get(block, "is_error", False))
            entry = self.finish_calls.pop(call_id, None)
            if entry is not None:
                arguments, require_ended = entry
                if finish_succeeded(block, require_ended=require_ended):
                    self.finish_request = arguments
            if tool_result_reports_episode_ended(block):
                self.episode_ended = True

    def _consume_result_message(self, message) -> None:
        self.session_id = get(message, "session_id")
        subtype, reason = get(message, "subtype", ""), get(message, "terminal_reason")
        self.completed = (
            subtype == "success"
            and not get(message, "is_error", False)
            and reason in {None, "completed"}
        )
        if subtype == "error_max_turns":
            self.stop_reason = "max_turns"
        elif not self.completed:
            if subtype == "error_max_budget_usd":
                self.stop_reason = "budget_limit"
            details = get(message, "errors") or [get(message, "result") or reason or subtype]
            self.error = f"Claude Agent SDK ended ({subtype}): {'; '.join(str(x) for x in details)}"
