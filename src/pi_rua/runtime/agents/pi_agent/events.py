"""Translate Pi Coding Agent RPC events into Pi-RUA events, completion state, and accounting."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from pi_rua.core.constants import MCP_CALL_ID_META_KEY, MCP_TOOL_PREFIX
from pi_rua.core.tool_contracts import TOOL_TAG_COMPLETION
from pi_rua.runtime.agents.policy_compiler import get_completion_tool_fallbacks
from pi_rua.runtime.events import (
    AgentActivity,
    AssistantText,
    EventBus,
    ReasoningSummary,
)
from pi_rua.runtime.telemetry.logging import get_logger

logger = get_logger("pi_agent.events")


def normalize_tool_call_id(raw_id: Any) -> str:
    """Return the canonical bare `call_id` from either `call_id` or Pi's `call_id|item_id`."""
    if not isinstance(raw_id, str):
        return ""
    text = raw_id.strip()
    if "|" in text:
        call_id, _ = text.split("|", 1)
        return call_id or text
    return text


def bare_tool_name(name: str) -> str:
    """Strip Pi-RUA MCP prefix (or generic `mcp__<server>__` prefix) from a tool name."""
    if name.startswith(MCP_TOOL_PREFIX):
        return name[len(MCP_TOOL_PREFIX) :]
    if name.startswith("mcp__"):
        parts = name.split("__", 2)
        if len(parts) == 3:
            return parts[2]
    return name


def discover_completion_tools(toolkit: Any, executor: Any) -> tuple[str, ...]:
    """Discover completion tools declared via `ToolMetadata.tags` without hardcoding names."""
    found: list[str] = []
    for source in (executor, toolkit):
        if source is None:
            continue
        get_meta = getattr(source, "get_tool_metadata", None)
        if callable(get_meta):
            try:
                meta_map = get_meta() or {}
            except Exception as exc:
                logger.debug("Failed to read tool metadata from %s: %s", type(source).__name__, exc)
                meta_map = {}
            if isinstance(meta_map, Mapping):
                for tool_name, meta in meta_map.items():
                    tags = getattr(meta, "tags", ())
                    if TOOL_TAG_COMPLETION in tags and str(tool_name) not in found:
                        found.append(str(tool_name))
        if found:
            return tuple(found)

    if toolkit is not None:
        raw_tools = getattr(toolkit, "tools", None)
        if isinstance(raw_tools, Mapping):
            for tool_name, tool_def in raw_tools.items():
                meta = getattr(tool_def, "metadata", None)
                tags = getattr(meta, "tags", ()) if meta is not None else ()
                if TOOL_TAG_COMPLETION in tags and str(tool_name) not in found:
                    found.append(str(tool_name))
    return tuple(found)


def discover_completion_tool_name(toolkit: Any, executor: Any) -> str | None:
    """Return the primary completion tool name from metadata tags or fallback registry."""
    tagged = discover_completion_tools(toolkit, executor)
    if tagged:
        return tagged[0]

    names: list[str] = []
    if executor is not None and hasattr(executor, "get_tool_schemas"):
        try:
            for schema in executor.get_tool_schemas() or ():
                if isinstance(schema, Mapping) and isinstance(schema.get("name"), str):
                    names.append(schema["name"])
        except Exception as exc:
            logger.debug("Failed reading tool schemas from executor: %s", exc)
    if not names and toolkit is not None:
        raw_tools = getattr(toolkit, "tools", None)
        if isinstance(raw_tools, Mapping):
            names.extend(str(name) for name in raw_tools)

    fallbacks = get_completion_tool_fallbacks()
    if not fallbacks:
        return None
    for name in names:
        bare = bare_tool_name(name).lower()
        if bare in fallbacks and not fallbacks[bare]:
            return name
    for name in names:
        if bare_tool_name(name).lower() in fallbacks:
            return name
    return None


def _iter_result_dicts(result: Any) -> Iterator[dict[str, Any]]:
    raw_content = result.get("content") if isinstance(result, Mapping) else getattr(result, "content", None)
    if isinstance(raw_content, (str, Mapping)):
        items: list[Any] = [raw_content]
    elif isinstance(raw_content, list):
        items = raw_content
    else:
        items = []

    for content in items:
        if isinstance(content, str):
            text = content
        elif isinstance(content, Mapping) and content.get("type") == "text":
            raw_text = content.get("text", "")
            text = raw_text if isinstance(raw_text, str) else ""
        else:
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
                if not isinstance(entry, dict) or "output" not in entry:
                    continue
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


def tool_result_reports_episode_ended(result: Any, *, is_error: bool = False) -> bool:
    """Return True when a tool result payload indicates the environment ended the episode."""
    if is_error:
        return False
    for value in _iter_result_dicts(result):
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


def tool_result_completed_ok(
    result: Any,
    *,
    is_error: bool = False,
    require_ended: bool = False,
) -> bool:
    """Return True when a completion tool result succeeded and satisfies `ended` requirements."""
    if is_error:
        return False
    saw_payload = False
    saw_ended_flag = False
    for value in _iter_result_dicts(result):
        saw_payload = True
        if "call_ok" in value:
            ok = value["call_ok"] is True and not value.get("error")
            if not ok:
                return False
            if require_ended or "ended" in value:
                saw_ended_flag = True
                if value.get("ended") is True:
                    return True
            else:
                return True
        elif "ended" in value:
            saw_ended_flag = True
            if value.get("ended") is True and not value.get("error"):
                return True
    if require_ended or saw_ended_flag:
        return False
    return not saw_payload or True


def _extract_transport_call_id(result: Any) -> str:
    if not isinstance(result, Mapping):
        return ""
    details = result.get("details")
    if isinstance(details, Mapping):
        meta = details.get("_meta")
        if isinstance(meta, Mapping):
            val = meta.get(MCP_CALL_ID_META_KEY)
            if isinstance(val, str):
                return val
    meta = result.get("_meta")
    if isinstance(meta, Mapping):
        val = meta.get(MCP_CALL_ID_META_KEY)
        if isinstance(val, str):
            return val
    return ""


class PiAgentEventAdapter:
    """Correlate Responses provider tool calls with Pi RPC events (including `call_id|item_id`)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._main_agent_id = ""
        self._started: set[str] = set()
        self._provider_calls: dict[str, dict[str, Any]] = {}
        self._alias_to_canonical: dict[str, str] = {}

    @property
    def main_agent_id(self) -> str:
        with self._lock:
            return self._main_agent_id

    def set_main_agent(self, agent_id: str) -> AgentActivity:
        with self._lock:
            self._main_agent_id = agent_id
            if agent_id:
                self._started.add(agent_id)
        return AgentActivity(
            kind="started",
            agent_id=agent_id,
            parent_agent_id="",
            turn_id="",
            label="main",
        )

    def is_main(self, agent_id: str) -> bool:
        with self._lock:
            return not agent_id or agent_id == self._main_agent_id

    def prepare_provider_calls(self, calls: tuple[dict[str, Any], ...]) -> None:
        """Index provider `function_call` items under bare `call_id`, `call_id|item_id`, and `item_id`."""
        with self._lock:
            for call in calls:
                call_id = str(call.get("call_id") or "")
                item_id = str(call.get("item_id") or "")
                canonical = call_id or item_id
                if not canonical:
                    continue
                record = {
                    "name": str(call.get("name") or ""),
                    "call_id": canonical,
                    "arguments": call.get("arguments", {}),
                }
                self._provider_calls[canonical] = record
                self._alias_to_canonical[canonical] = canonical
                if call_id and item_id:
                    combined = f"{call_id}|{item_id}"
                    self._alias_to_canonical[combined] = canonical
                    self._alias_to_canonical[item_id] = canonical

    def discard_provider_calls(self, calls: tuple[dict[str, Any], ...]) -> None:
        """Remove prepared provider call entries after a failed response write."""
        with self._lock:
            for call in calls:
                call_id = str(call.get("call_id") or "")
                item_id = str(call.get("item_id") or "")
                canonical = call_id or item_id
                if canonical:
                    self._remove_locked(canonical)

    def lookup_provider_call(
        self,
        tool_call_id: str,
        *,
        pop: bool = False,
    ) -> dict[str, Any] | None:
        """Match a Pi `toolCallId` (`call_id` or `call_id|item_id`) back to its provider call."""
        normalized = normalize_tool_call_id(tool_call_id)
        with self._lock:
            canonical = (
                self._alias_to_canonical.get(tool_call_id)
                or self._alias_to_canonical.get(normalized)
            )
            if canonical is None:
                return None
            record = self._provider_calls.get(canonical)
            if pop:
                self._remove_locked(canonical)
            return dict(record) if record is not None else None

    def _remove_locked(self, canonical: str) -> None:
        self._provider_calls.pop(canonical, None)
        stale_aliases = [k for k, v in self._alias_to_canonical.items() if v == canonical]
        for alias in stale_aliases:
            self._alias_to_canonical.pop(alias, None)

    def from_provider_batch(
        self,
        exchange_id: str,
        metadata: Mapping[str, Any],
        calls: tuple[dict[str, Any], ...],
    ) -> tuple[AgentActivity, ...]:
        agent_id = str(metadata.get("thread_id") or self.main_agent_id)
        events: list[AgentActivity] = []
        with self._lock:
            if agent_id and agent_id not in self._started:
                self._started.add(agent_id)
                events.append(
                    AgentActivity(
                        kind="started",
                        agent_id=agent_id,
                        label="main",
                    )
                )
        public_calls = tuple(
            {
                "name": str(call.get("name", "")),
                "call_id": str(call.get("call_id") or call.get("item_id") or ""),
                "arguments": call.get("arguments", {}),
            }
            for call in calls
        )
        events.append(
            AgentActivity(
                kind="tool_batch",
                agent_id=agent_id,
                parent_agent_id="",
                turn_id="",
                label="main",
                exchange_id=exchange_id,
                tool_names=tuple(str(call.get("name", "")) for call in public_calls),
                tool_calls=public_calls,
            )
        )
        return tuple(events)


class PiRunState:
    """Track turn counts, tool calls, usage, completion, and emit Pi-RUA events from Pi RPC events."""

    def __init__(
        self,
        *,
        event_bus: EventBus | None,
        adapter: PiAgentEventAdapter,
        completion_tools: Iterable[str] | None = None,
    ) -> None:
        self._bus = event_bus
        self._adapter = adapter
        self._completion_tools: frozenset[str] = frozenset(
            bare_tool_name(str(name)).lower() for name in (completion_tools or ())
        )
        self.turns: int = 0
        self.tool_calls: int = 0
        self.steps: int = 0
        self.texts: list[str] = []
        self.finish_request: dict[str, Any] | None = None
        self.episode_ended: bool = False
        self.completed: bool = False
        self.settled: bool = False
        self.will_retry: bool = False
        self.stop_reason: str | None = None
        self.error: str | None = None
        self.pending_reasoning: bool = False
        self.usage: dict[str, int] = {
            "input": 0,
            "output": 0,
            "cache_read": 0,
            "cache_write": 0,
            "reasoning": 0,
            "total_tokens": 0,
        }
        self._tool_args: dict[str, dict[str, Any]] = {}
        self._turn_seq: int = 0
        self._current_turn_id: str = ""

    def reset_for_prompt(self) -> None:
        """Reset per-prompt completion flags before sending a prompt or continuation nudge."""
        self.settled = False
        self.completed = False
        self.will_retry = False

    def _emit(self, event: Any) -> None:
        if self._bus is not None:
            self._bus.emit(event)

    def _is_completion_tool(self, name: str) -> tuple[bool, bool]:
        bare = bare_tool_name(name).lower()
        if self._completion_tools:
            return (bare in self._completion_tools, False)
        fallbacks = get_completion_tool_fallbacks()
        if bare in fallbacks:
            return (True, bool(fallbacks[bare]))
        return (False, False)

    def consume(
        self,
        event: Mapping[str, Any],
        *,
        max_turns: int = 0,
        stop_on_episode_ended: bool = False,
    ) -> bool:
        """Consume one Pi RPC event. Return True if the caller should abort the active run immediately."""
        event_type = str(event.get("type") or "")
        if event_type == "turn_start":
            return self._on_turn_start(max_turns=max_turns)
        if event_type == "message_end":
            self._on_message_end(event)
            return False
        if event_type == "tool_execution_start":
            self._on_tool_execution_start(event)
            return False
        if event_type == "tool_execution_end":
            return self._on_tool_execution_end(
                event,
                stop_on_episode_ended=stop_on_episode_ended,
            )
        if event_type == "turn_end":
            return self._on_turn_end(event, max_turns=max_turns)
        if event_type == "agent_end":
            self._on_agent_end(event)
            return False
        if event_type == "agent_settled":
            self._on_agent_settled(event)
            return False
        return False

    def _on_turn_start(self, *, max_turns: int) -> bool:
        if max_turns > 0 and self.turns >= max_turns and self.finish_request is None:
            if not self.stop_reason:
                self.stop_reason = "max_turns"
            return True
        self._turn_seq += 1
        self._current_turn_id = f"turn_{self._turn_seq}"
        self._emit(
            AgentActivity(
                kind="running",
                agent_id=self._adapter.main_agent_id,
                turn_id=self._current_turn_id,
                label="main",
            )
        )
        return False

    def _on_message_end(self, event: Mapping[str, Any]) -> None:
        message = event.get("message")
        if not isinstance(message, Mapping) or message.get("role") != "assistant":
            return

        self._accumulate_usage(message.get("usage"))
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                btype = block.get("type")
                if btype == "thinking":
                    thinking = block.get("thinking")
                    if isinstance(thinking, str) and thinking.strip():
                        self.pending_reasoning = True
                        self._emit(ReasoningSummary(text=thinking.strip()))
                elif btype == "text":
                    raw_text = block.get("text")
                    if isinstance(raw_text, str) and raw_text.strip():
                        cleaned = raw_text.strip()
                        self.texts.append(cleaned)
                        self.steps += 1
                        self.pending_reasoning = False
                        self._emit(
                            AssistantText(
                                text=cleaned,
                                agent_step=self.steps,
                                turn=self.turns + 1,
                            )
                        )
                        self._emit(
                            AgentActivity(
                                kind="message",
                                agent_id=self._adapter.main_agent_id,
                                turn_id=self._current_turn_id,
                                label="main",
                                text=cleaned,
                            )
                        )
                elif btype == "toolCall":
                    call_id = str(block.get("id") or "")
                    raw_args = block.get("arguments")
                    args = dict(raw_args) if isinstance(raw_args, Mapping) else {}
                    if call_id:
                        self._tool_args[call_id] = args
                        norm = normalize_tool_call_id(call_id)
                        if norm:
                            self._tool_args[norm] = args

        self.turns += 1
        stop_reason = message.get("stopReason")
        if stop_reason == "error" and not self.stop_reason:
            err_msg = message.get("errorMessage")
            self.error = str(err_msg) if err_msg else "Pi agent returned an assistant error"

    def _accumulate_usage(self, usage: Any) -> None:
        if not isinstance(usage, Mapping):
            return
        mapping = (
            ("input", "input"),
            ("output", "output"),
            ("cacheRead", "cache_read"),
            ("cacheWrite", "cache_write"),
            ("reasoning", "reasoning"),
            ("totalTokens", "total_tokens"),
        )
        for src_key, dst_key in mapping:
            val = usage.get(src_key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                self.usage[dst_key] += val

    def _on_tool_execution_start(self, event: Mapping[str, Any]) -> None:
        raw_call_id = str(event.get("toolCallId") or "")
        canonical_id = normalize_tool_call_id(raw_call_id) or raw_call_id
        tool_name = str(event.get("toolName") or "")
        raw_args = event.get("args")
        args = dict(raw_args) if isinstance(raw_args, Mapping) else {}
        if raw_call_id:
            self._tool_args[raw_call_id] = args
        if canonical_id:
            self._tool_args[canonical_id] = args

        provider_call = self._adapter.lookup_provider_call(raw_call_id, pop=False)
        call_name = str(provider_call.get("name") or tool_name) if provider_call else tool_name
        call_entry = (
            dict(provider_call)
            if provider_call is not None
            else {"name": call_name, "call_id": canonical_id, "arguments": args}
        )
        self._emit(
            AgentActivity(
                kind="tool_started",
                agent_id=self._adapter.main_agent_id,
                turn_id=self._current_turn_id,
                label="main",
                item_id=canonical_id,
                tool_names=(call_name,),
                tool_calls=(call_entry,),
            )
        )

    def _on_tool_execution_end(
        self,
        event: Mapping[str, Any],
        *,
        stop_on_episode_ended: bool,
    ) -> bool:
        raw_call_id = str(event.get("toolCallId") or "")
        canonical_id = normalize_tool_call_id(raw_call_id) or raw_call_id
        tool_name = str(event.get("toolName") or "")
        is_error = bool(event.get("isError", False))
        result = event.get("result")

        self.tool_calls += 1
        self.steps += 1
        self.pending_reasoning = False

        provider_call = self._adapter.lookup_provider_call(raw_call_id, pop=True)
        args = (
            self._tool_args.pop(raw_call_id, None)
            or self._tool_args.pop(canonical_id, None)
            or (
                dict(provider_call.get("arguments", {}))
                if provider_call and isinstance(provider_call.get("arguments"), Mapping)
                else {}
            )
        )
        self._tool_args.pop(canonical_id, None)

        call_name = str(provider_call.get("name") or tool_name) if provider_call else tool_name
        call_entry = (
            dict(provider_call)
            if provider_call is not None
            else {"name": call_name, "call_id": canonical_id, "arguments": args}
        )
        transport_call_id = _extract_transport_call_id(result)

        self._emit(
            AgentActivity(
                kind="tool_failed" if is_error else "tool_completed",
                agent_id=self._adapter.main_agent_id,
                turn_id=self._current_turn_id,
                label="main",
                item_id=canonical_id,
                transport_call_id=transport_call_id,
                tool_names=(call_name,),
                tool_calls=(call_entry,),
            )
        )

        reported_ended = tool_result_reports_episode_ended(result, is_error=is_error)
        if reported_ended:
            self.episode_ended = True

        is_completion, require_ended = self._is_completion_tool(call_name)
        if is_completion and tool_result_completed_ok(
            result,
            is_error=is_error,
            require_ended=require_ended,
        ):
            self.finish_request = dict(args)
            return False

        if reported_ended and stop_on_episode_ended and self.finish_request is None:
            if not self.stop_reason:
                self.stop_reason = "episode_ended"
            return True
        return False

    def _on_turn_end(self, event: Mapping[str, Any], *, max_turns: int) -> bool:
        self._emit(
            AgentActivity(
                kind="idle",
                agent_id=self._adapter.main_agent_id,
                turn_id=self._current_turn_id,
                label="main",
            )
        )
        message = event.get("message")
        msg_stop = message.get("stopReason") if isinstance(message, Mapping) else None
        if (
            max_turns > 0
            and self.turns >= max_turns
            and self.finish_request is None
            and msg_stop == "toolUse"
        ):
            if not self.stop_reason:
                self.stop_reason = "max_turns"
            return True
        return False

    def _on_agent_end(self, event: Mapping[str, Any]) -> None:
        self.will_retry = bool(event.get("willRetry", False))
        if not self.will_retry and not self.error and not self.stop_reason:
            self.completed = True

    def _on_agent_settled(self, event: Mapping[str, Any]) -> None:
        self.settled = True
        aborted = bool(event.get("aborted", False))
        if not aborted and not self.error and not self.stop_reason:
            self.completed = True
