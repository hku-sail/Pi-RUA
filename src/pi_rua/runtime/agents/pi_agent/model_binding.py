"""Bind Pi Coding Agent Responses exchanges to Pi-RUA request normalization and tool batches."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from pi_rua.runtime.events import EventBus, ToolCallBatch
from pi_rua.runtime.provider.contracts import PreparedReply, RequestContext
from pi_rua.runtime.provider.protocols.responses import order_function_call_completions
from pi_rua.runtime.telemetry.logging import get_logger

from .events import PiAgentEventAdapter

logger = get_logger("pi_agent.model_binding")

_TRAILING_CWD_RE = re.compile(r"(?:\r?\n\r?\n)?<cwd>\r?\n[\s\S]*?\r?\n</cwd>\s*$")


def strip_trailing_cwd(text: str) -> str:
    """Remove Pi's trailing `<cwd>...</cwd>` block when local storage access is disabled."""
    return _TRAILING_CWD_RE.sub("", text)


def _extract_message_text(item: Any) -> str | None:
    if not isinstance(item, Mapping):
        return None
    item_type = item.get("type")
    if item_type is not None and item_type != "message":
        return None
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if (
                not isinstance(part, Mapping)
                or part.get("type") not in {"input_text", "text"}
                or not isinstance(part.get("text"), str)
            ):
                return None
            parts.append(part["text"])
        return "\n".join(parts)
    return None


def normalize_pi_responses_request(
    request: dict[str, Any],
    *,
    allow_file_read: bool,
) -> dict[str, Any]:
    """Normalize Pi's OpenAI Responses request without mutating *request*.

    - Promotes a leading `developer` or `system` message in `input` to top-level `instructions`
      so downstream Pi-RUA adapters, `ContextManager` (including `sliding_window`), and
      `traj_store` receive canonical Responses payloads.
    - Strips trailing `\\n\\n<cwd>\\n...\\n</cwd>` when `allow_file_read` is False so local
      scratch paths never leak into the model prompt when storage access is disabled.
    """
    updated: dict[str, Any] | None = None
    existing_instructions = request.get("instructions")
    instructions_text = existing_instructions if isinstance(existing_instructions, str) else ""

    items = request.get("input")
    if isinstance(items, list) and items:
        first = items[0]
        if isinstance(first, Mapping) and first.get("role") in {"developer", "system"}:
            promoted = _extract_message_text(first)
            if promoted is not None:
                if not allow_file_read:
                    promoted = strip_trailing_cwd(promoted)
                if instructions_text:
                    cleaned_existing = (
                        instructions_text if allow_file_read else strip_trailing_cwd(instructions_text)
                    )
                    combined = f"{cleaned_existing}\n\n{promoted}" if promoted else cleaned_existing
                else:
                    combined = promoted
                updated = dict(request)
                updated["instructions"] = combined
                updated["input"] = list(items[1:])
                return updated

    if not allow_file_read and instructions_text:
        cleaned_existing = strip_trailing_cwd(instructions_text)
        if cleaned_existing != instructions_text:
            updated = dict(request)
            updated["instructions"] = cleaned_existing
            return updated

    return request


def extract_responses_tool_calls(response: bytes) -> tuple[dict[str, Any], ...]:
    """Extract `function_call` items (preserving both `call_id` and `item_id`) from Responses wire bytes."""
    decoded = response.decode("utf-8", errors="replace")
    payloads: list[dict[str, Any]] = []
    if any(line.startswith("data:") for line in decoded.splitlines()):
        for line in decoded.splitlines():
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if not raw or raw == "[DONE]":
                continue
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "response.completed":
                completed = event.get("response")
                if isinstance(completed, dict):
                    payloads = [completed]
                    break
            if event.get("type") == "response.output_item.done":
                item = event.get("item")
                if isinstance(item, dict):
                    payloads.append({"output": [item]})
    else:
        try:
            payload = json.loads(response)
        except (TypeError, ValueError):
            payload = None
        if isinstance(payload, dict):
            payloads.append(payload)

    calls: list[dict[str, Any]] = []
    seen: set[Any] = set()
    for payload in payloads:
        for item in payload.get("output") or ():
            if not isinstance(item, dict) or item.get("type") != "function_call":
                continue
            name = item.get("name")
            if not isinstance(name, str) or not name:
                continue
            call_id = str(item.get("call_id") or "")
            item_id = str(item.get("id") or "")
            dedup_key = call_id or item_id or (name, len(calls))
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            arguments = item.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    pass
            entry: dict[str, Any] = {
                "name": name,
                "call_id": call_id or item_id,
                "arguments": arguments,
            }
            if item_id:
                entry["item_id"] = item_id
            calls.append(entry)
    return tuple(calls)


def _is_compaction_request(request: Mapping[str, Any]) -> bool:
    """Return True when a Responses request looks like Pi's internal compaction summarizer."""
    if request.get("tools"):
        return False
    items = request.get("input")
    if not isinstance(items, list):
        return False
    for item in reversed(items):
        if not isinstance(item, Mapping) or item.get("role") != "user":
            continue
        text = _extract_message_text(item) or ""
        lowered = text.lower()
        return (
            "summarize" in lowered
            and ("conversation" in lowered or "checkpoint" in lowered or "compaction" in lowered)
        )
    return False


class PiAgentResponsesBinding:
    """Pi Coding Agent request normalization and tool-batch binding for `ProviderGateway`."""

    def __init__(
        self,
        event_bus: EventBus | None = None,
        sdk_events: PiAgentEventAdapter | None = None,
        *,
        allow_file_read: bool = False,
    ) -> None:
        self._event_bus = event_bus
        self._sdk_events = sdk_events or PiAgentEventAdapter()
        self._allow_file_read = bool(allow_file_read)

    def set_allow_file_read(self, allow_file_read: bool) -> None:
        self._allow_file_read = bool(allow_file_read)

    def request_context(self, request: dict[str, Any] | None) -> RequestContext:
        metadata: dict[str, str] = {}
        main_id = self._sdk_events.main_agent_id
        if main_id:
            metadata["thread_id"] = main_id
        return RequestContext(
            metadata=metadata,
            preserve_history=_is_compaction_request(request or {}),
        )

    def prepare_request(self, request: dict[str, Any]) -> dict[str, Any]:
        return normalize_pi_responses_request(
            request,
            allow_file_read=self._allow_file_read,
        )

    def prepare_response(
        self,
        body: bytes,
        exchange_id: str,
        metadata: dict[str, str],
    ) -> PreparedReply:
        ordered = order_function_call_completions(body)
        calls = extract_responses_tool_calls(ordered)
        if calls:
            try:
                self._sdk_events.prepare_provider_calls(calls)
            except Exception:
                logger.exception("Pi Agent tool batch prepare callback failed")
        return PreparedReply(ordered, exchange_id, metadata, calls)

    def response_written(self, reply: PreparedReply) -> None:
        if not reply.tool_calls or self._event_bus is None:
            return
        try:
            activities = self._sdk_events.from_provider_batch(
                reply.exchange_id,
                reply.metadata,
                reply.tool_calls,
            )
            for activity in activities:
                self._event_bus.emit(activity)
            batch_activity = activities[-1]
            if self._sdk_events.is_main(batch_activity.agent_id):
                self._event_bus.emit(
                    ToolCallBatch(
                        batch_id=reply.exchange_id,
                        tool_names=batch_activity.tool_names,
                        tool_calls=batch_activity.tool_calls,
                    )
                )
        except Exception:
            logger.exception("Pi Agent tool batch publish callback failed")

    def response_failed(self, reply: PreparedReply) -> None:
        if reply.tool_calls:
            try:
                self._sdk_events.discard_provider_calls(reply.tool_calls)
            except Exception:
                logger.exception("Pi Agent tool batch discard callback failed")
