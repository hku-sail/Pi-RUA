"""Thin Codex Responses (`codex_responses/exchange_*`) WireAdapter."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from traj_store.ingest.pipeline import (
    IngestOptions,
    SessionArtifacts,
    compute_canonical_sha256,
    convert_blocks_to_atif,
    extract_image_ref,
    first_int,
    int_or_none,
    iter_wire_exchange_dirs,
    merge_usage,
    qualify_tool_name,
    read_exchange_meta,
    read_wire_request_json,
    read_wire_response_bytes,
    run_ingest_pipeline,
)
from traj_store.ingest.protocol import (
    NormalizedInputItem,
    NormalizedOutput,
    NormalizedToolCall,
    RawTurn,
)
from traj_store.media import MediaRegistry
from traj_store.models import EpisodeRecord, ExchangeUsage

_BUILTIN_TOOL_DEFINITIONS: dict[str, dict[str, Any]] = {
    "web_search": {
        "name": "web_search",
        "description": "Search the web.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

_CODEX_TEXT_TYPES = frozenset({"input_text", "output_text", "text"})
_CODEX_IMAGE_TYPES = frozenset({"input_image", "image", "image_url"})


class CodexIngestError(ValueError):
    """Raised when a Codex wire trace directory is missing or completely unreadable."""


@dataclass
class ParsedResponseBody:
    output_items: list[dict[str, Any]]
    provider_response_id: str | None
    usage: ExchangeUsage
    status: str
    partial: bool
    error: str | None
    raw_usage: dict[str, Any] | None = None


@dataclass
class _ResponsesSseState:
    done_items: dict[int, dict[str, Any]] = field(default_factory=dict)
    partial_items: dict[int, dict[str, Any]] = field(default_factory=dict)
    completed_output: list[dict[str, Any]] = field(default_factory=list)
    terminal_fallback_output: list[dict[str, Any]] = field(default_factory=list)
    provider_response_id: str | None = None
    usage: ExchangeUsage = field(default_factory=ExchangeUsage)
    raw_usage: dict[str, Any] | None = None
    completed: bool = False
    status: str = "incomplete"
    error_detail: str | None = None


def _usage_from_dict(raw: Any) -> ExchangeUsage:
    if not isinstance(raw, dict):
        return ExchangeUsage()
    input_tokens = int_or_none(raw.get("input_tokens"))
    output_tokens = int_or_none(raw.get("output_tokens"))
    total_tokens = int_or_none(raw.get("total_tokens"))
    in_details_raw = raw.get("input_tokens_details")
    in_details: dict[str, Any] = in_details_raw if isinstance(in_details_raw, dict) else {}
    out_details_raw = raw.get("output_tokens_details")
    out_details: dict[str, Any] = out_details_raw if isinstance(out_details_raw, dict) else {}
    cached_tokens = first_int(in_details.get("cached_tokens"), raw.get("cached_tokens"))
    cache_write_tokens = first_int(
        in_details.get("cache_write_tokens"),
        in_details.get("cache_creation_input_tokens"),
        raw.get("cache_write_tokens"),
        raw.get("cache_creation_input_tokens"),
    )
    reasoning_tokens = first_int(out_details.get("reasoning_tokens"), raw.get("reasoning_tokens"))
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return ExchangeUsage(
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        cache_write_tokens=cache_write_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=total_tokens,
    )


def _iter_sse_json_events(text: str) -> Iterator[dict[str, Any]]:
    data_lines: list[str] = []
    for raw_line in text.splitlines() + [""]:
        line = raw_line.rstrip("\r")
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
            continue
        if line or not data_lines:
            continue
        payload_text = "\n".join(data_lines)
        data_lines = []
        if payload_text == "[DONE]":
            continue
        try:
            event = json.loads(payload_text)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event


def _parse_responses_json_body(stripped: str) -> ParsedResponseBody | None:
    try:
        body = json.loads(stripped)
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    raw_usage = body.get("usage") if isinstance(body.get("usage"), dict) else None
    resp_id = body.get("id") if isinstance(body.get("id"), str) else None
    err = body.get("error")
    if err:
        err_msg = err.get("message") if isinstance(err, dict) else str(err)
        return ParsedResponseBody(
            output_items=[],
            provider_response_id=resp_id,
            usage=_usage_from_dict(raw_usage),
            status="failed",
            partial=True,
            error=str(err_msg),
            raw_usage=raw_usage,
        )
    status = str(body.get("status") or "completed")
    items = [it for it in (body.get("output") or []) if isinstance(it, dict)]
    return ParsedResponseBody(
        output_items=items,
        provider_response_id=resp_id,
        usage=_usage_from_dict(raw_usage),
        status=status,
        partial=(status != "completed"),
        error=None if status == "completed" else f"status={status}",
        raw_usage=raw_usage,
    )


def _apply_responses_delta_event(state: _ResponsesSseState, ev_type: str, event: dict[str, Any]) -> None:
    out_idx = int(event.get("output_index", 0))
    delta = str(event.get("delta") or "")
    if ev_type == "response.reasoning_text.delta":
        item = state.partial_items.setdefault(out_idx, {"type": "reasoning", "content": []})
        item["_delta_reasoning"] = str(item.get("_delta_reasoning") or "") + delta
    elif ev_type == "response.reasoning_summary_text.delta":
        item = state.partial_items.setdefault(out_idx, {"type": "reasoning", "summary": []})
        item["_delta_summary"] = str(item.get("_delta_summary") or "") + delta
    elif ev_type == "response.output_text.delta":
        item = state.partial_items.setdefault(
            out_idx, {"type": "message", "role": "assistant", "content": []}
        )
        item["_delta_text"] = str(item.get("_delta_text") or "") + delta
    elif ev_type == "response.function_call_arguments.delta":
        item = state.partial_items.setdefault(out_idx, {"type": "function_call", "arguments": ""})
        item["arguments"] = str(item.get("arguments") or "") + delta


def _apply_responses_terminal_event(
    state: _ResponsesSseState, ev_type: str, event: dict[str, Any]
) -> None:
    resp = event.get("response")
    if ev_type == "response.completed":
        state.completed = True
        state.status = "completed"
        if isinstance(resp, dict):
            if isinstance(resp.get("id"), str):
                state.provider_response_id = resp["id"]
            if isinstance(resp.get("usage"), dict):
                state.raw_usage = resp["usage"]
            state.usage = _usage_from_dict(resp.get("usage"))
            state.completed_output = [it for it in (resp.get("output") or []) if isinstance(it, dict)]
        return

    state.status = "failed" if ev_type == "response.failed" else "incomplete"
    if not isinstance(resp, dict):
        state.error_detail = ev_type
        return
    if isinstance(resp.get("id"), str):
        state.provider_response_id = resp["id"]
    if isinstance(resp.get("usage"), dict):
        state.raw_usage = resp["usage"]
    state.usage = _usage_from_dict(resp.get("usage"))
    state.terminal_fallback_output = [it for it in (resp.get("output") or []) if isinstance(it, dict)]
    err_obj = resp.get("error")
    if isinstance(err_obj, dict):
        parts = [str(v) for v in (err_obj.get("code"), err_obj.get("message")) if v]
        state.error_detail = ": ".join(parts) or ev_type
    else:
        state.error_detail = str(err_obj or ev_type)


def _apply_responses_sse_event(state: _ResponsesSseState, event: dict[str, Any]) -> None:
    ev_type = str(event.get("type") or "")
    if ev_type in {"response.created", "response.in_progress"}:
        resp = event.get("response")
        if isinstance(resp, dict) and isinstance(resp.get("id"), str):
            state.provider_response_id = resp["id"]
    elif ev_type == "response.output_item.added":
        out_idx = int(event.get("output_index", len(state.partial_items)))
        item = event.get("item")
        if isinstance(item, dict):
            state.partial_items[out_idx] = dict(item)
    elif ev_type in {
        "response.reasoning_text.delta",
        "response.reasoning_summary_text.delta",
        "response.output_text.delta",
        "response.function_call_arguments.delta",
    }:
        _apply_responses_delta_event(state, ev_type, event)
    elif ev_type == "response.output_item.done":
        out_idx = int(event.get("output_index", len(state.done_items)))
        item = event.get("item")
        if isinstance(item, dict):
            state.done_items[out_idx] = item
    elif ev_type in {"response.completed", "response.failed", "response.incomplete"}:
        _apply_responses_terminal_event(state, ev_type, event)


def _materialize_responses_items(state: _ResponsesSseState) -> list[dict[str, Any]]:
    if state.completed and state.completed_output:
        return state.completed_output
    if state.done_items or state.partial_items:
        items: list[dict[str, Any]] = []
        for idx in sorted(set(state.done_items) | set(state.partial_items)):
            if idx in state.done_items:
                items.append(state.done_items[idx])
            else:
                p = dict(state.partial_items[idx])
                if "_delta_reasoning" in p:
                    p["content"] = [{"type": "reasoning_text", "text": p.pop("_delta_reasoning")}]
                if "_delta_summary" in p:
                    p["summary"] = [{"type": "summary_text", "text": p.pop("_delta_summary")}]
                if "_delta_text" in p:
                    p["content"] = [{"type": "output_text", "text": p.pop("_delta_text")}]
                items.append(p)
        return items
    return list(state.terminal_fallback_output)


def parse_responses_body(response_bytes: bytes | None) -> ParsedResponseBody:
    """Parse Codex Responses SSE stream or JSON response, supporting truncated partial streams."""
    if not response_bytes:
        return ParsedResponseBody(
            output_items=[],
            provider_response_id=None,
            usage=ExchangeUsage(),
            status="empty",
            partial=True,
            error="empty_response_body",
            raw_usage=None,
        )

    text = response_bytes.decode("utf-8", errors="replace")
    stripped = text.strip()
    if stripped.startswith("{"):
        parsed_json = _parse_responses_json_body(stripped)
        if parsed_json is not None:
            return parsed_json

    state = _ResponsesSseState()
    for event in _iter_sse_json_events(text):
        _apply_responses_sse_event(state, event)

    items = _materialize_responses_items(state)
    error_detail = state.error_detail
    if not state.completed and error_detail is None:
        error_detail = "stream_truncated_before_completed"

    return ParsedResponseBody(
        output_items=items,
        provider_response_id=state.provider_response_id,
        usage=state.usage,
        status=state.status,
        partial=(not state.completed or error_detail is not None),
        error=error_detail,
        raw_usage=state.raw_usage,
    )


def _flatten_responses_tools(
    tools: list[Any],
    namespace: str | None = None,
) -> list[tuple[dict[str, Any], str | None]]:
    flattened: list[tuple[dict[str, Any], str | None]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "namespace":
            sub_ns = qualify_tool_name(str(tool.get("name") or ""), namespace)
            flattened.extend(_flatten_responses_tools(tool.get("tools") or [], sub_ns))
        else:
            flattened.append((tool, namespace))
    return flattened


def _extract_request_raw_tools(request: dict[str, Any]) -> list[Any]:
    tools: list[Any] = []
    seen: set[str] = set()

    def add(values: Any) -> None:
        for tool in values or []:
            marker = compute_canonical_sha256(tool)
            if marker not in seen:
                seen.add(marker)
                tools.append(tool)

    add(request.get("tools"))
    inp = request.get("input")
    if isinstance(inp, list):
        for item in inp:
            if isinstance(item, dict) and item.get("type") == "additional_tools":
                add(item.get("tools"))
    return tools


def normalize_responses_tools(raw_tools: list[Any]) -> list[dict[str, Any]]:
    """Normalize Responses API tools (including `type='namespace'`) to OpenAI function schemas."""
    normalized: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for tool, namespace in _flatten_responses_tools(raw_tools):
        tool_type = tool.get("type")
        builtin = _BUILTIN_TOOL_DEFINITIONS.get(str(tool_type))
        if builtin is not None:
            name = qualify_tool_name(str(builtin["name"]), namespace)
            entry = {
                "type": "function",
                "function": {
                    "name": name,
                    "description": builtin["description"],
                    "parameters": builtin["parameters"],
                    "strict": False,
                },
            }
        elif tool_type == "function" and isinstance(tool.get("function"), dict):
            fn = dict(tool["function"])
            name = qualify_tool_name(str(fn.get("name") or ""), namespace)
            fn["name"] = name
            entry = {"type": "function", "function": fn}
        elif tool.get("name"):
            name = qualify_tool_name(str(tool["name"]), namespace)
            if tool_type == "custom":
                params: Any = {
                    "type": "object",
                    "properties": {"input": {"type": "string"}},
                    "required": ["input"],
                    "additionalProperties": False,
                }
            else:
                params = (
                    tool.get("parameters")
                    or tool.get("inputSchema")
                    or tool.get("input_schema")
                    or {"type": "object"}
                )
            entry = {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(tool.get("description") or ""),
                    "parameters": params,
                    "strict": bool(tool.get("strict", False)),
                },
            }
        else:
            continue

        if not name or name in seen_names:
            continue
        seen_names.add(name)
        normalized.append(entry)
    return normalized


def _plain_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        value = [value]
    if isinstance(value, list):
        return "\n".join(
            str(part.get("text") or "")
            for part in value
            if isinstance(part, dict) and part.get("text")
        )
    return ""


def _is_context_compaction_request(request: dict[str, Any]) -> bool:
    if _extract_request_raw_tools(request):
        return False
    inp = request.get("input")
    if not isinstance(inp, list):
        return False
    for item in reversed(inp):
        if (
            isinstance(item, dict)
            and item.get("type") == "message"
            and item.get("role") == "user"
        ):
            return "CONTEXT CHECKPOINT COMPACTION" in _plain_text(item.get("content"))
    return False


def _extract_image_ref_path(block: dict[str, Any]) -> tuple[str | None, str | None]:
    ref = block.get("image_url") or block.get("url")
    if isinstance(ref, dict) and "url" in ref and isinstance(ref["url"], dict):
        ref = ref["url"]
    if isinstance(ref, dict):
        img_path = extract_image_ref(ref)
        if img_path is not None:
            return img_path, (
                str(ref["media_type"]) if isinstance(ref.get("media_type"), str) else None
            )
    return None, None


def _lookahead_call_id(
    input_items: list[dict[str, Any]],
    start_idx: int,
    *,
    source_kind: str,
) -> str | None:
    for j in range(start_idx + 1, len(input_items)):
        nxt = input_items[j]
        nt = nxt.get("type")
        if nt == "reasoning":
            break
        if nt == "message" and nxt.get("role") == "assistant":
            if source_kind == "assistant":
                break
            continue
        if nt in {"function_call", "custom_tool_call"}:
            return str(nxt.get("call_id") or nxt.get("id") or "") or None
        break
    return None


def _decode_input_items(req: dict[str, Any]) -> list[NormalizedInputItem]:
    raw_input = req.get("input")
    if isinstance(raw_input, str):
        items: list[dict[str, Any]] = [{"type": "message", "role": "user", "content": raw_input}]
    elif isinstance(raw_input, list):
        items = [it for it in raw_input if isinstance(it, dict)]
    else:
        items = []

    out: list[NormalizedInputItem] = []
    for idx, item in enumerate(items):
        itype = item.get("type")
        if itype == "reasoning":
            out.append(
                NormalizedInputItem(
                    kind="reasoning",
                    text=_plain_text(item.get("content") or item.get("summary")).strip(),
                    lookahead_call_id=_lookahead_call_id(items, idx, source_kind="reasoning"),
                )
            )
        elif itype == "message":
            role = str(item.get("role") or "user")
            if role in {"system", "developer"}:
                out.append(
                    NormalizedInputItem(kind="system_msg", role=role, content_raw=item.get("content"))
                )
            elif role == "user":
                out.append(
                    NormalizedInputItem(kind="user_msg", role="user", content_raw=item.get("content"))
                )
            elif role == "assistant":
                out.append(
                    NormalizedInputItem(
                        kind="assistant_msg",
                        role="assistant",
                        text=_plain_text(item.get("content")),
                        lookahead_call_id=_lookahead_call_id(items, idx, source_kind="assistant"),
                    )
                )
        elif itype in {"function_call", "custom_tool_call"}:
            out.append(
                NormalizedInputItem(
                    kind="tool_call",
                    call_id=str(item.get("call_id") or item.get("id") or ""),
                    raw_item=item,
                )
            )
        elif itype in {"function_call_output", "custom_tool_call_output"}:
            out.append(
                NormalizedInputItem(
                    kind="tool_result",
                    call_id=str(item.get("call_id") or ""),
                    content_raw=item.get("output"),
                )
            )
    return out


def _decode_output(output_items: list[dict[str, Any]]) -> NormalizedOutput | None:
    if not output_items:
        return None
    assistant_parts: list[str] = []
    reasoning_chunks: list[str] = []
    tool_calls: list[NormalizedToolCall] = []

    for item in output_items:
        itype = item.get("type")
        if itype == "reasoning":
            txt = _plain_text(item.get("content") or item.get("summary")).strip()
            if txt:
                reasoning_chunks.append(txt)
        elif itype == "message" and item.get("role") == "assistant":
            txt = _plain_text(item.get("content"))
            if txt:
                assistant_parts.append(txt)
        elif itype in {"function_call", "custom_tool_call"}:
            cid = str(item.get("call_id") or item.get("id") or "")
            name = qualify_tool_name(str(item.get("name") or ""), item.get("namespace"))
            if itype == "custom_tool_call":
                raw_text = str(item.get("input") or "")
                args_dict: dict[str, Any] = {"input": raw_text}
            else:
                raw_args = item.get("arguments")
                if isinstance(raw_args, str):
                    raw_text = raw_args
                    try:
                        parsed = json.loads(raw_args) if raw_args.strip() else {}
                    except ValueError:
                        parsed = {"_raw": raw_args}
                    args_dict = parsed if isinstance(parsed, dict) else {"_value": parsed}
                elif isinstance(raw_args, dict):
                    raw_text = json.dumps(raw_args, ensure_ascii=False, separators=(",", ":"))
                    args_dict = dict(raw_args)
                else:
                    raw_text = ""
                    args_dict = {}
            tool_calls.append(
                NormalizedToolCall(
                    tool_call_id=cid,
                    function_name=name,
                    arguments=args_dict,
                    raw_arguments_text=raw_text,
                )
            )

    return NormalizedOutput(
        assistant_parts=tuple(assistant_parts),
        reasoning_text="\n\n".join(reasoning_chunks) if reasoning_chunks else None,
        tool_calls=tuple(tool_calls),
    )


class CodexWireAdapter:
    """WireAdapter for Codex Responses (`codex_responses/exchange_*`)."""

    protocol_name = "codex_responses"
    backend_name = "codex"
    wire_subdir = "codex_responses"
    top_system_key = "instructions"
    error_cls = CodexIngestError
    empty_fallback_label = "codex"

    def can_handle(self, session_dir: Path) -> bool:
        wire_dir = session_dir / self.wire_subdir
        if not wire_dir.is_dir():
            return False
        for ex in wire_dir.iterdir():
            if ex.is_dir() and ex.name.startswith("exchange_"):
                for fname in (
                    "request.training.json.gz",
                    "request.training.json",
                    "request.provider.json.gz",
                    "request.codex.json.gz",
                ):
                    if (ex / fname).is_file():
                        return True
        return False

    def parse_usage_dict(self, raw: Any) -> ExchangeUsage:
        return _usage_from_dict(raw)

    def parse_attempt_response(
        self, response_bytes: bytes
    ) -> tuple[dict[str, Any] | None, str | None]:
        parsed = parse_responses_body(response_bytes)
        return parsed.raw_usage, parsed.status

    def convert_content(
        self,
        raw_value: Any,
        *,
        session_dir: Path,
        media_registry: MediaRegistry,
        source_role: str,
        step_id: int,
        tool_call_id: str | None,
        register_observations: bool,
        obs_ids_out: list[str] | None = None,
        image_sha256s_out: list[str] | None = None,
    ) -> tuple[str | list[dict[str, Any]], list[str]]:
        return convert_blocks_to_atif(
            raw_value,
            session_dir=session_dir,
            media_registry=media_registry,
            source_role=source_role,
            step_id=step_id,
            tool_call_id=tool_call_id,
            register_observations=register_observations,
            text_block_types=_CODEX_TEXT_TYPES,
            image_block_types=_CODEX_IMAGE_TYPES,
            extract_image_ref_fn=_extract_image_ref_path,
            unarchived_note="unarchived_image_reference_skipped",
            untyped_dict_as_json=True,
            obs_ids_out=obs_ids_out,
            image_sha256s_out=image_sha256s_out,
        )

    def decode_turns(self, session_dir: Path) -> list[RawTurn]:
        wire_dir = session_dir / self.wire_subdir
        turns: list[RawTurn] = []
        for idx, ex_dir in iter_wire_exchange_dirs(wire_dir):
            meta = read_exchange_meta(ex_dir)
            req, has_tr_req = read_wire_request_json(
                ex_dir, fallback_names=("request.provider.json.gz", "request.codex.json.gz")
            )
            resp_bytes, has_tr_resp = read_wire_response_bytes(
                ex_dir, fallback_names=("response.body.gz", "response.codex.body.gz")
            )
            parsed = parse_responses_body(resp_bytes)
            merged_usage = merge_usage(parsed.usage, _usage_from_dict(meta.get("usage")))

            skip_reason: str | None = None
            tools: list[dict[str, Any]] = []
            top_system_text = ""
            prev_resp_id: str | None = None
            input_items: list[NormalizedInputItem] = []

            if req is not None:
                if _is_context_compaction_request(req):
                    skip_reason = "skipped_context_compaction_request"
                else:
                    tools = normalize_responses_tools(_extract_request_raw_tools(req))
                    top_system_text = _plain_text(req.get("instructions"))
                    raw_prev = req.get("previous_response_id")
                    prev_resp_id = str(raw_prev) if isinstance(raw_prev, str) and raw_prev else None
                    input_items = _decode_input_items(req)

            turns.append(
                RawTurn(
                    index=idx,
                    exchange_id=ex_dir.name,
                    directory=ex_dir,
                    meta=meta,
                    request=req,
                    has_training_request=has_tr_req,
                    has_training_response=has_tr_resp,
                    has_response_bytes=(resp_bytes is not None),
                    provider_response_id=parsed.provider_response_id,
                    usage=merged_usage,
                    status=parsed.status,
                    partial=parsed.partial,
                    error=parsed.error,
                    tools=tools,
                    top_system_text=top_system_text,
                    previous_response_id=prev_resp_id,
                    skip_reason=skip_reason,
                    input_items=input_items,
                    output=_decode_output(parsed.output_items),
                )
            )
        return turns

    def decode_usage(self, session_dir: Path) -> list[ExchangeUsage]:
        return [t.usage for t in self.decode_turns(session_dir)]


CODEX_ADAPTER = CodexWireAdapter()


def ingest_codex_session(
    session_dir: Path | str,
    *,
    run_meta: dict[str, Any] | None = None,
    artifacts: SessionArtifacts | None = None,
    embed_legacy_atif_extra: bool = False,
) -> EpisodeRecord:
    """Ingest a Codex Responses session directory into a validated ATIF-v1.8 EpisodeRecord."""
    return run_ingest_pipeline(
        session_dir,
        CODEX_ADAPTER,
        run_meta=run_meta,
        artifacts=artifacts,
        options=IngestOptions(embed_legacy_atif_extra=embed_legacy_atif_extra),
    )
