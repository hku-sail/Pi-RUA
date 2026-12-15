"""Thin Claude Messages (`claude_messages/exchange_*`) WireAdapter."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from traj_store.ingest.pipeline import (
    IngestOptions,
    SessionArtifacts,
    convert_blocks_to_atif,
    extract_image_ref,
    first_int,
    int_or_none,
    iter_wire_exchange_dirs,
    merge_usage,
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

_CLAUDE_TEXT_TYPES = frozenset({"text"})
_CLAUDE_IMAGE_TYPES = frozenset({"image"})


class ClaudeIngestError(ValueError):
    """Raised when a Claude Messages wire trace directory is missing or completely unreadable."""


@dataclass
class ParsedClaudeResponse:
    content_blocks: list[dict[str, Any]]
    provider_response_id: str | None
    usage: ExchangeUsage
    status: str
    stop_reason: str | None
    partial: bool
    error: str | None
    raw_usage: dict[str, Any] | None = None


@dataclass
class _ClaudeSseState:
    blocks_by_idx: dict[int, dict[str, Any]] = field(default_factory=dict)
    partial_json_by_idx: dict[int, str] = field(default_factory=dict)
    provider_response_id: str | None = None
    start_usage_raw: dict[str, Any] = field(default_factory=dict)
    delta_usage_raw: dict[str, Any] = field(default_factory=dict)
    saw_delta_usage: bool = False
    stop_reason: str | None = None
    completed: bool = False
    error_detail: str | None = None


def _claude_usage_from_dict(raw: Any) -> ExchangeUsage:
    """Parse Anthropic Messages usage: total prompt = input_tokens + cache_read + cache_creation."""
    if not isinstance(raw, dict):
        return ExchangeUsage()
    base_in = int_or_none(raw.get("input_tokens"))
    cache_read = first_int(raw.get("cache_read_input_tokens"), raw.get("cached_tokens"))
    cache_write = first_int(raw.get("cache_creation_input_tokens"), raw.get("cache_write_tokens"))
    out_tok = int_or_none(raw.get("output_tokens"))
    out_details_raw = raw.get("output_tokens_details")
    out_details: dict[str, Any] = out_details_raw if isinstance(out_details_raw, dict) else {}
    thinking = first_int(
        out_details.get("thinking_tokens"),
        out_details.get("reasoning_tokens"),
        raw.get("thinking_tokens"),
        raw.get("reasoning_tokens"),
    )

    total_in: int | None = None
    if base_in is not None or cache_read is not None or cache_write is not None:
        total_in = (base_in or 0) + (cache_read or 0) + (cache_write or 0)

    total_tok: int | None = None
    if total_in is not None and out_tok is not None:
        total_tok = total_in + out_tok

    return ExchangeUsage(
        input_tokens=total_in,
        cached_tokens=cache_read,
        cache_write_tokens=cache_write,
        output_tokens=out_tok,
        reasoning_tokens=thinking,
        total_tokens=total_tok,
    )


def _safe_block_index(raw_val: Any, default: int) -> int:
    parsed = int_or_none(raw_val)
    return parsed if parsed is not None else default


def _iter_sse_json_events(text: str) -> Iterator[dict[str, Any]]:
    data_lines: list[str] = []
    for raw_line in text.splitlines() + [""]:
        line = raw_line.rstrip("\r")
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
            continue
        if line or not data_lines:
            continue
        payload = "\n".join(data_lines)
        data_lines = []
        if payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event


def _parse_claude_json_body(stripped: str) -> ParsedClaudeResponse | None:
    try:
        body = json.loads(stripped)
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    raw_usage = body.get("usage") if isinstance(body.get("usage"), dict) else None
    resp_id = body.get("id") if isinstance(body.get("id"), str) else None
    if body.get("type") == "error" or body.get("error"):
        err = body.get("error")
        msg = err.get("message") if isinstance(err, dict) else str(err or "error")
        return ParsedClaudeResponse(
            content_blocks=[],
            provider_response_id=resp_id,
            usage=_claude_usage_from_dict(raw_usage),
            status="failed",
            stop_reason=None,
            partial=True,
            error=str(msg),
            raw_usage=raw_usage,
        )
    blocks = [b for b in (body.get("content") or []) if isinstance(b, dict)]
    stop_r = body.get("stop_reason")
    is_partial = stop_r not in {None, "end_turn", "tool_use", "stop_sequence"}
    return ParsedClaudeResponse(
        content_blocks=blocks,
        provider_response_id=resp_id,
        usage=_claude_usage_from_dict(raw_usage),
        status="completed" if not is_partial else str(stop_r),
        stop_reason=str(stop_r) if stop_r is not None else None,
        partial=is_partial,
        error=None if not is_partial else f"stop_reason={stop_r}",
        raw_usage=raw_usage,
    )


def _apply_partial_tool_json(block: dict[str, Any], raw_json: str) -> None:
    block["_raw_input_json"] = raw_json
    if raw_json.strip():
        try:
            parsed_in = json.loads(raw_json)
            block["input"] = parsed_in if isinstance(parsed_in, dict) else {"_value": parsed_in}
        except ValueError:
            block["input"] = {"_raw": raw_json}


def _apply_claude_block_delta(state: _ClaudeSseState, event: dict[str, Any]) -> None:
    idx = _safe_block_index(event.get("index"), 0)
    delta = event.get("delta")
    if not isinstance(delta, dict):
        return
    dtype = delta.get("type")
    blk = state.blocks_by_idx.setdefault(idx, {})
    if dtype == "thinking_delta":
        blk.setdefault("type", "thinking")
        blk["thinking"] = str(blk.get("thinking") or "") + str(delta.get("thinking") or "")
    elif dtype == "text_delta":
        blk.setdefault("type", "text")
        blk["text"] = str(blk.get("text") or "") + str(delta.get("text") or "")
    elif dtype == "input_json_delta":
        blk.setdefault("type", "tool_use")
        state.partial_json_by_idx[idx] = state.partial_json_by_idx.get(idx, "") + str(
            delta.get("partial_json") or ""
        )
    elif dtype == "signature_delta":
        blk["signature"] = str(blk.get("signature") or "") + str(delta.get("signature") or "")


def _apply_claude_sse_event(state: _ClaudeSseState, event: dict[str, Any]) -> None:
    ev_type = event.get("type")
    if ev_type == "message_start":
        msg = event.get("message")
        if isinstance(msg, dict):
            if isinstance(msg.get("id"), str):
                state.provider_response_id = msg["id"]
            if isinstance(msg.get("usage"), dict):
                state.start_usage_raw = dict(msg["usage"])
    elif ev_type == "content_block_start":
        idx = _safe_block_index(event.get("index"), len(state.blocks_by_idx))
        cb = event.get("content_block")
        if isinstance(cb, dict):
            state.blocks_by_idx[idx] = dict(cb)
    elif ev_type == "content_block_delta":
        _apply_claude_block_delta(state, event)
    elif ev_type == "content_block_stop":
        idx = _safe_block_index(event.get("index"), -1)
        if idx in state.partial_json_by_idx and idx in state.blocks_by_idx:
            _apply_partial_tool_json(state.blocks_by_idx[idx], state.partial_json_by_idx[idx])
    elif ev_type == "message_delta":
        delta = event.get("delta")
        if isinstance(delta, dict) and delta.get("stop_reason") is not None:
            state.stop_reason = str(delta["stop_reason"])
        if isinstance(event.get("usage"), dict):
            state.delta_usage_raw = dict(event["usage"])
            state.saw_delta_usage = True
    elif ev_type == "message_stop":
        state.completed = True
    elif ev_type == "error":
        err = event.get("error")
        state.error_detail = str(err.get("message") if isinstance(err, dict) else (err or "error"))


def parse_claude_response_body(response_bytes: bytes | None) -> ParsedClaudeResponse:
    """Parse Anthropic Messages SSE stream or JSON response body into structured content blocks."""
    if not response_bytes:
        return ParsedClaudeResponse(
            content_blocks=[],
            provider_response_id=None,
            usage=ExchangeUsage(),
            status="empty",
            stop_reason=None,
            partial=True,
            error="empty_response_body",
            raw_usage=None,
        )

    text = response_bytes.decode("utf-8", errors="replace")
    stripped = text.strip()
    if stripped.startswith("{"):
        parsed_json = _parse_claude_json_body(stripped)
        if parsed_json is not None:
            return parsed_json

    state = _ClaudeSseState()
    for event in _iter_sse_json_events(text):
        _apply_claude_sse_event(state, event)

    for idx, raw_json in state.partial_json_by_idx.items():
        if idx in state.blocks_by_idx and "_raw_input_json" not in state.blocks_by_idx[idx]:
            _apply_partial_tool_json(state.blocks_by_idx[idx], raw_json)

    merged_raw_usage = dict(state.start_usage_raw)
    if not state.saw_delta_usage and not state.completed:
        merged_raw_usage.pop("output_tokens", None)
    for k, v in state.delta_usage_raw.items():
        if v is not None:
            merged_raw_usage[k] = v
    usage = _claude_usage_from_dict(merged_raw_usage) if merged_raw_usage else ExchangeUsage()

    ordered_blocks = [state.blocks_by_idx[i] for i in sorted(state.blocks_by_idx)]
    error_detail = state.error_detail
    if error_detail:
        status, partial = "failed", True
    elif not state.completed:
        status, partial, error_detail = "incomplete", True, "stream_truncated_before_message_stop"
    elif state.stop_reason in {"max_tokens", "refusal"}:
        status, partial, error_detail = str(state.stop_reason), True, f"stop_reason={state.stop_reason}"
    else:
        status, partial = "completed", False

    return ParsedClaudeResponse(
        content_blocks=ordered_blocks,
        provider_response_id=state.provider_response_id,
        usage=usage,
        status=status,
        stop_reason=state.stop_reason,
        partial=partial,
        error=error_detail,
        raw_usage=merged_raw_usage or None,
    )


def normalize_claude_tools(raw_tools: list[Any]) -> list[dict[str, Any]]:
    """Normalize Anthropic Messages tool schemas into OpenAI function schemas."""
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tool in raw_tools or []:
        if not isinstance(tool, dict):
            continue
        name = str(tool.get("name") or "")
        if not name or name in seen:
            continue
        seen.add(name)
        params = tool.get("input_schema") or tool.get("parameters") or {"type": "object"}
        normalized.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(tool.get("description") or ""),
                    "parameters": params,
                    "strict": False,
                },
            }
        )
    return normalized


def _claude_system_text(system_val: Any) -> str:
    if isinstance(system_val, str):
        return system_val
    if isinstance(system_val, list):
        parts = []
        for item in system_val:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n\n".join(parts)
    return ""


def _extract_claude_image_ref(block: dict[str, Any]) -> tuple[str | None, str | None]:
    source = block.get("source")
    if isinstance(source, dict):
        img_url = source.get("image_url")
        if isinstance(img_url, dict):
            img_path = extract_image_ref(img_url)
            if img_path is not None:
                return img_path, str(img_url.get("media_type") or source.get("media_type") or "image/png")
        img_path = extract_image_ref(source)
        if img_path is not None:
            return img_path, str(source.get("media_type") or "image/png")
    img_url = block.get("image_url")
    if isinstance(img_url, dict):
        img_path = extract_image_ref(img_url)
        if img_path is not None:
            return img_path, str(img_url.get("media_type") or "image/png")
    return None, None


def _decode_claude_input_items(req: dict[str, Any]) -> list[NormalizedInputItem]:
    raw_messages = [m for m in (req.get("messages") or []) if isinstance(m, dict)]
    out: list[NormalizedInputItem] = []
    for msg in raw_messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if role == "system":
            out.append(NormalizedInputItem(kind="system_msg", role="system", content_raw=content))
        elif role == "user":
            blocks = content if isinstance(content, list) else None
            tool_result_blocks = (
                [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_result"]
                if blocks is not None
                else []
            )
            non_tr_blocks = (
                [b for b in blocks if not (isinstance(b, dict) and b.get("type") == "tool_result")]
                if blocks is not None
                else None
            )
            for tr in tool_result_blocks:
                out.append(
                    NormalizedInputItem(
                        kind="tool_result",
                        call_id=str(tr.get("tool_use_id") or ""),
                        content_raw=tr.get("content"),
                        is_error=(tr.get("is_error") is True),
                    )
                )
            user_raw = content if blocks is None else (non_tr_blocks if non_tr_blocks else None)
            if user_raw is not None:
                out.append(NormalizedInputItem(kind="user_msg", role="user", content_raw=user_raw))
        elif role == "assistant":
            msg_blocks = (
                [b for b in content if isinstance(b, dict)]
                if isinstance(content, list)
                else ([{"type": "text", "text": content}] if isinstance(content, str) else [])
            )
            tool_use_blocks = tuple(
                b for b in msg_blocks if b.get("type") == "tool_use" and b.get("id")
            )
            thinking_chunks = [
                str(b.get("thinking") or "").strip()
                for b in msg_blocks
                if b.get("type") == "thinking" and str(b.get("thinking") or "").strip()
            ]
            text_chunks = [
                str(b.get("text") or "")
                for b in msg_blocks
                if b.get("type") == "text" and str(b.get("text") or "")
            ]
            out.append(
                NormalizedInputItem(
                    kind="assistant_msg",
                    role="assistant",
                    text="\n\n".join(text_chunks),
                    thinking="\n\n".join(thinking_chunks),
                    tool_use_blocks=tool_use_blocks,
                )
            )
    return out


def _decode_claude_output(parsed: ParsedClaudeResponse) -> NormalizedOutput | None:
    if not parsed.content_blocks:
        return None
    thinking_chunks = [
        str(b.get("thinking") or "").strip()
        for b in parsed.content_blocks
        if b.get("type") == "thinking" and str(b.get("thinking") or "").strip()
    ]
    text_chunks = [
        str(b.get("text") or "")
        for b in parsed.content_blocks
        if b.get("type") == "text" and str(b.get("text") or "")
    ]
    tool_calls: list[NormalizedToolCall] = []
    for b in parsed.content_blocks:
        if b.get("type") != "tool_use":
            continue
        cid = str(b.get("id") or "")
        fname = str(b.get("name") or "")
        raw_in = b.get("input")
        args_dict = dict(raw_in) if isinstance(raw_in, dict) else {}
        raw_json_str = b.get("_raw_input_json")
        raw_args_text = (
            str(raw_json_str)
            if isinstance(raw_json_str, str) and raw_json_str.strip()
            else json.dumps(args_dict, ensure_ascii=False, separators=(",", ":"))
        )
        tool_calls.append(
            NormalizedToolCall(
                tool_call_id=cid,
                function_name=fname,
                arguments=args_dict,
                raw_arguments_text=raw_args_text,
            )
        )
    extra: dict[str, Any] = {"stop_reason": parsed.stop_reason}
    if any(b.get("type") == "redacted_thinking" for b in parsed.content_blocks):
        extra["has_redacted_thinking"] = True
    return NormalizedOutput(
        assistant_parts=tuple(text_chunks),
        reasoning_text="\n\n".join(thinking_chunks) if thinking_chunks else None,
        tool_calls=tuple(tool_calls),
        extra=extra,
    )


class ClaudeWireAdapter:
    """WireAdapter for Anthropic Claude Messages (`claude_messages/exchange_*`)."""

    protocol_name = "claude_messages"
    backend_name = "claude_code"
    wire_subdir = "claude_messages"
    top_system_key = "top_system"
    error_cls = ClaudeIngestError
    empty_fallback_label = "claude"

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
                    "request.claude.json.gz",
                ):
                    if (ex / fname).is_file():
                        return True
        return False

    def parse_usage_dict(self, raw: Any) -> ExchangeUsage:
        return _claude_usage_from_dict(raw)

    def parse_attempt_response(
        self, response_bytes: bytes
    ) -> tuple[dict[str, Any] | None, str | None]:
        parsed = parse_claude_response_body(response_bytes)
        return parsed.raw_usage, parsed.stop_reason or parsed.status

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
            text_block_types=_CLAUDE_TEXT_TYPES,
            image_block_types=_CLAUDE_IMAGE_TYPES,
            extract_image_ref_fn=_extract_claude_image_ref,
            unarchived_note="unarchived_claude_image_skipped",
            none_as_empty=True,
            obs_ids_out=obs_ids_out,
            image_sha256s_out=image_sha256s_out,
        )

    def decode_turns(self, session_dir: Path) -> list[RawTurn]:
        wire_dir = session_dir / self.wire_subdir
        turns: list[RawTurn] = []
        for idx, ex_dir in iter_wire_exchange_dirs(wire_dir):
            meta = read_exchange_meta(ex_dir)
            req, has_tr_req = read_wire_request_json(
                ex_dir, fallback_names=("request.provider.json.gz", "request.claude.json.gz")
            )
            resp_bytes, has_tr_resp = read_wire_response_bytes(
                ex_dir, fallback_names=("response.body.gz", "response.claude.body.gz")
            )
            parsed = parse_claude_response_body(resp_bytes)
            merged_usage = merge_usage(
                parsed.usage, _claude_usage_from_dict(meta.get("usage")), compute_total=True
            )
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
                    stop_reason=parsed.stop_reason,
                    tools=normalize_claude_tools((req or {}).get("tools") or []) if req else [],
                    top_system_text=_claude_system_text((req or {}).get("system")) if req else "",
                    input_items=_decode_claude_input_items(req) if req else [],
                    output=_decode_claude_output(parsed),
                )
            )
        return turns

    def decode_usage(self, session_dir: Path) -> list[ExchangeUsage]:
        return [t.usage for t in self.decode_turns(session_dir)]


CLAUDE_ADAPTER = ClaudeWireAdapter()


def ingest_claude_session(
    session_dir: Path | str,
    *,
    run_meta: dict[str, Any] | None = None,
    artifacts: SessionArtifacts | None = None,
    embed_legacy_atif_extra: bool = False,
) -> EpisodeRecord:
    """Ingest a Claude Messages (`claude_messages/exchange_*`) session into a validated ATIF-v1.8 EpisodeRecord."""
    return run_ingest_pipeline(
        session_dir,
        CLAUDE_ADAPTER,
        run_meta=run_meta,
        artifacts=artifacts,
        options=IngestOptions(embed_legacy_atif_extra=embed_legacy_atif_extra),
    )
