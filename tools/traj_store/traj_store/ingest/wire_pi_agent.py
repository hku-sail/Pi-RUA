"""Thin Pi Agent Responses (`pi_agent_responses/exchange_*`) WireAdapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from traj_store.ingest.pipeline import (
    IngestOptions,
    SessionArtifacts,
    iter_wire_exchange_dirs,
    merge_usage,
    read_exchange_meta,
    read_wire_request_json,
    read_wire_response_bytes,
    run_ingest_pipeline,
)
from traj_store.ingest.protocol import (
    NormalizedInputItem,
    RawTurn,
)
from traj_store.ingest.wire_codex import (
    _CODEX_IMAGE_TYPES,
    CodexWireAdapter,
    _decode_output,
    _extract_image_ref_path,
    _extract_request_raw_tools,
    _is_context_compaction_request,
    _plain_text,
    _usage_from_dict,
    normalize_responses_tools,
    parse_responses_body,
)
from traj_store.models import EpisodeRecord


class PiAgentIngestError(ValueError):
    """Raised when a Pi Agent Responses wire trace directory is missing or completely unreadable."""


def canonical_pi_agent_call_id(raw_id: str) -> str:
    """Return the bare call_id prefix for pipe-suffixed IDs (`call_1|fc_1` -> `call_1`)."""
    text = raw_id.strip()
    if "|" in text:
        head = text.split("|", 1)[0].strip()
        if head:
            return head
    return text


class _CallIdResolver:
    """Match bare (`call_1`) and pipe-suffixed (`call_1|fc_1`) call IDs across turns."""

    def __init__(self) -> None:
        self._exact: set[str] = set()
        self._by_base: dict[str, list[str]] = {}

    def register(self, call_id: str) -> None:
        cid = call_id.strip()
        if not cid or cid in self._exact:
            return
        self._exact.add(cid)
        self._by_base.setdefault(canonical_pi_agent_call_id(cid), []).append(cid)

    def resolve(self, raw_id: str) -> str:
        cid = raw_id.strip()
        if not cid or cid in self._exact:
            return cid
        cands = self._by_base.get(canonical_pi_agent_call_id(cid), [])
        if len(cands) == 1:
            return cands[0]
        return cid


def _content_has_image(raw_content: Any) -> bool:
    if not isinstance(raw_content, list):
        return False
    for part in raw_content:
        if not isinstance(part, dict):
            continue
        if str(part.get("type") or "") in _CODEX_IMAGE_TYPES:
            return True
        if _extract_image_ref_path(part) is not None:
            return True
    return False


def _extract_top_system_and_input(req: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Extract `instructions` with defensive fallback to a leading developer/system input item."""
    top_system_text = _plain_text(req.get("instructions"))
    raw_input = req.get("input")
    if isinstance(raw_input, str):
        items: list[dict[str, Any]] = [{"type": "message", "role": "user", "content": raw_input}]
    elif isinstance(raw_input, list):
        items = [it for it in raw_input if isinstance(it, dict)]
    else:
        items = []

    if not top_system_text and items:
        first = items[0]
        ftype = first.get("type")
        frole = str(first.get("role") or "")
        if ftype in (None, "message") and frole in {"developer", "system"} and not _content_has_image(
            first.get("content")
        ):
            candidate = _plain_text(first.get("content"))
            if candidate:
                top_system_text = candidate
                items = items[1:]

    return top_system_text, items


def _pi_lookahead_call_id(
    input_items: list[dict[str, Any]],
    start_idx: int,
    *,
    source_kind: str,
    resolver: _CallIdResolver,
) -> str | None:
    for j in range(start_idx + 1, len(input_items)):
        nxt = input_items[j]
        nt = nxt.get("type")
        if nt == "reasoning":
            break
        if nt in (None, "message") and nxt.get("role") == "assistant":
            if source_kind == "assistant":
                break
            continue
        if nt in {"function_call", "custom_tool_call"}:
            raw_cid = str(nxt.get("call_id") or nxt.get("id") or "")
            return resolver.resolve(raw_cid) or None
        break
    return None


def _decode_pi_input_items(
    items: list[dict[str, Any]],
    resolver: _CallIdResolver,
) -> list[NormalizedInputItem]:
    out: list[NormalizedInputItem] = []
    for idx, item in enumerate(items):
        itype = item.get("type")
        if itype == "reasoning":
            out.append(
                NormalizedInputItem(
                    kind="reasoning",
                    text=_plain_text(item.get("content") or item.get("summary")).strip(),
                    lookahead_call_id=_pi_lookahead_call_id(
                        items, idx, source_kind="reasoning", resolver=resolver
                    ),
                )
            )
        elif itype == "message" or (itype is None and "role" in item):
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
                        lookahead_call_id=_pi_lookahead_call_id(
                            items, idx, source_kind="assistant", resolver=resolver
                        ),
                    )
                )
        elif itype in {"function_call", "custom_tool_call"}:
            cid = resolver.resolve(str(item.get("call_id") or item.get("id") or ""))
            resolver.register(cid)
            out.append(NormalizedInputItem(kind="tool_call", call_id=cid, raw_item=item))
        elif itype in {"function_call_output", "custom_tool_call_output"}:
            cid = resolver.resolve(str(item.get("call_id") or ""))
            out.append(
                NormalizedInputItem(kind="tool_result", call_id=cid, content_raw=item.get("output"))
            )
    return out


class PiAgentWireAdapter(CodexWireAdapter):
    """WireAdapter for Pi Agent Responses (`pi_agent_responses/exchange_*`)."""

    protocol_name = "pi_agent_responses"
    backend_name = "pi_agent"
    wire_subdir = "pi_agent_responses"
    top_system_key = "instructions"
    error_cls = PiAgentIngestError
    empty_fallback_label = "pi_agent"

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
                    "request.pi_agent.json.gz",
                ):
                    if (ex / fname).is_file():
                        return True
        return False

    def decode_turns(self, session_dir: Path) -> list[RawTurn]:
        wire_dir = session_dir / self.wire_subdir
        turns: list[RawTurn] = []
        resolver = _CallIdResolver()

        for idx, ex_dir in iter_wire_exchange_dirs(wire_dir):
            meta = read_exchange_meta(ex_dir)
            req, has_tr_req = read_wire_request_json(
                ex_dir, fallback_names=("request.provider.json.gz", "request.pi_agent.json.gz")
            )
            resp_bytes, has_tr_resp = read_wire_response_bytes(
                ex_dir, fallback_names=("response.body.gz", "response.pi_agent.body.gz")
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
                    top_system_text, raw_items = _extract_top_system_and_input(req)
                    raw_prev = req.get("previous_response_id")
                    prev_resp_id = str(raw_prev) if isinstance(raw_prev, str) and raw_prev else None
                    input_items = _decode_pi_input_items(raw_items, resolver)

            decoded_output = _decode_output(parsed.output_items)
            if decoded_output is not None:
                for tc in decoded_output.tool_calls:
                    resolver.register(tc.tool_call_id)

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
                    output=decoded_output,
                )
            )
        return turns


PI_AGENT_ADAPTER = PiAgentWireAdapter()


def ingest_pi_agent_session(
    session_dir: Path | str,
    *,
    run_meta: dict[str, Any] | None = None,
    artifacts: SessionArtifacts | None = None,
    embed_legacy_atif_extra: bool = False,
) -> EpisodeRecord:
    """Ingest a Pi Agent Responses session directory into a validated ATIF-v1.8 EpisodeRecord."""
    return run_ingest_pipeline(
        session_dir,
        PI_AGENT_ADAPTER,
        run_meta=run_meta,
        artifacts=artifacts,
        options=IngestOptions(embed_legacy_atif_extra=embed_legacy_atif_extra),
    )


__all__ = [
    "PI_AGENT_ADAPTER",
    "PiAgentIngestError",
    "PiAgentWireAdapter",
    "canonical_pi_agent_call_id",
    "ingest_pi_agent_session",
]
