"""Shared Responses-to-Chat Completions normalization and response decoding helpers."""

from __future__ import annotations

import json
from typing import Any

from pi_rua.runtime.provider.contracts import DecodedResponse
from pi_rua.runtime.provider.conversions import responses_chat
from pi_rua.runtime.provider.protocols.chat_completions import parse_response


def has_text(parts: Any) -> bool:
    if isinstance(parts, str):
        return bool(parts.strip())
    return isinstance(parts, list) and any(
        isinstance(part, dict) and bool(str(part.get("text", "")).strip())
        for part in parts
    )


def sanitize_responses_input_for_chat(
    history: Any,
    *,
    reject_opaque_reasoning: bool = False,
) -> None:
    """Strip assistant 'phase' metadata and ensure readable reasoning items carry a summary list."""
    if not isinstance(history, list):
        return
    for item in history:
        if not isinstance(item, dict):
            continue
        if item.get("role") == "assistant":
            item.pop("phase", None)
        if item.get("type") == "reasoning" and not has_text(item.get("summary")):
            if has_text(item.get("content")):
                item["summary"] = []
            elif reject_opaque_reasoning and item.get("encrypted_content"):
                raise ValueError("Chat adapter cannot replay opaque-only reasoning; plaintext reasoning is required")


def merge_leading_system_messages(
    messages: list[dict[str, Any]],
    *,
    forbid_interleaved: bool = False,
) -> list[dict[str, Any]]:
    """Collapse consecutive leading system messages into a single system message."""
    prefix = 0
    while prefix < len(messages) and messages[prefix].get("role") == "system":
        prefix += 1
    if forbid_interleaved and any(m.get("role") == "system" for m in messages[prefix:]):
        raise ValueError("Chat template cannot preserve interleaved system instructions")
    if prefix > 1:
        merged_text = "\n\n".join(str(m.get("content", "")) for m in messages[:prefix])
        return [{"role": "system", "content": merged_text}] + messages[prefix:]
    return messages


def decode_chat_response_with_usage(response: bytes, decode_state: dict[str, Any]) -> DecodedResponse:
    """Parse upstream Chat Completions bytes, normalize reasoning/cache usage fields, and emit Responses bytes."""
    body = parse_response(response)
    usage = body.get("usage")
    if isinstance(usage, dict):
        if "reasoning_tokens" in usage:
            usage.setdefault("completion_tokens_details", {}).setdefault(
                "reasoning_tokens", usage["reasoning_tokens"]
            )
        if "prompt_cache_hit_tokens" in usage:
            usage.setdefault("prompt_tokens_details", {}).setdefault(
                "cached_tokens", usage["prompt_cache_hit_tokens"]
            )
    return responses_chat.decode_response(json.dumps(body).encode(), decode_state)
