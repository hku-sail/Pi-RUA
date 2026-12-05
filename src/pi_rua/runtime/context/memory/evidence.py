"""Layer 1 generic Responses evidence helpers shared by memory adapters and writers.

Contains zero embodied domain knowledge. Domain-specific extraction, keyframe
ranking, and structured card rendering live behind :class:`MemoryDomainAdapter`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from pi_rua.runtime.context.responses_items import (
    CONTINUATION_NUDGE_PREFIX,
    ImageHashCache,
    image_hash,
    text_from,
    text_part,
)
from pi_rua.runtime.context.responses_items import (
    compact_json as compact,
)
from pi_rua.runtime.context.responses_items import (
    extract_tool_output_json as extract_json_payload,
)

_MARKDOWN_BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)]|#+)\s*")
_WHITESPACE_RE = re.compile(r"\s+")
_MAX_ASSISTANT_NOTE_CHARS = 600
_MAX_COMPACT_ERR_CHARS = 180
_PLAIN_ERROR_PREFIX_RE = re.compile(
    r"^\s*(?:err|error|unsupported\s+call|mcp\s+error|tool\s+error)\s*:",
    re.IGNORECASE,
)
_PLAIN_ERROR_PHRASE_RE = re.compile(
    r"(?:"
    r"(?:^|\n)\s*(?:traceback\b|(?:err|error|failed|exception|unsupported\s+call)\s*:)"
    r"|\b\w*(?:error|exception)\s*:"
    r"|\bfailed\s*:"
    r"|\b(?:tool\s+(?:call\s+)?failed|mcp\s+error|(?:request|command|call)\s+rejected|unsupported\s+call)\b"
    r"|\binvalid\s+(?:argument|arguments|param|params|parameter|parameters|input|inputs|json|payload|request|tool|call|schema|path|value|type)\b"
    r"|\b(?:unknown|unsupported|missing|unexpected)\s+(?:required\s+)?(?:tool|call|argument|arguments|param|params|parameter|parameters|field|fields|method)\b"
    r")",
    re.IGNORECASE,
)


def _image_hash(part: Mapping[str, Any], *, cache: ImageHashCache | None = None) -> str:
    """Compute canonical SHA-256 or archived stem hash for an image block."""
    return image_hash(part, cache=cache)


def public_assistant_text(item: Mapping[str, Any]) -> str:
    """Extract only public text blocks from an assistant message (never private reasoning)."""
    content = item.get("content", [])
    if isinstance(content, str):
        return content
    blocks = content if isinstance(content, list) else [content]
    parts: list[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("thought") is True:
            continue
        if block.get("type") not in (None, "output_text", "text", "input_text"):
            continue
        txt = block.get("text")
        if isinstance(txt, str) and txt.strip():
            parts.append(txt)
    return "\n".join(parts)


def clean_assistant_note(
    raw_texts: Sequence[str],
    *,
    max_chars: int = _MAX_ASSISTANT_NOTE_CHARS,
) -> str | None:
    """Normalize and bound concatenated public assistant note lines."""
    lines: list[str] = []
    for raw in raw_texts:
        for line in raw.splitlines():
            cleaned = _MARKDOWN_BULLET_RE.sub("", line).strip()
            if cleaned:
                lines.append(cleaned)
    if not lines:
        return None
    merged = _WHITESPACE_RE.sub(" ", " ".join(lines)).strip()
    if not merged:
        return None
    if len(merged) > max_chars:
        if max_chars <= 3:
            return merged[:max_chars]
        return merged[: max_chars - 3].rstrip() + "..."
    return merged


def compact_error_text(text: str, max_chars: int = _MAX_COMPACT_ERR_CHARS) -> str:
    """Collapse whitespace and bound a plain-text tool error snippet."""
    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 3].rstrip() + "..."


def is_plain_text_error(
    plain: str,
    *,
    exempt_from_body_scan: bool = False,
) -> bool:
    """Return True when an unparsed plain-text tool output signals a tool/MCP error."""
    if not plain:
        return False
    if _PLAIN_ERROR_PREFIX_RE.match(plain):
        return True
    if exempt_from_body_scan:
        return False
    return bool(_PLAIN_ERROR_PHRASE_RE.search(plain))


__all__ = [
    "CONTINUATION_NUDGE_PREFIX",
    "_image_hash",
    "clean_assistant_note",
    "compact",
    "compact_error_text",
    "extract_json_payload",
    "image_hash",
    "is_plain_text_error",
    "public_assistant_text",
    "text_from",
    "text_part",
]
