"""Canonical Responses wire-item utilities shared across context policies and memory.

Single source of truth for Responses item classification, round boundary splitting,
reasoning eviction (with paired server-id cleanup), output block normalization,
tool-output JSON unwrapping, structural image detection, and LRU image hashing.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from pi_rua.core.constants import CONTINUATION_NUDGE_PREFIX, IMAGE_REF_KEYS
from pi_rua.runtime.context.history import MemoryInputValidationError

CALL_TYPES: frozenset[str] = frozenset({"function_call", "custom_tool_call"})
OUTPUT_TYPES: frozenset[str] = frozenset({"function_call_output", "custom_tool_call_output"})
ALL_IMAGE_TYPES: frozenset[str] = frozenset({
    "input_image",
    "output_image",
    "image_url",
    "image",
})
TEXT_BLOCK_TYPES: frozenset[str | None] = frozenset({None, "input_text", "output_text", "text"})

_CONTROL_ROLES: frozenset[str] = frozenset({"system", "developer", "user"})
_CONTROL_ITEM_TYPES: frozenset[str] = frozenset({
    "additional_tools",
    "compaction",
    "compaction_summary",
})
_MCP_WRAPPER_KEYS: frozenset[str] = frozenset({"type", "text"})
_PLAIN_ERROR_PREFIX_RE = re.compile(
    r"^\s*(?:err|error|unsupported\s+call|mcp\s+error|tool\s+error)\s*:",
    re.IGNORECASE,
)


def item_effective_type(item: Mapping[str, Any]) -> str | None:
    """Return explicit Responses item type, inferring ``'message'`` when only ``role`` is set."""
    item_type = item.get("type")
    if isinstance(item_type, str) and item_type:
        return item_type
    return "message" if item.get("role") is not None else None


def is_text_block(block: Mapping[str, Any]) -> bool:
    """Return True for Responses text content blocks."""
    return block.get("type") in TEXT_BLOCK_TYPES and isinstance(block.get("text"), str)


def is_image_block(block: Any) -> bool:
    """Return True when ``block`` is a dict whose ``type`` is a canonical image/file type."""
    return isinstance(block, Mapping) and block.get("type") in ALL_IMAGE_TYPES


def text_part(value: str) -> dict[str, str]:
    """Construct a Responses ``input_text`` block."""
    return {"type": "input_text", "text": value}


def compact_json(value: Any) -> str:
    """Serialize ``value`` compactly without ASCII escaping."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def digest(value: Any) -> str:
    """Compute a deterministic SHA-256 hex digest of a JSON-serializable structure."""
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def text_from(item: Mapping[str, Any]) -> str:
    """Extract concatenated text from a Responses message item's ``content``."""
    content = item.get("content", [])
    if isinstance(content, str):
        return content
    blocks = content if isinstance(content, list) else [content]
    return "\n".join(
        part["text"]
        for part in blocks
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    )


def is_continuation_nudge(item: Any) -> bool:
    """Return True for runtime-injected user continuation nudges."""
    return (
        isinstance(item, dict)
        and item.get("role") == "user"
        and text_from(item).lstrip().startswith(CONTINUATION_NUDGE_PREFIX)
    )


def normalize_output_blocks(value: Any) -> list[dict[str, Any]]:
    """Normalize a tool output into a list with adjacent text blocks merged via ``\\n``."""
    if value is None:
        return []
    if isinstance(value, str):
        return [{"type": "input_text", "text": value}] if value else []
    if isinstance(value, dict):
        if is_text_block(value):
            text = value["text"]
            return [{"type": "input_text", "text": text}] if text else []
        return [value]
    if not isinstance(value, list):
        return [{"type": "input_text", "text": json.dumps(value, ensure_ascii=False)}]

    merged: list[dict[str, Any]] = []
    text_buf: list[str] = []

    def flush_text() -> None:
        if text_buf:
            merged.append({"type": "input_text", "text": "\n".join(text_buf)})
            text_buf.clear()

    for block in value:
        if isinstance(block, dict) and is_text_block(block):
            text_buf.append(block["text"])
        elif isinstance(block, dict):
            flush_text()
            merged.append(block)
        elif isinstance(block, str):
            text_buf.append(block)
    flush_text()
    return merged


def count_output_images(value: Any) -> int:
    """Count image blocks inside a tool output value."""
    if isinstance(value, Mapping):
        return int(value.get("type") in ALL_IMAGE_TYPES)
    if isinstance(value, list):
        return sum(1 for block in value if is_image_block(block))
    return 0


def item_contains_image(node: Any) -> bool:
    """Structural O(nodes) check for any image payload without ``json.dumps`` serialization."""
    if isinstance(node, str):
        return node.startswith("data:image/")
    if isinstance(node, dict):
        if node.get("type") in ALL_IMAGE_TYPES:
            return True
        if any(key in node for key in IMAGE_REF_KEYS) or isinstance(node.get("image_ref"), str):
            return True
        mime = node.get("mime_type") or node.get("mimeType") or node.get("media_type")
        if isinstance(mime, str) and mime.startswith("image/") and isinstance(node.get("data"), str):
            return True
        return any(item_contains_image(val) for val in node.values())
    if isinstance(node, (list, tuple)):
        return any(item_contains_image(elem) for elem in node)
    return False


def evict_reasoning_items(
    items: Sequence[Any],
    item_ids: Sequence[str],
    *,
    keep_n: int,
    batch_size: int = 1,
) -> tuple[list[Any], tuple[str, ...], tuple[str, ...]]:
    """Drop oldest Responses ``reasoning`` items in deterministic batches (structural CoW).

    Strips server-issued ``id`` fields on assistant ``message`` and tool-call items
    immediately following an evicted reasoning item in the same turn so stateless
    Responses endpoints (``store=false``) do not reject ``fc_...`` / ``msg_...`` items
    whose paired ``rs_...`` reasoning item was removed. Uses ``item_effective_type`` so
    role-only messages without an explicit ``type`` key are handled identically.
    """
    reasoning_indices = [
        index
        for index, item in enumerate(items)
        if isinstance(item, dict) and item.get("type") == "reasoning"
    ]
    evict_count = max(0, len(reasoning_indices) - keep_n) // batch_size * batch_size
    if evict_count == 0:
        return list(items), tuple(item_ids), ()

    drop_indices = set(reasoning_indices[:evict_count])
    kept_items: list[Any] = []
    kept_ids: list[str] = []
    dropped_ids: list[str] = []
    in_evicted_turn = False
    for index, (item_id, item) in enumerate(zip(item_ids, items, strict=True)):
        if index in drop_indices:
            dropped_ids.append(item_id)
            in_evicted_turn = True
            continue
        out_item = item
        if isinstance(item, dict):
            eff_type = item_effective_type(item)
            role = item.get("role")
            if (
                eff_type == "reasoning"
                or eff_type == "additional_tools"
                or eff_type in OUTPUT_TYPES
                or (eff_type == "message" and role in _CONTROL_ROLES)
            ):
                in_evicted_turn = False
            elif in_evicted_turn and (
                eff_type in CALL_TYPES or (eff_type == "message" and role == "assistant")
            ):
                if "id" in item:
                    out_item = {k: v for k, v in item.items() if k != "id"}
        kept_items.append(out_item)
        kept_ids.append(item_id)
    return kept_items, tuple(kept_ids), tuple(dropped_ids)


@dataclass(frozen=True)
class History:
    """Segmented Responses history after the latest hard control boundary."""

    start: int
    ends: tuple[int, ...]
    digests: tuple[str, ...]


def _require_call_id(item: Mapping[str, Any]) -> str:
    value = item.get("call_id")
    if not isinstance(value, str) or not value:
        raise MemoryInputValidationError("Expected a nonempty Responses call_id")
    return value


def _is_control_item(item: Mapping[str, Any], *, ignore_continuation_nudges: bool) -> bool:
    if item.get("type") in _CONTROL_ITEM_TYPES:
        return True
    if item.get("role") in _CONTROL_ROLES:
        if ignore_continuation_nudges and is_continuation_nudge(item):
            return False
        return True
    return False


def _find_segment_start(items: Sequence[dict[str, Any]], *, ignore_continuation_nudges: bool) -> int:
    start = max(
        (
            i + 1
            for i, item in enumerate(items)
            if _is_control_item(item, ignore_continuation_nudges=ignore_continuation_nudges)
        ),
        default=0,
    )
    # A control message can arrive while siblings in a tool batch are outstanding.
    # Pin the rest of that batch too so its outputs never enter the new segment alone.
    crossing: set[str] = set()
    for item in items[:start]:
        kind = item.get("type")
        if kind in CALL_TYPES:
            crossing.add(_require_call_id(item))
        elif kind in OUTPUT_TYPES:
            crossing.discard(_require_call_id(item))
    while crossing and start < len(items):
        item = items[start]
        kind = item.get("type")
        if kind in CALL_TYPES:
            crossing.add(_require_call_id(item))
        elif kind in OUTPUT_TYPES:
            crossing.discard(_require_call_id(item))
        start += 1
    return start


def split_rounds(
    items: Sequence[Any],
    *,
    ignore_continuation_nudges: bool = False,
) -> History:
    """Split a Responses history into tool rounds without splitting parallel call batches."""
    if any(not isinstance(item, dict) for item in items):
        raise MemoryInputValidationError("Expected Responses history objects")
    dict_items: Sequence[dict[str, Any]] = items
    start = _find_segment_start(
        dict_items, ignore_continuation_nudges=ignore_continuation_nudges
    )
    pending: set[str] = set()
    seen: set[str] = set()
    ends: list[int] = []
    hashes: list[str] = []
    previous = start
    prefix_hash = digest(list(dict_items[:start]))
    for index in range(start, len(dict_items)):
        item = dict_items[index]
        kind = item.get("type")
        if kind in CALL_TYPES:
            call_id = _require_call_id(item)
            if call_id in seen:
                raise MemoryInputValidationError("Missing or duplicate Responses call_id")
            seen.add(call_id)
            pending.add(call_id)
        elif kind in OUTPUT_TYPES:
            call_id = _require_call_id(item)
            if call_id not in pending:
                raise MemoryInputValidationError("Unpaired Responses tool output")
            pending.remove(call_id)
            if not pending:
                end = index + 1
                prefix_hash = digest((prefix_hash, list(dict_items[previous:end])))
                ends.append(end)
                hashes.append(prefix_hash)
                previous = end
        elif kind != "reasoning" and item.get("role") != "assistant":
            if not (ignore_continuation_nudges and not pending and is_continuation_nudge(item)):
                raise MemoryInputValidationError(f"Unsupported Responses history item {kind!r}")
    return History(start, tuple(ends), tuple(hashes))


def _is_mcp_text_wrapper(obj: Any) -> bool:
    return (
        isinstance(obj, dict)
        and obj.get("type") == "text"
        and isinstance(obj.get("text"), str)
        and set(obj.keys()) <= _MCP_WRAPPER_KEYS
    )


def extract_tool_output_json(
    texts: Sequence[str],
    *,
    _depth: int = 0,
) -> tuple[dict[str, Any], str | None]:
    """Decode the first JSON dict from tool output texts, unwrapping Codex MCP text wrappers.

    Returns ``(payload_dict, unwrapped_plain_text)``. When a non-wrapper JSON dict is found,
    ``unwrapped_plain_text`` is ``None``. When no JSON dict is found (including when an MCP
    ``{"type": "text", "text": "..."}`` wrapper holds plain text such as an error string),
    returns ``({}, plain_text_or_none)`` without returning the outer wrapper dict.
    """
    decoder = json.JSONDecoder()
    plain_parts: list[str] = []
    for text in texts:
        if not isinstance(text, str):
            continue
        if _PLAIN_ERROR_PREFIX_RE.match(text):
            plain_parts.append(text)
            continue
        saw_wrapper_plain = False
        pos = text.find("{")
        while pos >= 0:
            try:
                obj, rel_end = decoder.raw_decode(text[pos:])
            except ValueError:
                pos = text.find("{", pos + 1)
                continue
            next_pos = pos + max(rel_end, 1)
            if not isinstance(obj, dict):
                pos = text.find("{", next_pos)
                continue
            if not _is_mcp_text_wrapper(obj):
                return obj, None
            inner = obj["text"]
            if _depth < 4:
                inner_obj, inner_plain = extract_tool_output_json((inner,), _depth=_depth + 1)
                if inner_obj:
                    return inner_obj, None
                if inner_plain is not None:
                    plain_parts.append(inner_plain)
            elif inner:
                plain_parts.append(inner)
            saw_wrapper_plain = True
            pos = text.find("{", next_pos)
        if not saw_wrapper_plain and text:
            plain_parts.append(text)
    return {}, ("\n".join(plain_parts) if plain_parts else None)


class ImageHashCache:
    """Thread-safe bounded LRU cache mapping inline image data URLs to SHA-256 digests."""

    def __init__(self, max_entries: int = 256) -> None:
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, str] = OrderedDict()

    def hash_part(self, part: Mapping[str, Any]) -> str:
        url = part.get("image_url")
        if isinstance(url, Mapping) and "url" in url:
            url = url["url"]
        if isinstance(url, Mapping):
            for ref_key in (*IMAGE_REF_KEYS, "image_ref"):
                if ref_key in url:
                    return PurePosixPath(str(url[ref_key])).stem
        if url is None and isinstance(part.get("image_ref"), str):
            return PurePosixPath(part["image_ref"]).stem
        if isinstance(url, str) and url.startswith("data:"):
            with self._lock:
                cached = self._cache.get(url)
                if cached is not None:
                    self._cache.move_to_end(url)
                    return cached
            try:
                raw_bytes = base64.b64decode(url.split(",", 1)[1], validate=True)
            except (ValueError, IndexError) as exc:
                raise MemoryInputValidationError(
                    "Invalid inline image data URL"
                ) from exc
            digest_hex = hashlib.sha256(raw_bytes).hexdigest()
            with self._lock:
                self._cache[url] = digest_hex
                self._cache.move_to_end(url)
                if len(self._cache) > self._max_entries:
                    self._cache.popitem(last=False)
            return digest_hex
        raise MemoryInputValidationError(
            "Expected an inline observation or archived image reference"
        )


def image_hash(
    part: Mapping[str, Any],
    *,
    cache: ImageHashCache | None = None,
) -> str:
    """Compute canonical SHA-256 or archived stem hash for an image block."""
    if cache is not None:
        return cache.hash_part(part)
    url = part.get("image_url")
    if isinstance(url, Mapping) and "url" in url:
        url = url["url"]
    if isinstance(url, Mapping):
        for ref_key in (*IMAGE_REF_KEYS, "image_ref"):
            if ref_key in url:
                return PurePosixPath(str(url[ref_key])).stem
    if url is None and isinstance(part.get("image_ref"), str):
        return PurePosixPath(part["image_ref"]).stem
    if isinstance(url, str) and url.startswith("data:"):
        try:
            raw_bytes = base64.b64decode(url.split(",", 1)[1], validate=True)
        except (ValueError, IndexError) as exc:
            raise MemoryInputValidationError("Invalid inline image data URL") from exc
        return hashlib.sha256(raw_bytes).hexdigest()
    raise MemoryInputValidationError("Expected an inline observation or archived image reference")


__all__ = [
    "ALL_IMAGE_TYPES",
    "CALL_TYPES",
    "CONTINUATION_NUDGE_PREFIX",
    "History",
    "ImageHashCache",
    "OUTPUT_TYPES",
    "TEXT_BLOCK_TYPES",
    "compact_json",
    "count_output_images",
    "digest",
    "evict_reasoning_items",
    "extract_tool_output_json",
    "image_hash",
    "is_continuation_nudge",
    "is_image_block",
    "is_text_block",
    "item_contains_image",
    "item_effective_type",
    "normalize_output_blocks",
    "split_rounds",
    "text_from",
    "text_part",
]
