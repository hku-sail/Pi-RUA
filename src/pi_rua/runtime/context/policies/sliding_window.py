"""Sliding window that trims complete interaction blocks in O(N) with Structural CoW."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from pi_rua.core.tool_contracts import TOOL_TAG_OBSERVATION, ToolMetadata
from pi_rua.runtime.context.history import (
    DEFAULT_IMAGE_TOKENS,
    ContextBlock,
    ContextBudget,
    ContextDecision,
    ContextPolicyRuntime,
    ContextRequest,
    _strip_images,
    estimate_tokens,
    register_context_policy,
)
from pi_rua.runtime.context.responses_items import (
    ALL_IMAGE_TYPES,
    CALL_TYPES,
    OUTPUT_TYPES,
    count_output_images,
    evict_reasoning_items,
    item_contains_image,
    item_effective_type,
    normalize_output_blocks,
)


class ContextBudgetExceeded(ValueError):
    pass


@register_context_policy("sliding_window")
class SlidingWindowPolicy:
    name = "sliding_window"
    version = "4"

    def __init__(
        self,
        *,
        max_estimated_input_tokens: int,
        target_estimated_input_tokens: int,
        reserve_output_tokens: int = 0,
        keep_recent_blocks: int = 4,
        keep_observation_blocks: int = 1,
        min_recent_tool_images: int = 3,
        image_eviction_batch_size: int = 20,
        min_recent_reasoning_items: int | None = None,
        reasoning_eviction_batch_size: int = 8,
        ephemeral_image_tools: tuple[str, ...] | list[str] = (),
        ephemeral_image_scope: str = "turn",
        runtime: ContextPolicyRuntime | None = None,
    ) -> None:
        self._budget = ContextBudget(
            max_estimated_input_tokens=max_estimated_input_tokens,
            target_estimated_input_tokens=target_estimated_input_tokens,
            reserve_output_tokens=reserve_output_tokens,
            keep_recent_blocks=keep_recent_blocks,
            keep_observation_blocks=keep_observation_blocks,
        )
        if (
            isinstance(min_recent_tool_images, bool)
            or not isinstance(min_recent_tool_images, int)
            or min_recent_tool_images < 0
        ):
            raise ValueError("min_recent_tool_images must be a non-negative integer")
        if (
            isinstance(image_eviction_batch_size, bool)
            or not isinstance(image_eviction_batch_size, int)
            or image_eviction_batch_size < 1
        ):
            raise ValueError("image_eviction_batch_size must be a positive integer")
        if min_recent_reasoning_items is not None and (
            isinstance(min_recent_reasoning_items, bool)
            or not isinstance(min_recent_reasoning_items, int)
            or min_recent_reasoning_items < 0
        ):
            raise ValueError("min_recent_reasoning_items must be a non-negative integer")
        if (
            isinstance(reasoning_eviction_batch_size, bool)
            or not isinstance(reasoning_eviction_batch_size, int)
            or reasoning_eviction_batch_size < 1
        ):
            raise ValueError("reasoning_eviction_batch_size must be a positive integer")
        if isinstance(ephemeral_image_tools, str):
            raw_ephemeral = [part.strip() for part in ephemeral_image_tools.split(",") if part.strip()]
        elif isinstance(ephemeral_image_tools, (list, tuple)):
            raw_ephemeral = []
            for entry in ephemeral_image_tools:
                if not isinstance(entry, str) or not entry.strip():
                    raise ValueError("ephemeral_image_tools entries must be non-empty strings")
                raw_ephemeral.append(entry.strip())
        else:
            raise ValueError("ephemeral_image_tools must be a sequence of tool names")
        self._min_recent_tool_images = min_recent_tool_images
        self._image_eviction_batch_size = image_eviction_batch_size
        self._min_recent_reasoning_items = min_recent_reasoning_items
        self._reasoning_eviction_batch_size = reasoning_eviction_batch_size
        self._ephemeral_image_tools: tuple[str, ...] = tuple(dict.fromkeys(raw_ephemeral))
        if not isinstance(ephemeral_image_scope, str) or ephemeral_image_scope not in {"turn", "state_version"}:
            raise ValueError("ephemeral_image_scope must be 'turn' or 'state_version'")
        if ephemeral_image_scope != "turn" and not self._ephemeral_image_tools:
            raise ValueError(
                "ephemeral_image_scope='state_version' requires non-empty ephemeral_image_tools"
            )
        self._ephemeral_image_scope: str = ephemeral_image_scope
        self._tool_metadata: Mapping[str, ToolMetadata] = (
            dict(runtime.tool_metadata)
            if runtime is not None and runtime.tool_metadata is not None
            else {}
        )

    @property
    def options(self) -> dict[str, Any]:
        opts: dict[str, Any] = {
            "max_input_tokens": self._budget.max_estimated_input_tokens,
            "target_input_tokens": self._budget.target_estimated_input_tokens,
            "reserve_output_tokens": self._budget.reserve_output_tokens,
            "recent_turns": self._budget.keep_recent_blocks,
            "latest_observations": self._budget.keep_observation_blocks,
            "image_keep_n": self._min_recent_tool_images,
            "image_eviction_batch": self._image_eviction_batch_size,
        }
        if self._min_recent_reasoning_items is not None:
            opts["reasoning_keep_n"] = self._min_recent_reasoning_items
            opts["reasoning_eviction_batch"] = self._reasoning_eviction_batch_size
        if self._ephemeral_image_tools:
            opts["ephemeral_image_tools"] = list(self._ephemeral_image_tools)
            if self._ephemeral_image_scope != "turn":
                opts["ephemeral_image_scope"] = self._ephemeral_image_scope
        return opts

    def select(self, request: ContextRequest) -> ContextDecision:
        if request.body.get("previous_response_id"):
            raise ValueError(
                "sliding_window does not support previous_response_id; "
                "the provider may still retain removed history"
            )

        if request.wire_format not in {"responses", "gemini"}:
            raise ValueError(f"sliding_window does not support {request.wire_format}")

        before = estimate_tokens(request.body)
        item_ids = tuple(f"item_{index:04d}" for index, _ in enumerate(request.items))

        working_request = request
        remaining_item_ids = item_ids
        ephemeral_stripped = 0
        ephemeral_attached = 0
        ephemeral_tail_payload: tuple[list[str], list[dict[str, Any]]] | None = None
        if (
            request.wire_format == "responses"
            and not request.preserve_history
            and self._ephemeral_image_tools
        ):
            if self._ephemeral_image_scope == "state_version":
                working_request, ephemeral_stripped = _strip_ephemeral_image_tools_by_state_version(
                    working_request,
                    tool_names=self._ephemeral_image_tools,
                )
            else:
                (
                    working_request,
                    ephemeral_stripped,
                    ephemeral_tail_payload,
                ) = _strip_ephemeral_image_tools(
                    working_request,
                    tool_names=self._ephemeral_image_tools,
                )

        # Evict old images in batches independently of the token threshold.
        # Batched eviction preserves a more stable shared prompt-cache prefix.
        compacted_request = working_request
        evicted_images = 0
        if request.wire_format == "responses":
            compacted_request, evicted_images = _evict_old_images(
                working_request,
                keep_n=self._min_recent_tool_images,
                batch_size=self._image_eviction_batch_size,
            )

        dropped_reasoning_ids: tuple[str, ...] = ()
        if (
            request.wire_format == "responses"
            and not request.preserve_history
            and self._min_recent_reasoning_items is not None
        ):
            compacted_request, remaining_item_ids, dropped_reasoning_ids = _evict_old_reasoning(
                compacted_request,
                remaining_item_ids,
                keep_n=self._min_recent_reasoning_items,
                batch_size=self._reasoning_eviction_batch_size,
            )
        if ephemeral_tail_payload is not None:
            compacted_request, ephemeral_attached = _attach_ephemeral_tail_to_last_tool(
                compacted_request,
                labels=ephemeral_tail_payload[0],
                images=ephemeral_tail_payload[1],
            )
        evicted_reasoning = len(dropped_reasoning_ids)
        after_eviction = estimate_tokens(compacted_request.body)

        reason_parts: list[str] = []
        if ephemeral_stripped or ephemeral_attached:
            reason_parts.append("ephemeral_image_tools")
        if evicted_images:
            reason_parts.append("image_window")
        if evicted_reasoning:
            reason_parts.append("reasoning_window")

        # Preserve requested text and calls while retaining the image window.
        if request.preserve_history or after_eviction <= self._budget.trigger_tokens:
            return ContextDecision(
                request=compacted_request,
                policy=self.name,
                version=self.version,
                truncated=bool(evicted_images or evicted_reasoning or ephemeral_stripped),
                estimated_tokens_before=before,
                estimated_tokens_after=after_eviction,
                kept_item_ids=remaining_item_ids,
                dropped_item_ids=dropped_reasoning_ids,
                reason=(
                    "preserve_history"
                    if request.preserve_history
                    else "+".join(reason_parts)
                    if reason_parts
                    else "under_budget"
                ),
                options=self.options,
            )

        if request.wire_format != "responses":
            raise ValueError(
                f"sliding_window block trimming requires responses wire_format, got {request.wire_format!r}"
            )

        # Fall back to trimming complete interaction blocks in O(N) only if window eviction is insufficient.
        blocks = _build_blocks(
            compacted_request.items,
            item_ids=remaining_item_ids,
            tool_metadata=self._tool_metadata,
        )
        protected = _protected_blocks(blocks, self._budget)
        kept = _trim_blocks_linear(
            compacted_request,
            blocks,
            protected,
            target_tokens=self._budget.target_tokens,
        )

        effective = _request_with_blocks(compacted_request, blocks, kept)
        kept_ids = tuple(
            item_id
            for index, block in enumerate(blocks)
            if index in kept
            for item_id in block.item_ids
        )
        after = estimate_tokens(effective.body)
        did_evict_images = bool(evicted_images)
        did_evict_reasoning = bool(evicted_reasoning)

        if after > self._budget.target_tokens:
            # Block trimming already broke the prefix cache; flush any remaining
            # batch-aligned reasoning/image slack down to the retention floors
            # before failing with ContextBudgetExceeded.
            if self._min_recent_reasoning_items is not None:
                effective, kept_ids, extra_dropped_reasoning = _evict_old_reasoning(
                    effective,
                    kept_ids,
                    keep_n=self._min_recent_reasoning_items,
                    batch_size=1,
                )
                if extra_dropped_reasoning:
                    did_evict_reasoning = True
                after = estimate_tokens(effective.body)
            if after > self._budget.target_tokens:
                effective, extra_evicted_images = _evict_old_images(
                    effective,
                    keep_n=self._min_recent_tool_images,
                    batch_size=1,
                )
                if extra_evicted_images:
                    did_evict_images = True
                after = estimate_tokens(effective.body)

        if after > self._budget.target_tokens:
            raise ContextBudgetExceeded(
                "pinned context exceeds target_estimated_input_tokens: "
                f"estimated={after}, target={self._budget.target_tokens}"
            )

        kept_set = set(kept_ids)
        dropped_ids = tuple(item_id for item_id in item_ids if item_id not in kept_set)
        final_reason_parts: list[str] = []
        if ephemeral_stripped or ephemeral_attached:
            final_reason_parts.append("ephemeral_image_tools")
        if did_evict_images:
            final_reason_parts.append("image_window")
        if did_evict_reasoning:
            final_reason_parts.append("reasoning_window")
        final_reason_parts.append("token_budget")
        return ContextDecision(
            request=effective,
            policy=self.name,
            version=self.version,
            truncated=True,
            estimated_tokens_before=before,
            estimated_tokens_after=after,
            kept_item_ids=kept_ids,
            dropped_item_ids=dropped_ids,
            reason="+".join(final_reason_parts),
            options=self.options,
        )


def _trim_blocks_linear(
    request: ContextRequest,
    blocks: list[ContextBlock],
    protected: set[int],
    *,
    target_tokens: int,
) -> set[int]:
    """Drop oldest unprotected blocks in O(N) using exact structural byte + image accounting."""
    envelope_body = dict(request.body)
    envelope_body[request.items_key] = []
    env_sanitized, env_images = _strip_images(envelope_body)
    env_bytes = (
        len(json.dumps(env_sanitized, ensure_ascii=False, separators=(",", ":"), default=str).encode())
        if env_sanitized is not None
        else 0
    )

    block_bytes: list[int] = []
    block_elems: list[int] = []
    block_images: list[int] = []
    for block in blocks:
        b_bytes = 0
        b_elems = 0
        b_imgs = 0
        for item in block.items:
            stripped, imgs = _strip_images(item)
            b_imgs += imgs
            if stripped is not None:
                b_bytes += len(
                    json.dumps(stripped, ensure_ascii=False, separators=(",", ":"), default=str).encode()
                )
                b_elems += 1
        block_bytes.append(b_bytes)
        block_elems.append(b_elems)
        block_images.append(b_imgs)

    kept = set(range(len(blocks)))
    total_item_bytes = sum(block_bytes)
    total_elems = sum(block_elems)
    total_images = env_images + sum(block_images)

    def _current_tokens() -> int:
        commas = max(0, total_elems - 1)
        text_tokens = (env_bytes + total_item_bytes + commas + 3) // 4
        return max(1, text_tokens + total_images * DEFAULT_IMAGE_TOKENS)

    after = _current_tokens()
    for index in range(len(blocks)):
        if after <= target_tokens:
            break
        if index in protected:
            continue
        kept.remove(index)
        total_item_bytes -= block_bytes[index]
        total_elems -= block_elems[index]
        total_images -= block_images[index]
        after = _current_tokens()
    return kept


def _strip_ephemeral_image_tools(
    request: ContextRequest,
    *,
    tool_names: tuple[str, ...],
) -> tuple[ContextRequest, int, tuple[list[str], list[dict[str, Any]]] | None]:
    """Strip probe-tool images from persistent tool outputs and collect trailing ones (CoW)."""
    if not tool_names or not request.items:
        return request, 0, None

    ephemeral_set = set(tool_names)
    raw_items = request.items

    call_names: dict[str, str] = {}
    pending_calls: set[str] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        call_id = item.get("call_id")
        if item_type in CALL_TYPES and isinstance(call_id, str) and call_id:
            call_names[call_id] = str(item.get("name") or "tool").split("__")[-1]
            pending_calls.add(call_id)
        elif item_type in OUTPUT_TYPES and isinstance(call_id, str) and call_id:
            pending_calls.discard(call_id)

    trailing_start = len(raw_items)
    while (
        trailing_start > 0
        and isinstance(raw_items[trailing_start - 1], dict)
        and raw_items[trailing_start - 1].get("type") in OUTPUT_TYPES
    ):
        trailing_start -= 1

    has_match = False
    for item in raw_items:
        if not isinstance(item, dict) or item.get("type") not in OUTPUT_TYPES:
            continue
        short_name = call_names.get(item.get("call_id") or "", "")
        if short_name in ephemeral_set and count_output_images(item.get("output")) > 0:
            has_match = True
            break
    if not has_match:
        return request, 0, None

    can_attach_tail = not pending_calls and trailing_start < len(raw_items)

    items = list(raw_items)
    stripped_past = 0
    ephemeral_labels: list[str] = []
    ephemeral_images: list[dict[str, Any]] = []

    for index, item in enumerate(items):
        if not isinstance(item, dict) or item.get("type") not in OUTPUT_TYPES:
            continue
        call_id = item.get("call_id")
        short_name = call_names.get(call_id or "", "")
        if short_name not in ephemeral_set or count_output_images(item.get("output")) == 0:
            continue
        is_trailing = index >= trailing_start
        if is_trailing and not can_attach_tail:
            continue
        new_output, extracted = _extract_ephemeral_images(
            item.get("output"),
            tool_name=short_name,
            call_id=call_id,
        )
        items[index] = {**item, "output": new_output}
        if is_trailing:
            ephemeral_labels.append(f"{short_name}({call_id})" if call_id else short_name)
            ephemeral_images.extend(extracted)
        else:
            stripped_past += len(extracted)

    tail_payload = (ephemeral_labels, ephemeral_images) if ephemeral_images else None
    return request.with_items(items), stripped_past, tail_payload


_CODEX_ENVELOPE_PREFIX = re.compile(
    r"^(?:Chunk ID:[^\n]*\n)?(?:Wall time:[^\n]*\n)?(?:Process exited[^\n]*\n)?Output:\s*"
)


def _collect_output_texts(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        if value.get("type") not in ALL_IMAGE_TYPES and isinstance(value.get("text"), str):
            return [value["text"]]
        return []
    if isinstance(value, list):
        texts: list[str] = []
        for block in value:
            if isinstance(block, dict):
                if block.get("type") not in ALL_IMAGE_TYPES and isinstance(block.get("text"), str):
                    texts.append(block["text"])
            elif isinstance(block, str):
                texts.append(block)
        return texts
    return []


def _state_version_from_dict(obj: Any) -> int | None:
    if not isinstance(obj, dict):
        return None
    vals: list[int] = []
    for key in ("state_version", "latest_completed_state_version", "image_state_version"):
        v = obj.get(key)
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            vals.append(v)
    st = obj.get("state")
    if isinstance(st, dict):
        v = st.get("state_version")
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            vals.append(v)
    return max(vals) if vals else None


def _state_versions_from_parsed(parsed: Any) -> list[int]:
    if isinstance(parsed, dict):
        v = _state_version_from_dict(parsed)
        return [v] if v is not None else []
    if not isinstance(parsed, list):
        return []
    out_vals: list[int] = []
    for elem in parsed:
        if isinstance(elem, dict) and isinstance(elem.get("text"), str):
            inner = elem["text"].strip()
            if inner.startswith("{"):
                try:
                    v = _state_version_from_dict(json.loads(inner))
                except (ValueError, TypeError):
                    v = None
                if v is not None:
                    out_vals.append(v)
    return out_vals


def _try_parse_json_container(text: str) -> Any:
    if not (text.startswith("{") or text.startswith("[")):
        return None
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, (dict, list)) else None


def _extract_output_state_version(value: Any) -> int | None:
    """Extract the highest non-negative integer ``state_version`` from a tool output payload."""
    found: list[int] = []
    for raw_text in _collect_output_texts(value):
        s = raw_text.strip()
        if not s:
            continue
        parsed = _try_parse_json_container(s)
        if parsed is not None:
            found.extend(_state_versions_from_parsed(parsed))
            continue
        match = _CODEX_ENVELOPE_PREFIX.match(s)
        if match is not None:
            parsed_tail = _try_parse_json_container(s[match.end() :].strip())
            if parsed_tail is not None:
                found.extend(_state_versions_from_parsed(parsed_tail))
    return max(found) if found else None


def _strip_ephemeral_image_tools_by_state_version(
    request: ContextRequest,
    *,
    tool_names: tuple[str, ...],
) -> tuple[ContextRequest, int]:
    """Keep ephemeral probe images in-place for the current ``state_version`` and strip older ones (CoW)."""
    if not tool_names or not request.items:
        return request, 0

    ephemeral_set = set(tool_names)
    raw_items = request.items

    call_names: dict[str, str] = {}
    output_exec_sv: dict[int, int | None] = {}
    running_sv: int | None = None
    first_sv: int | None = None
    batch_indices: list[int] = []

    for index, item in enumerate(raw_items):
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        call_id = item.get("call_id")
        if item_type in OUTPUT_TYPES:
            item_sv = _extract_output_state_version(item.get("output"))
            if item_sv is not None:
                if first_sv is None:
                    first_sv = item_sv
                running_sv = item_sv if running_sv is None else max(running_sv, item_sv)
            batch_indices.append(index)
        else:
            for out_idx in batch_indices:
                output_exec_sv[out_idx] = running_sv
            batch_indices.clear()
            if item_type in CALL_TYPES and isinstance(call_id, str) and call_id:
                call_names[call_id] = str(item.get("name") or "tool").split("__")[-1]
    for out_idx in batch_indices:
        output_exec_sv[out_idx] = running_sv

    latest_sv = running_sv
    if latest_sv is None:
        return request, 0

    def _is_stale(exec_sv: int | None) -> bool:
        if exec_sv is not None:
            return exec_sv < latest_sv
        return first_sv is not None and latest_sv > first_sv

    stale_indices: set[int] = set()
    for index, item in enumerate(raw_items):
        if not isinstance(item, dict) or item.get("type") not in OUTPUT_TYPES:
            continue
        short_name = call_names.get(item.get("call_id") or "", "")
        if short_name in ephemeral_set and count_output_images(item.get("output")) > 0:
            if _is_stale(output_exec_sv.get(index)):
                stale_indices.add(index)

    if not stale_indices:
        return request, 0

    items = list(raw_items)
    stripped_past = 0
    for index in sorted(stale_indices):
        item = items[index]
        call_id = item.get("call_id")
        short_name = call_names.get(call_id or "", "")
        new_output, extracted = _extract_ephemeral_images(
            item.get("output"),
            tool_name=short_name,
            call_id=call_id,
        )
        items[index] = {**item, "output": new_output}
        stripped_past += len(extracted)

    return request.with_items(items), stripped_past


def _attach_ephemeral_tail_to_last_tool(
    request: ContextRequest,
    *,
    labels: list[str],
    images: list[dict[str, Any]],
) -> tuple[ContextRequest, int]:
    """Append current-turn ephemeral probe images to the end of the last tool output (CoW)."""
    if not images or not request.items:
        return request, 0
    tail_item = request.items[-1]
    if not isinstance(tail_item, dict) or tail_item.get("type") not in OUTPUT_TYPES:
        return request, 0

    base_blocks = normalize_output_blocks(tail_item.get("output"))
    notice = {
        "type": "input_text",
        "text": (
            "[Ephemeral visual preview for "
            + ", ".join(labels)
            + " — shown this turn only; record any needed pixel/3D readings now.]"
        ),
    }
    items = list(request.items)
    items[-1] = {**tail_item, "output": [*base_blocks, *images, notice]}
    return request.with_items(items), len(images)


def _extract_ephemeral_images(
    value: Any,
    *,
    tool_name: str,
    call_id: Any,
) -> tuple[Any, list[dict[str, Any]]]:
    image_index = 0
    extracted: list[dict[str, Any]] = []

    def placeholder() -> dict[str, str]:
        nonlocal image_index
        image_index += 1
        return {
            "type": "input_text",
            "text": (
                f"[ephemeral probe image omitted: tool={tool_name}, call_id={call_id}, "
                f"image={image_index}]"
            ),
        }

    if isinstance(value, dict) and value.get("type") in ALL_IMAGE_TYPES:
        extracted.append(value)
        return [placeholder()], extracted
    if not isinstance(value, list):
        return value, extracted

    output: list[Any] = []
    for block in value:
        if isinstance(block, dict) and block.get("type") in ALL_IMAGE_TYPES:
            extracted.append(block)
            output.append(placeholder())
        else:
            output.append(block)
    return normalize_output_blocks(output), extracted


def _evict_old_reasoning(
    request: ContextRequest,
    item_ids: tuple[str, ...],
    *,
    keep_n: int,
    batch_size: int,
) -> tuple[ContextRequest, tuple[str, ...], tuple[str, ...]]:
    """Drop oldest Responses-API reasoning items in deterministic batches via shared helper."""
    kept_items, kept_ids, dropped_ids = evict_reasoning_items(
        request.items,
        item_ids,
        keep_n=keep_n,
        batch_size=batch_size,
    )
    if not dropped_ids:
        return request, item_ids, ()
    return request.with_items(kept_items), kept_ids, dropped_ids


def _evict_old_images(
    request: ContextRequest,
    *,
    keep_n: int,
    batch_size: int,
) -> tuple[ContextRequest, int]:
    image_count = sum(
        count_output_images(item.get("output"))
        for item in request.items
        if isinstance(item, dict) and item.get("type") in OUTPUT_TYPES
    )

    evict_count = max(0, image_count - keep_n) // batch_size * batch_size
    if evict_count == 0:
        return request, 0

    items = list(request.items)
    call_names = {
        item.get("call_id"): str(item.get("name") or "tool").split("__")[-1]
        for item in items
        if isinstance(item, dict)
        and item.get("type") in CALL_TYPES
        and isinstance(item.get("call_id"), str)
    }
    remaining = evict_count
    for index, item in enumerate(items):
        if remaining == 0:
            break
        if not isinstance(item, dict) or item.get("type") not in OUTPUT_TYPES:
            continue
        call_id = item.get("call_id")
        tool_name = call_names.get(call_id, "tool")
        output, replaced = _replace_images(
            item.get("output"),
            limit=remaining,
            tool_name=tool_name,
            call_id=call_id,
        )
        if replaced > 0:
            items[index] = {**item, "output": output}
            remaining -= replaced

    return request.with_items(items), evict_count - remaining


def _replace_images(
    value: Any,
    *,
    limit: int,
    tool_name: str,
    call_id: Any,
) -> tuple[Any, int]:
    if limit == 0:
        return value, 0

    image_index = 0

    def placeholder() -> dict[str, str]:
        nonlocal image_index
        image_index += 1
        return {
            "type": "input_text",
            "text": (
                f"[image omitted: tool={tool_name}, call_id={call_id}, "
                f"image={image_index}]"
            ),
        }

    if isinstance(value, dict) and value.get("type") in ALL_IMAGE_TYPES:
        return placeholder(), 1
    if not isinstance(value, list):
        return value, 0

    replaced = 0
    output: list[Any] = []
    for block in value:
        if (
            replaced < limit
            and isinstance(block, dict)
            and block.get("type") in ALL_IMAGE_TYPES
        ):
            output.append(placeholder())
            replaced += 1
        else:
            output.append(block)
    return output, replaced


def _build_blocks(
    items: tuple[Any, ...],
    *,
    item_ids: tuple[str, ...] | None = None,
    tool_metadata: Mapping[str, ToolMetadata] | None = None,
) -> list[ContextBlock]:
    resolved_ids = (
        item_ids
        if item_ids is not None
        else tuple(f"item_{index:04d}" for index, _ in enumerate(items))
    )
    if len(resolved_ids) != len(items):
        raise ValueError("item_ids length must match items length")

    blocks: list[ContextBlock] = []
    current: list[tuple[str, Any]] = []
    pending_calls: set[str] = set()
    saw_output = False

    def flush() -> None:
        nonlocal current, pending_calls, saw_output
        if not current:
            return
        values = tuple(value for _, value in current)
        blocks.append(
            ContextBlock(
                item_ids=tuple(item_id for item_id, _ in current),
                items=values,
                kind=_block_kind(values),
                pinned=bool(pending_calls),
                observation=_is_observation(values, tool_metadata=tool_metadata),
            )
        )
        current = []
        pending_calls = set()
        saw_output = False

    for item_id, item in zip(resolved_ids, items, strict=True):
        item_type = item_effective_type(item) if isinstance(item, dict) else None
        role = item.get("role") if isinstance(item, dict) else None

        if item_type == "additional_tools" or (
            item_type == "message" and role in {"system", "developer", "user"}
        ):
            flush()
            blocks.append(
                ContextBlock(
                    item_ids=(item_id,),
                    items=(item,),
                    kind="metadata" if item_type == "additional_tools" else str(role),
                    pinned=item_type == "additional_tools"
                    or role in {"system", "developer"},
                    observation=False,
                )
            )
            continue

        if item_type in CALL_TYPES:
            if current and saw_output and not pending_calls:
                flush()
            current.append((item_id, item))
            call_id = item.get("call_id")
            if isinstance(call_id, str) and call_id:
                pending_calls.add(call_id)
            continue

        if item_type in OUTPUT_TYPES:
            call_id = item.get("call_id")
            if not isinstance(call_id, str) or call_id not in pending_calls:
                raise ValueError(f"tool output has no matching call: {call_id!r}")
            current.append((item_id, item))
            pending_calls.remove(call_id)
            saw_output = True
            continue

        if current and saw_output and not pending_calls:
            flush()
        current.append((item_id, item))

    flush()
    return blocks


def _protected_blocks(blocks: list[ContextBlock], budget: ContextBudget) -> set[int]:
    protected = {index for index, block in enumerate(blocks) if block.pinned}

    user_blocks = [index for index, block in enumerate(blocks) if block.kind == "user"]
    if user_blocks:
        protected.add(user_blocks[0])
        protected.add(user_blocks[-1])

    history = [
        index
        for index, block in enumerate(blocks)
        if block.kind not in {"metadata", "system", "developer", "user"}
    ]
    protected.update(history[-budget.keep_recent_blocks :] if budget.keep_recent_blocks else ())

    observations = [index for index, block in enumerate(blocks) if block.observation]
    protected.update(
        observations[-budget.keep_observation_blocks :]
        if budget.keep_observation_blocks
        else ()
    )
    return protected


def _request_with_blocks(
    request: ContextRequest,
    blocks: list[ContextBlock],
    kept: set[int],
) -> ContextRequest:
    items = [
        item
        for index, block in enumerate(blocks)
        if index in kept
        for item in block.items
    ]
    return request.with_items(items)


def _block_kind(items: tuple[Any, ...]) -> str:
    if any(
        isinstance(item, dict) and item.get("type") in CALL_TYPES for item in items
    ):
        return "tool_turn"
    return "assistant_turn"


def _is_observation(
    items: tuple[Any, ...],
    *,
    tool_metadata: Mapping[str, ToolMetadata] | None = None,
) -> bool:
    for item in items:
        if not isinstance(item, dict):
            continue
        if tool_metadata:
            name = str(item.get("name") or "").split("__")[-1]
            meta = tool_metadata.get(name)
            if meta is not None and meta.has_tag(TOOL_TAG_OBSERVATION):
                return True
        if item_contains_image(item):
            return True
    return False
