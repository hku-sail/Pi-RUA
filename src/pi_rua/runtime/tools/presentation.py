"""Domain-agnostic pure numeric rounding and generic model-facing payload compaction.

Boundary rule:
- Strictly pure & stateless functions: no Session, no EventBus, no SDK, no disk I/O.
- Zero domain tool names or embodied field knowledge (those live in pi_rua.embodied.presentation).
- Never mutates input dicts or lists.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

from pi_rua.core.tool_contracts import CompactContext, CompactFn


def round_compact(value, decimals: int):
    """Round floats to ``decimals`` places, emitting integer-valued results as int."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return value
        rounded = round(value, decimals)
        if rounded == 0:
            return 0
        if decimals <= 0 or rounded.is_integer():
            return int(rounded)
        return rounded
    if isinstance(value, dict):
        return {key: round_compact(item, decimals) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(round_compact(item, decimals) for item in value)
    return value


def round_physical(value):
    """Copy physical values with at most five decimal places and positive zero."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return round(value, 5) or 0.0
    if isinstance(value, dict):
        return {key: round_physical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(round_physical(item) for item in value)
    return value


def is_empty_container(value: Any) -> bool:
    return isinstance(value, (dict, list, tuple)) and len(value) == 0


def compact_tool_payload(
    payload: dict[str, Any],
    *,
    compact_fn: CompactFn | None = None,
    omit_image_path: bool = False,
    dedup_static_fields: bool = False,
) -> dict[str, Any]:
    """Apply domain-agnostic compaction plus an optional tool-owned compact_fn."""
    out = deepcopy(payload)
    state_version = out.get("state_version")
    raw_state_version = (
        out["state"].get("state_version")
        if isinstance(out.get("state"), dict)
        else None
    )
    is_device_state = isinstance(out.get("state"), dict) and out["state"].get("kind") == "devices"
    effective_state_version = state_version if state_version is not None else raw_state_version

    if "captured_at" in out and out["captured_at"] is not None:
        if dedup_static_fields and not is_device_state:
            out.pop("captured_at", None)
        else:
            out["captured_at"] = round_compact(out["captured_at"], 0)

    if compact_fn is not None:
        ctx = CompactContext(
            omit_image_path=omit_image_path,
            state_version=state_version if isinstance(state_version, int) and not isinstance(state_version, bool) else None,
            dedup_static_fields=bool(dedup_static_fields),
        )
        out = compact_fn(out, ctx)

    # Deduplicate redundant metadata keys when identical to primary keys.
    if effective_state_version is not None and out.get("image_state_version") == effective_state_version:
        out.pop("image_state_version", None)
    if (
        isinstance(out.get("cameras"), list)
        and isinstance(out.get("image_cameras"), list)
        and out["cameras"] == out["image_cameras"]
    ):
        out.pop("cameras", None)

    return out


def receipt_summary(fields: Any, *, data: dict, images: tuple[Path, ...], call_id: str) -> str:
    """Format existing feedback only; never query, execute, print or infer success.

    Keep reported false/zero/null values and stopping evidence. Tool-specific
    payloads are listed by key, not replaced by a fabricated Direct result.
    """
    result = fields.model_dump(exclude_unset=True)
    result["call_id"] = call_id
    result["images"] = [str(path) for path in images]
    if "image_cameras" in data:
        result["image_cameras"] = data["image_cameras"]
    if "image_sizes_wh" in data:
        result["image_sizes_wh"] = data["image_sizes_wh"]
    remaining = sorted(
        data.keys() - type(fields).model_fields.keys() - {"image_cameras", "image_sizes_wh"}
    )
    if remaining:
        result["data_fields"] = remaining
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
