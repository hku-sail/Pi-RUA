"""In-place native history pruning and checkpoint generation for memory handoffs."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pi_rua.runtime.context.history import MemoryInputValidationError
from pi_rua.runtime.context.responses_items import (
    ALL_IMAGE_TYPES,
    CALL_TYPES,
    OUTPUT_TYPES,
    History,
    ImageHashCache,
    count_output_images,
    extract_tool_output_json,
    image_hash,
    item_effective_type,
    normalize_output_blocks,
    text_part,
)

_EID_ROUND_RE = re.compile(r"^r(\d+)\.\d+$")
_CONTROL_ROLES = frozenset({"user", "developer", "system"})


@dataclass(frozen=True)
class NativePruneResult:
    pruned_items: list[dict[str, Any]]
    checkpoint_message: dict[str, Any]
    kept_indices: tuple[int, ...]
    dropped_indices: tuple[int, ...]
    pruned_head_len: int
    head_images_retained: int
    keyframe_images_retained: int
    images_omitted: int


def _format_snapshot_tag(snap: Any) -> str:
    if isinstance(snap, int) and not isinstance(snap, bool):
        return f" s{snap}"
    if isinstance(snap, str) and snap.strip():
        return f" {snap.strip()}"
    return ""


def _label_round(eid: str) -> int | None:
    match = _EID_ROUND_RE.match(eid)
    return int(match.group(1)) if match else None


def _plural(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def _round_span(start: int, end: int) -> str:
    return f"round {start}" if start == end else f"rounds {start}..{end}"


def build_checkpoint_message(
    *,
    cutoff: int,
    epoch: int | None,
    head_rounds: int,
    head_images: int,
    kept_keyframes: int,
    omitted_images: int,
) -> dict[str, Any]:
    """Build a deterministic pure-text user checkpoint message after pruned rounds."""
    epoch_tag = f" (epoch {epoch})" if epoch is not None else ""
    full_span = _round_span(1, cutoff)
    kept_desc = f"{_plural(kept_keyframes, 'keyframe image', 'keyframe images')} retained in-place"
    omitted_desc = f"{_plural(omitted_images, 'older image', 'older images')} omitted"
    all_prefix = "all " if head_images > 1 else ""

    if head_rounds > 0 and head_rounds < cutoff:
        head_span = _round_span(1, head_rounds)
        tail_span = _round_span(head_rounds + 1, cutoff)
        head_desc = f"{head_span} with {all_prefix}{_plural(head_images, 'original image', 'original images')}"
        details = f"{head_desc}; {tail_span} with {kept_desc} and {omitted_desc}; earlier thinking cleared"
    elif head_rounds > 0:
        head_desc = f"{full_span} with {all_prefix}{_plural(head_images, 'original image', 'original images')}"
        details = f"{head_desc}; earlier thinking cleared"
    else:
        details = f"{kept_desc} and {omitted_desc}; earlier thinking cleared"

    msg = (
        f"[Context checkpoint through round {cutoff}{epoch_tag}: "
        f"{full_span} preserved as native tool history ({details}). "
        f"Recent rounds continue below.]"
    )
    return {"type": "message", "role": "user", "content": [text_part(msg)]}


def _prune_output_images(
    output: Any,
    *,
    eid: str,
    remaining_tail_keys: Counter[tuple[str, str, str]],
    image_hash_cache: ImageHashCache | None,
) -> tuple[Any, bool, int, int]:
    """Prune non-keyframe images from one tool output using structural CoW."""
    raw_parts = output if isinstance(output, list) else ([] if output is None else [output])
    if not any(isinstance(p, dict) and p.get("type") in ALL_IMAGE_TYPES for p in raw_parts):
        return output, False, 0, 0

    parts: list[dict[str, Any]] = [
        p if isinstance(p, dict) else text_part(str(p)) for p in raw_parts
    ]
    texts = [p["text"] for p in parts if isinstance(p.get("text"), str)]
    result, _ = extract_tool_output_json(texts)
    raw_cams = result.get("image_cameras")
    if isinstance(raw_cams, (list, tuple)):
        cams = list(raw_cams)
    elif isinstance(result.get("image_sizes_wh"), dict):
        cams = list(result["image_sizes_wh"].keys())
    else:
        cams = []
    snap_tag = _format_snapshot_tag(result.get("snapshot_id"))

    new_parts: list[dict[str, Any]] = []
    img_idx = 0
    retained = 0
    omitted = 0
    did_omit = False
    for part in parts:
        part_type = part.get("type")
        if part_type == "input_image":
            cam = str(cams[img_idx]) if img_idx < len(cams) else str(img_idx)
            key = (eid, cam, image_hash(part, cache=image_hash_cache))
            img_idx += 1
            if remaining_tail_keys.get(key, 0) > 0:
                new_parts.append(part)
                remaining_tail_keys[key] -= 1
                if remaining_tail_keys[key] == 0:
                    del remaining_tail_keys[key]
                retained += 1
            else:
                new_parts.append(text_part(f"[image omitted: {eid}{snap_tag} {cam}]"))
                omitted += 1
                did_omit = True
        elif part_type in ALL_IMAGE_TYPES:
            new_parts.append(text_part(f"[image omitted: {eid}{snap_tag} {part_type}]"))
            omitted += 1
            did_omit = True
        else:
            new_parts.append(part)

    if did_omit:
        return normalize_output_blocks(new_parts), True, retained, omitted
    return output, False, retained, omitted


def _build_remaining_tail_keys(
    kept_labels: Sequence[dict[str, Any]],
    head_rounds: int,
) -> Counter[tuple[str, str, str]]:
    remaining: Counter[tuple[str, str, str]] = Counter()
    for lbl in kept_labels:
        eid = str(lbl["id"])
        lbl_round = _label_round(eid)
        if lbl_round is not None and lbl_round <= head_rounds:
            continue
        remaining[(eid, str(lbl["camera"]), str(lbl["sha256"]))] += 1
    return remaining


def _prune_item_in_round(
    item: Any,
    *,
    round_num: int,
    head_rounds: int,
    out_seq: int,
    in_evicted_turn: bool,
    remaining_tail_keys: Counter[tuple[str, str, str]],
    image_hash_cache: ImageHashCache | None,
) -> tuple[Any, int, bool, int, int, int]:
    """Process one non-reasoning item with structural CoW (zero deepcopy)."""
    if not isinstance(item, dict):
        return item, out_seq, in_evicted_turn, 0, 0, 0

    eff_type = item_effective_type(item)
    role = item.get("role")
    out_item = item
    next_evicted = in_evicted_turn

    if (
        eff_type in OUTPUT_TYPES
        or eff_type == "additional_tools"
        or (eff_type == "message" and role in _CONTROL_ROLES)
    ):
        next_evicted = False
    elif in_evicted_turn and (
        eff_type in CALL_TYPES or (eff_type == "message" and role == "assistant")
    ):
        if "id" in item:
            out_item = {k: v for k, v in item.items() if k != "id"}

    head_imgs = 0
    kf_imgs = 0
    omitted_imgs = 0
    if eff_type in OUTPUT_TYPES:
        out_seq += 1
        output = out_item.get("output")
        if round_num <= head_rounds:
            head_imgs = count_output_images(output)
        else:
            new_output, did_omit, kf_imgs, omitted_imgs = _prune_output_images(
                output,
                eid=f"r{round_num}.{out_seq}",
                remaining_tail_keys=remaining_tail_keys,
                image_hash_cache=image_hash_cache,
            )
            if did_omit:
                out_item = dict(out_item) if out_item is item else out_item
                out_item["output"] = new_output

    return out_item, out_seq, next_evicted, head_imgs, kf_imgs, omitted_imgs


def prune_native_prefix(
    items: Sequence[Any],
    history: History,
    *,
    cutoff: int,
    head_rounds: int,
    kept_labels: Sequence[dict[str, Any]],
    epoch: int | None = None,
    image_hash_cache: ImageHashCache | None = None,
) -> NativePruneResult:
    """Prune rounds ``1..cutoff`` in-place while preserving native tool turns.

    Strips all ``reasoning`` items in ``1..cutoff`` (popping paired server-issued
    ``id`` fields on immediately following assistant messages and tool calls),
    keeps all original images in pinned head rounds ``1..head_rounds``, and in
    ``head_rounds+1..cutoff`` keeps only selected keyframe images in-place while
    replacing non-keyframe images with compact text placeholders. Uses Structural
    Copy-on-Write so retained base64 image payloads are never deep-copied.
    """
    if cutoff < 1 or cutoff > len(history.ends):
        raise MemoryInputValidationError(
            f"Invalid cutoff={cutoff} for history with {len(history.ends)} rounds"
        )
    if head_rounds < 0 or head_rounds > cutoff:
        raise MemoryInputValidationError(
            f"Invalid head_rounds={head_rounds} for cutoff={cutoff}"
        )

    remaining_tail_keys = _build_remaining_tail_keys(kept_labels, head_rounds)
    starts = (history.start, *history.ends)
    pruned_items: list[dict[str, Any]] = []
    kept_indices: list[int] = []
    dropped_indices: list[int] = []
    pruned_head_len = 0
    head_images_retained = 0
    keyframe_images_retained = 0
    images_omitted = 0
    in_evicted_turn = False

    for r in range(1, cutoff + 1):
        out_seq = 0
        for orig_idx in range(starts[r - 1], history.ends[r - 1]):
            item = items[orig_idx]
            if isinstance(item, dict) and item.get("type") == "reasoning":
                dropped_indices.append(orig_idx)
                in_evicted_turn = True
                continue
            kept_indices.append(orig_idx)
            out_item, out_seq, in_evicted_turn, h_img, kf_img, om_img = _prune_item_in_round(
                item,
                round_num=r,
                head_rounds=head_rounds,
                out_seq=out_seq,
                in_evicted_turn=in_evicted_turn,
                remaining_tail_keys=remaining_tail_keys,
                image_hash_cache=image_hash_cache,
            )
            head_images_retained += h_img
            keyframe_images_retained += kf_img
            images_omitted += om_img
            pruned_items.append(out_item)
        if r == head_rounds:
            pruned_head_len = len(pruned_items)

    if remaining_tail_keys:
        raise MemoryInputValidationError(
            f"Unmatched keyframe labels during native_pruning: {sorted(remaining_tail_keys)}"
        )

    checkpoint_message = build_checkpoint_message(
        cutoff=cutoff,
        epoch=epoch,
        head_rounds=head_rounds,
        head_images=head_images_retained,
        kept_keyframes=keyframe_images_retained,
        omitted_images=images_omitted,
    )
    return NativePruneResult(
        pruned_items=pruned_items,
        checkpoint_message=checkpoint_message,
        kept_indices=tuple(kept_indices),
        dropped_indices=tuple(dropped_indices),
        pruned_head_len=pruned_head_len,
        head_images_retained=head_images_retained,
        keyframe_images_retained=keyframe_images_retained,
        images_omitted=images_omitted,
    )
