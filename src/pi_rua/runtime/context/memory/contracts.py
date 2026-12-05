"""Layer 1 memory domain-inversion contracts, generic adapter, and adapter registry.

Defines :class:`MemoryDomainAdapter` so Layer 1 (:mod:`pi_rua.runtime.context`) stays
100% domain-agnostic while Layer 2 domain packages (such as manipulation) supply
domain-specific round extraction, liveness inspection, keyframe selection, and
structured handoff rendering via Layer 4 dependency injection.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, runtime_checkable

from pi_rua.core.tool_contracts import (
    TOOL_TAG_COMPLETION,
    TOOL_TAG_INITIAL_SCENE,
    TOOL_TAG_LOCALIZATION,
    TOOL_TAG_PHYSICAL,
    ToolMetadata,
)
from pi_rua.runtime.context.memory.evidence import (
    clean_assistant_note,
    compact,
    compact_error_text,
    is_plain_text_error,
    public_assistant_text,
)
from pi_rua.runtime.context.responses_items import (
    CALL_TYPES,
    OUTPUT_TYPES,
    extract_tool_output_json,
    image_hash,
    is_continuation_nudge,
    text_from,
    text_part,
)


def _non_bool_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


@dataclass(frozen=True)
class KeyframeCandidate:
    """Single candidate observation frame keyed deterministically by ``(round_index, frame_seq)``."""

    round_index: int
    frame_seq: int
    call_seq: int | None
    tool_name: str
    camera: str | None
    image_hash: str
    image_block: Mapping[str, Any]
    label: Mapping[str, Any] = field(default_factory=dict)
    state_version: int | None = None
    step_index: int | None = None
    boundary_kind: str | None = None
    slot: str = ""
    trigger_eid: str | None = None
    domain_tags: frozenset[str] = frozenset()
    domain_meta: Mapping[str, Any] = field(default_factory=dict)

    @property
    def frame_key(self) -> tuple[int, int]:
        return (self.round_index, self.frame_seq)

    @property
    def dedup_key(self) -> tuple[Any, Any, Any]:
        return (
            self.label.get("snapshot"),
            self.label.get("camera"),
            self.label.get("sha256") or self.image_hash,
        )


@dataclass(frozen=True)
class ToolCallRecord:
    """Structured tool-call record keyed deterministically by ``(round_index, call_seq)``."""

    round_index: int
    call_seq: int
    eid: str
    call_id: str
    tool_name: str
    arguments: Any
    output_payload: Mapping[str, Any] | None
    call_ok: bool
    error: str | None = None
    state_version: int | None = None
    step_index: int | None = None
    tags: frozenset[str] = frozenset()
    domain_payload: Mapping[str, Any] = field(default_factory=dict)

    @property
    def record_key(self) -> tuple[int, int]:
        return (self.round_index, self.call_seq)


@dataclass(frozen=True)
class RoundEvidence:
    """Incremental extraction output for one completed interaction round."""

    round_index: int
    round_digest: str
    records: tuple[ToolCallRecord, ...]
    keyframes: tuple[KeyframeCandidate, ...]
    assistant_notes: tuple[str, ...]
    visible_parts: tuple[dict[str, Any], ...]
    facts: Mapping[str, Any]
    boundary_kinds: frozenset[str] = frozenset()
    boundary_kind: str | None = None
    has_physical_action: bool = False
    has_initial_scene: bool = False
    refresh: bool = False
    is_continuation_nudge_only: bool = False

    @property
    def assistant_note(self) -> str | None:
        return self.assistant_notes[0] if self.assistant_notes else None


@dataclass(frozen=True)
class EpisodeLiveness:
    """Episode termination and remaining step-budget inspection result."""

    phase: Literal["active", "env_ended", "finalized"] = "active"
    is_terminal: bool = False
    terminal_reason: str | None = None
    remaining_steps: int | None = None
    total_steps: int | None = None
    steps_taken: int | None = None
    should_skip_handoff: bool = False


@dataclass(frozen=True)
class RenderSegment:
    """Single text or frame segment for interleaved timeline handoff rendering."""

    kind: Literal["text", "frame"]
    text: str | None = None
    frame: KeyframeCandidate | None = None
    frame_index: int | None = None
    slot: str | None = None
    caption: str | None = None

    def to_checkpoint_dict(self) -> dict[str, Any]:
        if self.kind == "text":
            return {"kind": "text", "text": self.text or ""}
        label = dict(self.frame.label) if self.frame is not None else {}
        return {
            "kind": "frame",
            "frame_index": self.frame_index,
            "label": label,
            "slot": self.slot or (self.frame.slot if self.frame is not None else ""),
            "caption": self.caption or "",
        }


@dataclass(frozen=True)
class MemoryRenderContext:
    """Read-only context passed to :meth:`MemoryDomainAdapter.render_structured_facts`."""

    prefix_rounds: tuple[RoundEvidence, ...]
    selected_keyframes: tuple[KeyframeCandidate, ...] = ()
    card_layout: Literal["text_then_frames", "interleaved_timeline"] = "text_then_frames"
    skip_note_rounds: frozenset[int] = frozenset()
    max_chars: int | None = None
    tool_metadata: Mapping[str, ToolMetadata] = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryRenderResult:
    """Rendered structured memory handoff card."""

    plain_text: str
    cited_evidence_ids: tuple[str, ...]
    segments: tuple[RenderSegment, ...] = ()


@dataclass(frozen=True)
class AuxiliaryPromptTemplates:
    """Domain prompt templates for auxiliary notes/summary writers and handoff headers."""

    actor_role: str = "an autonomous agent"
    handoff_header_prefix: str = "Historical memory"
    notes_prompt: str = (
        "Update the running task notes using the previous notes and only the new observations. "
        "Keep relevant progress, failed attempts, corrections and open questions. "
        "Retain the original evidence ids for still-relevant older observations."
    )
    summary_prompt: str = (
        "Review the expired multimodal history. Summarize subgoals completed, attempted actions, "
        "observed outcomes, last known state, hypotheses and open questions. Use the images."
    )


@runtime_checkable
class MemoryDomainAdapter(Protocol):
    """Layer 1↔2 dependency-inversion protocol for domain-specific memory policies."""

    name: str
    boundary_priority: tuple[str, ...]
    auxiliary_prompts: AuxiliaryPromptTemplates

    def extract_round(
        self,
        round_index: int,
        round_digest: str,
        round_items: Sequence[Mapping[str, Any]],
        *,
        tool_metadata: Mapping[str, ToolMetadata],
        image_hash_fn: Callable[[Mapping[str, Any]], str],
    ) -> RoundEvidence: ...

    def resolve_head_round_count(
        self,
        rounds: Sequence[RoundEvidence],
        *,
        requested_head_rounds: int,
        pin_head_until_tool: str | None = None,
        pin_head_max_tokens: int = 0,
        prefix_token_counts: Sequence[int] | None = None,
        tool_metadata: Mapping[str, ToolMetadata] = ...,
    ) -> int: ...

    def inspect_liveness(
        self,
        rounds: Sequence[RoundEvidence],
        *,
        raw_items: Sequence[Any] = (),
        segment_start: int = 0,
        tool_metadata: Mapping[str, ToolMetadata] = ...,
    ) -> EpisodeLiveness: ...

    def select_keyframes(
        self,
        prefix_rounds: Sequence[RoundEvidence],
        *,
        max_keyframes: int | None = 6,
        preserve_initial_frame: bool = True,
        max_milestone_keyframes: int = 0,
        skip_rounds: frozenset[int] = frozenset(),
        pinned_frame_keys: Collection[tuple[Any, Any, Any]] = (),
        legacy: bool = False,
        chronological: bool = False,
    ) -> tuple[KeyframeCandidate, ...]: ...

    def render_structured_facts(
        self,
        ctx: MemoryRenderContext,
    ) -> MemoryRenderResult: ...


def _parse_call_arguments(raw_args: Any) -> Any:
    if isinstance(raw_args, str):
        try:
            return json.loads(raw_args)
        except ValueError:
            return raw_args
    return raw_args


def _extract_generic_step_budget(payload: Mapping[str, Any]) -> tuple[int | None, int | None, int | None]:
    raw_state = payload.get("state")
    state: Mapping[str, Any] = raw_state if isinstance(raw_state, Mapping) else {}
    raw_status = payload.get("status")
    status: Mapping[str, Any] = raw_status if isinstance(raw_status, Mapping) else {}
    rem: int | None = None
    for container in (payload, state, status):
        for key in ("remaining_subtask_steps", "remaining_steps"):
            cand = _non_bool_int(container.get(key))
            if cand is not None:
                rem = cand
                break
        if rem is not None:
            break
    steps = _non_bool_int(payload.get("step"))
    if steps is None:
        steps = _non_bool_int(state.get("steps"))
    if steps is None:
        steps = _non_bool_int(state.get("step"))
    total: int | None = None
    for container in (payload, state, status):
        for key in ("max_subtask_steps", "total_steps", "max_steps"):
            cand = _non_bool_int(container.get(key))
            if cand is not None:
                total = cand
                break
        if total is not None:
            break
    if total is None and rem is not None and rem >= 0 and steps is not None and steps >= 0:
        total = steps + rem
    return rem, total, steps


def _generic_frame_caption(frame: KeyframeCandidate) -> str:
    lbl = frame.label
    eid = lbl.get("id") or f"r{frame.round_index}"
    role = frame.slot or "frame"
    fields = [f"Frame {eid}", f"role={role}"]
    if lbl.get("snapshot"):
        fields.append(str(lbl["snapshot"]))
    if lbl.get("step") is not None:
        fields.append(f"step={lbl['step']}")
    if lbl.get("camera"):
        fields.append(str(lbl["camera"]))
    return f"  [{' | '.join(fields)}]"


class GenericMemoryDomainAdapter:
    """Domain-agnostic Layer 1 default implementation of :class:`MemoryDomainAdapter`."""

    name: str = "generic"
    boundary_priority: tuple[str, ...] = (
        TOOL_TAG_COMPLETION,
        TOOL_TAG_INITIAL_SCENE,
        TOOL_TAG_PHYSICAL,
    )
    auxiliary_prompts: AuxiliaryPromptTemplates = AuxiliaryPromptTemplates()

    def extract_round(
        self,
        round_index: int,
        round_digest: str,
        round_items: Sequence[Mapping[str, Any]],
        *,
        tool_metadata: Mapping[str, ToolMetadata],
        image_hash_fn: Callable[[Mapping[str, Any]], str] = image_hash,
    ) -> RoundEvidence:
        calls: dict[str, Mapping[str, Any]] = {}
        facts: dict[str, Any] = {}
        visible: list[dict[str, Any]] = []
        records: list[ToolCallRecord] = []
        keyframes: list[KeyframeCandidate] = []
        assistant_texts: list[str] = []
        boundary_kinds: set[str] = set()
        has_physical = False
        has_initial_scene = False
        refresh = False
        frame_seq = 0

        for item in round_items:
            if is_continuation_nudge(item):
                assistant_texts.clear()
            if item.get("role") == "assistant" and item.get("type") != "reasoning":
                visible.append(text_part("Recorded actor message: " + text_from(item)))
                pub = public_assistant_text(item)
                if pub.strip():
                    assistant_texts.append(pub)
            item_type = item.get("type")
            if item_type in CALL_TYPES:
                calls[str(item["call_id"])] = item
                continue
            if item_type not in OUTPUT_TYPES:
                continue

            call_id = str(item["call_id"])
            call = calls[call_id]
            tool_name = str(call.get("name") or "").split("__")[-1]
            meta = tool_metadata.get(tool_name)
            tags = meta.tags if meta is not None else frozenset()
            raw_output = item.get("output")
            raw_parts = raw_output if isinstance(raw_output, list) else [raw_output]
            parts = [p if isinstance(p, dict) else text_part(str(p)) for p in raw_parts]
            texts = [p["text"] for p in parts if isinstance(p.get("text"), str)]
            result, unwrapped_text = extract_tool_output_json(texts)
            args = _parse_call_arguments(call.get("arguments", call.get("input")))

            call_seq = len(records)
            eid = f"r{round_index}.{call_seq + 1}"
            raw_state = result.get("state")
            state: Mapping[str, Any] = raw_state if isinstance(raw_state, Mapping) else {}
            sv = result.get("state_version") if "state_version" in result else state.get("state_version")
            step = _non_bool_int(result.get("step"))
            if step is None:
                step = _non_bool_int(state.get("steps"))

            row: dict[str, Any] = {"tool": tool_name, "args": args}
            for key in ("call_ok", "error", "snapshot_id", "remaining_steps"):
                if key in result:
                    row[key] = result[key]
            if sv is not None:
                row["state_version"] = sv
            if step is not None:
                row["step"] = step
            if not result:
                plain = unwrapped_text if unwrapped_text is not None else "\n".join(texts)
                row["output"] = plain
                exempt = "skill_read" in tags
                if is_plain_text_error(plain, exempt_from_body_scan=exempt):
                    row["call_ok"] = False
                    row["error"] = compact_error_text(plain)
            facts[eid] = row

            call_ok = row.get("call_ok", True) is not False and not row.get("error")
            error_str = str(row["error"]) if row.get("error") else None
            if not call_ok:
                refresh = True

            if TOOL_TAG_PHYSICAL in tags:
                has_physical = True
                if call_ok:
                    boundary_kinds.add(TOOL_TAG_PHYSICAL)
            if TOOL_TAG_INITIAL_SCENE in tags:
                has_initial_scene = True
                if call_ok:
                    boundary_kinds.add(TOOL_TAG_INITIAL_SCENE)
            if TOOL_TAG_COMPLETION in tags and call_ok:
                boundary_kinds.add(TOOL_TAG_COMPLETION)
                refresh = True

            images = [p for p in parts if p.get("type") == "input_image"]
            raw_cams = result.get("image_cameras")
            cams = list(raw_cams) if isinstance(raw_cams, (list, tuple)) else []
            visible.append(text_part(compact({eid: row})))
            visible.extend(text_part(t) for t in texts)
            for idx, part in enumerate(images):
                cam = str(cams[idx]) if idx < len(cams) else str(idx)
                sha = image_hash_fn(part)
                label = {
                    "id": eid,
                    "snapshot": row.get("snapshot_id"),
                    "step": row.get("step"),
                    "camera": cam,
                    "sha256": sha,
                }
                visible.extend((text_part(compact(label)), part))
                keyframes.append(
                    KeyframeCandidate(
                        round_index=round_index,
                        frame_seq=frame_seq,
                        call_seq=call_seq,
                        tool_name=tool_name,
                        camera=cam,
                        image_hash=sha,
                        image_block=part,
                        label=label,
                        state_version=_non_bool_int(sv),
                        step_index=step,
                        domain_tags=tags,
                    )
                )
                frame_seq += 1

            records.append(
                ToolCallRecord(
                    round_index=round_index,
                    call_seq=call_seq,
                    eid=eid,
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments=args,
                    output_payload=result or None,
                    call_ok=call_ok,
                    error=error_str,
                    state_version=_non_bool_int(sv),
                    step_index=step,
                    tags=tags,
                    domain_payload={"image_count": len(images)},
                )
            )

        primary_boundary = next((b for b in self.boundary_priority if b in boundary_kinds), None)
        cleaned = clean_assistant_note(assistant_texts)
        notes = (cleaned,) if cleaned else ()
        nudge_only = bool(round_items) and all(is_continuation_nudge(it) for it in round_items)
        return RoundEvidence(
            round_index=round_index,
            round_digest=round_digest,
            records=tuple(records),
            keyframes=tuple(keyframes),
            assistant_notes=notes,
            visible_parts=tuple(visible),
            facts=facts,
            boundary_kinds=frozenset(boundary_kinds),
            boundary_kind=primary_boundary,
            has_physical_action=has_physical,
            has_initial_scene=has_initial_scene,
            refresh=refresh,
            is_continuation_nudge_only=nudge_only,
        )

    def resolve_head_round_count(
        self,
        rounds: Sequence[RoundEvidence],
        *,
        requested_head_rounds: int,
        pin_head_until_tool: str | None = None,
        pin_head_max_tokens: int = 0,
        prefix_token_counts: Sequence[int] | None = None,
        tool_metadata: Mapping[str, ToolMetadata] = {},
    ) -> int:
        if (pin_head_until_tool is None and requested_head_rounds <= 0) or not rounds:
            return 0
        if pin_head_until_tool is None:
            target = min(len(rounds), requested_head_rounds)
            candidates = list(range(target, 0, -1))
        else:
            cap = requested_head_rounds if requested_head_rounds > 0 else 8
            scan_limit = min(len(rounds), cap)
            target_round = 0
            scene_img: list[int] = []
            scene_any: list[int] = []
            for idx in range(scan_limit):
                rnd = rounds[idx]
                if rnd.has_physical_action:
                    break
                rnum = rnd.round_index
                saw_scene_any = False
                saw_scene_img = False
                hit_target = False
                for rec in rnd.records:
                    if not rec.call_ok:
                        continue
                    has_img = int(rec.domain_payload.get("image_count", 0)) >= 1
                    if TOOL_TAG_INITIAL_SCENE in rec.tags:
                        saw_scene_any = True
                        if has_img:
                            saw_scene_img = True
                    if rec.tool_name == pin_head_until_tool and has_img:
                        hit_target = True
                if saw_scene_any:
                    scene_any.append(rnum)
                if saw_scene_img:
                    scene_img.append(rnum)
                if hit_target:
                    target_round = rnum
                    break
            candidates = []
            for cand in (
                ([target_round] if target_round > 0 else [])
                + list(reversed(scene_img))
                + list(reversed(scene_any))
            ):
                if cand > 0 and cand not in candidates:
                    candidates.append(cand)
        if not candidates:
            return 0
        if pin_head_max_tokens > 0 and prefix_token_counts is not None:
            for k in candidates:
                if 1 <= k <= len(prefix_token_counts) and prefix_token_counts[k - 1] <= pin_head_max_tokens:
                    return k
            return 0
        return candidates[0]

    @staticmethod
    def _extract_raw_output_texts(raw_out: Any) -> list[str]:
        if isinstance(raw_out, str):
            return [raw_out]
        if isinstance(raw_out, Mapping) and isinstance(raw_out.get("text"), str):
            return [raw_out["text"]]
        if isinstance(raw_out, list):
            return [
                p if isinstance(p, str) else p["text"]
                for p in raw_out
                if isinstance(p, str) or (isinstance(p, Mapping) and isinstance(p.get("text"), str))
            ]
        return []

    @staticmethod
    def _payload_is_env_ended(payload: Mapping[str, Any], rem: int | None) -> bool:
        state = payload.get("state")
        feedback = payload.get("feedback")
        return (
            payload.get("ended") is True
            or (isinstance(state, Mapping) and state.get("ended") is True)
            or (isinstance(feedback, Mapping) and feedback.get("stop_reason") == "native_end")
            or (rem is not None and rem <= 0)
        )

    def _inspect_liveness_from_raw(
        self,
        raw_items: Sequence[Any],
        segment_start: int,
        tool_metadata: Mapping[str, ToolMetadata],
    ) -> EpisodeLiveness:
        call_tools: dict[str, str] = {}
        for idx in range(segment_start, len(raw_items)):
            item = raw_items[idx]
            if isinstance(item, Mapping) and item.get("type") in CALL_TYPES:
                cid = item.get("call_id")
                name = str(item.get("name") or "").split("__")[-1]
                if isinstance(cid, str) and cid and name:
                    call_tools[cid] = name

        remaining: int | None = None
        total: int | None = None
        steps_taken: int | None = None
        env_ended = False
        env_done = False
        for idx in range(len(raw_items) - 1, segment_start - 1, -1):
            item = raw_items[idx]
            if not isinstance(item, Mapping) or item.get("type") not in OUTPUT_TYPES:
                continue
            if item.get("isError") is True or item.get("is_error") is True:
                continue
            cid = item.get("call_id")
            tname = call_tools.get(cid, "") if isinstance(cid, str) else ""
            payload, _ = extract_tool_output_json(self._extract_raw_output_texts(item.get("output")))
            if not payload or payload.get("call_ok", True) is not True or payload.get("error"):
                continue
            meta = tool_metadata.get(tname)
            is_completion = meta is not None and meta.has_tag(TOOL_TAG_COMPLETION)
            if is_completion and (payload.get("submitted") is True or payload.get("ended") is True):
                if remaining is None:
                    rem, tot, stp = _extract_generic_step_budget(payload)
                    if rem is not None:
                        remaining, total, steps_taken = rem, tot, stp
                return EpisodeLiveness(
                    phase="finalized",
                    is_terminal=True,
                    terminal_reason="completion_tool",
                    remaining_steps=remaining,
                    total_steps=total,
                    steps_taken=steps_taken,
                    should_skip_handoff=True,
                )
            if env_done:
                continue
            rem, tot, stp = _extract_generic_step_budget(payload)
            if is_completion and payload.get("ended") is False:
                if rem is not None:
                    remaining, total, steps_taken = rem, tot, stp
                    if rem <= 0:
                        env_ended = True
                env_done = True
                continue
            ended_flag = self._payload_is_env_ended(payload, rem)
            if rem is not None:
                remaining, total, steps_taken = rem, tot, stp
            if ended_flag:
                env_ended = True
            if rem is not None or ended_flag:
                env_done = True
        return EpisodeLiveness(
            phase="env_ended" if env_ended else "active",
            is_terminal=env_ended,
            terminal_reason="env_ended" if env_ended else None,
            remaining_steps=remaining,
            total_steps=total,
            steps_taken=steps_taken,
            should_skip_handoff=env_ended,
        )

    def inspect_liveness(
        self,
        rounds: Sequence[RoundEvidence],
        *,
        raw_items: Sequence[Any] = (),
        segment_start: int = 0,
        tool_metadata: Mapping[str, ToolMetadata] = {},
    ) -> EpisodeLiveness:
        if raw_items:
            return self._inspect_liveness_from_raw(raw_items, segment_start, tool_metadata)
        remaining: int | None = None
        total: int | None = None
        steps_taken: int | None = None
        env_ended = False
        env_done = False
        for rnd in reversed(rounds):
            for rec in reversed(rnd.records):
                if not rec.call_ok or not rec.output_payload:
                    continue
                payload = rec.output_payload
                meta = tool_metadata.get(rec.tool_name)
                is_completion = TOOL_TAG_COMPLETION in rec.tags or (
                    meta is not None and meta.has_tag(TOOL_TAG_COMPLETION)
                )
                if is_completion and (
                    payload.get("submitted") is True or payload.get("ended") is True
                ):
                    if remaining is None:
                        rem, tot, stp = _extract_generic_step_budget(payload)
                        if rem is not None:
                            remaining, total, steps_taken = rem, tot, stp
                    return EpisodeLiveness(
                        phase="finalized",
                        is_terminal=True,
                        terminal_reason="completion_tool",
                        remaining_steps=remaining,
                        total_steps=total,
                        steps_taken=steps_taken,
                        should_skip_handoff=True,
                    )
                if env_done:
                    continue
                rem, tot, stp = _extract_generic_step_budget(payload)
                if is_completion and payload.get("ended") is False:
                    if rem is not None:
                        remaining, total, steps_taken = rem, tot, stp
                        if rem <= 0:
                            env_ended = True
                    env_done = True
                    continue
                ended_flag = self._payload_is_env_ended(payload, rem)
                if rem is not None:
                    remaining, total, steps_taken = rem, tot, stp
                if ended_flag:
                    env_ended = True
                if rem is not None or ended_flag:
                    env_done = True
        return EpisodeLiveness(
            phase="env_ended" if env_ended else "active",
            is_terminal=env_ended,
            terminal_reason="env_ended" if env_ended else None,
            remaining_steps=remaining,
            total_steps=total,
            steps_taken=steps_taken,
            should_skip_handoff=env_ended,
        )

    def select_keyframes(
        self,
        prefix_rounds: Sequence[RoundEvidence],
        *,
        max_keyframes: int | None = 6,
        preserve_initial_frame: bool = True,
        max_milestone_keyframes: int = 0,
        skip_rounds: frozenset[int] = frozenset(),
        pinned_frame_keys: Collection[tuple[Any, Any, Any]] = (),
        legacy: bool = False,
        chronological: bool = False,
    ) -> tuple[KeyframeCandidate, ...]:
        del max_milestone_keyframes, legacy, chronological
        pinned_set = set(pinned_frame_keys)
        all_frames: list[KeyframeCandidate] = []
        seen_dedup: set[tuple[Any, Any, Any]] = set()
        for rnd in prefix_rounds:
            if rnd.round_index in skip_rounds:
                continue
            for kf in rnd.keyframes:
                dkey = kf.dedup_key
                if dkey in pinned_set or dkey in seen_dedup:
                    continue
                seen_dedup.add(dkey)
                all_frames.append(kf)

        if not all_frames:
            return ()
        if max_keyframes is None or len(all_frames) <= max_keyframes:
            return tuple(
                replace(kf, slot="initial" if i == 0 else ("cutoff" if i == len(all_frames) - 1 else "sample"))
                for i, kf in enumerate(all_frames)
            )
        if max_keyframes <= 0:
            return ()
        if max_keyframes == 1:
            return (replace(all_frames[-1], slot="cutoff"),)

        chosen_indices: list[int] = []
        if preserve_initial_frame:
            chosen_indices.append(0)
        chosen_indices.append(len(all_frames) - 1)
        remaining = max_keyframes - len(chosen_indices)
        if remaining > 0:
            middle_count = len(all_frames) - 2
            if middle_count > 0:
                step = middle_count / (remaining + 1)
                for k in range(1, remaining + 1):
                    idx = max(1, min(len(all_frames) - 2, round(k * step)))
                    if idx not in chosen_indices:
                        chosen_indices.append(idx)
        chosen_indices = sorted(set(chosen_indices))[:max_keyframes]
        result: list[KeyframeCandidate] = []
        for idx in chosen_indices:
            slot = "initial" if idx == 0 else ("cutoff" if idx == len(all_frames) - 1 else "sample")
            result.append(replace(all_frames[idx], slot=slot))
        result.sort(key=lambda f: f.frame_key)
        return tuple(result)

    def render_structured_facts(
        self,
        ctx: MemoryRenderContext,
    ) -> MemoryRenderResult:
        rounds = ctx.prefix_rounds
        cutoff_round = rounds[-1].round_index if rounds else 0
        cited: list[str] = []
        lines: list[str] = [f"[1. Session Summary (rounds 1..{cutoff_round})]"]
        total_calls = sum(len(r.records) for r in rounds)
        failed_calls = [rec for r in rounds for rec in r.records if not rec.call_ok]
        lines.append(
            f"- Rounds archived: {len(rounds)}; tool calls: {total_calls}; failures: {len(failed_calls)}"
        )

        lines.append("")
        lines.append("[2. Tool Execution Ledger]")
        all_recs = [rec for r in rounds for rec in r.records]
        if not all_recs:
            lines.append("- None recorded.")
        else:
            for rec in all_recs[-16:]:
                cited.append(rec.eid)
                status = "ok" if rec.call_ok else f"error={rec.error or 'failed'}"
                sv_part = f" (sv={rec.state_version})" if rec.state_version is not None else ""
                lines.append(f"- {rec.eid} {rec.tool_name} {status}{sv_part}")

        note_lines: list[str] = []
        for rnd in rounds:
            if rnd.round_index in ctx.skip_note_rounds:
                continue
            if rnd.assistant_note:
                note_lines.append(f"- r{rnd.round_index}: {rnd.assistant_note}")
        if note_lines:
            lines.append("")
            lines.append("[3. Archived Agent Notes]")
            lines.extend(note_lines[-8:])

        overview_text = "\n".join(lines)
        dedup_cited = tuple(dict.fromkeys(cited))

        if ctx.card_layout != "interleaved_timeline":
            return MemoryRenderResult(plain_text=overview_text, cited_evidence_ids=dedup_cited)

        segments: list[RenderSegment] = [RenderSegment(kind="text", text=overview_text)]
        for idx, frame in enumerate(ctx.selected_keyframes):
            eid = str(frame.label.get("id") or "")
            if eid and eid not in cited:
                cited.append(eid)
            segments.append(
                RenderSegment(
                    kind="frame",
                    frame=frame,
                    frame_index=idx,
                    slot=frame.slot or "frame",
                    caption=_generic_frame_caption(frame),
                )
            )
        plain_text = "\n".join(
            (seg.text or "") if seg.kind == "text" else (seg.caption or "")
            for seg in segments
        )
        return MemoryRenderResult(
            plain_text=plain_text,
            cited_evidence_ids=tuple(dict.fromkeys(cited)),
            segments=tuple(segments),
        )


_ADAPTER_LOCK = threading.Lock()
_DEFAULT_ADAPTER_NAME = "generic"
_ADAPTER_FACTORIES: dict[str, Callable[[], MemoryDomainAdapter]] = {
    "generic": GenericMemoryDomainAdapter,
}


def register_memory_domain_adapter(
    name: str,
    factory: Callable[[], MemoryDomainAdapter],
) -> None:
    """Register a Layer 2 :class:`MemoryDomainAdapter` factory by name."""
    with _ADAPTER_LOCK:
        _ADAPTER_FACTORIES[name] = factory


def set_default_memory_domain_adapter(name: str) -> None:
    """Set the default registered :class:`MemoryDomainAdapter` name for ``None``/``'default'``."""
    global _DEFAULT_ADAPTER_NAME
    with _ADAPTER_LOCK:
        if name not in _ADAPTER_FACTORIES:
            available = ", ".join(sorted(_ADAPTER_FACTORIES))
            raise KeyError(
                f"Unknown memory domain adapter {name!r}; registered adapters: [{available}]"
            )
        _DEFAULT_ADAPTER_NAME = name


def get_memory_domain_adapter(name: str | None = None) -> MemoryDomainAdapter:
    """Instantiate a registered :class:`MemoryDomainAdapter`.

    ``None`` and ``"default"`` resolve to the configured default adapter (initially ``"generic"``).
    Unknown explicit names raise :class:`KeyError`.
    """
    with _ADAPTER_LOCK:
        target = _DEFAULT_ADAPTER_NAME if name is None or name == "default" else name
        factory = _ADAPTER_FACTORIES.get(target)
        if factory is None:
            available = ", ".join(sorted(_ADAPTER_FACTORIES))
            raise KeyError(
                f"Unknown memory domain adapter {name!r}; registered adapters: [{available}]"
            )
    return factory()


def registered_memory_domain_adapters() -> tuple[str, ...]:
    """Return all registered adapter names."""
    with _ADAPTER_LOCK:
        return tuple(sorted(_ADAPTER_FACTORIES))


__all__ = [
    "AuxiliaryPromptTemplates",
    "EpisodeLiveness",
    "GenericMemoryDomainAdapter",
    "KeyframeCandidate",
    "MemoryDomainAdapter",
    "MemoryRenderContext",
    "MemoryRenderResult",
    "RenderSegment",
    "RoundEvidence",
    "TOOL_TAG_LOCALIZATION",
    "ToolCallRecord",
    "get_memory_domain_adapter",
    "register_memory_domain_adapter",
    "registered_memory_domain_adapters",
    "set_default_memory_domain_adapter",
]
