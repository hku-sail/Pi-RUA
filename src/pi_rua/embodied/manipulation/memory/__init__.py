"""Layer 2 manipulation memory package (single-pass timeline, anchors, ledger, notes, interleaved)."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

from pi_rua.embodied.manipulation.memory.adapter import (
    MANIPULATION_AUXILIARY_PROMPTS,
    ManipulationMemoryAdapter,
    inspect_manipulation_liveness,
    register_manipulation_adapters,
)
from pi_rua.embodied.manipulation.memory.anchors import (
    extract_anchors,
    render_spatial_anchors,
)
from pi_rua.embodied.manipulation.memory.gripper_status import (
    LOCAL_MUTATION_RADIUS_M,
    TRANSPORT_DISP_THRESHOLD_M,
    ArmHoldingState,
    ArmHoldingTracker,
    ReleaseOutcome,
    Vec3,
    is_empty_grasp_arm,
)
from pi_rua.embodied.manipulation.memory.interleaved import (
    format_frame_caption,
    format_timeline_event,
    render_interleaved_timeline,
)
from pi_rua.embodied.manipulation.memory.ledger import (
    format_milestone,
    render_failures_and_skills,
    render_milestones,
    render_state_snapshot,
    render_structured_card,
    select_milestones,
)
from pi_rua.embodied.manipulation.memory.note_filter import (
    NOTES_SECTION_HEADER,
    has_measured_or_confirmed_fact,
    is_pure_intent,
    render_archived_agent_notes,
    select_archived_agent_notes,
)
from pi_rua.embodied.manipulation.memory.timeline import (
    INITIAL_SCENE_TOOLS,
    PHYSICAL_TOOLS,
    HoldingStep,
    ManipulationTimelineState,
    MutationPoint,
    acted_arms_for_record,
    build_manipulation_timeline,
    evaluate_grasp_record,
    is_effective_release_record,
    is_primary_scene_camera,
    is_wrist_camera,
)
from pi_rua.runtime.context.memory.contracts import (
    KeyframeCandidate,
    MemoryRenderContext,
    RoundEvidence,
)
from pi_rua.runtime.context.responses_items import compact_json, text_part

_DEFAULT_ADAPTER = ManipulationMemoryAdapter()
register_manipulation_adapters()


def extract_round(items: Sequence[Any], number: int, *, round_digest: str = "") -> RoundEvidence:
    """Extract manipulation :class:`RoundEvidence` from one Responses round slice."""
    return _DEFAULT_ADAPTER.extract_round(number, round_digest, items)


def select_keyframes_v2(
    rounds: Sequence[RoundEvidence],
    *,
    preserve_initial_frame: bool = True,
    max_keyframes: int | None = 6,
    max_milestone_keyframes: int = 0,
    pinned_frame_keys: Collection[tuple[Any, Any, Any]] = (),
) -> list[KeyframeCandidate]:
    """Select bounded manipulation keyframes in strict chronological order."""
    return list(
        _DEFAULT_ADAPTER.select_keyframes(
            rounds,
            preserve_initial_frame=preserve_initial_frame,
            max_keyframes=max_keyframes,
            max_milestone_keyframes=max_milestone_keyframes,
            pinned_frame_keys=pinned_frame_keys,
        )
    )


def keyframes_v2(
    rounds: Sequence[RoundEvidence],
    *,
    preserve_initial_frame: bool = True,
    max_keyframes: int | None = 6,
    max_milestone_keyframes: int = 0,
    pinned_frame_keys: Collection[tuple[Any, Any, Any]] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(labels, multimodal_parts)`` for selected manipulation keyframes."""
    selected = select_keyframes_v2(
        rounds,
        preserve_initial_frame=preserve_initial_frame,
        max_keyframes=max_keyframes,
        max_milestone_keyframes=max_milestone_keyframes,
        pinned_frame_keys=pinned_frame_keys,
    )
    labels = [dict(kf.label) for kf in selected]
    parts: list[dict[str, Any]] = []
    for kf in selected:
        parts.extend((text_part(compact_json(dict(kf.label))), dict(kf.image_block)))
    return labels, parts


def select_keyframes_legacy(
    rounds: Sequence[RoundEvidence],
    *,
    chronological: bool = False,
) -> list[KeyframeCandidate]:
    """Select legacy manipulation keyframes (landmark / pair / latest)."""
    return list(_DEFAULT_ADAPTER.select_keyframes(rounds, legacy=True, chronological=chronological))


def keyframes_legacy(rounds: Sequence[RoundEvidence]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(labels, multimodal_parts)`` for legacy manipulation keyframes."""
    selected = select_keyframes_legacy(rounds)
    labels = [dict(kf.label) for kf in selected]
    parts: list[dict[str, Any]] = []
    for kf in selected:
        parts.extend((text_part(compact_json(dict(kf.label))), dict(kf.image_block)))
    return labels, parts


def render_structured_facts(
    prefix: Sequence[RoundEvidence],
    *,
    skip_note_rounds: Collection[int] = (),
) -> tuple[str, list[str]]:
    """Render text_then_frames manipulation handoff card."""
    res = _DEFAULT_ADAPTER.render_structured_facts(
        MemoryRenderContext(
            prefix_rounds=tuple(prefix),
            card_layout="text_then_frames",
            skip_note_rounds=frozenset(skip_note_rounds),
        )
    )
    return res.plain_text, list(res.cited_evidence_ids)


def render_interleaved(
    prefix: Sequence[RoundEvidence],
    selected_frames: Sequence[KeyframeCandidate],
    *,
    skip_note_rounds: Collection[int] = (),
) -> tuple[list[dict[str, Any]], str, list[str]]:
    """Render interleaved manipulation handoff card as ``(segment_dicts, plain_text, cited)``."""
    res = _DEFAULT_ADAPTER.render_structured_facts(
        MemoryRenderContext(
            prefix_rounds=tuple(prefix),
            selected_keyframes=tuple(selected_frames),
            card_layout="interleaved_timeline",
            skip_note_rounds=frozenset(skip_note_rounds),
        )
    )
    return (
        [seg.to_checkpoint_dict() for seg in res.segments],
        res.plain_text,
        list(res.cited_evidence_ids),
    )


__all__ = [
    "ArmHoldingState",
    "ArmHoldingTracker",
    "HoldingStep",
    "INITIAL_SCENE_TOOLS",
    "LOCAL_MUTATION_RADIUS_M",
    "MANIPULATION_AUXILIARY_PROMPTS",
    "ManipulationMemoryAdapter",
    "ManipulationTimelineState",
    "MutationPoint",
    "NOTES_SECTION_HEADER",
    "PHYSICAL_TOOLS",
    "ReleaseOutcome",
    "TRANSPORT_DISP_THRESHOLD_M",
    "Vec3",
    "acted_arms_for_record",
    "build_manipulation_timeline",
    "evaluate_grasp_record",
    "extract_anchors",
    "extract_round",
    "format_frame_caption",
    "format_milestone",
    "format_timeline_event",
    "has_measured_or_confirmed_fact",
    "inspect_manipulation_liveness",
    "is_effective_release_record",
    "is_empty_grasp_arm",
    "is_primary_scene_camera",
    "is_pure_intent",
    "is_wrist_camera",
    "keyframes_legacy",
    "keyframes_v2",
    "register_manipulation_adapters",
    "render_archived_agent_notes",
    "render_failures_and_skills",
    "render_interleaved",
    "render_interleaved_timeline",
    "render_milestones",
    "render_spatial_anchors",
    "render_state_snapshot",
    "render_structured_card",
    "render_structured_facts",
    "select_archived_agent_notes",
    "select_keyframes_legacy",
    "select_keyframes_v2",
    "select_milestones",
]
