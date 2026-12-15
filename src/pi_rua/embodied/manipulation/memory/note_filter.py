"""Archived agent-note filtering, phase-scoped belief reconciliation, and budget truncation."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Mapping, Sequence

from pi_rua.embodied.manipulation.memory.timeline import (
    ManipulationTimelineState,
    dist3,
    truncate_note,
)

NOTES_SECTION_HEADER = (
    "[5. Recent Archived Agent Notes (unverified self-notes; telemetry above is authoritative)]"
)
_EEF_COORD_TOL_M = 0.03
_BELIEF_SUPERSEDE_RADIUS_XY_M = 0.06
_WORLD_COORD_MAX_ABS = 10.0
_MAX_BELIEF_NOTES = 8
_BELIEF_NOTE_TAGS = frozenset({"locate", "note", ""})
_MAX_SINGLE_ARCHIVED_NOTE_CHARS = 600
_MAX_NOTES_SECTION_CHARS = 12000
_VERIFICATION_FOLLOWUP_TOOLS = frozenset({"move", "capture_scene", "crop_zoom", "view_env_state"})
_EXPLORATORY_LOOKAHEAD_TOOLS = frozenset({"crop_zoom", "locate", "capture_scene", "view_env_state"})
_MILESTONE_PRIORITY = {"recovery": 1, "locate": 2, "grasp": 3, "release": 4, "subtask": 5}

_BRACKETED_NUM_TUPLE_RE = re.compile(
    r"(?P<open>[\(\[])\s*"
    r"(?P<body>[-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)+)"
    r"\s*(?P<close>[\)\]])"
)
_DECIMAL_NUM_RE = re.compile(r"^[-+]?\d+\.\d+$")
_PREFIX_BOUNDARY_RE = re.compile(r"[,;)\]\n]|->")
_NON_WORLD_COORD_PREFIX_RE = re.compile(
    r"(?:(?<![a-z0-9])(?:pixels?|px|bbox|rpy|quat(?:ernion)?|euler|size|dim(?:s|ensions?)?|extents?|resolutions?)\s*(?:[:=]|of|is)?\s*$|"
    r"(?<![a-z0-9])box\s*[:=]\s*$)",
    re.IGNORECASE,
)
_MEASURED_FACT_RE = re.compile(
    r"(?:[-+]?\d+\.\d+|\b\d+\s*(?:cm|mm|deg|px)\b|\d+\s*°|"
    r"pixel\s*\(\s*\d+|\[\s*\d+\s*,\s*\d+\s*\]|\brow\s+\d+)",
    re.IGNORECASE,
)
# Tightened confirmed-fact regex: omits task-overfit phrases ("can \d+ done", "route works").
_CONFIRMED_FACT_RE = re.compile(
    r"(?:\b(?:confirmed|localized|triangulated|verified|measured|converged|"
    r"stalled|empty|grasped|released|secured|lifted|attached|resting|"
    r"infeasible|wedged|trapped|pinned|pinning|recovered|held|gripped|"
    r"dropped|fell|shifted|slid|slipped|blocked|jammed|settled|contacting|"
    r"recomputing|wider|larger)\b|"
    r"\b(?:is|are|stayed|seated|resting|confirmed)\s+inside\b|"
    r"\b(?:subtask|step|grasp|placement)\s+done\b|"
    r"(?:已确认|已定位|已夹住|已抓取|已放下|已放入|空抓|卡住|限位|偏移|碰撞|脱困|恢复))",
    re.IGNORECASE,
)
# Tightened pre-action intent regex: omits bare "now a\b" so observational sentences survive.
_PRE_ACTION_INTENT_RE = re.compile(
    r"^(?:(?:now\s+)?(?:let me|i(?:'ll| will|'m going to| am going to)|continuing to|"
    r"pre-call intent\b|projecting\b|re-triangulating\b|opening gripper\b|"
    r"closing\b|releasing\b|capturing scene\b|trying\b|descend\b|retract\b|reposition\b)|"
    r"(?:现在)?(?:让我|我先|我将|接下来我|尝试|准备))",
    re.IGNORECASE,
)
_COORD_3D_RE = re.compile(
    r"[\[\(]\s*[-−+]?\d+(?:\.\d+)?\s*,\s*[-−+]?\d+(?:\.\d+)?\s*,\s*[-−+]?\d+(?:\.\d+)?\s*[\]\)]"
)


def is_pure_intent(text: str) -> bool:
    """Return True for pre-action intent chatter lacking confirmed facts or 3D coordinates."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return True
    return (
        bool(_PRE_ACTION_INTENT_RE.match(cleaned))
        and not _CONFIRMED_FACT_RE.search(cleaned)
        and not _COORD_3D_RE.search(cleaned)
    )


def has_measured_or_confirmed_fact(text: str) -> bool:
    return bool(_MEASURED_FACT_RE.search(text) or _CONFIRMED_FACT_RE.search(text))


def _parse_world_coord_tuples(text: str) -> list[tuple[float, ...]]:
    norm = text.replace("−", "-")
    out: list[tuple[float, ...]] = []
    for match in _BRACKETED_NUM_TUPLE_RE.finditer(norm):
        op, cl = match.group("open"), match.group("close")
        if not ((op == "(" and cl == ")") or (op == "[" and cl == "]")):
            continue
        raw_parts = [p.strip() for p in match.group("body").split(",")]
        if len(raw_parts) == 2 and not all(_DECIMAL_NUM_RE.match(p) for p in raw_parts):
            continue
        if len(raw_parts) == 3 and not any(_DECIMAL_NUM_RE.match(p) for p in raw_parts):
            continue
        if len(raw_parts) not in (2, 3):
            continue
        try:
            vals = tuple(float(p) for p in raw_parts)
        except ValueError:
            continue
        if not all(math.isfinite(v) and abs(v) <= _WORLD_COORD_MAX_ABS for v in vals):
            continue
        start = match.start()
        prefix = _PREFIX_BOUNDARY_RE.split(norm[max(0, start - 24) : start])[-1]
        if _NON_WORLD_COORD_PREFIX_RE.search(prefix):
            continue
        out.append(vals)
    return out


def _extract_world_3d_coords(
    text: str,
    *,
    prev_arm_poses: Sequence[tuple[float, float, float]] = (),
) -> list[tuple[float, float, float]]:
    out: list[tuple[float, float, float]] = []
    for tup in _parse_world_coord_tuples(text):
        if len(tup) != 3:
            continue
        pt = (tup[0], tup[1], tup[2])
        if prev_arm_poses and any(dist3(pt, pose) <= _EEF_COORD_TOL_M + 1e-9 for pose in prev_arm_poses):
            continue
        out.append(pt)
    return out


def _extract_world_xy_coords(
    text: str,
    *,
    prev_arm_poses: Sequence[tuple[float, float, float]] = (),
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for tup in _parse_world_coord_tuples(text):
        if len(tup) == 3:
            pt = (tup[0], tup[1], tup[2])
            if prev_arm_poses and any(
                dist3(pt, pose) <= _EEF_COORD_TOL_M + 1e-9 for pose in prev_arm_poses
            ):
                continue
        out.append((tup[0], tup[1]))
    return out


def _is_eef_only_coord_note(
    text: str,
    *,
    prev_arm_poses: Sequence[tuple[float, float, float]] = (),
) -> bool:
    if not prev_arm_poses or _CONFIRMED_FACT_RE.search(text):
        return False
    raw_3d = [tup for tup in _parse_world_coord_tuples(text) if len(tup) == 3]
    if not raw_3d:
        return False
    return not _extract_world_xy_coords(text, prev_arm_poses=prev_arm_poses)


def _set_milestone(round_milestone: dict[int, str], rnum: int, tag: str) -> None:
    prev = round_milestone.get(rnum)
    if prev is None or _MILESTONE_PRIORITY[tag] > _MILESTONE_PRIORITY[prev]:
        round_milestone[rnum] = tag


def _build_round_milestones(
    timeline: ManipulationTimelineState,
    round_notes: Mapping[int, str],
) -> tuple[dict[int, str], bool]:
    round_milestone: dict[int, str] = {}
    for rec in timeline.records:
        rnum = rec.get("round")
        if not isinstance(rnum, int) or rnum <= 0:
            continue
        tool = str(rec.get("tool") or "")
        fb = rec.get("feedback") or {}
        stop = fb.get("stop_reason")
        if stop == "subtask_advanced" or tool == "submit_subtask":
            _set_milestone(round_milestone, rnum, "subtask")
        elif tool == "release" or fb.get("action") == "release":
            _set_milestone(round_milestone, rnum, "release")
        elif tool == "grasp" or fb.get("action") == "grasp":
            _set_milestone(round_milestone, rnum, "grasp")

    for fr in sorted(timeline.hard_failure_rounds):
        _set_milestone(round_milestone, fr, "recovery")
    for mr in sorted(timeline.max_steps_rounds):
        if (mr - 1) in timeline.hard_failure_rounds or (
            (mr - 2) in timeline.hard_failure_rounds
            and round_milestone.get(mr - 1) not in ("grasp", "release", "subtask")
        ):
            _set_milestone(round_milestone, mr, "recovery")

    in_failure_streak = False
    ordered_rounds = sorted(
        timeline.hard_failure_rounds | timeline.move_reached_rounds | set(round_milestone)
    )
    for r_ord in ordered_rounds:
        if r_ord in timeline.hard_failure_rounds:
            in_failure_streak = True
        elif round_milestone.get(r_ord) in ("grasp", "release", "subtask"):
            in_failure_streak = False
        elif in_failure_streak and r_ord in timeline.move_reached_rounds:
            _set_milestone(round_milestone, r_ord, "recovery")
            in_failure_streak = False

    factual_epipolar = {
        lr
        for lr in timeline.epipolar_locate_rounds
        if (nxt := round_notes.get(lr + 1))
        and not is_pure_intent(nxt)
        and has_measured_or_confirmed_fact(nxt)
    }
    has_non_project_locate = bool(timeline.locate_3d_rounds or factual_epipolar)
    for lr in sorted(timeline.locate_3d_rounds | factual_epipolar):
        _set_milestone(round_milestone, lr, "locate")
    for lr in sorted(timeline.project_locate_rounds):
        if not has_non_project_locate:
            _set_milestone(round_milestone, lr, "locate")
        else:
            nxt = round_notes.get(lr + 1)
            if nxt and not is_pure_intent(nxt) and has_measured_or_confirmed_fact(nxt):
                _set_milestone(round_milestone, lr, "locate")
    return round_milestone, has_non_project_locate


def _match_milestone_notes(
    timeline: ManipulationTimelineState,
    round_notes: Mapping[int, str],
    round_milestone: Mapping[int, str],
    *,
    has_non_project_locate: bool,
) -> tuple[dict[int, str], set[int], set[int]]:
    primary_rounds = {r for r, t in round_milestone.items() if t != "recovery"}
    matched: dict[int, str] = {}
    locate_3d_matched: set[int] = set()
    skipped_followup: set[int] = set()

    def usable(r_cand: int) -> bool:
        txt = round_notes.get(r_cand)
        return bool(txt) and r_cand not in matched and not is_pure_intent(txt)

    def clean_followup(r_step: int) -> bool:
        tools = timeline.round_tools.get(r_step)
        return (
            r_step not in primary_rounds
            and bool(tools)
            and tools.issubset(_VERIFICATION_FOLLOWUP_TOOLS)
            and r_step not in timeline.round_move_failed
        )

    for rnum, tag in sorted(round_milestone.items()):
        note_round: int | None = None
        if tag in ("grasp", "release"):
            is_empty = (
                (tag == "grasp" and rnum in timeline.empty_grasp_rounds)
                or (tag == "release" and rnum in timeline.empty_release_rounds)
            )
            if is_empty:
                note_round = (rnum + 1) if usable(rnum + 1) else None
            else:
                f1 = clean_followup(rnum + 1)
                f2 = f1 and clean_followup(rnum + 2)
                if f1 and usable(rnum + 2):
                    note_round = rnum + 2
                    skipped_followup.add(rnum + 1)
                elif f2 and usable(rnum + 3):
                    note_round = rnum + 3
                    skipped_followup.update((rnum + 1, rnum + 2))
                elif usable(rnum + 1):
                    note_round = rnum + 1
        elif tag == "locate":
            note_round = _match_locate_note_round(
                rnum,
                timeline=timeline,
                primary_rounds=primary_rounds,
                has_non_project_locate=has_non_project_locate,
                usable=usable,
            )
            if note_round is not None and rnum in timeline.locate_3d_rounds:
                locate_3d_matched.add(note_round)
        elif tag == "recovery":
            if usable(rnum + 1):
                note_round = rnum + 1
            elif (rnum + 1) not in primary_rounds and usable(rnum + 2):
                note_round = rnum + 2
        else:
            note_round = (rnum + 1) if usable(rnum + 1) else (rnum if usable(rnum) else None)

        if note_round is not None:
            matched[note_round] = tag
    return matched, locate_3d_matched, skipped_followup


def _match_locate_note_round(
    rnum: int,
    *,
    timeline: ManipulationTimelineState,
    primary_rounds: set[int],
    has_non_project_locate: bool,
    usable: Callable[[int], bool],
) -> int | None:
    if usable(rnum + 1):
        return rnum + 1
    if rnum in timeline.locate_3d_rounds or (
        rnum in timeline.project_locate_rounds and not has_non_project_locate
    ):
        for step_r in (rnum + 1, rnum + 2):
            step_tools = timeline.round_tools.get(step_r)
            if (
                step_r in primary_rounds
                or step_r in timeline.project_locate_rounds
                or not step_tools
                or not step_tools.issubset(_EXPLORATORY_LOOKAHEAD_TOOLS)
                or usable(step_r)
            ):
                break
            if usable(step_r + 1):
                return step_r + 1
    if rnum not in timeline.epipolar_locate_rounds and usable(rnum):
        return rnum
    return None


def _build_carried_pose_lookup(
    round_arm_poses: Mapping[int, Mapping[str, tuple[float, float, float]]],
) -> tuple[list[int], dict[int, tuple[tuple[float, float, float], ...]]]:
    pose_rounds = sorted(round_arm_poses)
    carried: dict[int, tuple[tuple[float, float, float], ...]] = {}
    running: dict[str, tuple[float, float, float]] = {}
    for pr in pose_rounds:
        running.update(round_arm_poses[pr])
        carried[pr] = tuple(running.values())
    return pose_rounds, carried


def _prev_arm_poses(
    rnum: int,
    pose_rounds: Sequence[int],
    carried: Mapping[int, tuple[tuple[float, float, float], ...]],
) -> tuple[tuple[float, float, float], ...]:
    best: int | None = None
    for pr in pose_rounds:
        if pr < rnum:
            best = pr
        else:
            break
    return carried[best] if best is not None else ()


def _collect_candidate_notes(
    timeline: ManipulationTimelineState,
    round_notes: Mapping[int, str],
    *,
    matched: dict[int, str],
    skipped_followup: set[int],
    force_keep: set[int],
    pose_rounds: Sequence[int],
    carried_poses: Mapping[int, tuple[tuple[float, float, float], ...]],
) -> list[tuple[int, str, str]]:
    for r_cand in sorted(round_notes):
        if r_cand in matched or r_cand in skipped_followup:
            continue
        txt = round_notes[r_cand]
        if is_pure_intent(txt):
            continue
        prev_poses = _prev_arm_poses(r_cand, pose_rounds, carried_poses)
        if not _CONFIRMED_FACT_RE.search(txt) and not _extract_world_3d_coords(
            txt, prev_arm_poses=prev_poses
        ):
            continue
        matched[r_cand] = "locate" if (r_cand - 1) in timeline.invalid_locate_rounds else "note"

    if force_keep:
        locate_any = (
            timeline.locate_3d_rounds
            | timeline.project_locate_rounds
            | timeline.epipolar_locate_rounds
            | timeline.invalid_locate_rounds
        )
        for r_fk in sorted(force_keep):
            if r_fk in round_notes and r_fk not in matched and not is_pure_intent(round_notes[r_fk]):
                matched[r_fk] = "locate" if (r_fk - 1) in locate_any else "note"

    if matched:
        return [(rnum, matched[rnum], round_notes[rnum]) for rnum in sorted(matched)]

    eligible = [
        r
        for r in sorted(round_notes)
        if not _is_eef_only_coord_note(
            round_notes[r],
            prev_arm_poses=_prev_arm_poses(r, pose_rounds, carried_poses),
        )
    ]
    non_intent = [r for r in eligible if not is_pure_intent(round_notes[r])]
    chosen = non_intent or eligible
    return [(rnum, "", round_notes[rnum]) for rnum in chosen]


def _prune_superseded_belief_notes(
    candidates: Sequence[tuple[int, str, str]],
    *,
    committed_mutation_rounds: Collection[int],
    pose_rounds: Sequence[int],
    carried_poses: Mapping[int, tuple[tuple[float, float, float], ...]],
    inlined_done: set[int],
) -> list[tuple[int, str, str]]:
    belief_by_phase: dict[int, list[tuple[int, list[tuple[float, float]]]]] = {}
    for rnum, tag, note_txt in candidates:
        if tag not in _BELIEF_NOTE_TAGS:
            continue
        phase = sum(1 for k in committed_mutation_rounds if k < rnum)
        xy = _extract_world_xy_coords(
            note_txt, prev_arm_poses=_prev_arm_poses(rnum, pose_rounds, carried_poses)
        )
        belief_by_phase.setdefault(phase, []).append((rnum, xy))

    superseded: set[int] = set()
    for entries in belief_by_phase.values():
        for idx_a, (r_a, coords_a) in enumerate(entries):
            if not coords_a:
                continue
            later = [pt for _, coords_b in entries[idx_a + 1 :] for pt in coords_b]
            if not later:
                continue
            if all(
                any(
                    math.hypot(ax - bx, ay - by) <= _BELIEF_SUPERSEDE_RADIUS_XY_M + 1e-9
                    for bx, by in later
                )
                for ax, ay in coords_a
            ):
                superseded.add(r_a)

    return [
        (rnum, tag, txt)
        for rnum, tag, txt in candidates
        if rnum not in superseded and rnum not in inlined_done
    ]


def _allocate_note_budget(
    selected: list[tuple[int, str, str]],
    *,
    force_keep: set[int],
    locate_3d_matched: set[int],
    header: str,
) -> list[tuple[int, str, str]]:
    belief_indices = [idx for idx, (_, tag, _) in enumerate(selected) if tag in _BELIEF_NOTE_TAGS]
    if len(belief_indices) > _MAX_BELIEF_NOTES:
        excess = len(belief_indices) - _MAX_BELIEF_NOTES
        generic = [
            idx
            for idx in belief_indices
            if selected[idx][1] in ("note", "") and selected[idx][0] not in force_keep
        ]
        locate = [
            idx
            for idx in belief_indices
            if selected[idx][1] == "locate" and selected[idx][0] not in force_keep
        ]
        to_drop = set((generic + locate)[:excess])
        selected = [item for idx, item in enumerate(selected) if idx not in to_drop]

    items: list[tuple[int, str, str, int]] = []
    for rnum, tag, raw_note in selected:
        truncated = truncate_note(raw_note, _MAX_SINGLE_ARCHIVED_NOTE_CHARS)
        prefix_len = len(f"- r{rnum} ({tag}): ") if tag else len(f"- r{rnum}: ")
        items.append((rnum, tag, truncated, prefix_len + len(truncated)))

    total_chars = len(header) + sum(1 + line_len for _, _, _, line_len in items)
    if total_chars > _MAX_NOTES_SECTION_CHARS:
        pinned_locate_r = next(
            (r for r, tag, _, _ in reversed(items) if tag == "locate" and r in locate_3d_matched),
            None,
        ) or next((r for r, tag, _, _ in reversed(items) if tag == "locate"), None)
        while items and total_chars > _MAX_NOTES_SECTION_CHARS:
            drop_idx = (
                1
                if (pinned_locate_r is not None and len(items) > 1 and items[0][0] == pinned_locate_r)
                else 0
            )
            _, _, _, dropped_len = items.pop(drop_idx)
            total_chars -= 1 + dropped_len
    return [(rnum, tag, truncated) for rnum, tag, truncated, _ in items]


def select_archived_agent_notes(
    timeline: ManipulationTimelineState,
    *,
    inlined_complete_rounds: set[int] | None = None,
    skip_note_rounds: Collection[int] = (),
    force_keep_rounds: Collection[int] = (),
    header: str = NOTES_SECTION_HEADER,
) -> list[tuple[int, str, str]]:
    """Select, reconcile, and budget-truncate archived public agent notes."""
    skip_set = set(skip_note_rounds)
    round_notes = {
        r: txt for r, txt in timeline.round_notes.items() if r not in skip_set
    }
    if not round_notes:
        return []

    force_keep = set(force_keep_rounds)
    inlined_done = (inlined_complete_rounds or set()) - force_keep
    round_milestone, has_non_project_locate = _build_round_milestones(timeline, round_notes)
    matched, locate_3d_matched, skipped_followup = _match_milestone_notes(
        timeline,
        round_notes,
        round_milestone,
        has_non_project_locate=has_non_project_locate,
    )
    pose_rounds, carried_poses = _build_carried_pose_lookup(timeline.round_arm_poses)
    candidates = _collect_candidate_notes(
        timeline,
        round_notes,
        matched=matched,
        skipped_followup=skipped_followup,
        force_keep=force_keep,
        pose_rounds=pose_rounds,
        carried_poses=carried_poses,
    )
    if not candidates:
        return []
    selected = _prune_superseded_belief_notes(
        candidates,
        committed_mutation_rounds=timeline.committed_mutation_rounds,
        pose_rounds=pose_rounds,
        carried_poses=carried_poses,
        inlined_done=inlined_done,
    )
    if not selected:
        return []
    return _allocate_note_budget(
        selected,
        force_keep=force_keep,
        locate_3d_matched=locate_3d_matched,
        header=header,
    )


def render_archived_agent_notes(
    timeline: ManipulationTimelineState,
    *,
    inlined_complete_rounds: set[int] | None = None,
    skip_note_rounds: Collection[int] = (),
) -> list[str]:
    selected = select_archived_agent_notes(
        timeline,
        inlined_complete_rounds=inlined_complete_rounds,
        skip_note_rounds=skip_note_rounds,
        header=NOTES_SECTION_HEADER,
    )
    if not selected:
        return []
    return [
        NOTES_SECTION_HEADER,
        *(
            f"- r{rnum} ({tag}): {note_text}" if tag else f"- r{rnum}: {note_text}"
            for rnum, tag, note_text in selected
        ),
    ]


__all__ = [
    "NOTES_SECTION_HEADER",
    "has_measured_or_confirmed_fact",
    "is_pure_intent",
    "render_archived_agent_notes",
    "select_archived_agent_notes",
]
