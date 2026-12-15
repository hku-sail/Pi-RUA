"""Single-pass manipulation timeline state engine (4x -> 1x ArmHoldingTracker replay)."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pi_rua.embodied.manipulation.memory.gripper_status import (
    ArmHoldingState,
    ArmHoldingTracker,
    ReleaseOutcome,
    is_empty_grasp_arm,
)
from pi_rua.runtime.context.memory.contracts import RoundEvidence

PHYSICAL_TOOLS: frozenset[str] = frozenset({
    "move",
    "grasp",
    "release",
    "hold",
    "submit_subtask",
    "finish",
})
INITIAL_SCENE_TOOLS: frozenset[str] = frozenset({"capture_scene", "view_env_state"})
EXPLORATORY_PULSE_TOOLS: frozenset[str] = frozenset({"crop_zoom", "locate", "ground_target"})
FAILURE_STOP_REASONS: frozenset[str] = frozenset({
    "stalled",
    "opening_stalled",
    "diverging",
    "planning_rejected",
    "unsafe_motion",
})
MOTION_FAILURE_REASONS: frozenset[str] = FAILURE_STOP_REASONS
EXTERNAL_CAMERA_TOKENS: tuple[str, ...] = (
    "agentview",
    "head",
    "front",
    "overview",
    "third",
    "scene",
    "top",
)
WRIST_CAMERA_TOKENS: tuple[str, ...] = (
    "wrist",
    "eye_in_hand",
    "left_camera",
    "right_camera",
    "left_cam",
    "right_cam",
    "rgb_gripper",
)


def fmt_vec(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(v):.3f}" for v in vec) + "]"


def dist3(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def round_from_eid(eid: Any) -> int | None:
    if not isinstance(eid, str) or not eid.startswith("r"):
        return None
    head = eid[1:].split(".", 1)[0]
    return int(head) if head.isdigit() else None


def truncate_note(text: str, max_chars: int) -> str:
    cleaned = " ".join(text.split()).replace('"', "'")
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    limit = max_chars - 3
    cut = cleaned[:limit]
    if cleaned[limit : limit + 1] and not cleaned[limit].isspace():
        sp = cut.rfind(" ")
        if sp >= limit // 2:
            cut = cut[:sp]
    return cut.rstrip() + "..."


def is_wrist_camera(camera: str) -> bool:
    low = camera.lower()
    if any(tok in low for tok in EXTERNAL_CAMERA_TOKENS):
        return False
    return any(tok in low for tok in WRIST_CAMERA_TOKENS)


def is_primary_scene_camera(camera: str) -> bool:
    low = camera.lower()
    if is_wrist_camera(low):
        return False
    return any(tok in low for tok in EXTERNAL_CAMERA_TOKENS)


def is_motion_failure_stop(tool: str, fb: Mapping[str, Any], stop: Any) -> bool:
    """Return True if ``stop`` represents a motion failure (exempting calibrated grasp opening_stalled)."""
    if not isinstance(stop, str) or not stop:
        return False
    is_grasp = tool == "grasp" or fb.get("action") == "grasp"
    if is_grasp and stop == "opening_stalled":
        return False
    return stop in MOTION_FAILURE_REASONS


def is_executed_grasp(rec: Mapping[str, Any], fb: Mapping[str, Any]) -> bool:
    """Return True only when a grasp call actually executed without hard/pre-execution failure."""
    if rec.get("call_ok", True) is False or rec.get("error"):
        return False
    if fb.get("no_execution") or fb.get("steps_executed") == 0:
        return False
    return not is_motion_failure_stop(str(rec.get("tool") or ""), fb, fb.get("stop_reason"))


def acted_arm_names_from_args(args: Any) -> list[str]:
    if not isinstance(args, dict):
        return []
    targets = args.get("targets")
    if isinstance(targets, list) and targets:
        names = [
            str(entry["arm"])
            for entry in targets
            if isinstance(entry, dict) and isinstance(entry.get("arm"), str) and entry["arm"]
        ]
        if names:
            return names
    target_arms = args.get("arms")
    if isinstance(target_arms, list) and target_arms:
        return [str(a) for a in target_arms if a]
    if isinstance(args.get("arm"), str) and args["arm"]:
        return [args["arm"]]
    return []


def acted_arms_for_record(rec: Mapping[str, Any]) -> list[str]:
    arms = rec.get("arms") or {}
    arg_arms = acted_arm_names_from_args(rec.get("args"))
    if arg_arms:
        return arg_arms
    fb_arms = [
        str(name)
        for name, info in arms.items()
        if isinstance(info, dict) and info.get("opening_status") is not None
    ]
    if fb_arms:
        return fb_arms
    return [str(a) for a in arms.keys()]


def extract_arm_positions(rec: Mapping[str, Any]) -> dict[str, Any]:
    arms = rec.get("arms") or {}
    out: dict[str, Any] = {}
    for arm_name, info in arms.items():
        if isinstance(info, dict) and info.get("pos") is not None:
            out[str(arm_name)] = info["pos"]
    return out


def extract_positions_for_arms(
    arms: Mapping[str, Any],
    arm_names: Sequence[str],
) -> tuple[tuple[float, float, float], ...]:
    if not arm_names:
        return ()
    positions: list[tuple[float, float, float]] = []
    for name in arm_names:
        info = arms.get(name)
        if not isinstance(info, Mapping):
            return ()
        pos = info.get("pos")
        if not (isinstance(pos, (list, tuple)) and len(pos) >= 3):
            return ()
        positions.append((float(pos[0]), float(pos[1]), float(pos[2])))
    return tuple(positions)


def evaluate_grasp_record(rec: Mapping[str, Any]) -> tuple[bool, dict[str, bool]]:
    """Return ``(is_non_empty_milestone, per_arm_holding_updates)`` for a grasp record."""
    if rec.get("call_ok", True) is False or rec.get("error"):
        return False, {}
    fb = rec.get("feedback") or {}
    if fb.get("no_execution") or fb.get("steps_executed") == 0:
        return False, {}
    stop_reason = fb.get("stop_reason")
    if stop_reason in (FAILURE_STOP_REASONS - {"opening_stalled"}):
        return False, {}
    arms = rec.get("arms") or {}
    acted = acted_arms_for_record(rec)
    candidate_pairs = (
        [(a, arms[a]) for a in acted if a in arms]
        if acted and any(a in arms for a in acted)
        else [(str(a), info) for a, info in arms.items()]
    )
    informative = [
        (a, info)
        for a, info in candidate_pairs
        if isinstance(info, dict)
        and info.get("opening_status")
        and info.get("opening_status") != "unavailable"
    ]
    if not informative:
        informative = [
            (str(a), info)
            for a, info in arms.items()
            if isinstance(info, dict)
            and info.get("opening_status")
            and info.get("opening_status") != "unavailable"
        ]
    if informative:
        updates = {a: (not is_empty_grasp_arm(info)) for a, info in informative}
        return any(updates.values()), updates
    target_arms = acted or ["arm"]
    if fb.get("grasp_acquired") is False:
        return False, {a: False for a in target_arms}
    return True, {a: True for a in target_arms}


def is_effective_release_record(
    rec: Mapping[str, Any],
    holding_arms: ArmHoldingTracker | Mapping[str, bool] | Collection[str] | None = None,
) -> bool:
    """Return True when a release record executed and could release a held object."""
    if rec.get("call_ok", True) is False or rec.get("error"):
        return False
    fb = rec.get("feedback") or {}
    if fb.get("no_execution") or fb.get("steps_executed") == 0:
        return False
    stop_reason = fb.get("stop_reason")
    if stop_reason in (FAILURE_STOP_REASONS - {"opening_stalled"}):
        return False
    if holding_arms is None:
        return True
    acted = acted_arms_for_record(rec)
    if isinstance(holding_arms, ArmHoldingTracker):
        return holding_arms.any_holding() if not acted else any(holding_arms.is_holding(a) for a in acted)
    if isinstance(holding_arms, Mapping):
        return any(holding_arms.values()) if not acted else any(holding_arms.get(a, False) for a in acted)
    return bool(holding_arms) if not acted else any(a in holding_arms for a in acted)


@dataclass(frozen=True)
class HoldingStep:
    kind: str | None = None
    effective: bool = False
    effective_arms: tuple[str, ...] = ()
    acquired_arm_tokens: tuple[tuple[str, Any], ...] = ()
    release_outcome: ReleaseOutcome | None = None


@dataclass(frozen=True)
class MutationPoint:
    sv: int
    kind: str
    positions: tuple[tuple[float, float, float], ...]
    token: Any = None


@dataclass(frozen=True)
class ManipulationTimelineState:
    """Immutable single-pass state shared across keyframes, anchors, ledger, notes, and interleaved."""

    records: tuple[dict[str, Any], ...]
    round_notes: Mapping[int, str]
    cutoff_round: int
    final_holding: Mapping[str, ArmHoldingState]
    holding_steps: Mapping[tuple[int, int], HoldingStep]
    release_outcomes: Mapping[tuple[int, int], ReleaseOutcome]
    mutations: tuple[MutationPoint, ...]
    committed_mutation_rounds: frozenset[int]
    effective_grasp_rounds: frozenset[int]
    empty_grasp_rounds: frozenset[int]
    effective_release_rounds: frozenset[int]
    empty_release_rounds: frozenset[int]
    effective_physical_gr_indices: frozenset[int]
    milestone_record_keys: frozenset[tuple[int, int]]
    subtask_boundaries: tuple[int, ...]
    round_arm_poses: Mapping[int, Mapping[str, tuple[float, float, float]]]
    round_tools: Mapping[int, frozenset[str]]
    round_move_failed: frozenset[int]
    hard_failure_rounds: frozenset[int]
    max_steps_rounds: frozenset[int]
    move_reached_rounds: frozenset[int]
    locate_3d_rounds: frozenset[int]
    project_locate_rounds: frozenset[int]
    epipolar_locate_rounds: frozenset[int]
    invalid_locate_rounds: frozenset[int]
    valid_formal_anchor_rounds: frozenset[int]
    project_points_by_round: Mapping[int, tuple[Sequence[float], ...]]
    grasp_release_positions_by_round: Mapping[int, tuple[tuple[float, float, float], ...]]
    grasp_release_subtask_rounds: frozenset[int]
    post_result_milestone_rounds: frozenset[int]
    raw_anchors: tuple[dict[str, Any], ...]


def _advance_holding_tracker(
    rec: Mapping[str, Any],
    tracker: ArmHoldingTracker,
    *,
    record_key: tuple[int, int],
) -> HoldingStep:
    tool = str(rec.get("tool") or "")
    fb = rec.get("feedback") or {}
    arm_positions = extract_arm_positions(rec)

    if tool == "move" or fb.get("action") == "move":
        tracker.record_move_positions(arm_positions)
        return HoldingStep(kind="move")

    if rec.get("call_ok", True) is False or rec.get("error"):
        return HoldingStep()
    if fb.get("no_execution") or fb.get("steps_executed") == 0:
        return HoldingStep()
    if fb.get("stop_reason") in (MOTION_FAILURE_REASONS - {"opening_stalled"}):
        return HoldingStep()

    if tool == "grasp" or fb.get("action") == "grasp":
        _, updates = evaluate_grasp_record(rec)
        acquired_pairs: list[tuple[str, Any]] = []
        for arm_name, acquired in updates.items():
            ok, active_tok = tracker.record_grasp(
                arm_name,
                acquired=acquired,
                pos=arm_positions.get(arm_name),
                token=(*record_key, arm_name),
            )
            if ok:
                acquired_pairs.append((arm_name, active_tok))
        return HoldingStep(
            kind="grasp",
            effective=bool(acquired_pairs),
            effective_arms=tuple(a for a, _ in acquired_pairs),
            acquired_arm_tokens=tuple(acquired_pairs),
        )

    if tool == "release" or fb.get("action") == "release":
        acted = acted_arms_for_record(rec)
        outcome = tracker.record_release(acted or None, positions=arm_positions)
        return HoldingStep(
            kind="release",
            effective=bool(outcome.effective_arms),
            effective_arms=outcome.effective_arms,
            release_outcome=outcome,
        )

    return HoldingStep()


def _record_from_round_evidence(prefix_rounds: Sequence[RoundEvidence]) -> tuple[list[dict[str, Any]], dict[int, str], int]:
    records: list[dict[str, Any]] = []
    round_notes: dict[int, str] = {}
    for idx, rnd in enumerate(prefix_rounds, 1):
        rnum = rnd.round_index if rnd.round_index else idx
        note = rnd.assistant_note
        if isinstance(note, str) and note.strip():
            round_notes[rnum] = note.strip()
        for rec in rnd.records:
            payload = dict(rec.domain_payload)
            payload.setdefault("eid", rec.eid)
            payload.setdefault("round", rnum)
            payload.setdefault("tool", rec.tool_name)
            payload.setdefault("args", rec.arguments)
            payload.setdefault("call_ok", rec.call_ok)
            payload.setdefault("error", rec.error)
            payload.setdefault("state_version", rec.state_version)
            payload.setdefault("step", rec.step_index)
            payload["record_key"] = rec.record_key
            records.append(payload)

    cutoff_round = prefix_rounds[-1].round_index if prefix_rounds else 0
    if cutoff_round == 0 and prefix_rounds:
        cutoff_round = len(prefix_rounds)
    return records, round_notes, cutoff_round


def _record_arm_poses(
    rec: Mapping[str, Any],
    rnum: int,
    round_arm_poses: dict[int, dict[str, tuple[float, float, float]]],
) -> None:
    arms_data = rec.get("arms") or {}
    for arm_name, arm_info in arms_data.items():
        if not isinstance(arm_info, Mapping):
            continue
        raw_pos = arm_info.get("pos")
        if not (isinstance(raw_pos, (list, tuple)) and len(raw_pos) >= 3):
            continue
        if any(isinstance(raw_pos[i], bool) for i in range(3)):
            continue
        try:
            px, py, pz = float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2])
        except (TypeError, ValueError):
            continue
        if math.isfinite(px) and math.isfinite(py) and math.isfinite(pz):
            round_arm_poses.setdefault(rnum, {})[str(arm_name)] = (px, py, pz)


def _classify_round_signals(
    rec: Mapping[str, Any],
    rnum: int,
    *,
    round_tools: dict[int, set[str]],
    round_move_failed: set[int],
    hard_failure_rounds: set[int],
    max_steps_rounds: set[int],
    move_reached_rounds: set[int],
    locate_3d_rounds: set[int],
    project_locate_rounds: set[int],
    epipolar_locate_rounds: set[int],
    invalid_locate_rounds: set[int],
    valid_formal_anchor_rounds: set[int],
    project_points_by_round: dict[int, list[Sequence[float]]],
    grasp_release_positions_by_round: dict[int, list[tuple[float, float, float]]],
    grasp_release_subtask_rounds: set[int],
    post_result_milestone_rounds: set[int],
) -> None:
    tool = str(rec.get("tool") or "")
    fb = rec.get("feedback") or {}
    stop = fb.get("stop_reason")
    call_ok = rec.get("call_ok", True) is not False and not rec.get("error")
    stop_ev = rec.get("stop_evidence") or {}
    has_cause_hint = bool(stop_ev.get("cause_hints"))

    round_tools.setdefault(rnum, set()).add(tool)
    if tool == "move" and (
        not call_ok or is_motion_failure_stop(tool, fb, stop) or (stop == "max_steps" and has_cause_hint)
    ):
        round_move_failed.add(rnum)
    if (
        is_motion_failure_stop(tool, fb, stop)
        or (tool in PHYSICAL_TOOLS and not call_ok)
        or (tool == "move" and stop == "max_steps" and has_cause_hint)
    ):
        hard_failure_rounds.add(rnum)
    elif tool == "move" and stop == "max_steps":
        max_steps_rounds.add(rnum)
    elif tool == "move" and call_ok and (stop == "pose_reached" or fb.get("pose_reached")):
        move_reached_rounds.add(rnum)

    if tool in ("grasp", "release") or fb.get("action") in ("grasp", "release"):
        positions = extract_positions_for_arms(rec.get("arms") or {}, acted_arms_for_record(rec))
        if positions:
            grasp_release_positions_by_round.setdefault(rnum, []).extend(positions)

    is_subtask_or_gr = (
        stop == "subtask_advanced"
        or tool in ("submit_subtask", "grasp", "release")
        or fb.get("action") in ("grasp", "release")
    )
    if is_subtask_or_gr:
        grasp_release_subtask_rounds.add(rnum)
        post_result_milestone_rounds.add(rnum)

    if call_ok and rec.get("locate_valid") and (
        tool == "ground_target" or (tool == "locate" and rec.get("locate_method") != "project")
    ):
        valid_formal_anchor_rounds.add(rnum)
        if not is_subtask_or_gr:
            locate_3d_rounds.add(rnum)
            post_result_milestone_rounds.add(rnum)
    elif call_ok and tool == "locate" and rec.get("locate_method") == "project" and rec.get("locate_valid"):
        for anchor in rec.get("anchors") or ():
            if anchor.get("point_xyz") is not None:
                project_points_by_round.setdefault(rnum, []).append(anchor["point_xyz"])
        if not is_subtask_or_gr:
            project_locate_rounds.add(rnum)
            post_result_milestone_rounds.add(rnum)
    elif call_ok and tool == "locate" and rec.get("locate_method") == "epipolar":
        if not is_subtask_or_gr:
            epipolar_locate_rounds.add(rnum)
            post_result_milestone_rounds.add(rnum)
    elif tool in ("locate", "ground_target") and not is_subtask_or_gr:
        invalid_locate_rounds.add(rnum)


def build_manipulation_timeline(
    prefix_rounds: Sequence[RoundEvidence],
) -> ManipulationTimelineState:
    """Replay ``ArmHoldingTracker`` exactly once across ``prefix_rounds``."""
    records, round_notes, cutoff_round = _record_from_round_evidence(prefix_rounds)
    tracker = ArmHoldingTracker()
    holding_steps: dict[tuple[int, int], HoldingStep] = {}
    release_outcomes: dict[tuple[int, int], ReleaseOutcome] = {}
    mutations: list[MutationPoint] = []
    committed_events: list[tuple[int, Any]] = []
    effective_grasp_rounds: set[int] = set()
    empty_grasp_candidates: set[int] = set()
    effective_release_rounds: set[int] = set()
    empty_release_candidates: set[int] = set()
    effective_physical_gr_indices: set[int] = set()
    milestone_record_keys: set[tuple[int, int]] = set()
    subtask_boundaries: list[int] = []
    round_arm_poses: dict[int, dict[str, tuple[float, float, float]]] = {}
    round_tools: dict[int, set[str]] = {}
    round_move_failed: set[int] = set()
    hard_failure_rounds: set[int] = set()
    max_steps_rounds: set[int] = set()
    move_reached_rounds: set[int] = set()
    locate_3d_rounds: set[int] = set()
    project_locate_rounds: set[int] = set()
    epipolar_locate_rounds: set[int] = set()
    invalid_locate_rounds: set[int] = set()
    valid_formal_anchor_rounds: set[int] = set()
    project_points_by_round: dict[int, list[Sequence[float]]] = {}
    grasp_release_positions_by_round: dict[int, list[tuple[float, float, float]]] = {}
    grasp_release_subtask_rounds: set[int] = set()
    post_result_milestone_rounds: set[int] = set()
    raw_anchors: list[dict[str, Any]] = []
    physical_count = 0

    for rec_idx, rec in enumerate(records):
        tool = str(rec.get("tool") or "")
        fb = rec.get("feedback") or {}
        sv = rec.get("state_version")
        raw_rnum = rec.get("round")
        rnum = raw_rnum if isinstance(raw_rnum, int) and not isinstance(raw_rnum, bool) and raw_rnum > 0 else (round_from_eid(rec.get("eid")) or 0)
        rec_key = rec.get("record_key")
        if not isinstance(rec_key, tuple):
            rec_key = (rnum, rec_idx)
            rec["record_key"] = rec_key

        call_ok = rec.get("call_ok", True) is not False and not rec.get("error")
        stop = fb.get("stop_reason")

        if rnum > 0:
            _record_arm_poses(rec, rnum, round_arm_poses)
            _classify_round_signals(
                rec,
                rnum,
                round_tools=round_tools,
                round_move_failed=round_move_failed,
                hard_failure_rounds=hard_failure_rounds,
                max_steps_rounds=max_steps_rounds,
                move_reached_rounds=move_reached_rounds,
                locate_3d_rounds=locate_3d_rounds,
                project_locate_rounds=project_locate_rounds,
                epipolar_locate_rounds=epipolar_locate_rounds,
                invalid_locate_rounds=invalid_locate_rounds,
                valid_formal_anchor_rounds=valid_formal_anchor_rounds,
                project_points_by_round=project_points_by_round,
                grasp_release_positions_by_round=grasp_release_positions_by_round,
                grasp_release_subtask_rounds=grasp_release_subtask_rounds,
                post_result_milestone_rounds=post_result_milestone_rounds,
            )

        step = _advance_holding_tracker(rec, tracker, record_key=rec_key)
        holding_steps[rec_key] = step
        is_subtask = call_ok and (stop == "subtask_advanced" or tool == "submit_subtask")
        if is_subtask:
            milestone_record_keys.add(rec_key)
            if rnum > 0 and (not subtask_boundaries or subtask_boundaries[-1] != rnum):
                subtask_boundaries.append(rnum)
            if isinstance(sv, int) and not isinstance(sv, bool):
                mutations.append(MutationPoint(sv, "subtask", (), None))
            if rnum > 0 and (stop == "subtask_advanced" or not fb.get("no_execution")):
                committed_events.append((rnum, None))
        if step.kind == "grasp":
            if step.effective:
                milestone_record_keys.add(rec_key)
            if rnum > 0:
                (effective_grasp_rounds if step.effective else empty_grasp_candidates).add(rnum)
                for _, tok in step.acquired_arm_tokens:
                    committed_events.append((rnum, tok))
            if not is_subtask and step.acquired_arm_tokens and isinstance(sv, int) and not isinstance(sv, bool):
                arms = rec.get("arms") or {}
                for arm_name, tok in step.acquired_arm_tokens:
                    mutations.append(
                        MutationPoint(sv, "grasp", extract_positions_for_arms(arms, [arm_name]), tok)
                    )
        elif step.kind == "release" and step.release_outcome is not None:
            outcome = step.release_outcome
            release_outcomes[rec_key] = outcome
            if step.effective:
                milestone_record_keys.add(rec_key)
            if outcome.retracted_tokens:
                retracted = set(outcome.retracted_tokens)
                mutations = [m for m in mutations if m.token not in retracted]
                committed_events = [ev for ev in committed_events if ev[1] not in retracted]
            if rnum > 0:
                (effective_release_rounds if step.effective else empty_release_candidates).add(rnum)
                if outcome.transported_arms:
                    committed_events.append((rnum, None))
            if (
                not is_subtask
                and outcome.transported_arms
                and isinstance(sv, int)
                and not isinstance(sv, bool)
            ):
                arms = rec.get("arms") or {}
                mutations.append(
                    MutationPoint(
                        sv,
                        "release",
                        extract_positions_for_arms(arms, outcome.transported_arms),
                        None,
                    )
                )

        if tool in PHYSICAL_TOOLS:
            if step.kind in ("grasp", "release") and step.effective:
                effective_physical_gr_indices.add(physical_count)
            physical_count += 1

        for anchor in rec.get("anchors") or ():
            raw_anchors.append(dict(anchor))

    return ManipulationTimelineState(
        records=tuple(records),
        round_notes=round_notes,
        cutoff_round=cutoff_round,
        final_holding=tracker.snapshot(),
        holding_steps=holding_steps,
        release_outcomes=release_outcomes,
        mutations=tuple(mutations),
        committed_mutation_rounds=frozenset(r for r, _ in committed_events),
        effective_grasp_rounds=frozenset(effective_grasp_rounds),
        empty_grasp_rounds=frozenset(empty_grasp_candidates - effective_grasp_rounds),
        effective_release_rounds=frozenset(effective_release_rounds),
        empty_release_rounds=frozenset(empty_release_candidates - effective_release_rounds),
        effective_physical_gr_indices=frozenset(effective_physical_gr_indices),
        milestone_record_keys=frozenset(milestone_record_keys),
        subtask_boundaries=tuple(subtask_boundaries),
        round_arm_poses=round_arm_poses,
        round_tools={k: frozenset(v) for k, v in round_tools.items()},
        round_move_failed=frozenset(round_move_failed),
        hard_failure_rounds=frozenset(hard_failure_rounds),
        max_steps_rounds=frozenset(max_steps_rounds),
        move_reached_rounds=frozenset(move_reached_rounds),
        locate_3d_rounds=frozenset(locate_3d_rounds),
        project_locate_rounds=frozenset(project_locate_rounds),
        epipolar_locate_rounds=frozenset(epipolar_locate_rounds),
        invalid_locate_rounds=frozenset(invalid_locate_rounds),
        valid_formal_anchor_rounds=frozenset(valid_formal_anchor_rounds),
        project_points_by_round={k: tuple(v) for k, v in project_points_by_round.items()},
        grasp_release_positions_by_round={
            k: tuple(v) for k, v in grasp_release_positions_by_round.items()
        },
        grasp_release_subtask_rounds=frozenset(grasp_release_subtask_rounds),
        post_result_milestone_rounds=frozenset(post_result_milestone_rounds),
        raw_anchors=tuple(raw_anchors),
    )


__all__ = [
    "EXPLORATORY_PULSE_TOOLS",
    "EXTERNAL_CAMERA_TOKENS",
    "FAILURE_STOP_REASONS",
    "HoldingStep",
    "INITIAL_SCENE_TOOLS",
    "MOTION_FAILURE_REASONS",
    "ManipulationTimelineState",
    "MutationPoint",
    "PHYSICAL_TOOLS",
    "WRIST_CAMERA_TOKENS",
    "acted_arm_names_from_args",
    "acted_arms_for_record",
    "build_manipulation_timeline",
    "dist3",
    "evaluate_grasp_record",
    "extract_arm_positions",
    "extract_positions_for_arms",
    "fmt_vec",
    "is_effective_release_record",
    "is_executed_grasp",
    "is_motion_failure_stop",
    "is_primary_scene_camera",
    "is_wrist_camera",
    "round_from_eid",
    "truncate_note",
]
