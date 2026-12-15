"""Layer 2 ManipulationMemoryAdapter implementing Layer 1 MemoryDomainAdapter."""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import PurePosixPath
from threading import Lock
from typing import Any

from pi_rua.core.tool_contracts import ToolMetadata
from pi_rua.embodied.manipulation.memory.anchors import extract_anchors
from pi_rua.embodied.manipulation.memory.interleaved import render_interleaved_timeline
from pi_rua.embodied.manipulation.memory.ledger import render_structured_card
from pi_rua.embodied.manipulation.memory.timeline import (
    EXPLORATORY_PULSE_TOOLS,
    FAILURE_STOP_REASONS,
    INITIAL_SCENE_TOOLS,
    PHYSICAL_TOOLS,
    ManipulationTimelineState,
    build_manipulation_timeline,
    is_primary_scene_camera,
    is_wrist_camera,
)
from pi_rua.runtime.context.memory.contracts import (
    AuxiliaryPromptTemplates,
    EpisodeLiveness,
    KeyframeCandidate,
    MemoryRenderContext,
    MemoryRenderResult,
    RoundEvidence,
    ToolCallRecord,
    register_memory_domain_adapter,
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

_PLAIN_ERROR_BODY_EXEMPT_TOOLS = frozenset({"read_skill", "list_skills"})
_TERMINAL_ENVELOPE_TOOLS = frozenset({"finish", "submit_subtask", "wait_for_tools"})
_ADAPTIVE_HEAD_SCAN_CAP = 8
_V2_SLOT_NAMES: dict[Any, str] = {
    1: "initial",
    2: "locate",
    "M": "milestone",
    3: "multiview",
    4: "cutoff",
}

MANIPULATION_AUXILIARY_PROMPTS = AuxiliaryPromptTemplates(
    actor_role="a different robot actor",
    handoff_header_prefix="Historical robot memory",
    notes_prompt=(
        "Update the running robotics notes using the previous notes and only the new observations. "
        "Keep relevant progress, failed attempts, corrections and open questions. "
        "Retain the original evidence ids for still-relevant older observations."
    ),
    summary_prompt=(
        "Review the expired multimodal robot history. Summarize subgoals completed, attempted actions, "
        "observed outcomes, last known state, hypotheses and open questions. Use the images."
    ),
)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _non_bool_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _round_vec(value: Any, length: int = 3, digits: int = 3) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < length:
        return None
    out: list[float] = []
    for item in value[:length]:
        num = _finite_float(item)
        if num is None:
            return None
        out.append(round(num, digits))
    return out


def _extract_arm_pose(arm_state: Mapping[str, Any]) -> tuple[list[float] | None, list[float] | None]:
    pos: list[float] | None = None
    rpy: list[float] | None = None
    for key in ("control_pose", "pose"):
        raw = arm_state.get(key)
        if isinstance(raw, Mapping):
            if pos is None:
                pos = _round_vec(raw.get("position"), 3, 3)
            if rpy is None and "rpy" in raw:
                rpy = _round_vec(raw.get("rpy"), 3, 3)
        elif isinstance(raw, (list, tuple)):
            if pos is None and len(raw) >= 3:
                pos = _round_vec(raw, 3, 3)
            if rpy is None and len(raw) >= 6:
                rpy = _round_vec(raw[3:6], 3, 3)
    return pos, rpy


def _extract_single_arm_summary(
    arm_state: Mapping[str, Any],
    arm_fb: Mapping[str, Any],
) -> dict[str, Any]:
    entry: dict[str, Any] = {}
    pos, rpy = _extract_arm_pose(arm_state)
    actual_pose = arm_fb.get("actual_pose")
    if isinstance(actual_pose, (list, tuple)):
        if pos is None:
            pos = _round_vec(actual_pose, 3, 3)
        if rpy is None and len(actual_pose) >= 6:
            rpy = _round_vec(actual_pose[3:6], 3, 3)
    if pos is not None:
        entry["pos"] = pos
    if rpy is not None:
        entry["rpy"] = rpy
    if (grip := _finite_float(arm_state.get("gripper"))) is not None:
        entry["gripper"] = round(grip, 3)
    if (grip_cmd := _finite_float(arm_state.get("gripper_command"))) is not None:
        entry["gripper_command"] = round(grip_cmd, 3)
    meta = _as_mapping(arm_state.get("metadata"))
    opening_m: float | None = None
    for cand_val in (
        meta.get("gripper_opening_m"),
        arm_fb.get("actual_opening_m"),
        arm_fb.get("opening_m"),
    ):
        parsed = _finite_float(cand_val)
        if parsed is not None:
            opening_m = parsed
            break
    if opening_m is not None:
        entry["opening_m"] = round(opening_m, 4)
    if "pose_reached" in arm_fb:
        entry["pose_reached"] = bool(arm_fb["pose_reached"])
    if isinstance(arm_fb.get("opening_status"), str):
        entry["opening_status"] = arm_fb["opening_status"]
    if (pos_err := _finite_float(arm_fb.get("position_error_m"))) is not None:
        entry["position_error_m"] = round(pos_err, 4)
    if (ori_err := _finite_float(arm_fb.get("orientation_error_rad"))) is not None:
        entry["orientation_error_rad"] = round(ori_err, 4)
    if (target_pos := _round_vec(arm_fb.get("target_pose"), 3, 3)) is not None:
        entry["target_pos"] = target_pos
    if arm_fb.get("joint_limit_tightest") is not None:
        entry["joint_limit_tightest"] = arm_fb["joint_limit_tightest"]
    return entry


def _extract_arms_summary(
    state: Mapping[str, Any],
    feedback: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    state_arms = _as_mapping(state.get("arms"))
    fb_arms = _as_mapping(feedback.get("arms"))
    summary: dict[str, dict[str, Any]] = {}
    for arm_name in dict.fromkeys([*state_arms.keys(), *fb_arms.keys()]):
        arm_state = _as_mapping(state_arms.get(arm_name))
        arm_fb = _as_mapping(fb_arms.get(arm_name))
        entry = _extract_single_arm_summary(arm_state, arm_fb)
        if entry:
            summary[str(arm_name)] = entry
    return summary


def _extract_stop_evidence(feedback: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = feedback.get("stop_evidence")
    if not isinstance(raw, Mapping) or not raw:
        return None
    cause_hints: dict[str, str] = {}
    attributed: list[str] = []
    jlm = _finite_float(raw.get("joint_limit_margin_rad"))
    jlt = raw.get("joint_limit_tightest")
    arm_margins: dict[str, float] = {}

    def record_ev(arm_name: str | None, ev: Any, *, attribute: bool = True) -> None:
        nonlocal jlm, jlt
        if not isinstance(ev, Mapping):
            return
        name = arm_name or (ev.get("arm") if isinstance(ev.get("arm"), str) else None)
        if attribute and name and name not in attributed:
            attributed.append(name)
        hint = ev.get("cause_hint")
        if isinstance(hint, str) and hint:
            cause_hints[name or "*"] = hint
        cand = _finite_float(ev.get("joint_limit_margin_rad"))
        if cand is not None:
            if name and (name not in arm_margins or cand < arm_margins[name]):
                arm_margins[name] = round(cand, 4)
            if jlm is None or cand < jlm:
                jlm = cand
        if jlt is None and ev.get("joint_limit_tightest") is not None:
            jlt = ev.get("joint_limit_tightest")

    unsafe_arms = raw.get("unsafe_arms")
    explicit_unsafe = (
        [a for a in unsafe_arms if isinstance(a, str) and a]
        if isinstance(unsafe_arms, list)
        else []
    )
    has_explicit_unsafe = bool(explicit_unsafe)
    for arm_name in explicit_unsafe:
        if arm_name not in attributed:
            attributed.append(arm_name)

    record_ev(
        raw.get("arm") if isinstance(raw.get("arm"), str) else None,
        raw,
        attribute=not has_explicit_unsafe,
    )
    failures = raw.get("failures")
    has_explicit_failures = bool(failures) and isinstance(failures, (list, Mapping))
    if isinstance(failures, list):
        for item in failures:
            record_ev(None, item, attribute=not has_explicit_unsafe)
    elif isinstance(failures, Mapping):
        for an, aev in failures.items():
            record_ev(str(an), aev, attribute=not has_explicit_unsafe)

    arms_ev = raw.get("arms")
    if isinstance(arms_ev, Mapping):
        for an, aev in arms_ev.items():
            arm_attr = (
                not has_explicit_unsafe
                and not has_explicit_failures
                and isinstance(aev, Mapping)
                and (
                    bool(aev.get("cause_hint"))
                    or aev.get("unsafe") is True
                    or aev.get("failed") is True
                    or len(arms_ev) == 1
                )
            )
            record_ev(str(an), aev, attribute=arm_attr)

    out: dict[str, Any] = {}
    if cause_hints:
        out["cause_hints"] = cause_hints
    if attributed:
        out["attributed_arms"] = attributed
    if jlm is not None:
        out["joint_limit_margin_rad"] = round(jlm, 4)
    if arm_margins:
        out["arm_margins"] = arm_margins
    if jlt is not None:
        out["joint_limit_tightest"] = jlt
    return out or None


def _extract_skill_name(tool: str, args: Any, result: Mapping[str, Any]) -> str | None:
    if tool != "read_skill":
        return None
    raw = None
    if isinstance(args, Mapping):
        raw = args.get("path") or args.get("name") or args.get("skill")
    if not raw and isinstance(result.get("path"), str):
        raw = result["path"]
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = raw.strip()
    name = PurePosixPath(cleaned).name if cleaned.startswith("/") else cleaned.lstrip("./")
    if name.endswith(".md"):
        name = name[:-3]
    return name or None


def _arms_open_or_unknown(arms_summary: Mapping[str, Mapping[str, Any]]) -> bool:
    for arm_info in arms_summary.values():
        cmd = arm_info.get("gripper_command")
        if cmd is not None:
            if cmd < 0.5:
                return False
            continue
        grip = arm_info.get("gripper")
        if grip is not None and grip < 0.5:
            return False
    return True


def _classify_boundary(records: Sequence[Mapping[str, Any]]) -> str | None:
    if not records:
        return None
    has_failure = False
    has_exploratory_pulse = False
    has_subtask = False
    has_release = False
    has_capture = False
    has_clear_move = False

    for rec in records:
        tool = str(rec.get("tool") or "")
        fb = rec.get("feedback") or {}
        stop = fb.get("stop_reason")
        call_ok = rec.get("call_ok", True) is not False and not rec.get("error")
        is_grasp_opening_stalled = (
            (tool == "grasp" or fb.get("action") == "grasp") and stop == "opening_stalled"
        )
        if not call_ok or (
            isinstance(stop, str) and stop in FAILURE_STOP_REASONS and not is_grasp_opening_stalled
        ):
            has_failure = True
        if tool in EXPLORATORY_PULSE_TOOLS:
            has_exploratory_pulse = True
        if stop == "subtask_advanced" or (tool == "submit_subtask" and call_ok):
            has_subtask = True
        if (tool == "release" or fb.get("action") == "release") and call_ok:
            if not (isinstance(stop, str) and stop in FAILURE_STOP_REASONS):
                has_release = True
        if tool == "capture_scene" and call_ok and int(rec.get("image_count", 0)) >= 2:
            has_capture = True
        if tool == "move" and call_ok:
            reached = fb.get("pose_reached") is True or fb.get("targets_reached") is True or stop == "pose_reached"
            if reached and _arms_open_or_unknown(rec.get("arms") or {}):
                has_clear_move = True

    if has_subtask:
        return "subtask_advanced"
    if has_release and not has_failure:
        return "release"
    if has_capture and not has_failure:
        return "capture_scene"
    if has_clear_move and not has_failure and not has_exploratory_pulse:
        return "clear_transit"
    return None


def _build_legacy_fact_row(
    *,
    tool: str,
    args: Any,
    result: Mapping[str, Any],
    unwrapped_text: str | None,
    texts: Sequence[str],
    state: Mapping[str, Any],
    feedback: Mapping[str, Any],
    sv: Any,
    step: Any,
) -> dict[str, Any]:
    arm = (state.get("arms") or {}).get("arm") or {}
    row: dict[str, Any] = {"tool": tool, "args": args}
    for key in ("call_ok", "error", "snapshot_id", "remaining_steps"):
        if key in result:
            row[key] = result[key]
    if sv is not None:
        row["state_version"] = sv
    if step is not None:
        row["step"] = step
    if arm.get("control_pose"):
        row["measured_pose"] = arm["control_pose"]
    elif arm.get("pose"):
        row["measured_pose"] = arm["pose"]
    for key in ("gripper", "gripper_command"):
        if key in arm:
            row[key] = arm[key]
    if len(state.get("arms") or {}) > 1:
        row["arms"] = state["arms"]
    for key in (
        "targets_reached",
        "pose_reached",
        "action",
        "no_execution",
        "stop_reason",
        "steps_executed",
        "grasp_acquired",
    ):
        if key in feedback:
            row[key] = feedback[key]
    if "geometry" in result:
        row["geometry"] = result["geometry"]
    if not result:
        plain = unwrapped_text if unwrapped_text is not None else "\n".join(texts)
        row["output"] = plain
        if is_plain_text_error(plain, exempt_from_body_scan=(tool in _PLAIN_ERROR_BODY_EXEMPT_TOOLS)):
            row["call_ok"] = False
            row["error"] = compact_error_text(plain)
    return row


def _select_scene_frames(group: Sequence[KeyframeCandidate], limit: int) -> list[KeyframeCandidate]:
    if not group or limit <= 0:
        return []
    primary = [f for f in group if is_primary_scene_camera(str(f.label.get("camera", "")))]
    if primary:
        return primary[:limit]
    non_wrist = [f for f in group if not is_wrist_camera(str(f.label.get("camera", "")))]
    if non_wrist:
        return non_wrist[:limit]
    return list(group[:limit])


def _order_cutoff_frames(group: Sequence[KeyframeCandidate]) -> list[KeyframeCandidate]:
    unique: list[KeyframeCandidate] = []
    seen_cams: set[str] = set()
    for fr in group:
        cam = str(fr.label.get("camera", ""))
        if cam not in seen_cams:
            seen_cams.add(cam)
            unique.append(fr)

    primary_first: list[KeyframeCandidate] = []
    wrist: list[KeyframeCandidate] = []
    other: list[KeyframeCandidate] = []
    for fr in unique:
        cam = str(fr.label.get("camera", ""))
        if is_wrist_camera(cam):
            wrist.append(fr)
        elif not primary_first and is_primary_scene_camera(cam):
            primary_first.append(fr)
        else:
            other.append(fr)
    if not primary_first and other:
        primary_first.append(other.pop(0))
    return [*primary_first, *wrist, *other]


def _subsample_milestones(frames: Sequence[KeyframeCandidate], limit: int) -> list[KeyframeCandidate]:
    if limit <= 0 or not frames:
        return []
    if len(frames) <= limit:
        return list(frames)
    if limit == 1:
        return [frames[-1]]
    n = len(frames)
    return [frames[round(i * (n - 1) / (limit - 1))] for i in range(limit)]


def _select_milestone_frames(
    timeline_entries: Sequence[tuple[int, dict[str, Any], list[KeyframeCandidate]]],
    *,
    milestone_record_keys: frozenset[tuple[int, int]],
    excluded_keys: set[tuple[Any, Any, Any]],
    limit: int,
) -> tuple[list[KeyframeCandidate], dict[tuple[int, int], str]]:
    if limit <= 0 or not timeline_entries:
        return [], {}
    raw_milestones: list[KeyframeCandidate] = []
    milestone_triggers: dict[tuple[int, int], str] = {}
    milestone_record_count = 0

    for idx, (eff_round, rec, call_frames) in enumerate(timeline_entries):
        if rec["record_key"] not in milestone_record_keys:
            continue
        milestone_record_count += 1
        chosen = _select_scene_frames(call_frames, 1)
        used_fallback = False
        if not chosen:
            fallback_nxt: list[KeyframeCandidate] = []
            for nxt_round, nxt_rec, nxt_frames in timeline_entries[idx + 1 :]:
                if nxt_round > eff_round + 1:
                    break
                if not nxt_frames:
                    continue
                nxt_tool = nxt_rec.get("tool")
                if nxt_tool == "capture_scene" or nxt_tool in PHYSICAL_TOOLS:
                    chosen = _select_scene_frames(nxt_frames, 1)
                    break
                if not fallback_nxt:
                    fallback_nxt = _select_scene_frames(nxt_frames, 1)
            if not chosen and fallback_nxt:
                chosen = fallback_nxt
            used_fallback = bool(chosen)
        if chosen:
            fr = chosen[0]
            if used_fallback and fr.label.get("id") != rec.get("eid"):
                milestone_triggers[fr.frame_key] = rec["eid"]
            elif not used_fallback:
                milestone_triggers.pop(fr.frame_key, None)
            raw_milestones.append(fr)

    if milestone_record_count == 0:
        phys_items = [entry for entry in timeline_entries if entry[1].get("tool") in PHYSICAL_TOOLS]
        if len(phys_items) >= 6:
            phys_frames = [_select_scene_frames(cf, 1)[0] for _, _, cf in phys_items if cf]
            if phys_frames:
                mid = len(phys_frames) // 2
                for p_idx in sorted(range(len(phys_frames)), key=lambda i: (abs(i - mid), i)):
                    cand = phys_frames[p_idx]
                    if cand.dedup_key not in excluded_keys:
                        raw_milestones.append(cand)
                        break

    unique_milestones: list[KeyframeCandidate] = []
    seen_m: set[tuple[Any, Any, Any]] = set()
    for fr in raw_milestones:
        dkey = fr.dedup_key
        if dkey in excluded_keys or dkey in seen_m:
            continue
        seen_m.add(dkey)
        unique_milestones.append(fr)
    return _subsample_milestones(unique_milestones, limit), milestone_triggers


def _select_keyframes_legacy(
    prefix_rounds: Sequence[RoundEvidence],
    *,
    chronological: bool = False,
) -> tuple[KeyframeCandidate, ...]:
    last: list[KeyframeCandidate] = []
    landmark: list[KeyframeCandidate] = []
    pair: list[KeyframeCandidate] = []
    for rnd in prefix_rounds:
        by_call: dict[str, list[KeyframeCandidate]] = {}
        for kf in rnd.keyframes:
            by_call.setdefault(str(kf.label.get("id") or ""), []).append(kf)
        for group in by_call.values():
            last = group
            if group[0].domain_meta.get("is_legacy_locate"):
                landmark = group
            if group[0].domain_meta.get("is_multiview_capture"):
                pair = group

    selected: list[KeyframeCandidate] = []
    seen: set[tuple[Any, Any, Any]] = set()
    for slot_name, group in (("landmark", landmark), ("pair", pair), ("latest", last)):
        for kf in group:
            dkey = kf.dedup_key
            if dkey in seen:
                continue
            seen.add(dkey)
            selected.append(replace(kf, slot=slot_name, trigger_eid=None))
    if chronological:
        selected.sort(key=lambda f: f.frame_key)
    return tuple(selected)


def _normalize_tool_name(name: Any) -> str:
    return name.split("__")[-1].lower() if isinstance(name, str) and name else ""


def _parse_output_payload(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        if isinstance(raw.get("text"), str) and set(raw.keys()) <= {"type", "text"}:
            parsed, _ = extract_tool_output_json([raw["text"]])
            return parsed or None
        return raw
    parts = raw if isinstance(raw, list) else [raw]
    texts = [
        p if isinstance(p, str) else p["text"]
        for p in parts
        if isinstance(p, str) or (isinstance(p, dict) and isinstance(p.get("text"), str))
    ]
    if not texts:
        return None
    parsed, _ = extract_tool_output_json(texts)
    return parsed or None


def _is_valid_tool_payload(payload: Mapping[str, Any]) -> bool:
    return (
        payload.get("call_ok", True) is True
        and not payload.get("error")
        and payload.get("isError") is not True
        and payload.get("is_error") is not True
    )


def _extract_manipulation_step_budget(payload: Mapping[str, Any]) -> tuple[int | None, int | None, int | None]:
    state = _as_mapping(payload.get("state"))
    feedback = _as_mapping(payload.get("feedback"))
    status = _as_mapping(payload.get("status"))

    rem: int | None = None
    for container in (payload, state, feedback, status):
        for key in ("remaining_subtask_steps", "remaining_steps"):
            rem = _non_bool_int(container.get(key))
            if rem is not None:
                break
        if rem is not None:
            break
    if rem is None:
        return None, None, None

    total: int | None = None
    for container in (payload, state, status):
        for key in ("max_subtask_steps", "total_steps", "max_steps"):
            total = _non_bool_int(container.get(key))
            if total is not None:
                break
        if total is not None:
            break

    step = (
        _non_bool_int(state.get("native_steps"))
        if _non_bool_int(state.get("native_steps")) is not None
        else (
            _non_bool_int(payload.get("step"))
            if _non_bool_int(payload.get("step")) is not None
            else _non_bool_int(state.get("step"))
        )
    )
    if total is None and rem >= 0 and step is not None and step >= 0:
        total = step + rem
    return rem, total, step


def _iter_output_entries(
    parsed: Mapping[str, Any],
    outer_tool: str,
    call_tools: Mapping[str, str],
) -> list[tuple[str, Mapping[str, Any]]]:
    sub_results = parsed.get("results")
    if isinstance(sub_results, list) and outer_tool in ("wait_for_tools", ""):
        entries: list[tuple[str, Mapping[str, Any]]] = []
        for entry in reversed(sub_results):
            if not isinstance(entry, Mapping):
                continue
            if entry.get("error") or entry.get("isError") is True or entry.get("is_error") is True:
                continue
            sub_payload = _parse_output_payload(entry.get("output"))
            if not sub_payload:
                continue
            sub_tool = _normalize_tool_name(
                entry.get("tool_name") or entry.get("tool") or entry.get("name")
            )
            if not sub_tool and isinstance(entry.get("call_id"), str):
                sub_tool = call_tools.get(entry["call_id"], "")
            entries.append((sub_tool or outer_tool, sub_payload))
        return entries
    return [(outer_tool, parsed)]


def _subtask_step_budget(payload: Mapping[str, Any]) -> tuple[int | None, int | None]:
    state = _as_mapping(payload.get("state"))
    sub_rem: int | None = None
    for container in (payload, state):
        sub_rem = _non_bool_int(container.get("remaining_subtask_steps"))
        if sub_rem is not None:
            break
    if sub_rem is None:
        return None, None
    total: int | None = None
    for container in (payload, state):
        for key in ("max_subtask_steps", "total_steps", "max_steps"):
            total = _non_bool_int(container.get(key))
            if total is not None:
                break
        if total is not None:
            break
    return sub_rem, total


def _collect_call_tools(items: Sequence[Any], start: int) -> tuple[dict[str, str], bool]:
    call_tools: dict[str, str] = {}
    has_terminal_tool = False
    for idx in range(start, len(items)):
        item = items[idx]
        if isinstance(item, Mapping) and item.get("type") in CALL_TYPES:
            cid = item.get("call_id")
            tname = _normalize_tool_name(item.get("name"))
            if isinstance(cid, str) and cid and tname:
                call_tools[cid] = tname
                if tname in _TERMINAL_ENVELOPE_TOOLS:
                    has_terminal_tool = True
    return call_tools, has_terminal_tool


def _finalized_liveness_for_entry(
    entry_tool: str,
    payload: Mapping[str, Any],
    remaining: int | None,
    total: int | None,
    steps_taken: int | None,
) -> EpisodeLiveness | None:
    if entry_tool == "finish" and payload.get("submitted") is True:
        if remaining is None:
            rem, tot, stp = _extract_manipulation_step_budget(payload)
            if rem is not None:
                remaining, total, steps_taken = rem, tot, stp
        return EpisodeLiveness(
            phase="finalized",
            is_terminal=True,
            terminal_reason="finish",
            remaining_steps=remaining,
            total_steps=total,
            steps_taken=steps_taken,
            should_skip_handoff=True,
        )
    if entry_tool == "submit_subtask" and payload.get("ended") is True:
        if remaining is None:
            rem, tot, stp = _extract_manipulation_step_budget(payload)
            if rem is not None:
                remaining, total, steps_taken = rem, tot, stp
            else:
                sub_rem, sub_tot = _subtask_step_budget(payload)
                if sub_rem is not None:
                    remaining, total = sub_rem, sub_tot
        return EpisodeLiveness(
            phase="finalized",
            is_terminal=True,
            terminal_reason="submit_subtask",
            remaining_steps=remaining,
            total_steps=total,
            steps_taken=steps_taken,
            should_skip_handoff=True,
        )
    return None


def inspect_manipulation_liveness(
    items: Sequence[Any],
    start: int = 0,
) -> EpisodeLiveness:
    """Inspect manipulation episode liveness and remaining step budget from ``items[start:]``."""
    call_tools, has_terminal_tool = _collect_call_tools(items, start)
    remaining: int | None = None
    total: int | None = None
    steps_taken: int | None = None
    env_ended = False
    env_done = False

    for idx in range(len(items) - 1, start - 1, -1):
        item = items[idx]
        if not isinstance(item, Mapping) or item.get("type") not in OUTPUT_TYPES:
            continue
        if item.get("isError") is True or item.get("is_error") is True:
            continue
        cid = item.get("call_id")
        tool_name = call_tools.get(cid, "") if isinstance(cid, str) else ""
        if env_done:
            if not has_terminal_tool:
                break
            if tool_name not in _TERMINAL_ENVELOPE_TOOLS:
                continue

        parsed = _parse_output_payload(item.get("output"))
        if not parsed:
            continue

        for entry_tool, payload in _iter_output_entries(parsed, tool_name, call_tools):
            if not _is_valid_tool_payload(payload):
                continue
            finalized = _finalized_liveness_for_entry(
                entry_tool, payload, remaining, total, steps_taken
            )
            if finalized is not None:
                return finalized
            if env_done:
                continue
            if entry_tool == "submit_subtask" and payload.get("ended") is False:
                if remaining is None:
                    sub_rem, sub_tot = _subtask_step_budget(payload)
                    if sub_rem is not None:
                        remaining, total = sub_rem, sub_tot
                        if sub_rem <= 0:
                            env_ended = True
                env_done = True
                continue

            rem, tot, stp = _extract_manipulation_step_budget(payload)
            state = payload.get("state")
            feedback = payload.get("feedback")
            ended_flag = (
                payload.get("ended") is True
                or (isinstance(state, Mapping) and state.get("ended") is True)
                or (isinstance(feedback, Mapping) and feedback.get("stop_reason") == "native_end")
                or (rem is not None and rem <= 0)
            )
            if rem is not None:
                remaining, total, steps_taken = rem, tot, stp
            if ended_flag:
                env_ended = True
            if rem is not None or ended_flag:
                env_done = True

        if env_done and not has_terminal_tool:
            break

    return EpisodeLiveness(
        phase="env_ended" if env_ended else "active",
        is_terminal=env_ended,
        terminal_reason="env_ended" if env_ended else None,
        remaining_steps=remaining,
        total_steps=total,
        steps_taken=steps_taken,
        should_skip_handoff=env_ended,
    )


class ManipulationMemoryAdapter:
    """Layer 2 manipulation implementation of :class:`MemoryDomainAdapter`."""

    name: str = "manipulation"
    boundary_priority: tuple[str, ...] = (
        "subtask_advanced",
        "release",
        "capture_scene",
        "clear_transit",
    )
    auxiliary_prompts: AuxiliaryPromptTemplates = MANIPULATION_AUXILIARY_PROMPTS

    def __init__(self, *, timeline_cache_size: int = 8) -> None:
        self._timeline_lock = Lock()
        self._timeline_cache: OrderedDict[tuple[str, ...], ManipulationTimelineState] = OrderedDict()
        self._timeline_cache_size = max(1, int(timeline_cache_size))

    def get_timeline(self, prefix_rounds: Sequence[RoundEvidence]) -> ManipulationTimelineState:
        """Return cached single-pass :class:`ManipulationTimelineState` for ``prefix_rounds``."""
        if not prefix_rounds:
            return build_manipulation_timeline(())
        key = tuple(
            rnd.round_digest if rnd.round_digest else f"r{rnd.round_index}:{len(rnd.records)}"
            for rnd in prefix_rounds
        )
        # Only cache when every round has a non-empty content digest to prevent stale hits on synthetic rounds.
        cacheable = all(bool(rnd.round_digest) for rnd in prefix_rounds)
        if cacheable:
            with self._timeline_lock:
                hit = self._timeline_cache.get(key)
                if hit is not None:
                    self._timeline_cache.move_to_end(key)
                    return hit
        state = build_manipulation_timeline(prefix_rounds)
        if cacheable:
            with self._timeline_lock:
                self._timeline_cache[key] = state
                if len(self._timeline_cache) > self._timeline_cache_size:
                    self._timeline_cache.popitem(last=False)
        return state

    def extract_round(
        self,
        round_index: int,
        round_digest: str,
        round_items: Sequence[Mapping[str, Any]],
        *,
        tool_metadata: Mapping[str, ToolMetadata] = {},
        image_hash_fn: Callable[[Mapping[str, Any]], str] = image_hash,
    ) -> RoundEvidence:
        calls: dict[str, Mapping[str, Any]] = {}
        facts: dict[str, Any] = {}
        visible: list[dict[str, Any]] = []
        records: list[ToolCallRecord] = []
        domain_records: list[dict[str, Any]] = []
        keyframes: list[KeyframeCandidate] = []
        assistant_texts: list[str] = []
        refresh = False
        has_physical = False
        has_initial_scene = False
        frame_seq = 0

        for item in round_items:
            if is_continuation_nudge(item):
                assistant_texts.clear()
            if item.get("role") == "assistant" and item.get("type") != "reasoning":
                visible.append(text_part("Recorded actor message: " + text_from(item)))
                pub_text = public_assistant_text(item)
                if pub_text.strip():
                    assistant_texts.append(pub_text)
            item_type = item.get("type")
            if item_type in CALL_TYPES:
                calls[str(item["call_id"])] = item
                continue
            if item_type not in OUTPUT_TYPES:
                continue

            call_id = str(item["call_id"])
            call = calls[call_id]
            tool = str(call["name"]).split("__")[-1]
            meta = tool_metadata.get(tool)
            tags = meta.tags if meta is not None else frozenset()
            raw_output = item["output"]
            raw_parts = raw_output if isinstance(raw_output, list) else [raw_output]
            parts = [p if isinstance(p, dict) else text_part(str(p)) for p in raw_parts]
            texts = [p["text"] for p in parts if isinstance(p.get("text"), str)]
            result, unwrapped_text = extract_tool_output_json(texts)
            state = _as_mapping(result.get("state"))
            feedback = _as_mapping(result.get("feedback"))

            call_seq = len(records)
            eid = f"r{round_index}.{call_seq + 1}"
            args = call.get("arguments", call.get("input"))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass

            sv = result.get("state_version") if "state_version" in result else state.get("state_version")
            step = state["native_steps"] if "native_steps" in state else result.get("step")
            row = _build_legacy_fact_row(
                tool=tool,
                args=args,
                result=result,
                unwrapped_text=unwrapped_text,
                texts=texts,
                state=state,
                feedback=feedback,
                sv=sv,
                step=step,
            )
            facts[eid] = row

            arms_summary = _extract_arms_summary(state, feedback)
            stop_ev = _extract_stop_evidence(feedback)
            anchors, locate_valid = extract_anchors(
                tool, args, result, eid, sv, call_ok=bool(row.get("call_ok", True))
            )
            locate_method = (
                result.get("method") or (args.get("method") if isinstance(args, dict) else None)
                if tool == "locate"
                else ("ground_target" if tool == "ground_target" else None)
            )
            ws_alert = feedback.get("working_state_alert") or result.get("working_state_alert")
            images = [p for p in parts if p.get("type") == "input_image"]
            domain_rec: dict[str, Any] = {
                "eid": eid,
                "round": round_index,
                "record_key": (round_index, call_seq),
                "tool": tool,
                "args": args,
                "call_ok": row.get("call_ok", True),
                "error": row.get("error"),
                "snapshot_id": result.get("snapshot_id"),
                "state_version": sv if sv is not None else result.get("image_state_version"),
                "step": step,
                "remaining_steps": result.get("remaining_steps"),
                "arms": arms_summary,
                "feedback": {
                    k: feedback[k]
                    for k in (
                        "action",
                        "stop_reason",
                        "pose_reached",
                        "targets_reached",
                        "steps_executed",
                        "grasp_acquired",
                        "no_execution",
                    )
                    if k in feedback
                },
                "stop_evidence": stop_ev,
                "working_state_alert": ws_alert if isinstance(ws_alert, dict) else None,
                "anchors": anchors,
                "locate_method": locate_method,
                "locate_valid": locate_valid,
                "skill_read": _extract_skill_name(tool, args, result) if row.get("call_ok", True) is not False else None,
                "image_count": len(images),
            }
            domain_records.append(domain_rec)

            if tool in PHYSICAL_TOOLS:
                has_physical = True
            if tool in INITIAL_SCENE_TOOLS:
                has_initial_scene = True

            refresh |= bool(
                row.get("error")
                or row.get("call_ok") is False
                or row.get("stop_reason") in FAILURE_STOP_REASONS
                or row.get("action") in {"grasp", "release"}
                or row.get("grasp_acquired")
            )
            visible.append(text_part(compact({eid: row})))
            visible.extend(text_part(t) for t in texts)

            raw_cams = result.get("image_cameras")
            cams = list(raw_cams) if isinstance(raw_cams, (list, tuple)) else []
            is_legacy_locate = tool == "locate" and bool((row.get("geometry") or {}).get("valid"))
            is_multiview = tool == "capture_scene" and len(images) >= 2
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
                        tool_name=tool,
                        camera=cam,
                        image_hash=sha,
                        image_block=part,
                        label=label,
                        state_version=_non_bool_int(domain_rec["state_version"]),
                        step_index=_non_bool_int(step),
                        domain_tags=tags,
                        domain_meta={
                            "locate_method": locate_method,
                            "locate_valid": locate_valid,
                            "is_legacy_locate": is_legacy_locate,
                            "is_multiview_capture": is_multiview,
                            "is_initial_scene_tool": tool in INITIAL_SCENE_TOOLS,
                            "is_physical_action": tool in PHYSICAL_TOOLS,
                        },
                    )
                )
                frame_seq += 1

            records.append(
                ToolCallRecord(
                    round_index=round_index,
                    call_seq=call_seq,
                    eid=eid,
                    call_id=call_id,
                    tool_name=tool,
                    arguments=args,
                    output_payload=result or None,
                    call_ok=row.get("call_ok", True) is not False and not row.get("error"),
                    error=str(row["error"]) if row.get("error") else None,
                    state_version=_non_bool_int(domain_rec["state_version"]),
                    step_index=_non_bool_int(step),
                    tags=tags,
                    domain_payload=domain_rec,
                )
            )

        boundary = _classify_boundary(domain_records)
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
            boundary_kinds=frozenset({boundary}) if boundary else frozenset(),
            boundary_kind=boundary,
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
        del tool_metadata
        if (pin_head_until_tool is None and requested_head_rounds <= 0) or not rounds:
            return 0
        if pin_head_until_tool is None:
            target = min(len(rounds), requested_head_rounds)
            candidates = list(range(target, 0, -1))
        else:
            cap = requested_head_rounds if requested_head_rounds > 0 else _ADAPTIVE_HEAD_SCAN_CAP
            scan_limit = min(len(rounds), cap)
            target_round = 0
            scene_img: list[int] = []
            scene_any: list[int] = []
            for idx in range(scan_limit):
                rnd = rounds[idx]
                if rnd.has_physical_action or any(r.tool_name in PHYSICAL_TOOLS for r in rnd.records):
                    break
                rnum = rnd.round_index
                saw_scene_any = False
                saw_scene_img = False
                hit_target = False
                for rec in rnd.records:
                    if not rec.call_ok:
                        continue
                    has_img = int(rec.domain_payload.get("image_count", 0)) >= 1
                    if rec.tool_name in INITIAL_SCENE_TOOLS:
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

    def inspect_liveness(
        self,
        rounds: Sequence[RoundEvidence],
        *,
        raw_items: Sequence[Any] = (),
        segment_start: int = 0,
        tool_metadata: Mapping[str, ToolMetadata] = {},
    ) -> EpisodeLiveness:
        del tool_metadata
        if raw_items:
            return inspect_manipulation_liveness(raw_items, segment_start)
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
                finalized = _finalized_liveness_for_entry(
                    rec.tool_name, payload, remaining, total, steps_taken
                )
                if finalized is not None:
                    return finalized
                if env_done:
                    continue
                if rec.tool_name == "submit_subtask" and payload.get("ended") is False:
                    if remaining is None:
                        sub_rem, sub_tot = _subtask_step_budget(payload)
                        if sub_rem is not None:
                            remaining, total = sub_rem, sub_tot
                            if sub_rem <= 0:
                                env_ended = True
                    env_done = True
                    continue
                rem, tot, stp = _extract_manipulation_step_budget(payload)
                state = payload.get("state")
                feedback = payload.get("feedback")
                ended_flag = (
                    payload.get("ended") is True
                    or (isinstance(state, Mapping) and state.get("ended") is True)
                    or (
                        isinstance(feedback, Mapping)
                        and feedback.get("stop_reason") == "native_end"
                    )
                    or (rem is not None and rem <= 0)
                )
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
        if legacy:
            return _select_keyframes_legacy(prefix_rounds, chronological=chronological)

        timeline_state = self.get_timeline(prefix_rounds)
        initial_scene: list[KeyframeCandidate] = []
        first_any: list[KeyframeCandidate] = []
        latest_locate: list[KeyframeCandidate] = []
        latest_multiview: list[KeyframeCandidate] = []
        latest_cutoff_state: list[KeyframeCandidate] = []
        latest_any: list[KeyframeCandidate] = []
        frame_order: dict[tuple[int, int], tuple[int, int]] = {}
        frames_by_eid: dict[str, list[KeyframeCandidate]] = {}
        call_seq = 0

        for idx, rnd in enumerate(prefix_rounds, 1):
            eff_round = rnd.round_index if rnd.round_index else idx
            if eff_round in skip_rounds:
                continue
            by_call: dict[str, list[KeyframeCandidate]] = {}
            for kf in rnd.keyframes:
                eid = str(kf.label.get("id") or "")
                by_call.setdefault(eid, []).append(kf)
            for eid, group in by_call.items():
                frames_by_eid[eid] = group
                for kf in group:
                    frame_order[kf.frame_key] = (eff_round, call_seq)
                call_seq += 1
                meta = group[0].domain_meta
                if not first_any:
                    first_any = group
                if not initial_scene and meta.get("is_initial_scene_tool"):
                    initial_scene = group
                latest_any = group
                if (
                    meta.get("is_physical_action")
                    or meta.get("is_multiview_capture")
                    or meta.get("is_initial_scene_tool")
                ):
                    latest_cutoff_state = group
                if meta.get("locate_valid") and group[0].tool_name in ("locate", "ground_target"):
                    latest_locate = group
                if meta.get("is_multiview_capture"):
                    latest_multiview = group

        cap = max_keyframes
        slot1_limit = 1 if (cap is not None and cap <= 3) else 2
        slot1 = _select_scene_frames(initial_scene or first_any, slot1_limit) if preserve_initial_frame else []
        slot2 = latest_locate[:2]
        slot3 = _select_scene_frames(latest_multiview, 2) if latest_multiview else []
        slot4_unique = _order_cutoff_frames(latest_cutoff_state or latest_any)

        pinned_set = set(pinned_frame_keys)
        if pinned_set:
            slot1 = [f for f in slot1 if f.dedup_key not in pinned_set]
            slot2 = [f for f in slot2 if f.dedup_key not in pinned_set]
            slot3 = [f for f in slot3 if f.dedup_key not in pinned_set]
            slot4_unique = [f for f in slot4_unique if f.dedup_key not in pinned_set]

        if cap is None:
            slot4_limit = len(slot4_unique)
        else:
            n_slot1 = len(slot1)
            min_locate = 0 if not slot2 else (2 if cap - n_slot1 - len(slot4_unique) >= 2 else 1)
            slot4_limit = min(len(slot4_unique), max(1, cap - n_slot1 - min_locate))
        slot4_primary = slot4_unique[:slot4_limit]
        slot4_overflow = slot4_unique[slot4_limit:]

        timeline_entries = [
            (
                int(rec.get("round") or 0),
                rec,
                frames_by_eid.get(str(rec.get("eid") or ""), []),
            )
            for rec in timeline_state.records
            if int(rec.get("round") or 0) not in skip_rounds
        ]
        s1_s4_keys = {f.dedup_key for f in [*slot1, *slot4_primary]} | pinned_set
        slot_m, milestone_triggers = _select_milestone_frames(
            timeline_entries,
            milestone_record_keys=timeline_state.milestone_record_keys,
            excluded_keys=s1_s4_keys,
            limit=max_milestone_keyframes,
        )

        slot4_all_keys = {f.dedup_key for f in slot4_unique}
        slot3_dedup = [f for f in slot3 if f.dedup_key not in slot4_all_keys]
        selected_keys: set[tuple[Any, Any, Any]] = set()
        kept_per_slot: dict[Any, list[KeyframeCandidate]] = {1: [], "M": [], 2: [], 3: [], 4: []}

        for slot_id, candidates in (
            (1, slot1),
            (4, slot4_primary),
            (2, slot2),
            ("M", slot_m),
            (3, slot3_dedup),
            (4, slot4_overflow),
        ):
            active = candidates
            if slot_id == "M" and candidates:
                avail = [f for f in candidates if f.dedup_key not in selected_keys]
                active = _subsample_milestones(avail, max(0, cap - len(selected_keys))) if cap is not None else avail
            for fr in active:
                if cap is not None and len(selected_keys) >= cap:
                    break
                dkey = fr.dedup_key
                if dkey in selected_keys:
                    continue
                selected_keys.add(dkey)
                kept_per_slot[slot_id].append(fr)

        selected: list[KeyframeCandidate] = []
        for slot_id in (1, "M", 2, 3, 4):
            slot_name = _V2_SLOT_NAMES[slot_id]
            for fr in kept_per_slot[slot_id]:
                trig = milestone_triggers.get(fr.frame_key) if slot_id == "M" else None
                selected.append(replace(fr, slot=slot_name, trigger_eid=trig))
        # Stable sort by (eff_round, call_seq) preserves intra-call camera ordering
        # produced by _order_cutoff_frames / _select_scene_frames ([primary, wrist, other]).
        selected.sort(key=lambda f: frame_order.get(f.frame_key, (f.round_index, 0)))
        return tuple(selected)

    def render_structured_facts(
        self,
        ctx: MemoryRenderContext,
    ) -> MemoryRenderResult:
        timeline = self.get_timeline(ctx.prefix_rounds)
        if ctx.card_layout == "interleaved_timeline":
            segments, plain_text, cited = render_interleaved_timeline(
                timeline,
                ctx.selected_keyframes,
                skip_note_rounds=ctx.skip_note_rounds,
            )
            return MemoryRenderResult(
                plain_text=plain_text,
                cited_evidence_ids=cited,
                segments=segments,
            )
        plain_text, cited = render_structured_card(
            timeline,
            skip_note_rounds=ctx.skip_note_rounds,
        )
        return MemoryRenderResult(
            plain_text=plain_text,
            cited_evidence_ids=cited,
        )


def register_manipulation_adapters() -> None:
    """Register manipulation memory & telemetry adapters into Layer 1 registries."""
    register_memory_domain_adapter("manipulation", ManipulationMemoryAdapter)
    from pi_rua.embodied.presentation import register_embodied_presentation_adapters

    register_embodied_presentation_adapters()


__all__ = [
    "MANIPULATION_AUXILIARY_PROMPTS",
    "ManipulationMemoryAdapter",
    "inspect_manipulation_liveness",
    "register_manipulation_adapters",
]
