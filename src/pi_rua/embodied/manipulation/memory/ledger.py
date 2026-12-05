"""State snapshot, physical milestone ledger, failure/taboo ledger, and text_then_frames card."""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from pi_rua.embodied.manipulation.memory.anchors import render_spatial_anchors
from pi_rua.embodied.manipulation.memory.gripper_status import is_empty_grasp_arm
from pi_rua.embodied.manipulation.memory.note_filter import render_archived_agent_notes
from pi_rua.embodied.manipulation.memory.timeline import (
    PHYSICAL_TOOLS,
    ManipulationTimelineState,
    acted_arms_for_record,
    fmt_vec,
    is_executed_grasp,
    is_motion_failure_stop,
    truncate_note,
)

_MAX_MILESTONES = 16
_MAX_PINNED_EARLIER_GRASP_RELEASE = 4
_MAX_FAILURE_GROUPS = 12
_MAX_ALERTS = 4
_JOINT_MARGIN_DISPLAY_THRESHOLD_RAD = 0.25
_MAX_CALL_ERROR_HINT_CHARS = 80
_ERROR_FLOAT_RE = re.compile(r"[-−+]?\d+\.\d+")


def _quantize_xyz(pt: Sequence[float] | None, step: float = 0.04) -> tuple[int, int, int] | None:
    if not pt or len(pt) < 3:
        return None
    return (round(pt[0] / step), round(pt[1] / step), round(pt[2] / step))


def _format_arm_state(arm_name: str, info: Mapping[str, Any], *, include_status: bool = False) -> str:
    parts = [arm_name]
    if "pos" in info:
        parts.append(f"pos={fmt_vec(info['pos'])}")
    if "rpy" in info:
        parts.append(f"rpy={fmt_vec(info['rpy'])}")
    grip = info.get("gripper")
    grip_cmd = info.get("gripper_command")
    raw_status = info.get("opening_status") if include_status else None
    status = raw_status if raw_status and raw_status != "unavailable" else None
    if grip is not None:
        g_str = f"grip={grip:.3f}"
        if status:
            g_str += f"({status})"
        elif (
            grip_cmd is not None
            and abs(grip - grip_cmd) > 0.15
            and not (info.get("opening_m") is None and grip <= 0.19 and grip_cmd <= 0.1)
        ):
            g_str += f"(cmd={grip_cmd:.2f})"
        parts.append(g_str)
    elif status:
        parts.append(f"opening={status}")
    if "opening_m" in info:
        parts.append(f"open={info['opening_m']:.4f}m")
    if include_status and info.get("pose_reached") is False and "position_error_m" in info:
        parts.append(f"err={info['position_error_m']:.3f}m")
    return " ".join(parts)


def _format_arms_line(arms: Mapping[str, Any], *, include_status: bool = False) -> str:
    if not arms:
        return "none"
    return "; ".join(
        _format_arm_state(name, info, include_status=include_status)
        for name, info in arms.items()
    )


def _extract_explicit_move_positions(rec: Mapping[str, Any]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    args = rec.get("args")
    if not isinstance(args, dict):
        return out
    targets = args.get("targets")
    if isinstance(targets, list):
        for entry in targets:
            if not isinstance(entry, dict):
                continue
            arm = str(entry.get("arm") or "arm")
            pos = entry.get("position") or entry.get("pose")
            if isinstance(pos, (list, tuple)) and len(pos) >= 3:
                try:
                    out[arm] = [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3)]
                except (TypeError, ValueError):
                    pass
    else:
        pos = args.get("position") or args.get("pose")
        if isinstance(pos, (list, tuple)) and len(pos) >= 3:
            arm = str(args.get("arm") or "arm")
            try:
                out[arm] = [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3)]
            except (TypeError, ValueError):
                pass
    return out


def _extract_move_targets(rec: Mapping[str, Any]) -> dict[str, list[float]]:
    out = _extract_explicit_move_positions(rec)
    for arm_name, info in (rec.get("arms") or {}).items():
        if arm_name not in out and isinstance(info.get("target_pos"), list):
            out[arm_name] = info["target_pos"]
    return out


def _fmt_compact_axis_component(value: float) -> str:
    rounded = round(value, 2)
    if abs(rounded) == 0.0:
        return "0"
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


def _format_rotate_axis(raw_axis: Any, angle: float) -> tuple[str | None, float]:
    if isinstance(raw_axis, (list, tuple)) and len(raw_axis) >= 3:
        if any(isinstance(raw_axis[i], bool) or not isinstance(raw_axis[i], (int, float)) for i in range(3)):
            return None, angle
        ax, ay, az = float(raw_axis[0]), float(raw_axis[1]), float(raw_axis[2])
        if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)):
            return None, angle
        norm = math.hypot(ax, ay, az)
        if norm <= 1e-12:
            return None, angle
        ux, uy, uz = ax / norm, ay / norm, az / norm
        for label, comp in (("x", ux), ("y", uy), ("z", uz)):
            if abs(comp) >= 1.0 - 1e-5:
                return label, (-angle if comp < 0 else angle)
        return "[" + ",".join(_fmt_compact_axis_component(v) for v in (ux, uy, uz)) + "]", angle
    if isinstance(raw_axis, str):
        cleaned = raw_axis.strip().lower()
        if cleaned in ("x", "y", "z", "+x", "+y", "+z", "-x", "-y", "-z"):
            if cleaned.startswith("-"):
                return cleaned[1:], -angle
            return (cleaned[1:] if cleaned.startswith("+") else cleaned), angle
        return (cleaned or None), angle
    return None, angle


def _format_rotate_spec(rot: Any) -> str | None:
    if not isinstance(rot, dict):
        return None
    raw_angle = rot.get("angle_rad")
    if isinstance(raw_angle, bool) or not isinstance(raw_angle, (int, float)):
        return None
    angle = float(raw_angle)
    if not math.isfinite(angle):
        return None
    axis_str, angle = _format_rotate_axis(rot.get("axis"), angle)
    if not axis_str:
        return None
    if abs(angle) < 5e-3:
        angle = 0.0
    frame_suffix = ",local" if rot.get("frame") == "local" else ""
    return f"{axis_str},{angle:+.2f}rad{frame_suffix}"


def _extract_move_rotations(rec: Mapping[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    args = rec.get("args")
    if not isinstance(args, dict):
        return out
    targets = args.get("targets")
    if isinstance(targets, list):
        for entry in targets:
            if not isinstance(entry, dict):
                continue
            rot_str = _format_rotate_spec(entry.get("rotate"))
            if rot_str is not None:
                out[str(entry.get("arm") or "arm")] = rot_str
    else:
        rot_str = _format_rotate_spec(args.get("rotate"))
        if rot_str is not None:
            out[str(args.get("arm") or "arm")] = rot_str
    return out


def render_state_snapshot(
    timeline: ManipulationTimelineState,
    *,
    cited: list[str],
) -> list[str]:
    """Render Section 1 (Initial & Cutoff Robot State Snapshot)."""
    lines = ["[1. Robot State Snapshot]"]
    initial_rec = None
    cutoff_rec = None
    latest_remaining = None
    latest_step = None
    latest_sv = None

    for rec in timeline.records:
        if rec.get("remaining_steps") is not None:
            latest_remaining = rec["remaining_steps"]
        if rec.get("step") is not None:
            latest_step = rec["step"]
        if rec.get("state_version") is not None:
            latest_sv = rec["state_version"]
        if rec.get("arms"):
            if initial_rec is None or (rec.get("step") == 0 and initial_rec.get("step") != 0):
                initial_rec = rec
            cutoff_rec = rec

    if initial_rec is not None:
        cited.append(initial_rec["eid"])
        i_meta = []
        if initial_rec.get("step") is not None:
            i_meta.append(f"step={initial_rec['step']}")
        if initial_rec.get("state_version") is not None:
            i_meta.append(f"sv={initial_rec['state_version']}")
        header = f"Initial ({', '.join(i_meta)})" if i_meta else "Initial"
        lines.append(f"- {header}: {_format_arms_line(initial_rec['arms'])}")
    else:
        lines.append("- Initial: unavailable")

    if cutoff_rec is not None:
        cited.append(cutoff_rec["eid"])
        c_meta = [f"round={timeline.cutoff_round}"]
        step_val = cutoff_rec.get("step") if cutoff_rec.get("step") is not None else latest_step
        sv_val = cutoff_rec.get("state_version") if cutoff_rec.get("state_version") is not None else latest_sv
        if step_val is not None:
            c_meta.append(f"step={step_val}")
        if sv_val is not None:
            c_meta.append(f"sv={sv_val}")
        if latest_remaining is not None:
            c_meta.append(f"remaining_steps={latest_remaining}")
        lines.append(f"- Cutoff ({', '.join(c_meta)}): {_format_arms_line(cutoff_rec['arms'], include_status=True)}")
    else:
        lines.append(f"- Cutoff (round={timeline.cutoff_round}): unavailable")
    return lines


def _format_move_milestone(rec: Mapping[str, Any], err_tag: str, sv_str: str) -> str:
    eid = rec["eid"]
    fb = rec.get("feedback") or {}
    arms = rec.get("arms") or {}
    explicit_positions = _extract_explicit_move_positions(rec)
    rotations = _extract_move_rotations(rec)
    targets = _extract_move_targets(rec)
    if explicit_positions or rotations or targets:
        ordered_arms: list[str] = []
        args = rec.get("args")
        if isinstance(args, dict) and isinstance(args.get("targets"), list):
            for entry in args["targets"]:
                if isinstance(entry, dict):
                    arm_name = str(entry.get("arm") or "arm")
                    if arm_name not in ordered_arms and (
                        arm_name in explicit_positions or arm_name in rotations or arm_name in targets
                    ):
                        ordered_arms.append(arm_name)
        for arm_name in (*explicit_positions, *rotations, *targets):
            if arm_name not in ordered_arms:
                ordered_arms.append(arm_name)
        parts = [
            f"{a}->{fmt_vec(explicit_positions[a])}+rot({rotations[a]})"
            if (a in explicit_positions and a in rotations)
            else (
                f"{a} rotate({rotations[a]})"
                if a in rotations
                else f"{a}->{fmt_vec(targets[a])}"
            )
            for a in ordered_arms
        ]
        tgt_str = ", ".join(parts)
    elif arms:
        tgt_str = ", ".join(f"{a}@{fmt_vec(i['pos'])}" for a, i in arms.items() if "pos" in i)
    else:
        tgt_str = ""
    stop = fb.get("stop_reason")
    outcome = stop or ("reached" if fb.get("pose_reached") or fb.get("targets_reached") else "done")
    if outcome == "pose_reached":
        outcome = "reached"
    max_err = max((i["position_error_m"] for i in arms.values() if "position_error_m" in i), default=None)
    max_ang_err = max((i["orientation_error_rad"] for i in arms.values() if "orientation_error_rad" in i), default=None)
    err_m = f" err={max_err:.3f}m" if outcome != "reached" and max_err is not None else ""
    ang_err_m = (
        f" ang_err={max_ang_err:.2f}rad"
        if outcome != "reached" and max_ang_err is not None and max_ang_err >= 0.05
        else ""
    )
    return f"- {eid} move({tgt_str}) {outcome}{err_m}{ang_err_m}{err_tag}{sv_str}"


def _format_gripper_milestone(rec: Mapping[str, Any], err_tag: str, sv_str: str) -> str:
    eid = rec["eid"]
    tool = rec["tool"]
    fb = rec.get("feedback") or {}
    arms = rec.get("arms") or {}
    raw_args = rec.get("args")
    args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
    targets = args.get("targets")
    target_arms = args.get("arms")
    if isinstance(targets, list) and targets:
        arm_names = [
            str(entry["arm"])
            for entry in targets
            if isinstance(entry, dict) and isinstance(entry.get("arm"), str) and entry["arm"]
        ]
    elif isinstance(target_arms, list) and target_arms:
        arm_names = [str(a) for a in target_arms]
    elif isinstance(arm_arg := args.get("arm"), str):
        arm_names = [arm_arg]
    else:
        arm_names = list(arms.keys())
    if not arm_names:
        arm_names = list(arms.keys())
    details: list[str] = []
    executed_grasp = tool == "grasp" and is_executed_grasp(rec, fb)
    for arm in arm_names or ["arm"]:
        info = arms.get(arm) or {}
        st = info.get("opening_status")
        pos = fmt_vec(info["pos"]) if "pos" in info else None
        tag = arm
        if st:
            tag += f"={st}"
            if executed_grasp and is_empty_grasp_arm(info):
                tag += "[EMPTY]"
        if pos:
            tag += f"@{pos}"
        details.append(tag)
    return f"- {eid} {tool}({', '.join(details)}){err_tag}{sv_str}"


def format_milestone(rec: Mapping[str, Any]) -> str:
    """Format one physical action record into a compact milestone line."""
    eid = rec["eid"]
    tool = rec["tool"]
    fb = rec.get("feedback") or {}
    sv = rec.get("state_version")
    sv_str = f" (sv={sv})" if sv is not None else ""
    stop = fb.get("stop_reason")
    err_tag = (
        f" error={rec['error']}"
        if rec.get("error")
        else (" call_failed" if rec.get("call_ok") is False else "")
    )
    if stop == "subtask_advanced" or tool == "submit_subtask":
        return f"- {eid} SUBTASK_ADVANCED{err_tag}{sv_str}"
    if tool == "move":
        return _format_move_milestone(rec, err_tag, sv_str)
    if tool in ("grasp", "release"):
        return _format_gripper_milestone(rec, err_tag, sv_str)
    if tool == "hold":
        steps = fb.get("steps_executed")
        s_part = f"steps={steps}" if steps is not None else ""
        return f"- {eid} hold({s_part}){err_tag}{sv_str}"
    return f"- {eid} {tool}{err_tag}{sv_str}"


def select_milestones(
    timeline: ManipulationTimelineState,
) -> tuple[list[dict[str, Any]], int, str]:
    """Select bounded physical milestones + exploratory call summary using precomputed timeline."""
    physical: list[dict[str, Any]] = []
    exploratory_counts: dict[str, int] = {}

    for rec in timeline.records:
        tool = rec["tool"]
        if tool in PHYSICAL_TOOLS:
            physical.append(rec)
        else:
            if tool == "locate":
                method = rec.get("locate_method") or "locate"
                if method == "epipolar":
                    key = "epipolar"
                elif not rec.get("locate_valid"):
                    key = f"invalid_{method}"
                else:
                    key = f"locate_{method}"
            else:
                key = tool
            exploratory_counts[key] = exploratory_counts.get(key, 0) + 1

    exp_total = sum(exploratory_counts.values())
    if exp_total:
        top_exp = ", ".join(
            f"{k}:{v}"
            for k, v in sorted(exploratory_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        )
        exp_summary = f"{exp_total} exploratory calls collapsed [{top_exp}]"
    else:
        exp_summary = "0 exploratory calls"

    if len(physical) > _MAX_MILESTONES:
        cutoff_idx = len(physical) - _MAX_MILESTONES
        earlier_subtask_idx = {
            i
            for i in range(cutoff_idx)
            if (physical[i].get("feedback") or {}).get("stop_reason") == "subtask_advanced"
            or physical[i]["tool"] == "submit_subtask"
        }
        earlier_eff_gr_idx = [
            i
            for i in range(cutoff_idx)
            if i in timeline.effective_physical_gr_indices and i not in earlier_subtask_idx
        ][-_MAX_PINNED_EARLIER_GRASP_RELEASE:]
        pinned_indices = sorted(earlier_subtask_idx | set(earlier_eff_gr_idx))
        shown = [*[physical[i] for i in pinned_indices], *physical[cutoff_idx:]]
    else:
        shown = physical
    return shown, len(physical), exp_summary


def render_milestones(
    timeline: ManipulationTimelineState,
    *,
    cited: list[str],
) -> list[str]:
    """Render Section 3 (Physical Action Milestones)."""
    shown, total_physical, exp_summary = select_milestones(timeline)
    if total_physical > _MAX_MILESTONES:
        header = (
            f"[3. Physical Action Milestones (showing {len(shown)} of {total_physical} physical calls; "
            f"{exp_summary})]"
        )
    else:
        header = f"[3. Physical Action Milestones ({total_physical} physical calls; {exp_summary})]"

    lines = [header]
    if not shown:
        lines.append("- None recorded.")
        return lines
    for rec in shown:
        cited.append(rec["eid"])
        lines.append(format_milestone(rec))
    return lines


def _record_ws_alerts(
    ws_alert: Mapping[str, Any],
    *,
    eid: str,
    alert_entries: dict[tuple[str, str | None, str, str], dict[str, Any]],
    cited: list[str],
) -> None:
    raw_entries = (
        [e for e in ws_alert.get("alerts") or () if isinstance(e, dict)]
        if ws_alert.get("kind") == "multi_arm_alerts" and isinstance(ws_alert.get("alerts"), list)
        else [ws_alert]
    )
    for entry in raw_entries:
        alert_type = str(entry.get("kind") or entry.get("type") or entry.get("alert") or "alert")
        raw_arm = entry.get("arm")
        alert_arm = str(raw_arm) if raw_arm else None
        msg = entry.get("message") or entry.get("guidance") or ""
        stale_warn = entry.get("stale_anchor_warning")
        clean_msg = truncate_note(str(msg).strip(), 200) if msg else ""
        clean_stale = (
            truncate_note(stale_warn.strip(), 130)
            if isinstance(stale_warn, str) and stale_warn.strip()
            else ""
        )
        dedup_msg = re.sub(r"\s*\(streak=\d+\)", "", clean_msg)
        key = (alert_type, alert_arm, dedup_msg, clean_stale)
        if key in alert_entries:
            prev_alert = alert_entries.pop(key)
            prev_alert["eid"] = eid
            prev_alert["msg"] = clean_msg
            prev_alert["count"] += 1
            alert_entries[key] = prev_alert
        else:
            alert_entries[key] = {
                "eid": eid,
                "type": alert_type,
                "arm": alert_arm,
                "msg": clean_msg,
                "stale": clean_stale,
                "count": 1,
            }
    if raw_entries:
        cited.append(eid)


def _add_failure_group(
    groups: dict[tuple[Any, ...], dict[str, Any]],
    *,
    kind: str,
    arm: str,
    pos: list[float] | None,
    cause_hint: str | None,
    round_num: int,
    eid: str,
    margin: float | None = None,
    dedup_cause_hint: str | None = None,
) -> None:
    hint_key = dedup_cause_hint if dedup_cause_hint is not None else (cause_hint or "")
    key = (kind, arm, _quantize_xyz(pos), hint_key)
    entry = groups.get(key)
    if entry is None:
        entry = {
            "kind": kind,
            "arm": arm,
            "pos": pos,
            "cause_hint": cause_hint,
            "margin": margin,
            "count": 0,
            "rounds": [],
            "last_eid": eid,
        }
        groups[key] = entry
    entry["count"] += 1
    entry["pos"] = pos or entry["pos"]
    if cause_hint:
        entry["cause_hint"] = cause_hint
    entry["last_eid"] = eid
    if margin is not None:
        entry["margin"] = margin
    if not entry["rounds"] or entry["rounds"][-1] != round_num:
        entry["rounds"].append(round_num)


def _record_motion_failure_groups(
    rec: Mapping[str, Any],
    *,
    groups: dict[tuple[Any, ...], dict[str, Any]],
    cited: list[str],
) -> None:
    fb = rec.get("feedback") or {}
    stop = fb.get("stop_reason")
    arms = rec.get("arms") or {}
    stop_ev = rec.get("stop_evidence") or {}
    cause_hints = stop_ev.get("cause_hints") or {}
    attributed = stop_ev.get("attributed_arms") or []
    margin = stop_ev.get("joint_limit_margin_rad")
    arm_margins = stop_ev.get("arm_margins") or {}
    rnum = rec["round"]
    eid = rec["eid"]

    kind = stop.upper() if isinstance(stop, str) and stop else "CALL_ERROR"
    targets = _extract_move_targets(rec)
    if attributed:
        failed_arms = list(attributed)
    else:
        failed_arms = [a for a, i in arms.items() if i.get("pose_reached") is False]
        if not failed_arms:
            failed_arms = list(targets.keys()) or list(arms.keys()) or ["arm"]

    for arm_name in failed_arms:
        pos = targets.get(arm_name) or (arms.get(arm_name) or {}).get("pos")
        hint = cause_hints.get(arm_name) or cause_hints.get("*")
        dedup_hint: str | None = None
        if hint is None and rec.get("error"):
            raw_err = " ".join(str(rec["error"]).split())
            hint = truncate_note(raw_err, _MAX_CALL_ERROR_HINT_CHARS)
            dedup_hint = truncate_note(_ERROR_FLOAT_RE.sub("<num>", raw_err), _MAX_CALL_ERROR_HINT_CHARS)
        _add_failure_group(
            groups,
            kind=kind,
            arm=arm_name,
            pos=pos,
            cause_hint=hint,
            round_num=rnum,
            eid=eid,
            margin=arm_margins.get(arm_name, margin),
            dedup_cause_hint=dedup_hint,
        )
    cited.append(eid)


def _format_failure_group(group: Mapping[str, Any]) -> str:
    loc_word = "near" if group["kind"] == "EMPTY_GRASP" else "toward"
    loc_str = f" {loc_word} {fmt_vec(group['pos'])}" if group["pos"] else ""
    meta: list[str] = []
    if group["cause_hint"]:
        meta.append(f"cause_hint={group['cause_hint']}")
    margin_val = group["margin"]
    if margin_val is not None and (
        group["cause_hint"] == "joint_limit_pinned"
        or (
            isinstance(margin_val, (int, float))
            and not isinstance(margin_val, bool)
            and margin_val < _JOINT_MARGIN_DISPLAY_THRESHOLD_RAD
        )
    ):
        meta.append(f"joint_margin={margin_val}rad")
    rlist = group["rounds"][-8:]
    r_str = ",".join(str(r) for r in rlist)
    if len(group["rounds"]) > 8:
        r_str = "...," + r_str
    meta.append(f"rounds {r_str}")
    return f"- {group['kind']} x{group['count']} on {group['arm']}{loc_str} ({'; '.join(meta)})"


def render_failures_and_skills(
    timeline: ManipulationTimelineState,
    *,
    cited: list[str],
    section_num: int = 4,
) -> list[str]:
    """Render Failure / Taboo Ledger & Consulted Skills section."""
    lines = [f"[{section_num}. Failure / Taboo Ledger & Consulted Skills]"]
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    alert_entries: dict[tuple[str, str | None, str, str], dict[str, Any]] = {}
    skills: list[str] = []

    for rec in timeline.records:
        tool = rec["tool"]
        fb = rec.get("feedback") or {}
        stop = fb.get("stop_reason")
        arms = rec.get("arms") or {}
        eid = rec["eid"]

        if rec.get("skill_read") and rec["skill_read"] not in skills:
            skills.append(rec["skill_read"])

        ws_alert = rec.get("working_state_alert")
        if isinstance(ws_alert, dict) and ws_alert:
            _record_ws_alerts(ws_alert, eid=eid, alert_entries=alert_entries, cited=cited)

        if (tool == "grasp" or fb.get("action") == "grasp") and is_executed_grasp(rec, fb):
            acted_arms = acted_arms_for_record(rec) or list(arms.keys())
            for arm_name in acted_arms:
                info = arms.get(arm_name)
                if isinstance(info, dict) and is_empty_grasp_arm(info):
                    _add_failure_group(
                        groups,
                        kind="EMPTY_GRASP",
                        arm=arm_name,
                        pos=info.get("pos"),
                        cause_hint=None,
                        round_num=rec["round"],
                        eid=eid,
                    )
                    cited.append(eid)

        if is_motion_failure_stop(tool, fb, stop) or stop == "max_steps" or (
            tool in PHYSICAL_TOOLS and (rec.get("call_ok") is False or rec.get("error"))
        ):
            _record_motion_failure_groups(rec, groups=groups, cited=cited)

    ranked = sorted(
        groups.values(),
        key=lambda g: (g["kind"] != "MAX_STEPS" or bool(g["cause_hint"]), g["rounds"][-1], g["count"]),
        reverse=True,
    )[:_MAX_FAILURE_GROUPS]
    lines.extend(_format_failure_group(g) for g in ranked)

    for ae in list(alert_entries.values())[-_MAX_ALERTS:]:
        prefix = f"{ae['type']}({ae['arm']})" if ae["arm"] else ae["type"]
        label = f"{ae['eid']} {prefix}"
        if ae["msg"]:
            label += f": {ae['msg']}"
        if ae["stale"]:
            label += f" [{ae['stale']}]"
        if ae["count"] > 1:
            label += f" (x{ae['count']})"
        lines.append(f"- Alert: {label}")

    if skills:
        lines.append(f"- Skills already read: {', '.join(skills)}")
    if len(lines) == 1:
        lines.append("- None.")
    return lines


def render_structured_card(
    timeline: ManipulationTimelineState,
    *,
    skip_note_rounds: Collection[int] = (),
) -> tuple[str, tuple[str, ...]]:
    """Render full text_then_frames manipulation handoff card from ``timeline``."""
    cited: list[str] = []
    inlined_complete_rounds: set[int] = set()
    sections = [
        render_state_snapshot(timeline, cited=cited),
        render_spatial_anchors(
            timeline,
            cited=cited,
            inlined_complete_rounds=inlined_complete_rounds,
        ),
        render_milestones(timeline, cited=cited),
        render_failures_and_skills(timeline, cited=cited),
    ]
    notes_section = render_archived_agent_notes(
        timeline,
        inlined_complete_rounds=inlined_complete_rounds,
        skip_note_rounds=skip_note_rounds,
    )
    if notes_section:
        sections.append(notes_section)
    text = "\n\n".join("\n".join(sec) for sec in sections)
    return text, tuple(dict.fromkeys(cited))


__all__ = [
    "format_milestone",
    "render_failures_and_skills",
    "render_milestones",
    "render_state_snapshot",
    "render_structured_card",
    "select_milestones",
]
