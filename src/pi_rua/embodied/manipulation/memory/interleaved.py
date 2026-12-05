"""Chronological interleaved text+frame timeline renderer for manipulation memory cards."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from pi_rua.embodied.manipulation.memory.anchors import render_spatial_anchors
from pi_rua.embodied.manipulation.memory.ledger import (
    format_milestone,
    render_failures_and_skills,
    render_state_snapshot,
    select_milestones,
)
from pi_rua.embodied.manipulation.memory.note_filter import select_archived_agent_notes
from pi_rua.embodied.manipulation.memory.timeline import (
    PHYSICAL_TOOLS,
    ManipulationTimelineState,
    fmt_vec,
    round_from_eid,
)
from pi_rua.runtime.context.memory.contracts import KeyframeCandidate, RenderSegment


def format_frame_caption(frame: KeyframeCandidate) -> str:
    """Render a compact caption line for an interleaved keyframe."""
    lbl = frame.label
    eid = lbl.get("id") or "frame"
    role = (
        f"{frame.slot}(after {frame.trigger_eid})"
        if (frame.trigger_eid and frame.trigger_eid != eid)
        else str(frame.slot)
    )
    fields = [f"Frame {eid}", f"role={role}"]
    if lbl.get("snapshot"):
        fields.append(str(lbl["snapshot"]))
    if lbl.get("step") is not None:
        fields.append(f"step={lbl['step']}")
    if lbl.get("camera"):
        fields.append(str(lbl["camera"]))
    return f"  [{' | '.join(fields)}]"


def format_timeline_event(rec: Mapping[str, Any]) -> str:
    """Format one record for Section 4 (Archived Key Timeline)."""
    tool = rec["tool"]
    if tool in PHYSICAL_TOOLS:
        return format_milestone(rec)

    eid = rec["eid"]
    sv = rec.get("state_version")
    sv_str = f" (sv={sv})" if sv is not None else ""
    err_tag = (
        f" error={rec['error']}"
        if rec.get("error")
        else (" call_failed" if rec.get("call_ok") is False else "")
    )

    if tool in ("locate", "ground_target"):
        method = rec.get("locate_method")
        src = (f"locate:{method}" if method else "locate") if tool == "locate" else "ground_target"
        anchors = [
            a
            for a in (rec.get("anchors") or ())
            if isinstance(a, dict) and a.get("point_xyz") is not None
        ]
        extras: list[str] = []
        if anchors:
            pts_str = ", ".join(fmt_vec(a["point_xyz"]) for a in anchors[:2])
            if len(anchors) > 2:
                pts_str += f" (+{len(anchors) - 2})"
            extras.append(pts_str)
            if tool == "locate" and method == "project":
                all_in = all(a.get("verified") for a in anchors)
                any_in = any(a.get("verified") for a in anchors)
                extras.append(
                    "in_bounds" if all_in else ("partial_in_bounds" if any_in else "out_of_bounds")
                )
        extra_str = (" " + " ".join(extras)) if extras else ""
        return f"- {eid} {src}{extra_str}{err_tag}{sv_str}"

    if tool in ("capture_scene", "view_env_state", "crop_zoom"):
        raw_args = rec.get("args")
        args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
        cam_arg = args.get("camera") or args.get("camera_name")
        if isinstance(cam_arg, str) and cam_arg.strip():
            return f"- {eid} {tool}({cam_arg.strip()}){err_tag}{sv_str}"
        cams_arg = args.get("cameras")
        if isinstance(cams_arg, list) and cams_arg:
            cam_names = [str(c).strip() for c in cams_arg if isinstance(c, str) and c.strip()]
            if cam_names:
                cams_str = ", ".join(cam_names[:3])
                if len(cam_names) > 3:
                    cams_str += f" (+{len(cam_names) - 3})"
                return f"- {eid} {tool}({cams_str}){err_tag}{sv_str}"
        return f"- {eid} {tool}{err_tag}{sv_str}"

    return f"- {eid} {tool}{err_tag}{sv_str}"


def _index_selected_frames(
    selected_frames: Sequence[KeyframeCandidate],
    *,
    skip_note_rounds_set: set[int],
) -> tuple[dict[str, list[tuple[int, KeyframeCandidate]]], set[str], set[int]]:
    frames_by_eid: dict[str, list[tuple[int, KeyframeCandidate]]] = {}
    trigger_eids: set[str] = set()
    locate_followup_rounds: set[int] = set()
    for idx, frame in enumerate(selected_frames):
        eid = frame.label.get("id")
        if isinstance(eid, str) and eid:
            frames_by_eid.setdefault(eid, []).append((idx, frame))
        if isinstance(frame.trigger_eid, str) and frame.trigger_eid:
            trigger_eids.add(frame.trigger_eid)
        if frame.slot in ("locate", "landmark"):
            r_loc = round_from_eid(eid)
            if r_loc is not None and (r_loc + 1) not in skip_note_rounds_set:
                locate_followup_rounds.add(r_loc + 1)
    return frames_by_eid, trigger_eids, locate_followup_rounds


def _build_timeline_entries(
    *,
    selected_notes: Sequence[tuple[int, str, str]],
    kept_records: Sequence[tuple[int, dict[str, Any]]],
    selected_frames: Sequence[KeyframeCandidate],
    frames_by_eid: Mapping[str, Sequence[tuple[int, KeyframeCandidate]]],
    cutoff_round: int,
) -> list[tuple[int, int, int, str, Any]]:
    matched_frame_indices = {
        idx
        for _, rec in kept_records
        if isinstance(rec.get("eid"), str) and rec["eid"] in frames_by_eid
        for idx, _ in frames_by_eid[rec["eid"]]
    }

    entries: list[tuple[int, int, int, str, Any]] = []
    for note_idx, (rnum, tag, note_text) in enumerate(selected_notes):
        line = f"- r{rnum} ({tag}) note: {note_text}" if (tag and tag != "note") else f"- r{rnum} note: {note_text}"
        entries.append((rnum, 0, note_idx, "note", line))

    for rec_idx, rec in kept_records:
        raw_r = rec.get("round")
        if isinstance(raw_r, int) and not isinstance(raw_r, bool) and raw_r > 0:
            rnum = raw_r
        else:
            rnum = round_from_eid(rec.get("eid")) or 0
        entries.append((rnum, 1, rec_idx, "record", rec))

    for idx, frame in enumerate(selected_frames):
        if idx in matched_frame_indices:
            continue
        r_orphan = round_from_eid(frame.label.get("id"))
        orphan_round = r_orphan if (r_orphan is not None and r_orphan > 0) else (cutoff_round + 1)
        entries.append((orphan_round, 2, idx, "orphan_frame", (idx, frame)))

    entries.sort(key=lambda item: (item[0], item[1], item[2]))
    return entries


def _assemble_segments(
    *,
    overview_text: str,
    timeline_header: str,
    timeline_entries: Sequence[tuple[int, int, int, str, Any]],
    frames_by_eid: Mapping[str, Sequence[tuple[int, KeyframeCandidate]]],
    cited: list[str],
) -> tuple[RenderSegment, ...]:
    segments: list[RenderSegment] = []
    text_buf: list[str] = [overview_text, "", timeline_header]

    def flush_text() -> None:
        if not text_buf:
            return
        chunk = "\n".join(text_buf)
        text_buf.clear()
        if chunk:
            if segments and segments[-1].kind == "text":
                prev_text = segments[-1].text or ""
                segments[-1] = RenderSegment(kind="text", text=f"{prev_text}\n{chunk}")
            else:
                segments.append(RenderSegment(kind="text", text=chunk))

    def emit_frame(frame_idx: int, frame: KeyframeCandidate) -> None:
        flush_text()
        segments.append(
            RenderSegment(
                kind="frame",
                frame=frame,
                frame_index=frame_idx,
                slot=str(frame.slot),
                caption=format_frame_caption(frame),
            )
        )

    if not timeline_entries:
        text_buf.append("- None recorded.")
    else:
        emitted: set[int] = set()
        for _, _, _, entry_kind, payload in timeline_entries:
            if entry_kind == "note":
                text_buf.append(payload)
            elif entry_kind == "record":
                rec_eid = payload["eid"]
                cited.append(rec_eid)
                text_buf.append(format_timeline_event(payload))
                for frame_idx, frame in frames_by_eid.get(rec_eid, ()):
                    if frame_idx not in emitted:
                        emitted.add(frame_idx)
                        emit_frame(frame_idx, frame)
            else:
                frame_idx, frame = payload
                if frame_idx not in emitted:
                    emitted.add(frame_idx)
                    emit_frame(frame_idx, frame)

    flush_text()
    return tuple(segments)


def render_interleaved_timeline(
    timeline: ManipulationTimelineState,
    selected_frames: Sequence[KeyframeCandidate],
    *,
    skip_note_rounds: Collection[int] = (),
) -> tuple[tuple[RenderSegment, ...], str, tuple[str, ...]]:
    """Render interleaved text+frame timeline using deterministic ``(round_index, call_seq)`` keys."""
    cited: list[str] = []
    inlined_complete_rounds: set[int] = set()

    overview_sections = [
        render_state_snapshot(timeline, cited=cited),
        render_spatial_anchors(
            timeline,
            cited=cited,
            inlined_complete_rounds=inlined_complete_rounds,
        ),
        render_failures_and_skills(timeline, cited=cited, section_num=3),
    ]
    overview_text = "\n\n".join("\n".join(sec) for sec in overview_sections)

    shown_physical, total_physical, exp_summary = select_milestones(timeline)
    skip_set = set(skip_note_rounds)
    frames_by_eid, trigger_eids, locate_followup_rounds = _index_selected_frames(
        selected_frames, skip_note_rounds_set=skip_set
    )

    shown_keys = {rec["record_key"] for rec in shown_physical}
    kept_records = [
        (rec_idx, rec)
        for rec_idx, rec in enumerate(timeline.records)
        if rec["record_key"] in shown_keys
        or (
            isinstance(rec.get("eid"), str)
            and (rec["eid"] in frames_by_eid or rec["eid"] in trigger_eids)
        )
    ]
    shown_physical_count = sum(1 for _, rec in kept_records if rec.get("tool") in PHYSICAL_TOOLS)
    if shown_physical_count < total_physical:
        timeline_header = (
            f"[4. Archived Key Timeline (chronological; showing {shown_physical_count} of "
            f"{total_physical} physical calls; {exp_summary}; "
            "notes are unverified self-notes, telemetry above is authoritative)]"
        )
    else:
        timeline_header = (
            f"[4. Archived Key Timeline (chronological; {total_physical} physical calls; "
            f"{exp_summary}; "
            "notes are unverified self-notes, telemetry above is authoritative)]"
        )

    selected_notes = select_archived_agent_notes(
        timeline,
        inlined_complete_rounds=inlined_complete_rounds,
        skip_note_rounds=skip_note_rounds,
        force_keep_rounds=locate_followup_rounds,
        header=timeline_header,
    )
    timeline_entries = _build_timeline_entries(
        selected_notes=selected_notes,
        kept_records=kept_records,
        selected_frames=selected_frames,
        frames_by_eid=frames_by_eid,
        cutoff_round=timeline.cutoff_round,
    )
    segments = _assemble_segments(
        overview_text=overview_text,
        timeline_header=timeline_header,
        timeline_entries=timeline_entries,
        frames_by_eid=frames_by_eid,
        cited=cited,
    )
    plain_text = "\n".join(
        (seg.text or "") if seg.kind == "text" else (seg.caption or "")
        for seg in segments
    )
    return segments, plain_text, tuple(dict.fromkeys(cited))


__all__ = [
    "format_frame_caption",
    "format_timeline_event",
    "render_interleaved_timeline",
]
