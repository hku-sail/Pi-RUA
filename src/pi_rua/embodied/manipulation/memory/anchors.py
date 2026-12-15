"""Spatial 3D anchor extraction, merging, local proximity invalidation, and section rendering."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from pi_rua.embodied.manipulation.memory.gripper_status import LOCAL_MUTATION_RADIUS_M
from pi_rua.embodied.manipulation.memory.note_filter import (
    has_measured_or_confirmed_fact,
    is_pure_intent,
)
from pi_rua.embodied.manipulation.memory.timeline import (
    ManipulationTimelineState,
    MutationPoint,
    dist3,
    fmt_vec,
    round_from_eid,
    truncate_note,
)

_MAX_FORMAL_ANCHORS = 10
_MAX_PROJECT_WITH_FORMAL = 2
_MAX_PROJECT_ONLY = 4
_PROJECT_MERGE_RADIUS_M = 0.03
_SAME_METHOD_DEDUP_RADIUS_M = 0.025
_MULTI_ANCHOR_CLUSTER_RADIUS_M = 0.06
_ANCHOR_PROXIMITY_RADIUS_M = 0.15
_LOCAL_MUTATION_RADIUS_M = LOCAL_MUTATION_RADIUS_M
_MAX_INLINE_NOTE_CHARS = 180
_INLINE_NOTE_COVERED_MAX_CHARS = _MAX_INLINE_NOTE_CHARS + 40
_EXPLORATORY_LOOKAHEAD_TOOLS = frozenset({"crop_zoom", "locate", "capture_scene", "view_env_state"})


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


def _max_reproj_err(geom: Mapping[str, Any]) -> float | None:
    errs = geom.get("reprojection_errors_px")
    if isinstance(errs, (list, tuple)):
        vals = [v for item in errs if (v := _finite_float(item)) is not None]
        if vals:
            return round(max(vals), 1)
    single = _finite_float(geom.get("reprojection_error_px"))
    return round(single, 1) if single is not None else None


def _extract_ground_target_anchor(
    args_dict: Mapping[str, Any],
    result: Mapping[str, Any],
    eid: str,
    sv: int | None,
) -> tuple[list[dict[str, Any]], bool]:
    if result.get("status") in ("not_visible", "error"):
        return [], False
    pt = _round_vec(result.get("point_3d"), 3, 3)
    if pt is None:
        return [], False
    g_sv = result.get("image_state_version") if "image_state_version" in result else sv
    anchor: dict[str, Any] = {
        "eid": eid,
        "method": "ground_target",
        "point_xyz": pt,
        "sv": g_sv,
        "verified": bool(result.get("verified_by_project")),
    }
    reproj = _finite_float(result.get("reprojection_error_px"))
    if reproj is not None:
        anchor["reproj_err_px"] = round(reproj, 1)
    ray = _finite_float(result.get("ray_angle_deg"))
    if ray is not None:
        anchor["ray_angle_deg"] = round(ray, 1)
    desc = result.get("target_description") or args_dict.get("target_description")
    if isinstance(desc, str) and desc.strip():
        anchor["label"] = desc.strip()[:60]
    return [anchor], True


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _extract_project_anchors(
    args_dict: Mapping[str, Any],
    result: Mapping[str, Any],
    eid: str,
    sv: int | None,
) -> tuple[list[dict[str, Any]], bool]:
    projections = _as_dict(result.get("projections"))
    pts_raw = result.get("points_xyz")
    if not isinstance(pts_raw, list):
        pts_raw = args_dict.get("points_xyz") if projections else []
    if not isinstance(pts_raw, list) or not pts_raw:
        return [], False
    in_bounds_ids: set[int] = set()
    for cam_entries in projections.values():
        if not isinstance(cam_entries, list):
            continue
        for idx, entry in enumerate(cam_entries, 1):
            if isinstance(entry, dict) and entry.get("in_front") and entry.get("in_bounds"):
                pid = entry.get("id")
                in_bounds_ids.add(int(pid) if isinstance(pid, int) else idx)
    anchors: list[dict[str, Any]] = []
    for idx, pt_raw in enumerate(pts_raw, 1):
        pt = _round_vec(pt_raw, 3, 3)
        if pt is None:
            continue
        anchors.append({
            "eid": eid,
            "method": "project",
            "point_xyz": pt,
            "sv": sv,
            "verified": idx in in_bounds_ids if projections else True,
        })
    return anchors, bool(anchors)


def _make_triangulate_entry(
    geom: Mapping[str, Any],
    *,
    eid: str,
    sv: Any,
) -> dict[str, Any] | None:
    if not geom.get("valid"):
        return None
    pt = _round_vec(geom.get("point_xyz"), 3, 3)
    if pt is None:
        return None
    entry: dict[str, Any] = {
        "eid": eid,
        "method": "triangulate",
        "point_xyz": pt,
        "sv": sv,
        "verified": False,
    }
    err = _max_reproj_err(geom)
    if err is not None:
        entry["reproj_err_px"] = err
    ray = _finite_float(geom.get("ray_angle_deg"))
    if ray is not None:
        entry["ray_angle_deg"] = round(ray, 1)
    return entry


def _extract_triangulate_anchors(
    result: Mapping[str, Any],
    eid: str,
    sv: int | None,
) -> tuple[list[dict[str, Any]], bool]:
    batch = result.get("points")
    if isinstance(batch, list):
        anchors: list[dict[str, Any]] = []
        for item in batch:
            if not isinstance(item, dict):
                continue
            geom = _as_dict(item.get("geometry"))
            svs = item.get("state_versions")
            int_svs = [s for s in svs if isinstance(s, int) and not isinstance(s, bool)] if isinstance(svs, list) else []
            item_sv = min(int_svs) if int_svs else item.get("state_version", sv)
            entry = _make_triangulate_entry(geom, eid=eid, sv=item_sv)
            if entry is not None:
                anchors.append(entry)
        return anchors, bool(anchors)

    geom = _as_dict(result.get("geometry"))
    svs = result.get("state_versions")
    int_svs = [s for s in svs if isinstance(s, int) and not isinstance(s, bool)] if isinstance(svs, list) else []
    eff_sv = min(int_svs) if int_svs else sv
    entry = _make_triangulate_entry(geom, eid=eid, sv=eff_sv)
    return ([entry], True) if entry is not None else ([], False)


def extract_anchors(
    tool: str,
    args: Any,
    result: Mapping[str, Any],
    eid: str,
    sv: int | None,
    *,
    call_ok: bool = True,
) -> tuple[list[dict[str, Any]], bool]:
    """Extract normalized 3D spatial anchors and validity flag from a locate/ground_target output."""
    if not result or call_ok is False or result.get("call_ok") is False or result.get("error"):
        return [], False
    args_dict = args if isinstance(args, Mapping) else {}
    if tool == "ground_target":
        return _extract_ground_target_anchor(args_dict, result, eid, sv)
    if tool != "locate":
        return [], False
    method = result.get("method") or args_dict.get("method")
    if method == "epipolar":
        return [], False
    if method == "project":
        return _extract_project_anchors(args_dict, result, eid, sv)
    if method == "triangulate":
        return _extract_triangulate_anchors(result, eid, sv)
    if method == "pixels":
        geom = _as_dict(result.get("geometry"))
        if geom.get("valid") is False:
            return [], False
        pts_raw = geom.get("points_xyz")
        if not isinstance(pts_raw, list):
            pts_raw = [geom["point_xyz"]] if "point_xyz" in geom else []
        anchors = [
            {"eid": eid, "method": "pixels", "point_xyz": pt, "sv": sv, "verified": False}
            for pt_raw in pts_raw
            if (pt := _round_vec(pt_raw, 3, 3)) is not None
        ]
        return anchors, bool(anchors)
    if method == "segment":
        geom = _as_dict(result.get("geometry"))
        if geom.get("valid") is False:
            return [], False
        pt = _round_vec(geom.get("median_xyz") or geom.get("point_xyz"), 3, 3)
        if pt is None:
            return [], False
        entry: dict[str, Any] = {"eid": eid, "method": "segment", "point_xyz": pt, "sv": sv, "verified": False}
        prompt = args_dict.get("prompt")
        if isinstance(prompt, str) and prompt.strip():
            entry["label"] = prompt.strip()[:60]
        return [entry], True
    return [], False


def _has_distant_points(points: Sequence[Sequence[float]], threshold_m: float) -> bool:
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if dist3(points[i], points[j]) > threshold_m:
                return True
    return False


def _merge_anchors(
    raw_anchors: Sequence[Mapping[str, Any]],
    *,
    multi_verified_rounds: set[int],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for raw in raw_anchors:
        anchor = dict(raw)
        pt = anchor["point_xyz"]
        method = anchor["method"]
        if method == "project":
            matched = False
            v_round = round_from_eid(anchor.get("eid"))
            for prev in reversed(merged):
                if prev["method"] != "project" and dist3(prev["point_xyz"], pt) <= _PROJECT_MERGE_RADIUS_M:
                    if anchor.get("verified") and v_round not in multi_verified_rounds:
                        prev["verified_by"] = anchor["eid"]
                        prev_eff_sv = (
                            prev.get("verified_sv")
                            if prev.get("verified_sv") is not None
                            else prev.get("sv")
                        )
                        if anchor.get("sv") is not None and (prev_eff_sv is None or anchor["sv"] >= prev_eff_sv):
                            prev["verified_sv"] = anchor["sv"]
                    matched = True
                    break
            if matched:
                continue

        replaced = False
        for idx in range(len(merged) - 1, -1, -1):
            prev = merged[idx]
            if prev["method"] == method and dist3(prev["point_xyz"], pt) <= _SAME_METHOD_DEDUP_RADIUS_M:
                if "verified_by" in prev and "verified_by" not in anchor:
                    anchor["verified_by"] = prev["verified_by"]
                    prev_vsv = prev.get("verified_sv")
                    if prev_vsv is not None and (anchor.get("sv") is None or prev_vsv > anchor["sv"]):
                        anchor["verified_sv"] = prev_vsv
                merged.pop(idx)
                merged.append(anchor)
                replaced = True
                break
        if not replaced:
            merged.append(anchor)
    return merged


def _classify_anchor_freshness(
    anchor: Mapping[str, Any],
    mutations: Sequence[MutationPoint],
) -> tuple[str, int]:
    a_sv = anchor.get("verified_sv") if anchor.get("verified_sv") is not None else anchor.get("sv")
    if not mutations:
        return "FRESH", 3
    if isinstance(a_sv, int) and not isinstance(a_sv, bool):
        later = [m for m in mutations if m.sv > a_sv]
    else:
        later = list(mutations)
    if not later:
        return "FRESH", 3

    latest_global: tuple[int, str] | None = None
    latest_nearby: tuple[int, str] | None = None
    pt = anchor["point_xyz"]
    for mut in later:
        if not mut.positions:
            latest_global = (mut.sv, mut.kind)
        elif any(dist3(pt, pos) <= _LOCAL_MUTATION_RADIUS_M for pos in mut.positions):
            latest_nearby = (mut.sv, mut.kind)

    if latest_global is not None:
        return f"STALE<{latest_global[1]}@sv{latest_global[0]}>", 0
    if latest_nearby is not None:
        return f"MAY_HAVE_MOVED<{latest_nearby[1]}@sv{latest_nearby[0]}>", 1
    latest = later[-1]
    return f"STATIC_REF(pre-{latest.kind}@sv{latest.sv})", 2


def _rank_anchors_with_quota(
    merged: Sequence[dict[str, Any]],
    mutations: Sequence[MutationPoint],
) -> tuple[list[tuple[int, dict[str, Any]]], dict[int, tuple[str, int]], bool]:
    formal: list[tuple[int, dict[str, Any]]] = []
    standalone_project: list[tuple[int, dict[str, Any]]] = []
    freshness_by_idx: dict[int, tuple[str, int]] = {}
    for idx, anchor in enumerate(merged):
        freshness_by_idx[idx] = _classify_anchor_freshness(anchor, mutations)
        if anchor["method"] != "project" or bool(anchor.get("label")):
            formal.append((idx, anchor))
        else:
            standalone_project.append((idx, anchor))

    if formal:
        kept_formal = (
            sorted(
                formal,
                key=lambda pair: (bool(pair[1].get("label")), freshness_by_idx[pair[0]][1], pair[0]),
                reverse=True,
            )[:_MAX_FORMAL_ANCHORS]
            if len(formal) > _MAX_FORMAL_ANCHORS
            else formal
        )
        if len(standalone_project) > _MAX_PROJECT_WITH_FORMAL:
            formal_pts = [a["point_xyz"] for _, a in kept_formal]
            kept_project = sorted(
                standalone_project,
                key=lambda pair: (
                    bool(pair[1].get("verified")),
                    all(dist3(pair[1]["point_xyz"], fp) > _ANCHOR_PROXIMITY_RADIUS_M for fp in formal_pts),
                    freshness_by_idx[pair[0]][1],
                    pair[0],
                ),
                reverse=True,
            )[:_MAX_PROJECT_WITH_FORMAL]
        else:
            kept_project = standalone_project
        return sorted([*kept_formal, *kept_project], key=lambda pair: pair[0]), freshness_by_idx, True

    kept_project = (
        sorted(
            standalone_project,
            key=lambda pair: (bool(pair[1].get("verified")), freshness_by_idx[pair[0]][1], pair[0]),
            reverse=True,
        )[:_MAX_PROJECT_ONLY]
        if len(standalone_project) > _MAX_PROJECT_ONLY
        else standalone_project
    )
    return sorted(kept_project, key=lambda pair: pair[0]), freshness_by_idx, False


def _is_distant_grasp_release_round(
    timeline: ManipulationTimelineState,
    cand_r: int,
    pt: Sequence[float],
) -> bool:
    positions = timeline.grasp_release_positions_by_round.get(cand_r)
    if not positions:
        return False
    return all(dist3(pt, pos) > _ANCHOR_PROXIMITY_RADIUS_M for pos in positions)


def _pick_formal_anchor_note(
    anchor: Mapping[str, Any],
    *,
    timeline: ManipulationTimelineState,
    multi_verified_rounds: set[int],
    multi_anchor_rounds: set[int],
    used_note_rounds: set[int],
) -> tuple[str | None, int | None]:
    anchor_round = round_from_eid(anchor["eid"])
    if anchor_round is None:
        return None, None
    pt = anchor["point_xyz"]

    def non_intent(cand_r: int) -> str | None:
        txt = timeline.round_notes.get(cand_r)
        return txt if (txt and not is_pure_intent(txt)) else None

    def usable(cand_r: int) -> str | None:
        return None if cand_r in used_note_rounds else non_intent(cand_r)

    verified_round = round_from_eid(anchor.get("verified_by"))
    if (
        verified_round is not None
        and verified_round >= anchor_round
        and verified_round not in multi_verified_rounds
        and not (verified_round == anchor_round and anchor_round in multi_anchor_rounds)
        and not _is_distant_grasp_release_round(timeline, verified_round + 1, pt)
    ):
        cand = usable(verified_round + 1)
        if cand is not None:
            return cand, verified_round + 1

    if anchor_round not in multi_anchor_rounds and not _is_distant_grasp_release_round(
        timeline, anchor_round + 1, pt
    ):
        cand = usable(anchor_round + 1)
        if cand is not None:
            return cand, anchor_round + 1

    if anchor_round not in multi_anchor_rounds:
        for step_r in (anchor_round + 1, anchor_round + 2):
            step_tools = timeline.round_tools.get(step_r)
            step_proj_pts = timeline.project_points_by_round.get(step_r)
            distant_project = bool(step_proj_pts) and not any(
                dist3(pt, pp) <= _PROJECT_MERGE_RADIUS_M for pp in step_proj_pts
            )
            if (
                not step_tools
                or not step_tools.issubset(_EXPLORATORY_LOOKAHEAD_TOOLS)
                or step_r in timeline.valid_formal_anchor_rounds
                or distant_project
                or non_intent(step_r) is not None
            ):
                break
            cand_r = step_r + 1
            if not _is_distant_grasp_release_round(timeline, cand_r, pt):
                cand = usable(cand_r)
                if cand is not None:
                    return cand, cand_r

    if (
        anchor_round not in multi_anchor_rounds
        and (anchor_round - 1) not in timeline.post_result_milestone_rounds
    ):
        cand = usable(anchor_round)
        if cand is not None:
            return cand, anchor_round
    return None, None


def _attach_anchor_note(
    anchor: Mapping[str, Any],
    *,
    has_formal: bool,
    timeline: ManipulationTimelineState,
    all_project_points_by_round: Mapping[int, Sequence[Sequence[float]]],
    multi_verified_rounds: set[int],
    multi_anchor_rounds: set[int],
    used_note_rounds: set[int],
    inlined_complete_rounds: set[int] | None,
) -> str | None:
    raw_note: str | None = None
    chosen_round: int | None = None
    if anchor["method"] != "project":
        raw_note, chosen_round = _pick_formal_anchor_note(
            anchor,
            timeline=timeline,
            multi_verified_rounds=multi_verified_rounds,
            multi_anchor_rounds=multi_anchor_rounds,
            used_note_rounds=used_note_rounds,
        )
    elif not has_formal:
        anchor_round = round_from_eid(anchor["eid"])
        if (
            anchor_round is not None
            and anchor_round not in multi_verified_rounds
            and len(all_project_points_by_round.get(anchor_round, ())) == 1
            and (anchor_round + 1) not in timeline.grasp_release_subtask_rounds
            and not _is_distant_grasp_release_round(timeline, anchor_round + 1, anchor["point_xyz"])
            and (anchor_round + 1) not in used_note_rounds
        ):
            cand = timeline.round_notes.get(anchor_round + 1)
            if cand and not is_pure_intent(cand) and has_measured_or_confirmed_fact(cand):
                raw_note = cand
                chosen_round = anchor_round + 1

    if not raw_note:
        return None
    cleaned_full = " ".join(raw_note.split()).replace('"', "'")
    snippet = truncate_note(raw_note, _MAX_INLINE_NOTE_CHARS)
    if not snippet:
        return None
    if chosen_round is not None:
        used_note_rounds.add(chosen_round)
        if inlined_complete_rounds is not None and len(cleaned_full) <= _INLINE_NOTE_COVERED_MAX_CHARS:
            inlined_complete_rounds.add(chosen_round)
    return f'note="{snippet}"'


def _format_anchor_row(
    anchor: Mapping[str, Any],
    *,
    freshness: str,
    note_tag: str | None,
) -> str:
    sv_part = f"sv={anchor['sv']}, " if anchor.get("sv") is not None else ""
    src = f"locate:{anchor['method']}" if anchor["method"] != "ground_target" else "ground_target"
    extras: list[str] = []
    if anchor.get("label"):
        extras.append(f'"{anchor["label"]}"')
    if anchor.get("reproj_err_px") is not None:
        extras.append(f"reproj={anchor['reproj_err_px']}px")
    if anchor.get("ray_angle_deg") is not None:
        extras.append(f"ray={anchor['ray_angle_deg']}deg")
    if anchor.get("verified_by"):
        extras.append(f"verified by {anchor['verified_by']} project")
    elif anchor["method"] == "project":
        extras.append("in_bounds" if anchor.get("verified") else "out_of_bounds")
    elif anchor.get("verified"):
        extras.append("project_verified")
    if note_tag:
        extras.append(note_tag)
    extra_str = (" " + " ".join(extras)) if extras else ""
    return f"- {anchor['eid']} {src} ({sv_part}{freshness}): {fmt_vec(anchor['point_xyz'])}{extra_str}"


def render_spatial_anchors(
    timeline: ManipulationTimelineState,
    *,
    cited: list[str],
    inlined_complete_rounds: set[int] | None = None,
) -> list[str]:
    """Render Section 2 (Spatial Anchors) from a precomputed ``ManipulationTimelineState``."""
    lines = ["[2. Spatial Anchors (3D, latest per target/method)]"]
    if not timeline.raw_anchors:
        lines.append("- None recorded.")
        return lines

    all_project_points_by_round: dict[int, list[Sequence[float]]] = {}
    formal_points_by_round: dict[int, list[Sequence[float]]] = {}
    for anchor in timeline.raw_anchors:
        a_round = round_from_eid(anchor.get("eid"))
        if a_round is None:
            continue
        if anchor["method"] == "project":
            all_project_points_by_round.setdefault(a_round, []).append(anchor["point_xyz"])
        else:
            formal_points_by_round.setdefault(a_round, []).append(anchor["point_xyz"])

    multi_verified_rounds = {
        r
        for r, pts in all_project_points_by_round.items()
        if _has_distant_points(pts, _MULTI_ANCHOR_CLUSTER_RADIUS_M)
    }
    multi_anchor_rounds = {
        r
        for r, pts in formal_points_by_round.items()
        if _has_distant_points(pts, _MULTI_ANCHOR_CLUSTER_RADIUS_M)
    }

    merged = _merge_anchors(timeline.raw_anchors, multi_verified_rounds=multi_verified_rounds)
    kept_pairs, freshness_by_idx, has_formal = _rank_anchors_with_quota(merged, timeline.mutations)
    used_note_rounds: set[int] = set()

    for idx, anchor in reversed(kept_pairs):
        cited.append(anchor["eid"])
        note_tag = _attach_anchor_note(
            anchor,
            has_formal=has_formal,
            timeline=timeline,
            all_project_points_by_round=all_project_points_by_round,
            multi_verified_rounds=multi_verified_rounds,
            multi_anchor_rounds=multi_anchor_rounds,
            used_note_rounds=used_note_rounds,
            inlined_complete_rounds=inlined_complete_rounds,
        )
        lines.append(
            _format_anchor_row(anchor, freshness=freshness_by_idx[idx][0], note_tag=note_tag)
        )
    return lines


__all__ = [
    "extract_anchors",
    "render_spatial_anchors",
]
