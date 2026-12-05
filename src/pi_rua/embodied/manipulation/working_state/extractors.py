"""Pure-function tool output extractors and single-source cause-hint parsing."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, TypeGuard

from pi_rua.embodied.manipulation.memory.gripper_status import is_empty_grasp_arm

_CARDINAL_AXES: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}


def is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def as_xyz(value: Any) -> tuple[float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    if any(isinstance(value[i], bool) for i in range(3)):
        return None
    try:
        x, y, z = float(value[0]), float(value[1]), float(value[2])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None
    return (x, y, z)


def round_xyz(pt: tuple[float, float, float]) -> list[float]:
    return [round(pt[0], 3), round(pt[1], 3), round(pt[2], 3)]


def dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def unit_dir(
    start: tuple[float, float, float],
    target: tuple[float, float, float],
) -> tuple[float, float, float] | None:
    dx, dy, dz = target[0] - start[0], target[1] - start[1], target[2] - start[2]
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    if norm < 1e-4:
        return None
    return (dx / norm, dy / norm, dz / norm)


def cosine(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def field_get(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def extract_arm_move_command(
    request: Any,
    arm_name: str,
) -> tuple[bool, tuple[str, tuple[float, float, float]] | None]:
    """Return ``(has_explicit_translation, rotate_sig)`` for ``arm_name`` from a move request.

    ``rotate_sig`` is ``(frame, signed_unit_axis)`` where ``signed_unit_axis`` absorbs the sign
    of ``angle_rad`` into the unit axis vector so ``(+axis, -angle)`` and ``(-axis, +angle)``
    share the same canonical signature.
    """
    if request is None:
        return (False, None)

    entry: Any = None
    targets = field_get(request, "targets")
    if isinstance(targets, (list, tuple)):
        for cand in targets:
            cand_arm = field_get(cand, "arm")
            if cand_arm is not None and str(cand_arm) == arm_name:
                entry = cand
                break
    else:
        req_arm = field_get(request, "arm")
        if req_arm is None or str(req_arm) == arm_name:
            entry = request

    if entry is None:
        return (False, None)

    has_explicit_translation = (
        field_get(entry, "position") is not None or field_get(entry, "pose") is not None
    )
    rotate = field_get(entry, "rotate")
    if rotate is None:
        return (has_explicit_translation, None)

    raw_axis = field_get(rotate, "axis")
    if isinstance(raw_axis, str):
        axis_vec = _CARDINAL_AXES.get(raw_axis.strip().lower())
    else:
        axis_vec = as_xyz(raw_axis)
    angle_rad = finite_float(field_get(rotate, "angle_rad"))
    if axis_vec is None or angle_rad is None:
        return (has_explicit_translation, None)
    norm = math.hypot(axis_vec[0], axis_vec[1], axis_vec[2])
    if norm <= 1e-12:
        return (has_explicit_translation, None)

    sign = 1.0 if angle_rad >= 0.0 else -1.0
    signed_unit_axis = (
        sign * axis_vec[0] / norm,
        sign * axis_vec[1] / norm,
        sign * axis_vec[2] / norm,
    )
    raw_frame = field_get(rotate, "frame")
    frame = raw_frame if raw_frame in ("world", "local") else "world"
    return (has_explicit_translation, (frame, signed_unit_axis))


def extract_attributed_arms(evidence: Any) -> set[str]:
    if not isinstance(evidence, Mapping):
        return set()
    attributed: set[str] = set()
    for group_key in ("failures", "arms"):
        group = evidence.get(group_key)
        if isinstance(group, Mapping):
            attributed.update(str(k) for k in group.keys())
    ev_arm = evidence.get("arm")
    if isinstance(ev_arm, str) and ev_arm:
        attributed.add(ev_arm)
    return attributed


def _append_unique_hint(bucket: dict[str, list[str]], key: str, raw: Any) -> None:
    if not isinstance(raw, str):
        return
    cleaned = raw.strip()
    if not cleaned:
        return
    entries = bucket.setdefault(key, [])
    if cleaned not in entries:
        entries.append(cleaned)


def _collect_arm_section_hints(payload: Mapping[str, Any], out: dict[str, list[str]]) -> None:
    arms = payload.get("arms")
    if not isinstance(arms, Mapping):
        return
    for arm_name, arm_data in arms.items():
        if not isinstance(arm_data, Mapping):
            continue
        key = str(arm_name)
        _append_unique_hint(out, key, arm_data.get("cause_hint"))
        arm_ev = arm_data.get("stop_evidence")
        if isinstance(arm_ev, Mapping):
            _append_unique_hint(out, key, arm_ev.get("cause_hint"))


def _collect_stop_evidence_hints(evidence: Mapping[str, Any], out: dict[str, list[str]]) -> None:
    for group_key in ("failures", "arms"):
        group = evidence.get(group_key)
        if not isinstance(group, Mapping):
            continue
        for arm_name, entry in group.items():
            if isinstance(entry, Mapping):
                _append_unique_hint(out, str(arm_name), entry.get("cause_hint"))
    ev_arm = evidence.get("arm")
    target_key = ev_arm if isinstance(ev_arm, str) and ev_arm else "*"
    _append_unique_hint(out, target_key, evidence.get("cause_hint"))


def extract_arm_cause_hints(payload: Mapping[str, Any]) -> dict[str, list[str]]:
    """Single-source collector of per-arm and unattributed (``"*"``) ``cause_hint`` strings."""
    if not isinstance(payload, Mapping):
        return {}
    out: dict[str, list[str]] = {}
    evidence = payload.get("stop_evidence")
    if isinstance(evidence, Mapping):
        _collect_stop_evidence_hints(evidence, out)
    _collect_arm_section_hints(payload, out)
    _append_unique_hint(out, "*", payload.get("cause_hint"))
    return out


def extract_arm_cause_hint(feedback: Mapping[str, Any], arm: str) -> str | None:
    """Return the primary ``cause_hint`` attributed to ``arm`` in ``feedback``."""
    evidence = feedback.get("stop_evidence")
    if not isinstance(evidence, Mapping):
        return None
    has_per_arm_group = any(
        isinstance(evidence.get(k), Mapping) and bool(evidence.get(k))
        for k in ("failures", "arms")
    )
    hints_by_arm = extract_arm_cause_hints({"stop_evidence": evidence})
    arm_hints = hints_by_arm.get(arm)
    if arm_hints:
        return arm_hints[0]
    if evidence.get("arm") is None and not has_per_arm_group:
        global_hints = hints_by_arm.get("*")
        if global_hints:
            return global_hints[0]
    return None


def extract_arm_stop_reason(feedback: Mapping[str, Any], arm: str, default: str) -> str:
    evidence = feedback.get("stop_evidence")
    if isinstance(evidence, Mapping):
        for group_key in ("failures", "arms"):
            group = evidence.get(group_key)
            if isinstance(group, Mapping):
                arm_ev = group.get(arm)
                if (
                    isinstance(arm_ev, Mapping)
                    and isinstance(arm_ev.get("stop_reason"), str)
                    and arm_ev["stop_reason"]
                ):
                    return arm_ev["stop_reason"]
    return default


def is_empty_grasp(
    arm_fb: Mapping[str, Any],
    arm_state: Mapping[str, Any] | Any | None = None,
) -> bool:
    if not isinstance(arm_fb, Mapping):
        return False
    state_opening_m: Any = None
    state_gripper: Any = None
    state_gripper_cmd: Any = None
    if isinstance(arm_state, Mapping):
        meta = arm_state.get("metadata")
        if isinstance(meta, Mapping):
            state_opening_m = meta.get("gripper_opening_m")
        if state_opening_m is None:
            state_opening_m = arm_state.get("opening_m")
        state_gripper = arm_state.get("gripper")
        state_gripper_cmd = arm_state.get("gripper_command")
    elif arm_state is not None:
        meta = getattr(arm_state, "metadata", None)
        if isinstance(meta, Mapping):
            state_opening_m = meta.get("gripper_opening_m")
        if state_opening_m is None:
            state_opening_m = getattr(arm_state, "opening_m", None)
        state_gripper = getattr(arm_state, "gripper", None)
        state_gripper_cmd = getattr(arm_state, "gripper_command", None)

    opening_m = next(
        (
            v
            for cand in (
                arm_fb.get("actual_opening_m"),
                arm_fb.get("opening_m"),
                state_opening_m,
            )
            if (v := finite_float(cand)) is not None
        ),
        None,
    )
    gripper = next(
        (
            v
            for cand in (
                state_gripper,
                arm_fb.get("actual_gripper"),
                arm_fb.get("gripper"),
            )
            if (v := finite_float(cand)) is not None
        ),
        None,
    )
    gripper_command = next(
        (
            v
            for cand in (
                state_gripper_cmd,
                arm_fb.get("gripper_command"),
                arm_fb.get("target_gripper"),
            )
            if (v := finite_float(cand)) is not None
        ),
        None,
    )
    info: dict[str, Any] = {}
    if isinstance(arm_fb.get("opening_status"), str):
        info["opening_status"] = arm_fb["opening_status"]
    if opening_m is not None:
        info["opening_m"] = opening_m
    if gripper is not None:
        info["gripper"] = gripper
    if gripper_command is not None:
        info["gripper_command"] = gripper_command
    return is_empty_grasp_arm(info)


def resolve_arm_position(
    arm_name: str,
    raw_fb: Mapping[str, Any] | None,
    start_pos_map: Mapping[str, tuple[float, float, float]],
    end_pos_map: Mapping[str, tuple[float, float, float]],
) -> tuple[float, float, float] | None:
    pt = end_pos_map.get(arm_name)
    if pt is not None:
        return pt
    if isinstance(raw_fb, Mapping):
        pt = as_xyz(raw_fb.get("actual_position"))
        if pt is not None:
            return pt
    return start_pos_map.get(arm_name)


def _collect_state_versions(node: Mapping[str, Any], out: list[int]) -> None:
    versions = node.get("state_versions")
    if isinstance(versions, (list, tuple)):
        for v in versions:
            if is_int(v):
                out.append(v)
    for key in ("state_version", "image_state_version"):
        val = node.get(key)
        if is_int(val):
            out.append(val)
    batch = node.get("points")
    if isinstance(batch, list):
        for item in batch:
            if isinstance(item, Mapping):
                _collect_state_versions(item, out)


def extract_snapshot_state_version(payload: Mapping[str, Any]) -> int | None:
    collected: list[int] = []
    _collect_state_versions(payload, collected)
    return min(collected) if collected else None


def _extract_geometry_points(node: Mapping[str, Any]) -> list[tuple[float, float, float]]:
    if node.get("geometry_valid") is False:
        return []
    geom = node.get("geometry")
    if not isinstance(geom, Mapping):
        return []
    geom_valid = geom.get("valid")
    if geom_valid is False or (isinstance(geom_valid, (list, tuple)) and not any(geom_valid)):
        return []
    pts: list[tuple[float, float, float]] = []
    pt = as_xyz(geom.get("point_xyz"))
    if pt is not None:
        pts.append(pt)
    raw_pts = geom.get("points_xyz")
    if isinstance(raw_pts, list):
        for raw in raw_pts:
            p = as_xyz(raw)
            if p is not None:
                pts.append(p)
    med = as_xyz(geom.get("median_xyz"))
    if med is not None:
        pts.append(med)
    return pts


def _is_projection_visible(projections: Mapping[str, Any], idx: int) -> bool:
    for cam_entries in projections.values():
        if (
            isinstance(cam_entries, list)
            and idx < len(cam_entries)
            and isinstance(cam_entries[idx], Mapping)
            and bool(cam_entries[idx].get("in_front"))
            and bool(cam_entries[idx].get("in_bounds"))
        ):
            return True
    return False


def _extract_projected_points(payload: Mapping[str, Any]) -> list[tuple[float, float, float]]:
    raw_pts = payload.get("points_xyz")
    if not isinstance(raw_pts, list):
        return []
    raw_projections = payload.get("projections")
    projections = raw_projections if isinstance(raw_projections, Mapping) and raw_projections else None
    pts: list[tuple[float, float, float]] = []
    for idx, raw in enumerate(raw_pts):
        pt = as_xyz(raw)
        if pt is None:
            continue
        if projections is not None and not _is_projection_visible(projections, idx):
            continue
        pts.append(pt)
    return pts


def _extract_top_level_points(payload: Mapping[str, Any]) -> list[tuple[float, float, float]]:
    found: list[tuple[float, float, float]] = []
    seen: set[tuple[float, float, float]] = set()

    def _add(pt: tuple[float, float, float] | None) -> None:
        if pt is not None and pt not in seen:
            seen.add(pt)
            found.append(pt)

    if payload.get("geometry_valid") is not False:
        _add(as_xyz(payload.get("point_xyz")))
    if payload.get("status") != "not_visible" and payload.get("verified_by_project") is not False:
        _add(as_xyz(payload.get("point_3d")))
    for pt in _extract_projected_points(payload):
        _add(pt)
    for pt in _extract_geometry_points(payload):
        _add(pt)
    return found


def _extract_batch_item_points(item: Mapping[str, Any]) -> list[tuple[float, float, float]]:
    if item.get("geometry_valid") is False:
        return []
    geom_pts = _extract_geometry_points(item)
    if geom_pts:
        return geom_pts
    if "geometry" not in item:
        pt = as_xyz(item.get("point_xyz"))
        if pt is not None:
            return [pt]
    return []


def extract_anchored_points(
    payload: Mapping[str, Any],
    *,
    default_sv: int | None,
) -> list[tuple[tuple[float, float, float], int]]:
    out: list[tuple[tuple[float, float, float], int]] = []
    seen: set[tuple[tuple[float, float, float], int]] = set()

    def _add(pt: tuple[float, float, float], sv: int | None) -> None:
        if sv is None:
            return
        pair = (pt, sv)
        if pair not in seen:
            seen.add(pair)
            out.append(pair)

    for pt in _extract_top_level_points(payload):
        _add(pt, default_sv)
    batch = payload.get("points")
    if isinstance(batch, list):
        for item in batch:
            if not isinstance(item, Mapping):
                continue
            item_sv = extract_snapshot_state_version(item)
            if item_sv is None:
                item_sv = default_sv
            for pt in _extract_batch_item_points(item):
                _add(pt, item_sv)
    return out
