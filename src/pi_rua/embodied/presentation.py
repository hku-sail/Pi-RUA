"""Embodied robot state, motion feedback, calibration, and locate compact projection functions."""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from pi_rua.core.tool_contracts import (
    TOOL_TAG_LOCALIZATION,
    CompactContext,
    CompactFn,
)
from pi_rua.runtime.agents.policy_compiler import register_completion_tool_fallback
from pi_rua.runtime.artifacts.atomic import write_json_atomic
from pi_rua.runtime.artifacts.contracts import (
    SCRATCH_LATEST_SNAPSHOT_RELPATH,
    register_telemetry_extractor,
)
from pi_rua.runtime.audit import register_scratch_shell_helper
from pi_rua.runtime.context.projection import (
    ProjectionContext,
    extract_state_version,
    register_projection_rule_factory,
)
from pi_rua.runtime.context.prompt import (
    PromptContext,
    PromptContribution,
    register_prompt_contributor,
)
from pi_rua.runtime.telemetry.logging import get_logger
from pi_rua.runtime.tools.presentation import (
    compact_tool_payload,
    is_empty_container,
    round_compact,
    round_physical,
)

logger = get_logger("embodied.presentation")

_UNSET = object()
_MANIP_SNAPSHOT_TOOL_NAMES = frozenset({"capture_scene", "move", "grasp", "release", "hold"})

_FEEDBACK_DROP_ARM_KEYS = frozenset({
    "actual_position",
    "actual_quaternion",
    "actual_gripper",
    "target_position",
    "target_quaternion",
    "target_gripper",
})

_FEEDBACK_EXEC_TARGET_KEYS = frozenset({
    "execution_target_position",
    "execution_target_quaternion",
})

_LOCATE_CONST_THRESHOLD_KEYS = frozenset({
    "min_ray_angle_deg",
    "max_allowed_reprojection_error_px",
})

# Unit-aware numerical precision for model-facing locate / ground_target / crop_zoom payloads:
# - 3D coordinates & metric distances: 4 decimals (0.1 mm)
# - Pixel coordinates: integer (0 decimals)
# - Angles (deg) & reprojection errors (px): 2 decimals
# - Crop scale factors: 3 decimals
# - Dimensionless scores / ratios: 4 decimals
LOCATE_DECIMALS_METERS = 4
LOCATE_DECIMALS_PIXELS = 0
LOCATE_DECIMALS_ANGLE_ERROR = 2
LOCATE_DECIMALS_SCALE = 3
LOCATE_DECIMALS_RATIO = 4

_LOCATE_PIXEL_KEYS = frozenset({
    "reprojected_pixels_xy",
    "pixel_xy",
    "pixel",
    "anchor_pixel",
    "segment_xy",
    "camera_pixels",
    "box",
    "crop_box_xyxy",
    "pixels",
    "input_pixels",
})

_LOCATE_METRIC_KEYS = frozenset({
    "point_xyz",
    "points_xyz",
    "point_3d",
    "ray_closest_distance_m",
    "depth_m",
    "median_xyz",
    "bounds_xyz",
    "z_percentiles",
    "spread_m",
    "spans_xyz_m",
    "table_plane",
    "offset_m",
    "residual_rms_m",
    "normal",
})

_LOCATE_ANGLE_ERROR_KEYS = frozenset({
    "ray_angle_deg",
    "reprojection_errors_px",
    "reprojection_error_px",
})

_LOCATE_RATIO_KEYS = frozenset({
    "score",
    "mask_fraction",
    "valid_depth_ratio",
})

_LOCATE_NUMERIC_TOP_KEYS = (
    "geometry_quality",
    "score",
    "box",
    "scale_xy",
    "table_plane",
    "samples",
    "projections",
    "points_xyz",
    "point_3d",
    "camera_pixels",
    "reprojection_error_px",
    "ray_angle_deg",
    "observations",
    "anchor_pixel",
    "segment_xy",
    "input_pixels",
    "crop_box_xyxy",
)


def round_locate_value(value: Any, *, key: str | None = None) -> Any:
    """Apply unit-aware numeric rounding to locate / ground_target / crop_zoom values."""
    if key in _LOCATE_PIXEL_KEYS:
        return round_compact(value, LOCATE_DECIMALS_PIXELS)
    if key in _LOCATE_METRIC_KEYS:
        return round_compact(value, LOCATE_DECIMALS_METERS)
    if key in _LOCATE_ANGLE_ERROR_KEYS:
        return round_compact(value, LOCATE_DECIMALS_ANGLE_ERROR)
    if key == "scale_xy":
        return round_compact(value, LOCATE_DECIMALS_SCALE)
    if key in _LOCATE_RATIO_KEYS:
        return round_compact(value, LOCATE_DECIMALS_RATIO)
    if isinstance(value, dict):
        return {k: round_locate_value(v, key=k) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(round_locate_value(item) for item in value)
    if isinstance(value, float):
        return round_compact(value, LOCATE_DECIMALS_METERS)
    return value


def round_locate_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of a locate / ground_target / crop_zoom payload with unit-aware rounding."""
    return {k: round_locate_value(v, key=k) for k, v in payload.items()}


def _finite_vector(value: Any, length: int) -> tuple[float, ...] | None:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    out: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        num = float(item)
        if not math.isfinite(num):
            return None
        out.append(num)
    return tuple(out)


def quaternion_wxyz_to_rpy(value: Any) -> tuple[float, float, float]:
    """Pure-stdlib wxyz quaternion to fixed-axis XYZ radians (yaw=0 at gimbal lock)."""
    quat = _finite_vector(value, 4)
    if quat is None:
        raise ValueError("quaternion_wxyz must be a finite 4-vector")
    w, x, y, z = quat
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-12:
        raise ValueError("quaternion_wxyz cannot be zero")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    r20 = 2.0 * (x * z - w * y)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    horizontal = math.hypot(r00, r10)
    if horizontal < 1e-12:
        roll, yaw = math.atan2(-r12, r11), 0.0
    else:
        roll, yaw = math.atan2(r21, r22), math.atan2(r10, r00)
    return (roll, math.atan2(-r20, horizontal), yaw)


def state_for_model(state):
    """Keep provenance and timing intact while formatting measured robot state."""
    result = deepcopy(state)
    if result.get("kind") == "devices":
        result["devices"] = round_physical(result["devices"])
        return result
    for arm in result.get("arms", {}).values():
        if not isinstance(arm, dict):
            continue
        cp = arm.get("control_pose")
        if isinstance(cp, dict) and "pose" not in arm:
            pos = _finite_vector(cp.get("position"), 3)
            quat = _finite_vector(cp.get("quaternion"), 4)
            if pos is not None and quat is not None:
                try:
                    arm["pose"] = round_physical([*pos, *quaternion_wxyz_to_rpy(quat)])
                except ValueError:
                    pass
        for key in ("control_pose", "joints", "gripper", "gripper_command"):
            if key in arm:
                arm[key] = round_physical(arm[key])
        meta = arm.get("metadata") or {}
        if "joint_limit_tightest" in meta:
            from pi_rua.core.proprioception import sanitize_joint_limit_tightest

            sanitized_jlt = sanitize_joint_limit_tightest(meta["joint_limit_tightest"])
            if sanitized_jlt is None:
                meta.pop("joint_limit_tightest", None)
            else:
                meta["joint_limit_tightest"] = sanitized_jlt
        for key in (
            "gripper_opening_m",
            "gripper_target_opening_m",
            "gripper_applied_command",
            "gripper_applied_target_opening_m",
            "closing_axis_world",
            "approach_axis_world",
            "joint_limit_margin_rad",
            "joint_limit_tightest",
            "T_world_from_root",
        ):
            if key in meta:
                meta[key] = round_physical(meta[key])
    root_meta = result.get("metadata") or {}
    for key in ("policy_state", "eef_pos", "eef_quat_xyzw", "gripper_qpos", "actor_observation_state"):
        if key in root_meta:
            root_meta[key] = round_physical(root_meta[key])
    for camera in root_meta.get("camera_provenance", {}).values():
        alignments = list(camera.get("actor_joint_alignment", {}).values())
        if "joint_alignment" in camera:
            alignments.append(camera["joint_alignment"])
        for aligned in alignments:
            if "joint_position_rad" in aligned:
                aligned["joint_position_rad"] = round_physical(aligned["joint_position_rad"])
    return result


def initial_state_json_for_prompt(state: Any, *, presentation_mode: str = "compact") -> str:
    """Serialize Turn-0 measured state, deriving arms[arm].pose outside presentation.mode=='raw'."""
    if presentation_mode == "raw":
        if hasattr(state, "model_dump_json"):
            return state.model_dump_json()
        return json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    raw = state.model_dump(mode="json") if hasattr(state, "model_dump") else state
    formatted = state_for_model(raw) if isinstance(raw, dict) else raw
    return json.dumps(formatted, ensure_ascii=False, separators=(",", ":"))


# Keep source_image_size_wh even in compact/dedup mode so the model retains source
# resolution; zoomed_image_size_wh duplicates top-level image_sizes_wh["crop_zoom_..."].
_CROP_ZOOM_VERBOSE_KEYS = frozenset({
    "coordinate_order",
    "zoomed_image_size_wh",
    "scale_xy",
})


def _rpy_to_quaternion_wxyz(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Pure-stdlib fixed-axis XYZ radians (R=Rz(yaw)@Ry(pitch)@Rx(roll)) to unit wxyz quaternion."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cy * cp * cr + sy * sp * sr
    x = cy * cp * sr - sy * sp * cr
    y = cy * sp * cr + sy * cp * sr
    z = sy * cp * cr - cy * sp * sr
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / norm, x / norm, y / norm, z / norm)


def _poses_match_se3(
    pose: Any,
    control_pose: Any,
    *,
    pos_tol_m: float = 1e-4,
    rot_tol_rad: float = 1e-3,
) -> bool:
    """Return True iff 6-DoF ``pose`` matches ``control_pose`` in both position and SO(3) orientation."""
    if not isinstance(control_pose, dict):
        return False
    pose_vec = _finite_vector(pose, 6)
    pos_vec = _finite_vector(control_pose.get("position"), 3)
    quat_vec = _finite_vector(control_pose.get("quaternion"), 4)
    if pose_vec is None or pos_vec is None or quat_vec is None:
        return False
    if math.dist(pose_vec[:3], pos_vec) > pos_tol_m:
        return False
    qw, qx, qy, qz = quat_vec
    q_norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if q_norm <= 1e-12:
        return False
    qb = (qw / q_norm, qx / q_norm, qy / q_norm, qz / q_norm)
    qa = _rpy_to_quaternion_wxyz(pose_vec[3], pose_vec[4], pose_vec[5])
    dot = abs(qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3])
    rot_err = 2.0 * math.acos(min(1.0, max(0.0, dot)))
    return rot_err <= rot_tol_rad


def compact_state_for_model(
    state: dict[str, Any],
    *,
    top_level_state_version: Any = None,
    dedup_static_fields: bool = False,
) -> dict[str, Any]:
    """Round measured robot state and drop empty/redundant fields without losing control signals."""
    result = state_for_model(state)
    if top_level_state_version is not None and result.get("state_version") == top_level_state_version:
        result.pop("state_version", None)
    if dedup_static_fields:
        if result.get("ended") is False:
            result.pop("ended", None)
        if top_level_state_version is not None and result.get("native_steps") == top_level_state_version:
            result.pop("native_steps", None)
    if result.get("kind") == "devices":
        if is_empty_container(result.get("metadata")):
            result.pop("metadata", None)
        return result
    for arm in result.get("arms", {}).values():
        if isinstance(arm.get("joints"), list) and len(arm["joints"]) == 0:
            arm.pop("joints", None)
        if dedup_static_fields:
            meta = arm.get("metadata")
            if isinstance(meta, dict) and "target_quaternion" in meta:
                meta["target_quaternion"] = round_physical(meta["target_quaternion"])
            if "pose" in arm and "control_pose" in arm and _poses_match_se3(arm["pose"], arm["control_pose"]):
                arm.pop("control_pose", None)
        if is_empty_container(arm.get("metadata")):
            arm.pop("metadata", None)
        for key in list(arm.keys()):
            if arm[key] is None:
                arm.pop(key, None)
    if is_empty_container(result.get("metadata")):
        result.pop("metadata", None)
    for key in list(result.keys()):
        if result[key] is None:
            result.pop(key, None)
    return result


def _is_recovery_active(recovery: Any) -> bool:
    if not recovery:
        return False
    if isinstance(recovery, dict):
        return bool(
            recovery.get("found")
            or recovery.get("used")
            or recovery.get("recovered")
            or recovery.get("applied")
        )
    return True


_CLEAN_REACHED_DROP_ARM_KEYS = frozenset({
    "actual_pose",
    "target_pose",
    "position_tolerance_m",
    "orientation_tolerance_rad",
    "gripper_command_submitted",
})


def _compact_arm_feedback(
    arm_fb: dict[str, Any],
    *,
    recovered_arm: bool = False,
    dedup_static_fields: bool = False,
    clean_pose_reached: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    arm_recovery = arm_fb.get("goal_recovery")
    recovery_active = recovered_arm or _is_recovery_active(arm_recovery)
    exec_pos = arm_fb.get("execution_target_position")
    exec_quat = arm_fb.get("execution_target_quaternion")
    target_differs = (
        (exec_pos is not None and exec_pos != arm_fb.get("target_position"))
        or (exec_quat is not None and exec_quat != arm_fb.get("target_quaternion"))
    )
    keep_exec_target = recovery_active or target_differs
    opening_status = arm_fb.get("opening_status")
    ignored_opening_statuses = (None, "not_requested", "unavailable") if dedup_static_fields else (None, "not_requested")
    include_opening = opening_status not in ignored_opening_statuses
    drop_clean_echo = (
        dedup_static_fields
        and clean_pose_reached
        and arm_fb.get("pose_reached") is True
        and not keep_exec_target
    )

    for key, value in arm_fb.items():
        if key in _FEEDBACK_DROP_ARM_KEYS:
            continue
        if drop_clean_echo and key in _CLEAN_REACHED_DROP_ARM_KEYS:
            continue
        if key in _FEEDBACK_EXEC_TARGET_KEYS and not keep_exec_target:
            continue
        if key in ("opening_status", "opening_reached") and not include_opening:
            continue
        if key == "goal_recovery" and not _is_recovery_active(arm_recovery):
            continue
        if value is None or is_empty_container(value):
            continue
        out[key] = round_physical(value)
    return out


def _is_fully_flattened(parent: dict[str, Any], child: Any) -> bool:
    return isinstance(child, dict) and all(k in parent and parent[k] == v for k, v in child.items())


def _compact_stop_evidence(evidence: Any) -> Any:
    if not isinstance(evidence, dict):
        return round_physical(evidence)
    out = {
        key: value
        for key, value in evidence.items()
        if value is not None and not is_empty_container(value)
    }
    failures = out.get("failures")
    arm = out.get("arm")
    if isinstance(failures, dict) and isinstance(arm, str) and list(failures.keys()) == [arm]:
        if _is_fully_flattened(out, failures[arm]):
            out.pop("failures", None)
    arms = out.get("arms")
    if isinstance(arms, dict) and isinstance(arm, str) and list(arms.keys()) == [arm]:
        if _is_fully_flattened(out, arms[arm]):
            out.pop("arms", None)
    return round_physical(out)


def feedback_for_model(
    feedback: dict[str, Any],
    *,
    dedup_static_fields: bool = False,
) -> dict[str, Any]:
    """Deduplicate pose/gripper repeats and strip nulls/empty containers while preserving all diagnostics."""
    if not isinstance(feedback, dict):
        return round_physical(feedback)
    out: dict[str, Any] = {}
    steps_executed = feedback.get("steps_executed")
    top_recovery = feedback.get("goal_recovery")
    top_recovery_active = _is_recovery_active(top_recovery)
    clean_pose_reached = (
        feedback.get("stop_reason") == "pose_reached"
        and feedback.get("pose_reached") is True
        and not top_recovery_active
    )
    recovered_arm_name = (
        top_recovery.get("arm")
        if top_recovery_active and isinstance(top_recovery, dict)
        else None
    )
    for key, value in feedback.items():
        if key == "control_frames":
            continue
        if key == "no_execution" and not value:
            continue
        if key == "executed_native_steps" and steps_executed is not None and value == steps_executed:
            continue
        if dedup_static_fields:
            if clean_pose_reached and key in ("profile", "requested_max_steps"):
                continue
            if (
                key == "targets_reached"
                and "pose_reached" in feedback
                and value == feedback.get("pose_reached")
            ):
                continue
        if key == "arms" and isinstance(value, dict):
            arms_out = {
                arm_name: (
                    _compact_arm_feedback(
                        arm_val,
                        recovered_arm=(
                            top_recovery_active
                            and (recovered_arm_name is None or recovered_arm_name == arm_name)
                        ),
                        dedup_static_fields=dedup_static_fields,
                        clean_pose_reached=clean_pose_reached,
                    )
                    if isinstance(arm_val, dict)
                    else round_physical(arm_val)
                )
                for arm_name, arm_val in value.items()
            }
            if arms_out:
                out["arms"] = arms_out
            continue
        if key == "goal_recovery":
            if not top_recovery_active:
                continue
        if key == "stop_evidence":
            if value is None or is_empty_container(value):
                continue
            compact_ev = _compact_stop_evidence(value)
            if compact_ev is not None and not is_empty_container(compact_ev):
                out["stop_evidence"] = compact_ev
            continue
        if value is None or is_empty_container(value):
            continue
        out[key] = round_physical(value)
    return out


def compact_camera_calibration(
    cal_map: dict[str, Any],
    *,
    omit_image_path: bool = False,
) -> dict[str, Any]:
    """Quantize K/T and optionally strip local image_path when shell/file read is disabled."""
    out: dict[str, Any] = {}
    for cam, entry in cal_map.items():
        if not isinstance(entry, dict):
            out[cam] = deepcopy(entry)
            continue
        item: dict[str, Any] = {}
        for key, value in entry.items():
            if key == "image_path" and omit_image_path:
                continue
            if key == "intrinsic_K":
                item[key] = round_compact(value, 1)
            elif key == "T_world_from_optical":
                item[key] = round_compact(value, 4)
            elif value is not None:
                item[key] = deepcopy(value)
        out[cam] = item
    return out


def _strip_locate_noise(node: dict[str, Any]) -> None:
    node.pop("message", None)
    node.pop("requested_snapshot_id", None)
    overlay = node.get("overlay")
    if isinstance(overlay, dict):
        overlay.pop("artifact_id", None)
        overlay.pop("path", None)
        if not overlay:
            node.pop("overlay", None)
    overlays = node.get("overlays")
    if isinstance(overlays, dict):
        for cam in list(overlays.keys()):
            ov = overlays[cam]
            if isinstance(ov, dict):
                ov.pop("artifact_id", None)
                ov.pop("path", None)
                if not ov:
                    overlays.pop(cam, None)
        if not overlays:
            node.pop("overlays", None)
    artifact = node.get("artifact")
    if isinstance(artifact, dict):
        artifact.pop("artifact_id", None)
        artifact.pop("path", None)
        if not artifact:
            node.pop("artifact", None)
    geom = node.get("geometry")
    if isinstance(geom, dict):
        for key in _LOCATE_CONST_THRESHOLD_KEYS:
            geom.pop(key, None)
        for key in list(geom.keys()):
            if geom[key] is None or is_empty_container(geom[key]):
                geom.pop(key, None)
        node["geometry"] = round_locate_value(geom)
    for num_key in _LOCATE_NUMERIC_TOP_KEYS:
        if num_key in node and node[num_key] is not None:
            node[num_key] = round_locate_value(node[num_key], key=num_key)


def compact_scene_payload(payload: dict[str, Any], ctx: CompactContext) -> dict[str, Any]:
    """Tool compact_fn for scene observation tools (view_env_state, capture_scene)."""
    out = payload
    if isinstance(out.get("camera_calibration"), dict):
        out["camera_calibration"] = compact_camera_calibration(
            out["camera_calibration"],
            omit_image_path=ctx.omit_image_path,
        )
    if isinstance(out.get("state"), dict):
        out["state"] = compact_state_for_model(
            out["state"],
            top_level_state_version=ctx.state_version,
            dedup_static_fields=ctx.dedup_static_fields,
        )
    return out


def compact_motion_payload(payload: dict[str, Any], ctx: CompactContext) -> dict[str, Any]:
    """Tool compact_fn for gripper/hold motion tools."""
    out = compact_scene_payload(payload, ctx)
    if isinstance(out.get("feedback"), dict):
        out["feedback"] = feedback_for_model(
            out["feedback"],
            dedup_static_fields=ctx.dedup_static_fields,
        )
    return out


def compact_move_payload(payload: dict[str, Any], ctx: CompactContext) -> dict[str, Any]:
    """Tool compact_fn for move: compact scene + feedback + deduplicate joint_limit_tightest."""
    out = compact_motion_payload(payload, ctx)
    if isinstance(out.get("feedback"), dict) and isinstance(out.get("state"), dict):
        fb_arms = out["feedback"].get("arms")
        st_arms = out["state"].get("arms")
        if isinstance(fb_arms, dict) and isinstance(st_arms, dict):
            for arm_name, arm_fb in fb_arms.items():
                if not isinstance(arm_fb, dict) or "joint_limit_tightest" not in arm_fb:
                    continue
                st_arm = st_arms.get(arm_name)
                if isinstance(st_arm, dict) and isinstance(st_arm.get("metadata"), dict):
                    st_arm["metadata"].pop("joint_limit_tightest", None)
                    if is_empty_container(st_arm["metadata"]):
                        st_arm.pop("metadata", None)
    return out


def compact_locate_payload(payload: dict[str, Any], ctx: CompactContext) -> dict[str, Any]:
    """Tool compact_fn for locate, crop_zoom, and ground_target."""
    out = compact_scene_payload(payload, ctx)
    _strip_locate_noise(out)
    if isinstance(out.get("points"), list):
        for pt in out["points"]:
            if isinstance(pt, dict):
                _strip_locate_noise(pt)
    if isinstance(out.get("crops"), list):
        for item in out["crops"]:
            if isinstance(item, dict):
                _strip_locate_noise(item)
                if ctx.dedup_static_fields:
                    for key in _CROP_ZOOM_VERBOSE_KEYS:
                        item.pop(key, None)
    if ctx.dedup_static_fields and ("crop_box_xyxy" in out or "crops" in out):
        for key in _CROP_ZOOM_VERBOSE_KEYS:
            out.pop(key, None)
    return out


def compact_episode_payload(payload: dict[str, Any], ctx: CompactContext) -> dict[str, Any]:
    """Tool compact_fn for finish / submit_subtask."""
    out = payload
    if isinstance(out.get("state"), dict):
        out["state"] = compact_state_for_model(
            out["state"],
            top_level_state_version=ctx.state_version,
            dedup_static_fields=ctx.dedup_static_fields,
        )
    return out


@functools.lru_cache(maxsize=1)
def _embodied_compact_fns_from_tool_defs() -> Mapping[str, CompactFn]:
    """Single-source mapping derived from `@tool(compact=...)` metadata across embodied providers."""
    from pi_rua.embodied.registry import default_embodied_tool_metadata

    return {
        name: meta.compact_fn
        for name, meta in default_embodied_tool_metadata().items()
        if meta.compact_fn is not None
    }


def compact_embodied_tool_payload(
    tool_name: str,
    payload: dict[str, Any],
    *,
    omit_image_path: bool = False,
    dedup_static_fields: bool = False,
) -> dict[str, Any]:
    """Apply generic compaction plus the embodied compact_fn declared on `@tool(compact=...)`."""
    return compact_tool_payload(
        payload,
        compact_fn=_embodied_compact_fns_from_tool_defs().get(tool_name),
        omit_image_path=omit_image_path,
        dedup_static_fields=dedup_static_fields,
    )


def _context_has_manipulation_snapshot_tools(context: PromptContext) -> bool:
    if context.tool_metadata:
        for name, meta in context.tool_metadata.items():
            tags = getattr(meta, "tags", frozenset())
            if "produces_snapshot" in tags or name in _MANIP_SNAPSHOT_TOOL_NAMES:
                return True
        return False
    if context.tool_names:
        return any(name in _MANIP_SNAPSHOT_TOOL_NAMES for name in context.tool_names)
    ep_state = getattr(context.episode, "state", None)
    if ep_state is not None:
        return bool(getattr(ep_state, "arms", None)) or getattr(ep_state, "kind", None) == "devices"
    return True


def _context_has_localization_tool(context: PromptContext) -> bool:
    if context.tool_metadata:
        return any(
            TOOL_TAG_LOCALIZATION in getattr(meta, "tags", frozenset()) or name == "locate"
            for name, meta in context.tool_metadata.items()
        )
    return not context.tool_names or "locate" in context.tool_names


class ScratchSnapshotPromptContributor:
    """Layer-2 PromptContributor emitting manipulation scratch-snapshot & snap_tools ergonomics."""

    contributor_id = "embodied.scratch_snapshot"
    layer = "storage_access"

    def contribute(self, context: PromptContext) -> PromptContribution | None:
        if context.session_dir is None or not context.scratch_snapshot_enabled:
            return None
        include_storage = (
            context.allow_storage_access
            if context.allow_storage_access is not None
            else context.codex_shell_tools
        )
        if not include_storage or not _context_has_manipulation_snapshot_tools(context):
            return None

        ep_state = getattr(context.episode, "state", None)
        is_devices = getattr(ep_state, "kind", None) == "devices"
        scratch_dir = str(context.session_dir / "scratch")
        snapshot_path = f"{scratch_dir}/latest_snapshot.json"
        snap_tools = ["`capture_scene`", "`move`", "`grasp`", "`release`", "`hold`"]
        bullets = [
            (
                f"- `{snapshot_path}` is updated after each snapshot-bearing observation or action call "
                f"({', '.join(snap_tools)}) with its `snapshot_id`, `state_version`, "
                "`state`, and returned `camera_calibration` (`image_path`, `image_size_wh`, and `intrinsic_K`/"
                "`T_world_from_optical` when calibrated). It does not exist before the first snapshot call and "
                "lists only the cameras returned by that call—load it instead of copying paths or matrices by hand."
            ),
        ]
        if context.can_execute_shell:
            snap_script = f"{scratch_dir}/snap_tools.py"
            bullets.append(
                f"- Pre-seeded helper `{snap_script}` reads `{snapshot_path}` automatically: run "
                f"`python3 {snap_script} sheet` (optional `--crops cam:x0,y0,x1,y1 ...` and `--xyz [label:]x,y,z ...`) "
                "to combine camera views or zoomed crops with `[x, y]` coordinate grids into a single "
                "side-by-side image per inspection and view it with `view_image`; use `info` for state/cameras "
                "and `ray cam:x,y --z <height>` only when single-view occlusion prevents two-view localization."
            )
            if _context_has_localization_tool(context):
                bullets.append(
                    "- Do not hand-code camera calibration or triangulation matrices in shell: use MCP "
                    '`locate(method="triangulate")` for two-view 3D localization (lossless float64 calibration + '
                    "visual verification overlays), using `snap_tools.py sheet` to read accurate `[x, y]` "
                    "pixels or project `--xyz` checks. Prefer 1 `snap_tools.py` call + 1 `view_image` per "
                    "observation step rather than multi-turn ad-hoc scripts; avoid >2 shell calls without "
                    "advancing perception or motion."
                )
            else:
                bullets.append(
                    "- Prefer 1 `snap_tools.py` call + 1 `view_image` per observation step rather than "
                    "multi-turn ad-hoc scripts; avoid >2 shell calls without advancing perception or motion."
                )
        if context.presentation_mode != "raw" and not is_devices:
            bullets.append(
                "- Read `state.arms[arm].pose` (`[x,y,z,roll,pitch,yaw]`) directly from tool receipts or "
                "`latest_snapshot.json` instead of converting quaternions manually."
            )
        return PromptContribution(
            system="Scratch workspace ergonomics:\n\n" + "\n".join(bullets),
            source="runtime/scratch_snapshot",
        )


def _has_calibrated_camera(cal: Mapping[str, Any]) -> bool:
    return any(
        isinstance(entry, Mapping)
        and (
            entry.get("intrinsic_K") is not None
            or entry.get("T_world_from_optical") is not None
        )
        for entry in cal.values()
    )


class EmbodiedScratchSnapshotRule:
    """Layer-2 ProjectionRule writing ``scratch/latest_snapshot.json`` before static-field dedup."""

    rule_id = "embodied.scratch_snapshot"

    def __init__(self) -> None:
        self._latest_state_version: int = -1
        self._latest_has_calibrated: bool = False

    def apply(self, payload: dict[str, Any], ctx: ProjectionContext) -> dict[str, Any]:
        if (
            not ctx.write_scratch_snapshot
            or ctx.session_dir is None
            or "produces_snapshot" not in ctx.tool_metadata.tags
        ):
            return payload
        sv = extract_state_version(payload)
        if sv is None and self._latest_state_version >= 0:
            return payload
        if sv is not None and sv < self._latest_state_version:
            return payload

        sid = payload.get("snapshot_id")
        has_snapshot = isinstance(sid, str) and bool(sid)
        raw_cal = payload.get("camera_calibration")
        cal = raw_cal if isinstance(raw_cal, dict) else {}
        has_calibrated = _has_calibrated_camera(cal)

        if not has_snapshot:
            # Only invalidate on a motion tool that actually advanced state_version;
            # never let a snapshot-less call clobber a snapshot at the same version.
            if "motion" not in ctx.tool_metadata.tags:
                return payload
            if sv is None or sv <= self._latest_state_version:
                return payload
        elif sv is not None and sv == self._latest_state_version:
            if self._latest_has_calibrated and not has_calibrated:
                return payload

        record: dict[str, Any] = {
            "snapshot_id": sid if has_snapshot else None,
            "state_version": sv,
            "tool_name": ctx.tool_name,
            "state": payload.get("state"),
            "camera_calibration": cal if has_snapshot else {},
        }
        if has_snapshot and isinstance(payload.get("image_cameras"), list):
            record["image_cameras"] = payload["image_cameras"]
        img_sv = payload.get("image_state_version")
        if has_snapshot and isinstance(img_sv, int) and not isinstance(img_sv, bool):
            record["image_state_version"] = img_sv
        try:
            write_json_atomic(ctx.session_dir / SCRATCH_LATEST_SNAPSHOT_RELPATH, record)
        except (OSError, TypeError, ValueError) as exc:
            logger.warning("Failed to update %s: %s", SCRATCH_LATEST_SNAPSHOT_RELPATH, exc)
            return payload
        if sv is not None:
            self._latest_state_version = sv
        self._latest_has_calibrated = bool(has_snapshot and has_calibrated)
        return payload

    def close(self) -> None:
        self._latest_state_version = -1
        self._latest_has_calibrated = False


class EmbodiedStaticFieldDedupRule:
    """Layer-2 ProjectionRule deduplicating session-static calibration, hand_geometry, and target_quaternion."""

    rule_id = "embodied.static_field_dedup"

    def __init__(self) -> None:
        self._seen_cam_cal: dict[str, Any] = {}
        self._seen_arm_target_quat: dict[str, Any] = {}
        self._seen_arm_hand_geometry: dict[str, Any] = {}
        self._seen_root_hand_geometry: Any = _UNSET

    def _dedup_camera_calibration(self, payload: dict[str, Any]) -> None:
        cal = payload.get("camera_calibration")
        if not isinstance(cal, dict):
            return
        reduced_cal: dict[str, Any] = {}
        for cam, entry in cal.items():
            if not isinstance(entry, dict) or cam not in self._seen_cam_cal or not isinstance(
                self._seen_cam_cal[cam], dict
            ):
                if cam not in self._seen_cam_cal or self._seen_cam_cal[cam] != entry:
                    reduced_cal[cam] = entry
                    self._seen_cam_cal[cam] = deepcopy(entry)
                continue
            prev = self._seen_cam_cal[cam]
            delta = {k: v for k, v in entry.items() if k not in prev or prev[k] != v}
            if delta:
                reduced_cal[cam] = delta
            self._seen_cam_cal[cam] = deepcopy(entry)
        if reduced_cal:
            payload["camera_calibration"] = reduced_cal
        else:
            payload.pop("camera_calibration", None)

    def _dedup_arm_static_fields(self, arm_name: str, arm: dict[str, Any]) -> None:
        meta = arm.get("metadata")
        if not isinstance(meta, dict):
            return
        if "hand_geometry" in meta:
            hg = meta["hand_geometry"]
            if arm_name in self._seen_arm_hand_geometry and self._seen_arm_hand_geometry[arm_name] == hg:
                meta.pop("hand_geometry", None)
            else:
                self._seen_arm_hand_geometry[arm_name] = deepcopy(hg)
        if "target_quaternion" in meta:
            tq = meta["target_quaternion"]
            if arm_name in self._seen_arm_target_quat and self._seen_arm_target_quat[arm_name] == tq:
                meta.pop("target_quaternion", None)
            else:
                self._seen_arm_target_quat[arm_name] = deepcopy(tq)
        if not meta:
            arm.pop("metadata", None)

    def _dedup_state_static_fields(self, payload: dict[str, Any]) -> None:
        state = payload.get("state")
        if not isinstance(state, dict):
            return
        root_meta = state.get("metadata")
        if isinstance(root_meta, dict) and "hand_geometry" in root_meta:
            hg = root_meta["hand_geometry"]
            if self._seen_root_hand_geometry is not _UNSET and self._seen_root_hand_geometry == hg:
                root_meta.pop("hand_geometry", None)
                if not root_meta:
                    state.pop("metadata", None)
            else:
                self._seen_root_hand_geometry = deepcopy(hg)
        arms = state.get("arms")
        if isinstance(arms, dict):
            for arm_name, arm in arms.items():
                if isinstance(arm, dict):
                    self._dedup_arm_static_fields(str(arm_name), arm)

    def apply(self, payload: dict[str, Any], ctx: ProjectionContext) -> dict[str, Any]:
        if ctx.is_passthrough or not ctx.dedup_static_fields or not ctx.call_succeeded:
            return payload
        self._dedup_camera_calibration(payload)
        self._dedup_state_static_fields(payload)
        return payload

    def close(self) -> None:
        self._seen_cam_cal.clear()
        self._seen_arm_target_quat.clear()
        self._seen_arm_hand_geometry.clear()
        self._seen_root_hand_geometry = _UNSET


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _sanitize_scalar(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 5) if math.isfinite(value) else None
    return value


def _primary_arm_mapping(container: Mapping[str, Any]) -> Mapping[str, Any] | None:
    arms = container.get("arms")
    if not isinstance(arms, Mapping):
        return None
    for preferred in ("arm", "arm0"):
        candidate = arms.get(preferred)
        if isinstance(candidate, Mapping):
            return candidate
    return next((v for v in arms.values() if isinstance(v, Mapping)), None)


def _extract_arm_telemetry(arm: Mapping[str, Any] | None) -> tuple[list[float] | None, float | None, Any]:
    if arm is None:
        return None, None, None
    pos: list[float] | None = None
    cp = arm.get("control_pose")
    if isinstance(cp, Mapping):
        raw_pos = cp.get("position")
        if isinstance(raw_pos, (list, tuple)) and len(raw_pos) >= 3:
            c0, c1, c2 = _finite_float(raw_pos[0]), _finite_float(raw_pos[1]), _finite_float(raw_pos[2])
            if c0 is not None and c1 is not None and c2 is not None:
                pos = [round(c0, 5), round(c1, 5), round(c2, 5)]
    g_val = _finite_float(arm.get("gripper"))
    gripper = round(g_val, 4) if g_val is not None else None
    raw_cmd = arm.get("gripper_command")
    gripper_cmd = _sanitize_scalar(raw_cmd) if raw_cmd is not None else None
    return pos, gripper, gripper_cmd


def _extract_feedback_telemetry(
    fb: Mapping[str, Any],
) -> tuple[float | None, bool | None, str | None]:
    fb_arm = _primary_arm_mapping(fb)
    pe_val = _finite_float(fb.get("position_error_m"))
    if pe_val is None and fb_arm is not None:
        pe_val = _finite_float(fb_arm.get("position_error_m"))
    pos_err = round(pe_val, 5) if pe_val is not None else None

    pose_reached = fb.get("pose_reached") if isinstance(fb.get("pose_reached"), bool) else None
    if pose_reached is None and fb_arm is not None and isinstance(fb_arm.get("pose_reached"), bool):
        pose_reached = fb_arm.get("pose_reached")
    if pose_reached is None and isinstance(fb.get("targets_reached"), bool):
        pose_reached = fb.get("targets_reached")
    stop_reason = fb.get("stop_reason") if isinstance(fb.get("stop_reason"), str) else None
    return pos_err, pose_reached, stop_reason


class ManipulationTelemetryExtractor:
    """Layer-2 TelemetryExtractor decoding manipulation arm state & motion feedback."""

    domain = "manipulation"

    def extract_point(
        self,
        tool_name: str,
        output: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        del tool_name
        if not isinstance(output, Mapping):
            return None
        raw_state = output.get("state")
        state: Mapping[str, Any] = raw_state if isinstance(raw_state, Mapping) else {}
        raw_fb = output.get("feedback")
        fb: Mapping[str, Any] = raw_fb if isinstance(raw_fb, Mapping) else {}
        pos, gripper, gripper_cmd = _extract_arm_telemetry(_primary_arm_mapping(state))
        pos_err, pose_reached, stop_reason = _extract_feedback_telemetry(fb)
        step = _sanitize_scalar(state.get("native_steps"))
        if pos is None and gripper is None and pos_err is None and pose_reached is None:
            return None
        return {
            "step": step,
            "eef_pos": pos,
            "gripper": gripper,
            "gripper_cmd": gripper_cmd,
            "pos_err_m": pos_err,
            "pose_reached": pose_reached,
            "stop_reason": stop_reason,
        }

    def extract_steps(self, output: Mapping[str, Any]) -> int | None:
        state = output.get("state")
        if isinstance(state, Mapping):
            native_steps = state.get("native_steps")
            if isinstance(native_steps, int) and not isinstance(native_steps, bool):
                return native_steps
            steps = state.get("steps")
            if isinstance(steps, int) and not isinstance(steps, bool):
                return steps
        return None


def register_embodied_presentation_adapters() -> None:
    """Idempotently register Layer-2 prompt, projection, telemetry, audit, and completion adapters."""
    register_prompt_contributor(ScratchSnapshotPromptContributor())
    register_projection_rule_factory(
        EmbodiedScratchSnapshotRule.rule_id,
        EmbodiedScratchSnapshotRule,
    )
    register_projection_rule_factory(
        EmbodiedStaticFieldDedupRule.rule_id,
        EmbodiedStaticFieldDedupRule,
    )
    register_telemetry_extractor(ManipulationTelemetryExtractor(), default=True)
    register_scratch_shell_helper("snap_tools.py")
    register_completion_tool_fallback("finish", requires_ended_flag=False)
    register_completion_tool_fallback("submit_subtask", requires_ended_flag=True)


register_embodied_presentation_adapters()

