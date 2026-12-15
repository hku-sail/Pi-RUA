"""Stateless, backend-agnostic 3-stage kinematic and contact stop diagnostics.

All computations rely strictly on robot proprioception (``joint_limit_margin_rad``,
``joint_limit_tightest``, ``approach_axis_world``, ``closing_axis_world``),
commanded tracking error (``remaining_delta_xyz``), and declared gripper body
geometry (``hand_geometry``).  Zero benchmark, task, or backend assumptions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np

from pi_rua.core.proprioception import sanitize_joint_limit_tightest


class CauseHint(StrEnum):
    JOINT_LIMIT_PINNED = "joint_limit_pinned"
    AXIAL_CONTACT_TIP_OR_HOUSING = "axial_contact_tip_or_housing"
    HOUSING_OVERHANG = "external_collision_check_housing_overhang"
    LATERAL_STOP_OR_WRIST_CLEARANCE = "lateral_contact_check_stop_or_wrist_clearance"
    EXTERNAL_COLLISION_JOINTS_FREE = "external_collision_joints_free"


@dataclass(frozen=True)
class DiagnosticConfig:
    jlm_pinned_rad: float = 0.08
    jlm_warn_rad: float = 0.15
    jlm_free_rad: float = 0.20
    axial_min_cos: float = 0.70
    housing_asym_min_half_m: float = 0.02
    min_remaining_norm_m: float = 1e-4
    min_axis_norm: float = 1e-6


DEFAULT_CONFIG = DiagnosticConfig()

JointLimitStatus = Literal["pinned", "warn", "mid", "free", "unknown"]


@dataclass(frozen=True)
class JointLimitAnalysis:
    margin_rad: float | None
    status: JointLimitStatus
    tightest: dict[str, Any] | None


@dataclass(frozen=True)
class MotionDirectionAnalysis:
    approach_axis: tuple[float, float, float]
    direction: tuple[float, float, float]
    axial_dot: float
    axial_cos: float
    is_axial: bool
    wrist_clearance_tilt_axis_world: list[float] | None


@dataclass(frozen=True)
class HousingClearanceAnalysis:
    hand_extent_along_remaining_m: float
    hand_min_extent_after_yaw_m: float
    yaw_reduces_extent: bool
    housing_wide_axis_world: list[float] | None
    housing_lateral_half_extents_m: list[float] | None


def _finite_float(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def _finite_vec3(value: Any) -> np.ndarray | None:
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.shape[0] != 3:
            return None
        seq = value.tolist()
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        seq = value
    else:
        return None
    coords: list[float] = []
    for item in seq:
        num = _finite_float(item)
        if num is None:
            return None
        coords.append(num)
    return np.asarray(coords, dtype=float)


def _finite_unit_vec(
    value: Any,
    *,
    min_norm: float = DEFAULT_CONFIG.min_axis_norm,
) -> np.ndarray | None:
    arr = _finite_vec3(value)
    if arr is None:
        return None
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= min_norm:
        return None
    return arr / norm


def _round_vec3(vec: np.ndarray, decimals: int = 3) -> list[float]:
    return [round(float(v), decimals) or 0.0 for v in vec]


def _arm_metadata(arm_state: Any) -> Mapping[str, Any]:
    raw_meta = getattr(arm_state, "metadata", None)
    return raw_meta if isinstance(raw_meta, Mapping) else {}


def analyze_joint_limits(
    arm_state: Any,
    cfg: DiagnosticConfig = DEFAULT_CONFIG,
) -> JointLimitAnalysis:
    """Stage 1: extract and classify joint-limit margin on canonical rounded boundaries."""
    meta = _arm_metadata(arm_state)
    jlm = _finite_float(meta.get("joint_limit_margin_rad"))
    if jlm is None:
        return JointLimitAnalysis(margin_rad=None, status="unknown", tightest=None)

    jlm_rounded = round(max(0.0, jlm), 4) or 0.0
    if jlm_rounded < cfg.jlm_pinned_rad:
        status: JointLimitStatus = "pinned"
    elif jlm_rounded < cfg.jlm_warn_rad:
        status = "warn"
    elif jlm_rounded <= cfg.jlm_free_rad:
        status = "mid"
    else:
        status = "free"

    tightest = (
        sanitize_joint_limit_tightest(meta.get("joint_limit_tightest"))
        if jlm_rounded < cfg.jlm_warn_rad
        else None
    )
    return JointLimitAnalysis(margin_rad=jlm_rounded, status=status, tightest=tightest)


def analyze_motion_direction(
    arm_state: Any,
    remaining_delta_xyz: Any,
    cfg: DiagnosticConfig = DEFAULT_CONFIG,
) -> MotionDirectionAnalysis | None:
    """Stage 2: classify axial vs lateral blocked motion and wrist-clearance tilt axis.

    Depends only on ``approach_axis_world`` and ``remaining_delta_xyz`` so it works
    even on backends without ``hand_geometry`` or ``closing_axis_world``.
    """
    meta = _arm_metadata(arm_state)
    a_axis = _finite_unit_vec(meta.get("approach_axis_world"), min_norm=cfg.min_axis_norm)
    if a_axis is None:
        return None

    delta_vec = _finite_vec3(remaining_delta_xyz)
    if delta_vec is None:
        return None
    delta_norm = float(np.linalg.norm(delta_vec))
    if not math.isfinite(delta_norm) or delta_norm <= cfg.min_remaining_norm_m:
        return None

    direction = delta_vec / delta_norm
    axial_dot = float(np.dot(direction, a_axis))
    axial_cos = abs(axial_dot)
    is_axial = axial_cos >= cfg.axial_min_cos - 1e-9

    # Right-hand rule: rotating by +theta around normalize(a x u) rotates fingertip
    # axis +a toward blocked lateral direction +u and swings wrist -a away toward -u.
    wrist_tilt_axis: list[float] | None = None
    if not is_axial:
        rem_perp = delta_vec - float(np.dot(delta_vec, a_axis)) * a_axis
        perp_norm = float(np.linalg.norm(rem_perp))
        if math.isfinite(perp_norm) and perp_norm > cfg.min_axis_norm:
            u_vec = rem_perp / perp_norm
            tilt_raw = np.cross(a_axis, u_vec)
            tilt_norm = float(np.linalg.norm(tilt_raw))
            if math.isfinite(tilt_norm) and tilt_norm > cfg.min_axis_norm:
                wrist_tilt_axis = _round_vec3(tilt_raw / tilt_norm, 3)

    return MotionDirectionAnalysis(
        approach_axis=(float(a_axis[0]), float(a_axis[1]), float(a_axis[2])),
        direction=(float(direction[0]), float(direction[1]), float(direction[2])),
        axial_dot=axial_dot,
        axial_cos=axial_cos,
        is_axial=is_axial,
        wrist_clearance_tilt_axis_world=wrist_tilt_axis,
    )


def analyze_housing_clearance(
    arm_state: Any,
    hand_geometry: Any,
    direction: MotionDirectionAnalysis | None,
    cfg: DiagnosticConfig = DEFAULT_CONFIG,
) -> HousingClearanceAnalysis | None:
    """Stage 3: optional housing extent and lateral asymmetry analysis."""
    if direction is None or not isinstance(hand_geometry, Mapping):
        return None

    spans: list[float] = []
    for key in (
        "housing_closing_span_m",
        "housing_perp_span_m",
        "housing_back_m",
        "fingertip_forward_m",
    ):
        num = _finite_float(hand_geometry.get(key))
        if num is None or num < 0.0:
            return None
        spans.append(num)
    w_close, w_perp, back_m, fwd_m = spans

    meta = _arm_metadata(arm_state)
    c_axis = _finite_unit_vec(meta.get("closing_axis_world"), min_norm=cfg.min_axis_norm)
    if c_axis is None:
        return None
    a_axis = np.asarray(direction.approach_axis, dtype=float)
    if abs(float(np.dot(c_axis, a_axis))) > 1e-2:
        return None
    c_ortho = c_axis - float(np.dot(c_axis, a_axis)) * a_axis
    c_ortho_norm = float(np.linalg.norm(c_ortho))
    if not math.isfinite(c_ortho_norm) or c_ortho_norm <= cfg.min_axis_norm:
        return None
    c_u = c_ortho / c_ortho_norm
    p_u = np.cross(a_axis, c_u)

    dir_vec = np.asarray(direction.direction, dtype=float)
    d_c = float(np.dot(dir_vec, c_u))
    d_p = float(np.dot(dir_vec, p_u))
    d_a = direction.axial_dot
    d_lat = math.hypot(d_c, d_p)

    closing_half = 0.5 * w_close
    perp_half = 0.5 * w_perp
    axial_extent = max(0.0, d_a) * fwd_m + max(0.0, -d_a) * back_m
    current_extent = abs(d_c) * closing_half + abs(d_p) * perp_half + axial_extent
    min_yaw_extent = min(current_extent, d_lat * min(closing_half, perp_half) + axial_extent)
    yaw_reduces_extent = (current_extent - min_yaw_extent) >= cfg.housing_asym_min_half_m - 1e-9

    housing_wide_axis_world: list[float] | None = None
    housing_lateral_half_extents_m: list[float] | None = None
    if abs(closing_half - perp_half) >= cfg.housing_asym_min_half_m - 1e-9:
        wide_axis = c_u if w_close >= w_perp else p_u
        for comp in wide_axis:
            if abs(float(comp)) >= 5e-4:
                if float(comp) < 0.0:
                    wide_axis = -wide_axis
                break
        housing_wide_axis_world = _round_vec3(wide_axis, 3)
        housing_lateral_half_extents_m = [
            round(max(closing_half, perp_half), 4) or 0.0,
            round(min(closing_half, perp_half), 4) or 0.0,
        ]

    return HousingClearanceAnalysis(
        hand_extent_along_remaining_m=round(current_extent, 4) or 0.0,
        hand_min_extent_after_yaw_m=round(min_yaw_extent, 4) or 0.0,
        yaw_reduces_extent=yaw_reduces_extent,
        housing_wide_axis_world=housing_wide_axis_world,
        housing_lateral_half_extents_m=housing_lateral_half_extents_m,
    )


def classify_stall_cause(
    joint_analysis: JointLimitAnalysis,
    motion_dir: MotionDirectionAnalysis | None,
    housing_analysis: HousingClearanceAnalysis | None,
    *,
    position_reached: bool = False,
) -> CauseHint | None:
    """Stage 4: exhaustive decision table mapping stages 1-3 to a ``CauseHint``."""
    if joint_analysis.status == "pinned":
        return CauseHint.JOINT_LIMIT_PINNED
    if joint_analysis.status != "free":
        return None
    if position_reached or motion_dir is None:
        return CauseHint.EXTERNAL_COLLISION_JOINTS_FREE
    if motion_dir.is_axial:
        return CauseHint.AXIAL_CONTACT_TIP_OR_HOUSING
    if housing_analysis is not None and housing_analysis.yaw_reduces_extent:
        return CauseHint.HOUSING_OVERHANG
    return CauseHint.LATERAL_STOP_OR_WRIST_CLEARANCE


def diagnose_stop(
    arm_state: Any,
    *,
    remaining_delta_xyz: Any = None,
    position_reached: bool = False,
    hand_geometry: Any = None,
    kind: Literal["stall", "max_steps"] = "stall",
    cfg: DiagnosticConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Produce structured stop diagnostics for ``stalled``/``diverging`` or ``max_steps``."""
    if kind not in ("stall", "max_steps"):
        raise ValueError(f"Unsupported diagnostic stop kind: {kind!r}")

    joint_analysis = analyze_joint_limits(arm_state, cfg=cfg)
    if kind == "max_steps":
        if joint_analysis.margin_rad is None or joint_analysis.margin_rad >= cfg.jlm_warn_rad:
            return {}
        out: dict[str, Any] = {"joint_limit_margin_rad": joint_analysis.margin_rad}
        if joint_analysis.tightest is not None:
            out["joint_limit_tightest"] = dict(joint_analysis.tightest)
        if joint_analysis.status == "pinned":
            out["cause_hint"] = CauseHint.JOINT_LIMIT_PINNED.value
        return out

    out = {}
    if joint_analysis.margin_rad is not None:
        out["joint_limit_margin_rad"] = joint_analysis.margin_rad
    if joint_analysis.tightest is not None:
        out["joint_limit_tightest"] = dict(joint_analysis.tightest)

    # Suppress housing and wrist-tilt diagnostics when a joint is pinned near its
    # mechanical limit so joint-limit stalls are never misdiagnosed as collisions.
    if joint_analysis.status == "pinned":
        out["cause_hint"] = CauseHint.JOINT_LIMIT_PINNED.value
        return out

    # Suppress directional extent/tilt on pure-orientation stalls so small in-tolerance
    # position drift is never mistaken for a lateral collision axis.
    if bool(position_reached):
        cause = classify_stall_cause(joint_analysis, None, None, position_reached=True)
        if cause is not None:
            out["cause_hint"] = cause.value
        return out

    motion_dir = analyze_motion_direction(arm_state, remaining_delta_xyz, cfg=cfg)
    housing_analysis = (
        analyze_housing_clearance(arm_state, hand_geometry, motion_dir, cfg=cfg)
        if motion_dir is not None
        else None
    )
    cause = classify_stall_cause(
        joint_analysis,
        motion_dir,
        housing_analysis,
        position_reached=False,
    )

    if housing_analysis is not None:
        out["hand_extent_along_remaining_m"] = housing_analysis.hand_extent_along_remaining_m
        out["hand_min_extent_after_yaw_m"] = housing_analysis.hand_min_extent_after_yaw_m
        if housing_analysis.housing_wide_axis_world is not None:
            out["housing_wide_axis_world"] = list(housing_analysis.housing_wide_axis_world)
        if housing_analysis.housing_lateral_half_extents_m is not None:
            out["housing_lateral_half_extents_m"] = list(
                housing_analysis.housing_lateral_half_extents_m
            )

    if cause is not None:
        out["cause_hint"] = cause.value
        if (
            cause is CauseHint.LATERAL_STOP_OR_WRIST_CLEARANCE
            and motion_dir is not None
            and motion_dir.wrist_clearance_tilt_axis_world is not None
        ):
            out["wrist_clearance_tilt_axis_world"] = list(
                motion_dir.wrist_clearance_tilt_axis_world
            )

    return out


def diagnose_proactive(
    arm_state: Any,
    *,
    cfg: DiagnosticConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Return proactive ``joint_limit_tightest`` warning strictly when ``jlm < jlm_warn_rad``."""
    joint_analysis = analyze_joint_limits(arm_state, cfg=cfg)
    if (
        joint_analysis.margin_rad is not None
        and joint_analysis.margin_rad < cfg.jlm_warn_rad
        and joint_analysis.tightest is not None
    ):
        return {"joint_limit_tightest": dict(joint_analysis.tightest)}
    return {}
