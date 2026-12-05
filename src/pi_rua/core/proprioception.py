"""Cross-backend capability-tiered proprioception contract and pure-math helpers.

Physical embodiments differ substantially (parallel-jaw vs suction vs dexterous
hands; revolute vs prismatic/continuous joints; OSC torque vs 6-DoF IK).
Backends opt in across four progressive tiers — reporting only what physically
applies and never fabricating unsupported cues:

- Tier 0 (mandatory): ``control_pose``, ``gripper``.
- Tier 1 (serial revolute arms): ``approach_axis_world``,
  ``joint_limit_margin_rad``, ``joint_limit_tightest`` (no escape axis).
- Tier 2 (two-finger opposing/parallel grippers only): ``closing_axis_world``
  and static ``HandGeometry`` in ``EnvironmentDescription.metadata``.
- Tier 3 (revolute arms with verified torque/OSC escape): optional
  ``escape_rotation_axis_world`` inside ``joint_limit_tightest``.

This module is strictly engine-agnostic (stdlib ``math`` + Pydantic only; zero
NumPy, simulator dependencies, or Layer-2 tool imports).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence, Set
from numbers import Integral
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pi_rua.core.types import is_bool_like, is_real_number, reject_bool_as_int

DEFAULT_JOINT_LIMIT_WARN_RAD: float = 0.15


def _vec3_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec3_cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _is_1d_sized_iterable(value: Any) -> bool:
    if isinstance(value, (str, bytes, bytearray, Mapping, Set)):
        return False
    if not (hasattr(value, "__len__") and hasattr(value, "__iter__")):
        return False
    ndim = getattr(value, "ndim", None)
    if ndim is not None and ndim != 1:
        return False
    return True


def _extract_vector(value: Any, length: int) -> tuple[float, ...] | None:
    if not _is_1d_sized_iterable(value):
        return None
    try:
        if len(value) != length:
            return None
        coords: list[float] = []
        for item in value:
            if not is_real_number(item):
                return None
            coords.append(float(item))
    except Exception:
        return None
    if len(coords) != length:
        return None
    return tuple(coords)


def _normalize_unit_vector3(
    value: Any,
    *,
    field_name: str,
    min_norm: float = 1e-8,
    round_digits: int | None = None,
) -> list[float]:
    if not _is_1d_sized_iterable(value) or len(value) != 3:
        raise ValueError(f"{field_name} must be a 3-element finite vector")
    coords: list[float] = []
    for item in value:
        if not is_real_number(item):
            raise ValueError(f"{field_name} entries must be finite numbers")
        coords.append(float(item))
    norm = math.hypot(*coords)
    if not math.isfinite(norm) or norm <= min_norm:
        raise ValueError(f"{field_name} must be non-zero")
    if round_digits is not None:
        return [round(c / norm, round_digits) or 0.0 for c in coords]
    return [(c / norm) or 0.0 for c in coords]


class _ProprioceptionModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    def to_metadata(self) -> dict[str, Any]:
        """Serialize into backward-compatible wire metadata omitting unset optional fields."""
        return self.model_dump(exclude_none=True)


class HandGeometry(_ProprioceptionModel):
    """Static per-arm Tier-2 geometry for two-finger parallel/opposing grippers.

    Stored under ``EnvironmentDescription.metadata["hand_geometry"][arm]``.
    Never emitted by suction cups, symmetric 3-finger hands, or dexterous hands.
    """

    closing_axis_local: list[float]
    approach_axis_local: list[float] | None = None
    housing_closing_span_m: float | None = None
    housing_perp_span_m: float | None = None
    housing_back_m: float | None = None
    fingertip_forward_m: float | None = None
    max_opening_m: float | None = None

    @field_validator("closing_axis_local", mode="before")
    @classmethod
    def _validate_closing_axis(cls, value: Any) -> list[float]:
        return _normalize_unit_vector3(value, field_name="closing_axis_local")

    @field_validator("approach_axis_local", mode="before")
    @classmethod
    def _validate_approach_axis(cls, value: Any) -> list[float] | None:
        if value is None:
            return None
        return _normalize_unit_vector3(value, field_name="approach_axis_local")

    @field_validator(
        "housing_closing_span_m",
        "housing_perp_span_m",
        "housing_back_m",
        "fingertip_forward_m",
        mode="before",
    )
    @classmethod
    def _validate_non_negative_extent(cls, value: Any) -> float | None:
        if value is None:
            return None
        if not is_real_number(value) or float(value) < 0.0:
            raise ValueError("hand geometry extent must be a finite non-negative number")
        return float(value) or 0.0

    @field_validator("max_opening_m", mode="before")
    @classmethod
    def _validate_positive_opening(cls, value: Any) -> float | None:
        if value is None:
            return None
        if not is_real_number(value) or float(value) <= 0.0:
            raise ValueError("max_opening_m must be a finite positive number")
        return float(value)

    @model_validator(mode="after")
    def _validate_axis_orthogonality(self) -> HandGeometry:
        if self.approach_axis_local is not None:
            dot = _vec3_dot(self.closing_axis_local, self.approach_axis_local)
            if abs(dot) > 1e-3:
                raise ValueError(
                    f"closing_axis_local and approach_axis_local must be orthogonal (|dot|={abs(dot):.4f})"
                )
        return self


class JointLimitTightest(_ProprioceptionModel):
    """Dynamic tightest-joint report emitted when margin < warn threshold."""

    joint: str = Field(min_length=1)
    index: int = Field(ge=1)
    total_joints: int = Field(ge=1)
    bound: Literal["lower", "upper"]
    margin_rad: float
    escape_rotation_axis_world: list[float] | None = None

    @field_validator("index", "total_joints", mode="before")
    @classmethod
    def _reject_bool_int(cls, value: Any) -> Any:
        reject_bool_as_int(value)
        if isinstance(value, Integral):
            return int(value)
        return value

    @field_validator("margin_rad", mode="before")
    @classmethod
    def _validate_margin(cls, value: Any) -> float:
        if not is_real_number(value) or float(value) < 0.0:
            raise ValueError("margin_rad must be a finite non-negative number")
        return float(value) or 0.0

    @field_validator("escape_rotation_axis_world", mode="before")
    @classmethod
    def _validate_escape_axis(cls, value: Any) -> list[float] | None:
        if value is None:
            return None
        return _normalize_unit_vector3(
            value,
            field_name="escape_rotation_axis_world",
            min_norm=1e-6,
            round_digits=3,
        )

    @model_validator(mode="after")
    def _validate_index_bounds(self) -> JointLimitTightest:
        if self.index > self.total_joints:
            raise ValueError(f"index ({self.index}) must be <= total_joints ({self.total_joints})")
        return self


class ArmProprioception(_ProprioceptionModel):
    """Dynamic per-arm proprioception serialized into ``ArmState.metadata``."""

    approach_axis_world: list[float] | None = None
    closing_axis_world: list[float] | None = None
    joint_limit_margin_rad: float | None = None
    joint_limit_tightest: JointLimitTightest | None = None
    gripper_opening_m: float | None = None

    @field_validator("approach_axis_world", mode="before")
    @classmethod
    def _validate_approach_world(cls, value: Any) -> list[float] | None:
        if value is None:
            return None
        return _normalize_unit_vector3(value, field_name="approach_axis_world")

    @field_validator("closing_axis_world", mode="before")
    @classmethod
    def _validate_closing_world(cls, value: Any) -> list[float] | None:
        if value is None:
            return None
        return _normalize_unit_vector3(value, field_name="closing_axis_world")

    @field_validator("joint_limit_margin_rad", "gripper_opening_m", mode="before")
    @classmethod
    def _validate_non_negative_scalar(cls, value: Any) -> float | None:
        if value is None:
            return None
        if not is_real_number(value) or float(value) < 0.0:
            raise ValueError("proprioceptive scalar must be a finite non-negative number")
        return float(value) or 0.0


def rotate_local_axis(
    quat_wxyz: Sequence[float] | Any,
    local_axis: Sequence[float] | Any,
) -> list[float] | None:
    """Rotate a TCP-local axis into world coordinates using a ``[w, x, y, z]`` quaternion.

    Returns a unit 3-vector with positive-zero canonicalization, or ``None`` if
    either input is malformed, non-finite, or degenerate.
    """
    q = _extract_vector(quat_wxyz, 4)
    v = _extract_vector(local_axis, 3)
    if q is None or v is None:
        return None
    q_norm = math.hypot(*q)
    v_norm = math.hypot(*v)
    if not (math.isfinite(q_norm) and q_norm > 1e-8 and math.isfinite(v_norm) and v_norm > 1e-8):
        return None
    qw, qx, qy, qz = (c / q_norm for c in q)
    v_unit = tuple(c / v_norm for c in v)
    u = (qx, qy, qz)
    cx, cy, cz = _vec3_cross(u, v_unit)
    t = (2.0 * cx, 2.0 * cy, 2.0 * cz)
    ux, uy, uz = _vec3_cross(u, t)
    rotated = (
        v_unit[0] + qw * t[0] + ux,
        v_unit[1] + qw * t[1] + uy,
        v_unit[2] + qw * t[2] + uz,
    )
    rot_norm = math.hypot(*rotated)
    if not (all(math.isfinite(c) for c in rotated) and math.isfinite(rot_norm) and rot_norm > 0.5):
        return None
    return [(c / rot_norm) or 0.0 for c in rotated]


def compute_revolute_joint_limits(
    joint_names: Sequence[str],
    q: Sequence[float | None],
    lower_limits: Sequence[float | None],
    upper_limits: Sequence[float | None],
    *,
    joint_axes_world: Sequence[Sequence[float] | Any | None] | None = None,
    warn_threshold_rad: float = DEFAULT_JOINT_LIMIT_WARN_RAD,
) -> tuple[float | None, dict[str, Any] | None]:
    """Compute minimum revolute joint-limit margin and optional tightest-joint metadata.

    Callers MUST filter out non-revolute (prismatic/slide/free/fixed), mimic,
    gripper, and other-arm joints before invoking this helper. Unlimited or
    continuous revolute joints in the arm chain may be kept with ``None`` or
    non-finite bounds so 1-indexed ``index`` and ``total_joints`` reflect the
    true kinematic chain while skipping them from margin evaluation.

    ``escape_rotation_axis_world`` (Tier 3) is attached ONLY when the caller
    explicitly supplies ``joint_axes_world`` for a Tier-3-capable backend.
    """
    n = len(joint_names)
    if len(q) != n or len(lower_limits) != n or len(upper_limits) != n:
        raise ValueError("joint_names, q, lower_limits, and upper_limits must have equal length")
    if joint_axes_world is not None and len(joint_axes_world) != n:
        raise ValueError("joint_axes_world must match joint_names length when provided")
    if n == 0:
        return None, None

    candidates: list[tuple[int, int, str, float, float, float]] = []
    for idx0, (name, q_val, lo_val, hi_val) in enumerate(
        zip(joint_names, q, lower_limits, upper_limits, strict=True)
    ):
        if not (is_real_number(q_val) and is_real_number(lo_val) and is_real_number(hi_val)):
            continue
        lo = float(lo_val)
        hi = float(hi_val)
        if hi <= lo:
            continue
        q_f = float(q_val)
        lo_margin = q_f - lo
        hi_margin = hi - q_f
        candidates.append((idx0, idx0 + 1, str(name), lo_margin, hi_margin, min(lo_margin, hi_margin)))

    if not candidates:
        return None, None

    best_idx0, best_ordinal, best_name, best_lo, best_hi, best_raw = min(candidates, key=lambda item: item[5])
    margin = max(0.0, float(best_raw))
    margin_rounded = round(margin, 4) or 0.0

    if margin_rounded >= warn_threshold_rad:
        return margin, None

    bound: Literal["lower", "upper"] = "lower" if best_lo <= best_hi else "upper"
    escape_axis: list[float] | None = None
    if joint_axes_world is not None:
        raw_entry = joint_axes_world[best_idx0]
        if raw_entry is not None:
            raw_axis = _extract_vector(raw_entry, 3)
            if raw_axis is not None:
                axis_norm = math.hypot(*raw_axis)
                if math.isfinite(axis_norm) and axis_norm > 1e-6:
                    sign = 1.0 if bound == "lower" else -1.0
                    escape_axis = _normalize_unit_vector3(
                        [v * sign for v in raw_axis],
                        field_name="escape_rotation_axis_world",
                        min_norm=1e-6,
                        round_digits=3,
                    )

    tightest = JointLimitTightest(
        joint=best_name,
        index=best_ordinal,
        total_joints=n,
        bound=bound,
        margin_rad=margin_rounded,
        escape_rotation_axis_world=escape_axis,
    )
    return margin, tightest.to_metadata()


def sanitize_joint_limit_tightest(raw: Any) -> dict[str, Any] | None:
    """Validate and round a proprioceptive ``joint_limit_tightest`` payload."""
    if not isinstance(raw, Mapping):
        return None
    joint = raw.get("joint")
    if not isinstance(joint, str) or not joint.strip():
        return None
    raw_index = raw.get("index")
    raw_total = raw.get("total_joints")
    if (
        is_bool_like(raw_index)
        or is_bool_like(raw_total)
        or not isinstance(raw_index, Integral)
        or not isinstance(raw_total, Integral)
    ):
        return None
    index = int(raw_index)
    total_joints = int(raw_total)
    if index < 1 or total_joints < index:
        return None
    bound = raw.get("bound")
    if bound not in ("lower", "upper"):
        return None
    raw_margin = raw.get("margin_rad")
    if not is_real_number(raw_margin):
        return None
    margin = float(raw_margin)
    out: dict[str, Any] = {
        "joint": joint.strip(),
        "index": index,
        "total_joints": total_joints,
        "bound": bound,
        "margin_rad": round(max(0.0, margin), 4) or 0.0,
    }
    raw_escape = _extract_vector(raw.get("escape_rotation_axis_world"), 3)
    if raw_escape is not None:
        norm = math.hypot(*raw_escape)
        if math.isfinite(norm) and norm > 1e-6:
            out["escape_rotation_axis_world"] = _normalize_unit_vector3(
                raw_escape,
                field_name="escape_rotation_axis_world",
                min_norm=1e-6,
                round_digits=3,
            )
    return out


__all__ = [
    "DEFAULT_JOINT_LIMIT_WARN_RAD",
    "ArmProprioception",
    "HandGeometry",
    "JointLimitTightest",
    "compute_revolute_joint_limits",
    "rotate_local_axis",
    "sanitize_joint_limit_tightest",
]
