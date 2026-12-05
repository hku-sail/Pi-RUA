"""Pose and aperture conversions shared across MuJoCo / robosuite adapters."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pi_rua.core.contracts import ArmState, Pose, RequestRejected

try:
    from scipy.spatial.transform import Rotation as _ScipyRotation  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - pure-CPU test venvs without scipy
    _ScipyRotation = None


def _quat_xyzw_to_matrix(xyzw: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(xyzw))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Quaternion must have non-zero finite norm")
    x, y, z, w = (float(v) / norm for v in xyzw)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _matrix_to_quat_wxyz(mat: np.ndarray) -> list[float]:
    m = np.asarray(mat, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (float(m[2, 1]) - float(m[1, 2])) / s
        y = (float(m[0, 2]) - float(m[2, 0])) / s
        z = (float(m[1, 0]) - float(m[0, 1])) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(1e-15, 1.0 + float(m[0, 0]) - float(m[1, 1]) - float(m[2, 2]))) * 2.0
        w = (float(m[2, 1]) - float(m[1, 2])) / s
        x = 0.25 * s
        y = (float(m[0, 1]) + float(m[1, 0])) / s
        z = (float(m[0, 2]) + float(m[2, 0])) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(1e-15, 1.0 + float(m[1, 1]) - float(m[0, 0]) - float(m[2, 2]))) * 2.0
        w = (float(m[0, 2]) - float(m[2, 0])) / s
        x = (float(m[0, 1]) + float(m[1, 0])) / s
        y = 0.25 * s
        z = (float(m[1, 2]) + float(m[2, 1])) / s
    else:
        s = math.sqrt(max(1e-15, 1.0 + float(m[2, 2]) - float(m[0, 0]) - float(m[1, 1]))) * 2.0
        w = (float(m[1, 0]) - float(m[0, 1])) / s
        x = (float(m[0, 2]) + float(m[2, 0])) / s
        y = (float(m[1, 2]) + float(m[2, 1])) / s
        z = 0.25 * s
    arr = np.array([w, x, y, z], dtype=np.float64)
    arr /= float(np.linalg.norm(arr))
    return [float(v) for v in arr]


class _NumpyRotation:
    """Minimal pure-NumPy stand-in for scipy.spatial.transform.Rotation."""

    def __init__(self, xyzw: np.ndarray) -> None:
        arr = np.asarray(xyzw, dtype=np.float64).reshape(4)
        norm = float(np.linalg.norm(arr))
        if not math.isfinite(norm) or norm <= 1e-12:
            raise ValueError("Quaternion must have non-zero finite norm")
        self._xyzw = arr / norm

    @classmethod
    def from_quat(cls, xyzw: Any) -> _NumpyRotation:
        return cls(np.asarray(xyzw, dtype=np.float64))

    @classmethod
    def from_matrix(cls, matrix: Any) -> _NumpyRotation:
        wxyz = _matrix_to_quat_wxyz(np.asarray(matrix, dtype=np.float64).reshape(3, 3))
        return cls(np.array([wxyz[1], wxyz[2], wxyz[3], wxyz[0]], dtype=np.float64))

    @classmethod
    def from_rotvec(cls, rotvec: Any) -> _NumpyRotation:
        rv = np.asarray(rotvec, dtype=np.float64).reshape(3)
        angle = float(np.linalg.norm(rv))
        if angle < 1e-12:
            half = 0.5 * rv
            return cls(np.array([half[0], half[1], half[2], 1.0], dtype=np.float64))
        axis = rv / angle
        s = math.sin(0.5 * angle)
        c = math.cos(0.5 * angle)
        return cls(np.array([axis[0] * s, axis[1] * s, axis[2] * s, c], dtype=np.float64))

    @classmethod
    def from_euler(cls, seq: str, angles: Any, *, degrees: bool = False) -> _NumpyRotation:
        vals = np.asarray(angles, dtype=np.float64).ravel()
        if degrees:
            vals = np.deg2rad(vals)
        axes = {"x": np.array([1.0, 0.0, 0.0]), "y": np.array([0.0, 1.0, 0.0]), "z": np.array([0.0, 0.0, 1.0])}
        intrinsic = seq.isupper()
        rot = cls(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
        for ch, angle in zip(seq.lower(), vals, strict=True):
            step = cls.from_rotvec(axes[ch] * float(angle))
            rot = (rot * step) if intrinsic else (step * rot)
        return rot

    def as_quat(self) -> np.ndarray:
        return self._xyzw.copy()

    def as_matrix(self) -> np.ndarray:
        return _quat_xyzw_to_matrix(self._xyzw)

    def magnitude(self) -> float:
        return float(np.linalg.norm(self.as_rotvec()))

    def inv(self) -> _NumpyRotation:
        x, y, z, w = self._xyzw
        return _NumpyRotation(np.array([-x, -y, -z, w], dtype=np.float64))

    def __mul__(self, other: _NumpyRotation) -> _NumpyRotation:
        x1, y1, z1, w1 = self._xyzw
        x2, y2, z2, w2 = other._xyzw
        return _NumpyRotation(
            np.array(
                [
                    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                ],
                dtype=np.float64,
            )
        )

    def as_rotvec(self) -> np.ndarray:
        q = self._xyzw.copy()
        if q[3] < 0.0:
            q = -q
        v = q[:3]
        sin_half = float(np.linalg.norm(v))
        if sin_half < 1e-12:
            return 2.0 * v
        angle = 2.0 * math.atan2(sin_half, float(q[3]))
        return (angle / sin_half) * v


Rotation: Any = _ScipyRotation if _ScipyRotation is not None else _NumpyRotation


def rotation(q: Any) -> Any:
    xyzw = np.asarray(q, dtype=float)[[1, 2, 3, 0]]
    if _ScipyRotation is not None:
        return _ScipyRotation.from_quat(xyzw)
    return _NumpyRotation(xyzw)


def quaternion(matrix: Any) -> list[float]:
    mat = np.asarray(matrix, dtype=float).reshape(3, 3)
    if _ScipyRotation is not None:
        quat_xyzw = np.asarray(_ScipyRotation.from_matrix(mat).as_quat(), dtype=float)
        return [float(v) for v in quat_xyzw[[3, 0, 1, 2]]]
    return _matrix_to_quat_wxyz(mat)


def state(position: Any, quat: Any, opening: float, command: float) -> ArmState:
    pos_vals = [float(v) for v in position]
    quat_vals = [float(v) for v in quat]
    return ArmState(
        control_pose=Pose(
            position=(pos_vals[0], pos_vals[1], pos_vals[2]),
            quaternion=(quat_vals[0], quat_vals[1], quat_vals[2], quat_vals[3]),
        ),
        gripper=float(np.clip(opening, 0.0, 1.0)),
        gripper_command=float(command),
    )


def fixed_rotation(target: Any, reference: Any, tolerance: float = 0.03) -> None:
    if float(np.linalg.norm((rotation(target) * rotation(reference).inv()).as_rotvec())) > tolerance:
        raise RequestRejected("This backend holds orientation fixed; preserve its initial quaternion")


def axis_angle(target: Any, reference: Any, axis: int, limit: float) -> float:
    vector = np.asarray((rotation(target) * rotation(reference).inv()).as_rotvec(), dtype=float)
    residual = vector.copy()
    residual[axis] = 0.0
    if float(np.linalg.norm(residual)) > 0.03 or abs(float(vector[axis])) > limit + 1e-6:
        raise RequestRejected("Target exceeds the backend's permitted rotation axis/range")
    return float(vector[axis])


def latched_grip(opening: float) -> float:
    return 1.0 if opening <= 0.001 else -float(opening)
