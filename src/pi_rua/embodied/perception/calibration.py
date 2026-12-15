"""Unified pinhole camera calibration validation and resize scaling primitives.

Single authoritative source for ``integer_pixel_centers`` convention and strict
K/T validation across Layer 2 (embodied) and Layer 3 (envs).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

PIXEL_COORDINATES_INTEGER_CENTERS = "integer_pixel_centers"

DET_K_MIN: float = 1e-12
HOMOGENEOUS_ROW_TOL: float = 1e-6
ROTATION_ORTHO_TOL: float = 1e-5
ROTATION_DET_TOL: float = 1e-5


@dataclass(frozen=True, slots=True)
class PinholeCalibrationMetrics:
    """Validated summary metrics for a pinhole camera model."""

    fx: float
    fy: float
    cx: float
    cy: float
    det_K: float
    det_R: float | None = None
    ortho_err: float | None = None


def validate_intrinsic_matrix(
    intrinsic_K: Any,
    *,
    camera_name: str = "camera",
    image_shape_hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, PinholeCalibrationMetrics]:
    """Validate a 3x3 pinhole intrinsic matrix under strict numerical tolerances.

    Checks shape ``(3, 3)``, finiteness, ``fx > 0``, ``fy > 0``, bottom row
    ``[0, 0, 1]`` within ``HOMOGENEOUS_ROW_TOL``, and ``|det(K)| >= DET_K_MIN``.
    """
    if image_shape_hw is not None:
        h, w = image_shape_hw
        if h <= 0 or w <= 0:
            raise ValueError(
                f"Camera {camera_name!r}: image_shape_hw must be positive, got {image_shape_hw}"
            )
    K = np.asarray(intrinsic_K, dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError(f"Camera {camera_name!r}: intrinsic_K must be a finite (3, 3) matrix")
    if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
        raise ValueError(
            f"Camera {camera_name!r}: focal lengths must be positive, got fx={K[0, 0]}, fy={K[1, 1]}"
        )
    if float(np.max(np.abs(K[2] - np.array([0.0, 0.0, 1.0])))) > HOMOGENEOUS_ROW_TOL:
        raise ValueError(
            f"Camera {camera_name!r}: intrinsic_K bottom row must be [0, 0, 1] within {HOMOGENEOUS_ROW_TOL}"
        )
    det_k = float(np.linalg.det(K))
    if not np.isfinite(det_k) or abs(det_k) < DET_K_MIN:
        raise ValueError(
            f"Camera {camera_name!r}: singular intrinsic_K (|det|={abs(det_k):.3e} < {DET_K_MIN})"
        )
    return K, PinholeCalibrationMetrics(
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        det_K=det_k,
    )


def validate_rigid_transform(
    T_world_from_optical: Any,
    *,
    camera_name: str = "camera",
) -> tuple[np.ndarray, float, float]:
    """Validate a 4x4 right-handed SE(3) optical-to-world transform.

    Checks shape ``(4, 4)``, finiteness, bottom row ``[0, 0, 0, 1]`` within
    ``HOMOGENEOUS_ROW_TOL``, ``||R^T R - I||_max <= ROTATION_ORTHO_TOL``, and
    ``|det(R) - 1| <= ROTATION_DET_TOL``.
    """
    T = np.asarray(T_world_from_optical, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError(
            f"Camera {camera_name!r}: T_world_from_optical must be a finite (4, 4) matrix"
        )
    if float(np.max(np.abs(T[3] - np.array([0.0, 0.0, 0.0, 1.0])))) > HOMOGENEOUS_ROW_TOL:
        raise ValueError(
            f"Camera {camera_name!r}: extrinsic bottom row must be [0, 0, 0, 1] within {HOMOGENEOUS_ROW_TOL}"
        )
    R = T[:3, :3]
    ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det_r = float(np.linalg.det(R))
    if ortho_err > ROTATION_ORTHO_TOL or abs(det_r - 1.0) > ROTATION_DET_TOL:
        raise ValueError(
            f"Camera {camera_name!r}: non-rigid rotation (ortho_err={ortho_err:.3e}, det_R={det_r:.6f})"
        )
    return T, det_r, ortho_err


def validate_pinhole_calibration(
    intrinsic_K: Any,
    T_world_from_optical: Any | None = None,
    *,
    camera_name: str = "camera",
    require_extrinsics: bool = True,
    image_shape_hw: tuple[int, int] | None = None,
    calibration_metadata: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, PinholeCalibrationMetrics]:
    """Jointly validate pinhole intrinsics, optional extrinsics, and pixel convention."""
    K, base = validate_intrinsic_matrix(
        intrinsic_K,
        camera_name=camera_name,
        image_shape_hw=image_shape_hw,
    )
    if calibration_metadata is not None:
        conv = calibration_metadata.get("pixel_coordinates")
        if conv is not None and conv != PIXEL_COORDINATES_INTEGER_CENTERS:
            raise ValueError(
                f"Camera {camera_name!r}: unsupported pixel_coordinates={conv!r}, "
                f"expected {PIXEL_COORDINATES_INTEGER_CENTERS!r}"
            )
    if T_world_from_optical is None:
        if require_extrinsics:
            raise ValueError(f"Camera {camera_name!r}: T_world_from_optical is required")
        return K, None, base
    T, det_r, ortho_err = validate_rigid_transform(T_world_from_optical, camera_name=camera_name)
    return K, T, PinholeCalibrationMetrics(
        fx=base.fx,
        fy=base.fy,
        cx=base.cx,
        cy=base.cy,
        det_K=base.det_K,
        det_R=det_r,
        ortho_err=ortho_err,
    )


def scale_intrinsic_integer_centers(
    intrinsic_K: np.ndarray,
    original_wh: tuple[int, int],
    target_wh: tuple[int, int],
) -> np.ndarray:
    """Scale a 3x3 pinhole intrinsic matrix under the integer_pixel_centers convention.

    Resizes from ``(orig_w, orig_h)`` to ``(new_w, new_h)`` preserving outer
    image boundaries ``[-0.5, W - 0.5] -> [-0.5, W' - 0.5]``.
    """
    K = np.asarray(intrinsic_K, dtype=np.float64).copy()
    orig_w, orig_h = original_wh
    new_w, new_h = target_wh
    if orig_w <= 0 or orig_h <= 0 or new_w <= 0 or new_h <= 0:
        raise ValueError(f"Image dimensions must be positive: {original_wh} -> {target_wh}")
    sx, sy = new_w / orig_w, new_h / orig_h
    K[0, 0] *= sx
    K[0, 1] *= sx
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 1] *= sy
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K


__all__ = [
    "DET_K_MIN",
    "HOMOGENEOUS_ROW_TOL",
    "PIXEL_COORDINATES_INTEGER_CENTERS",
    "PinholeCalibrationMetrics",
    "ROTATION_DET_TOL",
    "ROTATION_ORTHO_TOL",
    "scale_intrinsic_integer_centers",
    "validate_intrinsic_matrix",
    "validate_pinhole_calibration",
    "validate_rigid_transform",
]
