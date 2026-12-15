"""Shared camera calibration policy and Replicator projection conversion helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from pi_rua.embodied.perception.calibration import PIXEL_COORDINATES_INTEGER_CENTERS
from pi_rua.envs.services.environment.snapshots import CameraFrame


def apply_calibration_policy(
    frames: Mapping[str, CameraFrame],
    *,
    calibration_enabled: bool = True,
    extrinsics_enabled: bool = True,
) -> dict[str, CameraFrame]:
    """Strip intrinsics/extrinsics uniformly according to calibration and extrinsics policy."""
    if not calibration_enabled:
        return {
            name: replace(
                frame,
                intrinsic_K=None,
                T_world_from_optical=None,
                calibration={"status": "unavailable", "reason": "disabled_by_configuration"},
            )
            for name, frame in frames.items()
        }
    if not extrinsics_enabled:
        out: dict[str, CameraFrame] = {}
        for name, frame in frames.items():
            if frame.intrinsic_K is None:
                out[name] = replace(frame, T_world_from_optical=None)
            else:
                meta: dict[str, Any] = (
                    dict(frame.calibration) if isinstance(frame.calibration, Mapping) else {}
                )
                meta["status"] = "intrinsics_only"
                meta["reason"] = "extrinsics_disabled_by_configuration"
                out[name] = replace(frame, T_world_from_optical=None, calibration=meta)
        return out
    return dict(frames)


def intrinsic_from_replicator_projection(
    params: Mapping[str, Any],
    image_hw: tuple[int, int],
) -> np.ndarray:
    """Convert a USD/Replicator row-vector perspective matrix into an integer-pixel-center K.

    Maps NDC ``[-1, +1]`` onto pixel extent ``[-0.5, W - 0.5]`` / ``[-0.5, H - 0.5]`` so
    pixel centers lie at integers ``{0, ..., W - 1}`` and ``{0, ..., H - 1}``.
    """
    if params.get("cameraModel") != "pinhole":
        raise ValueError("Render calibration requires a pinhole camera")
    matrix = np.asarray(params.get("cameraProjection", []), dtype=np.float64)
    if matrix.size != 16 or not np.isfinite(matrix).all():
        raise ValueError("Render projection is missing or nonfinite")
    matrix = matrix.reshape(4, 4)
    # Permit off-center principal points, but reject skew, orthographic projection,
    # or transposed/column-vector conventions.
    zeros = matrix[[0, 0, 0, 1, 1, 1, 3, 3, 3], [1, 2, 3, 0, 2, 3, 0, 1, 3]]
    if (
        not np.allclose(zeros, 0.0, atol=1e-9)
        or not np.isclose(matrix[2, 3], -1.0, atol=1e-9)
        or min(float(matrix[0, 0]), float(matrix[1, 1])) <= 0.0
    ):
        raise ValueError("Unsupported render projection convention")
    height, width = image_hw
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive")
    return np.array(
        [
            [width * matrix[0, 0] / 2.0, 0.0, width * (1.0 - matrix[2, 0]) / 2.0 - 0.5],
            [0.0, height * matrix[1, 1] / 2.0, height * (1.0 + matrix[2, 1]) / 2.0 - 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def replicator_projection_metadata(
    params: Mapping[str, Any],
    product: str,
    *,
    tiled: bool = False,
) -> dict[str, Any]:
    """Build standard calibration metadata for a Replicator render-projection frame."""
    return {
        "status": "valid",
        "source": "render_projection",
        "pixel_coordinates": PIXEL_COORDINATES_INTEGER_CENTERS,
        "render_product": product,
        "render_resolution": [int(v) for v in params["renderProductResolution"]],
        "tiled": bool(tiled),
    }


__all__ = [
    "apply_calibration_policy",
    "intrinsic_from_replicator_projection",
    "replicator_projection_metadata",
]
