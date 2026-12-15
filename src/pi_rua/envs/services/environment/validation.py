"""Shared observation contract validator for EnvironmentService."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pi_rua.core.contracts import CameraDescription
from pi_rua.embodied.perception.calibration import (
    validate_intrinsic_matrix as _validate_pinhole_K,
)
from pi_rua.embodied.perception.calibration import (
    validate_pinhole_calibration,
)
from pi_rua.embodied.perception.calibration import (
    validate_rigid_transform as _validate_pinhole_T,
)

from .snapshots import CameraFrame, CapturedObservation


def _normalize_hw(value: int | tuple[int, int] | Sequence[int], label: str) -> tuple[int, int]:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive int or (height, width) pair, got bool")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"{label} must be positive, got {value}")
        return (int(value), int(value))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 2:
        h, w = value[0], value[1]
        if isinstance(h, bool) or isinstance(w, bool) or not isinstance(h, int) or not isinstance(w, int):
            raise ValueError(f"{label} dimensions must be positive integers, got {value!r}")
        if h <= 0 or w <= 0:
            raise ValueError(f"{label} dimensions must be positive, got {(h, w)}")
        return (int(h), int(w))
    raise ValueError(f"{label} must be a positive int or (height, width) pair, got {value!r}")


def _to_numeric_float64(value: Any, *, camera_name: str, field_name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not (np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)):
        raise ValueError(
            f"Camera {camera_name!r}: {field_name} must be a numeric array, got dtype {raw.dtype}"
        )
    return raw.astype(np.float64, copy=False)


def _check_intrinsic_conditioning(k_arr: np.ndarray, *, camera_name: str) -> float:
    cond_k = float(np.linalg.cond(k_arr))
    if not math.isfinite(cond_k) or cond_k > 1e10:
        raise ValueError(f"Camera {camera_name!r}: intrinsic_K is ill-conditioned (cond={cond_k:.6g})")
    return cond_k


def validate_intrinsic_matrix(intrinsic_K: Any, *, camera_name: str = "camera") -> dict[str, float]:
    """Verify 3x3 finite pinhole intrinsics using the Layer-2 strict calibration validator."""
    k_arr = _to_numeric_float64(intrinsic_K, camera_name=camera_name, field_name="intrinsic_K")
    k_checked, metrics = _validate_pinhole_K(k_arr, camera_name=camera_name)
    cond_k = _check_intrinsic_conditioning(k_checked, camera_name=camera_name)
    return {"det_K": metrics.det_K, "cond_K": cond_k}


def validate_rigid_transform(extrinsics_T: Any, *, camera_name: str = "camera") -> dict[str, float]:
    """Verify 4x4 finite right-handed SE(3) transform using the Layer-2 strict calibration validator."""
    t_arr = _to_numeric_float64(extrinsics_T, camera_name=camera_name, field_name="T_world_from_optical")
    _, det_r, ortho_err = _validate_pinhole_T(t_arr, camera_name=camera_name)
    return {"det_R": det_r, "ortho_err": ortho_err}


class FrameContractValidator:
    """Validate RGB dtype/channels, uniform or heterogeneous per-camera (H, W), depth, and K/T calibration."""

    def __init__(
        self,
        *,
        expected_size: int | tuple[int, int] | None = None,
        expected_camera_sizes: Mapping[str, int | tuple[int, int]] | None = None,
        strict_image_size_check: bool = True,
        require_extrinsics: bool = True,
    ) -> None:
        self.expected_size: tuple[int, int] | None = (
            _normalize_hw(expected_size, "expected_size") if expected_size is not None else None
        )
        self.expected_camera_sizes: dict[str, tuple[int, int]] = {
            str(cam): _normalize_hw(size, f"expected_camera_sizes[{cam!r}]")
            for cam, size in (expected_camera_sizes or {}).items()
        }
        self.strict_image_size_check = bool(strict_image_size_check)
        self.require_extrinsics = bool(require_extrinsics)

    def expected_size_for(self, camera_name: str) -> tuple[int, int] | None:
        if camera_name in self.expected_camera_sizes:
            return self.expected_camera_sizes[camera_name]
        return self.expected_size

    def _validate_calibration(
        self,
        camera_name: str,
        frame: CameraFrame,
        *,
        actual_hw: tuple[int, int],
        has_calibration: bool | None,
    ) -> None:
        cal_meta = frame.calibration if isinstance(frame.calibration, Mapping) else None
        if has_calibration is True:
            if frame.intrinsic_K is None:
                raise ValueError(f"Camera {camera_name!r}: has_calibration=True but intrinsic_K is missing")
            k_arr = _to_numeric_float64(frame.intrinsic_K, camera_name=camera_name, field_name="intrinsic_K")
            t_arr = (
                _to_numeric_float64(
                    frame.T_world_from_optical,
                    camera_name=camera_name,
                    field_name="T_world_from_optical",
                )
                if frame.T_world_from_optical is not None
                else None
            )
            k_checked, _, _ = validate_pinhole_calibration(
                k_arr,
                t_arr,
                camera_name=camera_name,
                require_extrinsics=self.require_extrinsics,
                image_shape_hw=actual_hw,
                calibration_metadata=cal_meta,
            )
            _check_intrinsic_conditioning(k_checked, camera_name=camera_name)
            return

        if has_calibration is False:
            if frame.T_world_from_optical is not None:
                raise ValueError(
                    f"Camera {camera_name!r}: has_calibration=False but leaked calibration matrices"
                )
            if frame.intrinsic_K is not None:
                if cal_meta is None or cal_meta.get("status") != "intrinsics_only":
                    raise ValueError(
                        f"Camera {camera_name!r}: has_calibration=False but leaked calibration matrices"
                    )
                k_arr = _to_numeric_float64(frame.intrinsic_K, camera_name=camera_name, field_name="intrinsic_K")
                k_checked, _, _ = validate_pinhole_calibration(
                    k_arr,
                    None,
                    camera_name=camera_name,
                    require_extrinsics=False,
                    image_shape_hw=actual_hw,
                    calibration_metadata=cal_meta,
                )
                _check_intrinsic_conditioning(k_checked, camera_name=camera_name)
            return

        if frame.T_world_from_optical is not None and frame.intrinsic_K is None:
            raise ValueError(f"Camera {camera_name!r}: T_world_from_optical requires intrinsic_K")
        if frame.intrinsic_K is not None:
            k_arr = _to_numeric_float64(frame.intrinsic_K, camera_name=camera_name, field_name="intrinsic_K")
            t_arr = (
                _to_numeric_float64(
                    frame.T_world_from_optical,
                    camera_name=camera_name,
                    field_name="T_world_from_optical",
                )
                if frame.T_world_from_optical is not None
                else None
            )
            k_checked, _, _ = validate_pinhole_calibration(
                k_arr,
                t_arr,
                camera_name=camera_name,
                require_extrinsics=False,
                image_shape_hw=actual_hw,
                calibration_metadata=cal_meta,
            )
            _check_intrinsic_conditioning(k_checked, camera_name=camera_name)

    def validate_frame(
        self,
        camera_name: str,
        frame: CameraFrame,
        *,
        has_calibration: bool | None = None,
    ) -> None:
        rgb = frame.rgb
        if not isinstance(rgb, np.ndarray):
            rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8:
            raise ValueError(f"Camera {camera_name!r}: expected uint8 RGB, got dtype {rgb.dtype}")
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Camera {camera_name!r}: expected RGB (H, W, 3), got shape {rgb.shape}")

        actual_hw = (int(rgb.shape[0]), int(rgb.shape[1]))
        if actual_hw[0] <= 0 or actual_hw[1] <= 0:
            raise ValueError(f"Camera {camera_name!r}: RGB dimensions must be positive, got {actual_hw}")
        if self.strict_image_size_check:
            expected_hw = self.expected_size_for(camera_name)
            if expected_hw is not None and actual_hw != expected_hw:
                raise ValueError(
                    f"Camera {camera_name!r} rendered size {actual_hw} != required {expected_hw} "
                    "(strict_image_size_check=true)"
                )

        if frame.depth_m is not None:
            depth = np.asarray(frame.depth_m)
            if depth.dtype == np.bool_ or not (
                np.issubdtype(depth.dtype, np.floating) or np.issubdtype(depth.dtype, np.integer)
            ):
                raise ValueError(f"Camera {camera_name!r}: depth_m must be a numeric array, got dtype {depth.dtype}")
            if depth.ndim != 2 or tuple(int(d) for d in depth.shape) != actual_hw:
                raise ValueError(
                    f"Camera {camera_name!r}: depth shape {depth.shape} must match RGB size {actual_hw}"
                )
            depth_f = depth.astype(np.float64, copy=False)
            if not np.isfinite(depth_f).all():
                raise ValueError(f"Camera {camera_name!r}: depth_m must contain only finite values")
            if float(depth_f.min()) < 0.0:
                raise ValueError(f"Camera {camera_name!r}: depth_m must be nonnegative (min={float(depth_f.min()):.6g})")

        self._validate_calibration(
            camera_name,
            frame,
            actual_hw=actual_hw,
            has_calibration=has_calibration,
        )

    def validate(
        self,
        observation: CapturedObservation,
        *,
        cameras: Sequence[CameraDescription] | Mapping[str, CameraDescription] | None = None,
    ) -> None:
        if not observation.cameras:
            raise ValueError("CapturedObservation contains zero cameras")

        desc_map: dict[str, CameraDescription] = {}
        if isinstance(cameras, Mapping):
            desc_map = {str(k): v for k, v in cameras.items()}
        elif cameras is not None:
            desc_map = {c.name: c for c in cameras}

        for cam_name, frame in observation.cameras.items():
            if desc_map and cam_name not in desc_map:
                raise ValueError(
                    f"Unknown camera {cam_name!r} in observation; declared cameras: {sorted(desc_map)}"
                )
            desc = desc_map.get(cam_name)
            has_cal = bool(desc.has_calibration) if desc is not None else None
            self.validate_frame(cam_name, frame, has_calibration=has_cal)


__all__ = [
    "FrameContractValidator",
    "validate_intrinsic_matrix",
    "validate_rigid_transform",
]
