"""Frozen camera sensor frame shared by perception geometry and environment snapshots."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, overload

import numpy as np


@dataclass(frozen=True)
class CameraFrame:
    rgb: np.ndarray
    depth_m: np.ndarray | None = None
    intrinsic_K: np.ndarray | None = None
    T_world_from_optical: np.ndarray | None = None
    calibration: Mapping[str, Any] | None = None

    def freeze(self) -> CameraFrame:
        rgb = np.array(self.rgb, dtype=np.uint8, copy=True)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("RGB must have shape [height, width, 3]")
        depth = _array(self.depth_m, np.float32)
        intrinsic = _array(self.intrinsic_K, np.float64)
        extrinsic = _array(self.T_world_from_optical, np.float64)
        if depth is not None and depth.shape != rgb.shape[:2]:
            raise ValueError("Depth and RGB must have the same dimensions")
        if extrinsic is not None and intrinsic is None:
            raise ValueError("Camera extrinsics require intrinsic K")
        for value, shape in ((intrinsic, (3, 3)), (extrinsic, (4, 4))):
            if value is not None:
                if value.shape != shape:
                    raise ValueError(f"Camera calibration must have shape {shape}")
                if not np.isfinite(value).all():
                    raise ValueError("Camera calibration must be finite")
        for value in (rgb, depth, intrinsic, extrinsic):
            if value is not None:
                value.setflags(write=False)
        return CameraFrame(rgb, depth, intrinsic, extrinsic, _metadata(self.calibration, freeze=True))


def _array(value, dtype):
    return None if value is None else np.array(value, dtype=dtype, copy=True)


@overload
def _metadata(value: None, *, freeze: bool = False) -> None: ...


@overload
def _metadata(value: Mapping[str, Any], *, freeze: bool = False) -> Mapping[str, Any]: ...


@overload
def _metadata(value: Any, *, freeze: bool = False) -> Any: ...


def _metadata(value: Any, *, freeze: bool = False) -> Any:
    if isinstance(value, Mapping):
        result = {key: _metadata(item, freeze=freeze) for key, item in value.items()}
        return MappingProxyType(result) if freeze else result
    if isinstance(value, (list, tuple)):
        result = [_metadata(item, freeze=freeze) for item in value]
        return tuple(result) if freeze else result
    return copy.deepcopy(value)


__all__ = ["CameraFrame", "_array", "_metadata"]
