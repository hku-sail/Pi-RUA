"""MediaBlob deduplication, ImageObservation registry, and crop_zoom intrinsic derivation (P0-4)."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from traj_store.models import (
    ImageMediaType,
    ImageObservation,
    MediaBlob,
    ObsCalibrationPrecision,
)

_PIL_FORMAT_TO_MIME: dict[str, ImageMediaType] = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "GIF": "image/gif",
}


class MediaError(ValueError):
    """Raised when an image asset cannot be decoded or validated."""


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _inspect_image_bytes(
    data: bytes,
    declared_media_type: str | None = None,
) -> tuple[int, int, ImageMediaType]:
    if not data:
        raise MediaError("Image bytes are empty")
    try:
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            fmt = (img.format or "").upper()
            img.load()
    except Exception as exc:
        raise MediaError(f"Invalid or corrupted image bytes: {exc}") from exc

    if width <= 0 or height <= 0:
        raise MediaError(f"Invalid image dimensions: {(width, height)}")

    inferred = _PIL_FORMAT_TO_MIME.get(fmt)
    if inferred is not None:
        return int(width), int(height), inferred

    if declared_media_type in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
        return int(width), int(height), declared_media_type  # type: ignore[return-value]
    raise MediaError(f"Unsupported image format: format={fmt!r}, declared={declared_media_type!r}")


def _is_valid_matrix(matrix: Any, rows: int, cols: int) -> bool:
    if not isinstance(matrix, list) or len(matrix) != rows:
        return False
    for row in matrix:
        if not isinstance(row, list) or len(row) != cols:
            return False
        for value in row:
            if not _is_finite_number(value):
                return False
    return True


def derive_crop_calibration(
    parent_calibration: dict[str, Any] | None,
    crop_box_xyxy: Sequence[int | float] | None,
    *,
    output_width: int | None = None,
    output_height: int | None = None,
    scale_xy: Sequence[float] | None = None,
    parent_calibration_precision: str | None = None,
) -> tuple[dict[str, Any] | None, ObsCalibrationPrecision]:
    """Derive transformed pinhole intrinsics K_crop for a cropped+resized image (P0-4).

    Never copies parent intrinsic_K verbatim onto a cropped view. Applies:
        M = [[sx, 0, -sx * x_min],
             [0, sy, -sy * y_min],
             [0,  0,           1]]
        K_crop = M @ K_parent
    preserving T_world_from_optical unchanged. Returns (None, 'unavailable') if parent K
    or crop geometry is incomplete, non-finite, or invalid.
    """
    if not isinstance(parent_calibration, dict):
        return None, "unavailable"
    parent_k = parent_calibration.get("intrinsic_K")
    if not _is_valid_matrix(parent_k, 3, 3):
        return None, "unavailable"
    if crop_box_xyxy is None or len(crop_box_xyxy) != 4:
        return None, "unavailable"
    if not all(_is_finite_number(v) for v in crop_box_xyxy):
        return None, "unavailable"

    x_min, y_min, x_max, y_max = [float(v) for v in crop_box_xyxy]
    crop_w = x_max - x_min
    crop_h = y_max - y_min
    if crop_w <= 0.0 or crop_h <= 0.0:
        return None, "unavailable"

    sx: float | None = None
    sy: float | None = None
    if (
        output_width is not None
        and output_height is not None
        and _is_finite_number(output_width)
        and _is_finite_number(output_height)
        and float(output_width) > 0.0
        and float(output_height) > 0.0
    ):
        sx = float(output_width) / crop_w
        sy = float(output_height) / crop_h
    elif scale_xy is not None and len(scale_xy) == 2 and all(_is_finite_number(v) for v in scale_xy):
        cand_sx, cand_sy = float(scale_xy[0]), float(scale_xy[1])
        if cand_sx > 0.0 and cand_sy > 0.0:
            sx, sy = cand_sx, cand_sy

    if sx is None or sy is None or not (math.isfinite(sx) and math.isfinite(sy)):
        return None, "unavailable"

    assert isinstance(parent_k, list)
    k = [[float(v) for v in row] for row in parent_k]
    m = [
        [sx, 0.0, -sx * x_min],
        [0.0, sy, -sy * y_min],
        [0.0, 0.0, 1.0],
    ]
    k_crop = [
        [sum(m[r][i] * k[i][c] for i in range(3)) for c in range(3)]
        for r in range(3)
    ]
    if not _is_valid_matrix(k_crop, 3, 3):
        return None, "unavailable"

    cal_meta: dict[str, Any] = {
        "status": "derived_crop",
        "source": "derived_from_parent_crop_zoom",
    }
    if parent_calibration_precision is not None:
        cal_meta["parent_calibration_precision"] = parent_calibration_precision

    derived: dict[str, Any] = {
        "intrinsic_K": k_crop,
        "crop_box_xyxy": [int(round(x_min)), int(round(y_min)), int(round(x_max)), int(round(y_max))],
        "scale_xy": [sx, sy],
        "calibration": cal_meta,
    }
    if output_height is not None and output_width is not None:
        derived["image_size"] = [int(output_height), int(output_width)]
    parent_t = parent_calibration.get("T_world_from_optical")
    if _is_valid_matrix(parent_t, 4, 4):
        derived["T_world_from_optical"] = copy.deepcopy(parent_t)

    return derived, "derived_crop"


class MediaRegistry:
    """Separates deduplicated raw image blobs (MediaBlob) from per-occurrence observations."""

    def __init__(self) -> None:
        self._blobs_by_sha256: dict[str, MediaBlob] = {}
        self._blobs_by_id: dict[str, MediaBlob] = {}
        self._blobs_by_path: dict[Path, MediaBlob] = {}
        self._blobs: list[MediaBlob] = []
        self._observations: list[ImageObservation] = []
        self._obs_index_by_id: dict[str, int] = {}

    @property
    def blobs(self) -> list[MediaBlob]:
        return list(self._blobs)

    @property
    def observations(self) -> list[ImageObservation]:
        return list(self._observations)

    def get_blob(self, blob_id: str) -> MediaBlob | None:
        return self._blobs_by_id.get(blob_id)

    def register_bytes(
        self,
        data: bytes,
        *,
        declared_media_type: str | None = None,
    ) -> MediaBlob:
        """Register raw image bytes without re-encoding; deduplicate strictly by SHA256."""
        sha = hashlib.sha256(data).hexdigest()
        existing = self._blobs_by_sha256.get(sha)
        if existing is not None:
            return existing

        width, height, media_type = _inspect_image_bytes(data, declared_media_type)
        blob_id = f"blob_{len(self._blobs):04d}"
        blob = MediaBlob(
            blob_id=blob_id,
            sha256=sha,
            media_type=media_type,
            width=width,
            height=height,
            size_bytes=len(data),
            data=data,
        )
        self._blobs.append(blob)
        self._blobs_by_sha256[sha] = blob
        self._blobs_by_id[blob_id] = blob
        return blob

    def register_file(
        self,
        path: Path,
        *,
        declared_media_type: str | None = None,
    ) -> MediaBlob:
        """Read exact raw bytes from disk (zero transcoding, cached per path) and register as MediaBlob."""
        resolved = path.resolve()
        cached = self._blobs_by_path.get(resolved)
        if cached is not None:
            return cached
        if not resolved.is_file():
            raise MediaError(f"Referenced image file does not exist: {path}")
        blob = self.register_bytes(resolved.read_bytes(), declared_media_type=declared_media_type)
        self._blobs_by_path[resolved] = blob
        return blob

    def add_observation(
        self,
        *,
        blob_id: str,
        source_role: Literal["user_initial", "tool_output"],
        step_id: int,
        tool_call_id: str | None = None,
        camera: str | None = None,
        snapshot_id: str | None = None,
        short_snapshot_id: str | None = None,
        parent_obs_id: str | None = None,
        crop_box_xyxy: list[int] | None = None,
        scale_xy: list[float] | None = None,
        calibration_precision: ObsCalibrationPrecision = "unavailable",
        calibration_dict: dict[str, Any] | None = None,
        calibration_json: str | None = None,
    ) -> ImageObservation:
        if blob_id not in self._blobs_by_id:
            raise MediaError(f"Unknown blob_id={blob_id!r} for ImageObservation")
        cal_str = calibration_json
        if cal_str is None and calibration_dict is not None:
            cal_str = json.dumps(calibration_dict, ensure_ascii=False, separators=(",", ":"))
        obs_id = f"obs_{len(self._observations):04d}"
        obs = ImageObservation(
            obs_id=obs_id,
            blob_id=blob_id,
            source_role=source_role,
            step_id=step_id,
            tool_call_id=tool_call_id,
            camera=camera,
            snapshot_id=snapshot_id,
            short_snapshot_id=short_snapshot_id,
            parent_obs_id=parent_obs_id,
            crop_box_xyxy=list(crop_box_xyxy) if crop_box_xyxy is not None else None,
            scale_xy=[float(x) for x in scale_xy] if scale_xy is not None else None,
            calibration_precision=calibration_precision,
            calibration_json=cal_str,
        )
        self._obs_index_by_id[obs_id] = len(self._observations)
        self._observations.append(obs)
        return obs

    def update_observation(self, obs_id: str, **updates: Any) -> ImageObservation:
        """Replace an observation in-place during post-alignment enrichment in O(1)."""
        idx = self._obs_index_by_id.get(obs_id)
        if idx is None:
            raise KeyError(f"Unknown obs_id={obs_id!r}")
        existing = self._observations[idx]
        cal_dict = updates.pop("calibration_dict", None)
        if cal_dict is not None and "calibration_json" not in updates:
            updates["calibration_json"] = json.dumps(
                cal_dict, ensure_ascii=False, separators=(",", ":")
            )
        updated = existing.model_copy(update=updates)
        self._observations[idx] = updated
        return updated

    def find_parent_observation(
        self,
        snapshot_id: str | None,
        camera: str | None,
        *,
        exclude_obs_id: str | None = None,
    ) -> ImageObservation | None:
        """Find the base (non-crop/non-overlay) observation matching (snapshot_id, camera)."""
        if not snapshot_id or not camera:
            return None
        fallback: ImageObservation | None = None
        for obs in self._observations:
            if obs.obs_id == exclude_obs_id:
                continue
            if obs.snapshot_id == snapshot_id and obs.camera == camera and obs.parent_obs_id is None:
                if obs.calibration_json is not None and obs.calibration_precision in {
                    "float64_raw",
                    "v1_quantized",
                }:
                    return obs
                if fallback is None:
                    fallback = obs
        return fallback
