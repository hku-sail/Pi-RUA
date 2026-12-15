"""Pure pinhole world-to-image reprojection and numbered crosshair overlay rendering."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from pi_rua.embodied.perception.frames import CameraFrame
from pi_rua.embodied.perception.overlay import LabelBox, encode_png_bytes, place_label_non_overlapping
from pi_rua.embodied.perception.triangulation import pinhole_calibration

_MIN_DEPTH_M = 1e-6


def _validate_points_xyz(points_xyz: Sequence[Sequence[float]]) -> np.ndarray:
    if not isinstance(points_xyz, (list, tuple)) or len(points_xyz) == 0:
        raise ValueError("points_xyz must be a non-empty sequence of [x, y, z] coordinates")
    parsed: list[list[float]] = []
    for pt in points_xyz:
        if not isinstance(pt, (list, tuple)) or len(pt) != 3:
            raise ValueError("Each point in points_xyz must be a 3-element [x, y, z] sequence")
        coords: list[float] = []
        for coord in pt:
            if isinstance(coord, bool) or not isinstance(coord, (int, float)):
                raise ValueError("points_xyz coordinates must be finite real numbers")
            val = float(coord)
            if not math.isfinite(val):
                raise ValueError("points_xyz coordinates must be finite real numbers")
            coords.append(val)
        parsed.append(coords)
    return np.asarray(parsed, dtype=float)


def project_world_points(
    frames_by_camera: Mapping[str, CameraFrame],
    points_xyz: Sequence[Sequence[float]],
) -> dict[str, list[dict[str, Any]]]:
    """Project world-frame 3D points into each calibrated camera's pixel grid.

    Uses p_cam = R^T (p_world - t), depth_m = p_cam[2], in_front = depth_m > 1e-6,
    u = fx * x/z + cx, v = fy * y/z + cy -> pixel_xy = [u, v], and
    in_bounds = in_front and 0 <= u < W and 0 <= v < H.
    """
    pts = _validate_points_xyz(points_xyz)
    projections: dict[str, list[dict[str, Any]]] = {}
    for cam_name, frame in frames_by_camera.items():
        k, t = pinhole_calibration(frame)
        rot_t = t[:3, :3].T
        origin = t[:3, 3]
        height, width = int(frame.rgb.shape[0]), int(frame.rgb.shape[1])
        cam_entries: list[dict[str, Any]] = []
        for idx, p_world in enumerate(pts, start=1):
            p_cam = rot_t @ (p_world - origin)
            depth_m = float(p_cam[2])
            in_front = bool(depth_m > _MIN_DEPTH_M)
            if not in_front:
                pixel_xy = None
                in_bounds = False
            else:
                projected = k @ p_cam
                u = float(projected[0] / projected[2])
                v = float(projected[1] / projected[2])
                if math.isfinite(u) and math.isfinite(v):
                    pixel_xy = [u, v]
                    in_bounds = bool(0.0 <= u < float(width) and 0.0 <= v < float(height))
                else:
                    pixel_xy = None
                    in_bounds = False
            cam_entries.append({
                "id": idx,
                "pixel_xy": pixel_xy,
                "in_front": in_front,
                "in_bounds": in_bounds,
                "depth_m": depth_m,
            })
        projections[cam_name] = cam_entries
    return projections


def draw_reprojection_markers(
    rgb: bytes,
    projected_points: Sequence[Mapping[str, Any]],
) -> bytes:
    """Draw numbered high-contrast crosshairs (1..N) for every visible projected point.

    If a camera has zero in-frame points, returns the unannotated frame as PNG bytes
    so off-frame visual feedback remains deterministic.
    """
    with Image.open(BytesIO(rgb)) as src:
        image = src.convert("RGB")
    w, h = image.size
    draw = ImageDraw.Draw(image)
    occupied: list[LabelBox] = []

    for fallback_idx, item in enumerate(projected_points, start=1):
        if not (item.get("in_front") and item.get("in_bounds")):
            continue
        pixel_xy = item.get("pixel_xy")
        if pixel_xy is None or len(pixel_xy) != 2:
            continue
        x, y = float(pixel_xy[0]), float(pixel_xy[1])
        cx = max(0, min(w - 1, int(round(x))))
        cy = max(0, min(h - 1, int(round(y))))
        arm = 7
        gap = 2
        # High-contrast black casing + bright magenta crosshair arms.
        segments = (
            [(max(0, cx - arm), cy), (max(0, cx - gap), cy)],
            [(min(w - 1, cx + gap), cy), (min(w - 1, cx + arm), cy)],
            [(cx, max(0, cy - arm)), (cx, max(0, cy - gap))],
            [(cx, min(h - 1, cy + gap)), (cx, min(h - 1, cy + arm))],
        )
        for seg in segments:
            draw.line(seg, fill=(0, 0, 0), width=3)
            draw.line(seg, fill=(255, 0, 255), width=1)
        draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), outline=(0, 0, 0), width=2)
        draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), outline=(255, 0, 255), width=1)

        label = str(item.get("id", fallback_idx))
        bx0, by0, bx1, by1 = draw.textbbox((0, 0), label, stroke_width=1)
        tw = max(8, int(bx1 - bx0))
        th = max(10, int(by1 - by0))
        box = place_label_non_overlapping(
            (float(cx), float(cy)),
            (tw, th),
            (w, h),
            occupied,
            margin=2,
            pad=2,
        )
        draw.text((box.x0, box.y0), label, fill=(255, 230, 0), stroke_width=1, stroke_fill=(0, 0, 0))

    return encode_png_bytes(image)
