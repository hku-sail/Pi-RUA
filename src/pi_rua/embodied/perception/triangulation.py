"""Metric triangulation of explicit corresponding pixels in calibrated RGB views."""
from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from typing import Any

import numpy as np

from pi_rua.embodied.perception.calibration import validate_pinhole_calibration
from pi_rua.embodied.perception.geometry import _pixels_xy

MIN_RAY_ANGLE_DEG = 1.0
MAX_REPROJECTION_ERROR_PX = 3.0


def pinhole_calibration(frame):
    """Validate a snapshot pinhole model before using it for ray geometry."""
    if frame.intrinsic_K is None or frame.T_world_from_optical is None:
        raise ValueError("Triangulation requires snapshot K and optical-to-world calibration")
    cal_meta = frame.calibration if isinstance(frame.calibration, Mapping) else None
    if cal_meta and cal_meta.get("status") not in (None, "valid", "calibrated"):
        raise ValueError("Snapshot camera calibration is not valid")
    k, t, _metrics = validate_pinhole_calibration(
        frame.intrinsic_K,
        frame.T_world_from_optical,
        camera_name=getattr(frame, "camera", None) or "camera",
        require_extrinsics=True,
        calibration_metadata=cal_meta,
    )
    if t is None:
        raise ValueError("Triangulation requires snapshot K and optical-to-world calibration")
    return k, t


def triangulate(frames, pixels) -> dict[str, Any]:
    """Use optical-to-world transforms; never inspect depth or infer correspondences.

    Callers bind all views to one immutable snapshot. Inputs must be undistorted
    pinhole images. Geometry checks cannot establish semantic point identity.
    """
    if len(frames) != len(pixels) or not 2 <= len(frames) <= 3:
        raise ValueError("Triangulation requires 2 or 3 corresponding views")
    origins, rays, calibrations, selected = [], [], [], []
    for frame, pixel in zip(frames, pixels, strict=True):
        height, width = int(frame.rgb.shape[0]), int(frame.rgb.shape[1])
        uv = _pixels_xy([pixel], width=width, height=height)[0].astype(float)
        k, t = pinhole_calibration(frame)
        ray = t[:3, :3] @ np.linalg.solve(k, np.r_[uv, 1.])
        rays.append(ray / np.linalg.norm(ray))
        origins.append(t[:3, 3])
        calibrations.append((k, t))
        selected.append(uv)
    # A useful baseline must separate rays, not merely rotate a camera in place.
    angle = max(np.degrees(np.arccos(np.clip(abs(a @ b), 0, 1)))
                for a, b in combinations(rays, 2))
    result = {"valid": False, "reasons": [], "ray_angle_deg": float(angle),
              "min_ray_angle_deg": MIN_RAY_ANGLE_DEG,
              "max_allowed_reprojection_error_px": MAX_REPROJECTION_ERROR_PX}
    if angle < MIN_RAY_ANGLE_DEG:
        return dict(result, reasons=["insufficient_parallax"])
    projectors = np.array([np.eye(3) - np.outer(ray, ray) for ray in rays])
    point = np.linalg.solve(projectors.sum(axis=0), np.einsum("nij,nj->i", projectors, origins))
    if not np.isfinite(point).all():
        return dict(result, reasons=["nonfinite_solution"])
    skew_distances = []
    for (o1, r1), (o2, r2) in combinations(zip(origins, rays, strict=True), 2):
        cross = np.cross(r1, r2)
        norm = float(np.linalg.norm(cross))
        diff = o2 - o1
        if norm > 1e-9:
            skew_distances.append(abs(float(np.dot(diff, cross))) / norm)
        else:
            perp = diff - float(np.dot(diff, r1)) * r1
            skew_distances.append(float(np.linalg.norm(perp)))
    errors, in_front, reprojected = [], [], []
    for (k, t), uv in zip(calibrations, selected, strict=True):
        optical = t[:3, :3].T @ (point - t[:3, 3])
        in_front.append(bool(optical[2] > 1e-6))
        if not in_front[-1]:
            errors.append(None)
            reprojected.append(None)
            continue
        projected = k @ optical
        proj_uv = projected[:2] / projected[2]
        error = float(np.linalg.norm(proj_uv - uv))
        if np.isfinite(error) and np.isfinite(proj_uv).all():
            errors.append(error)
            reprojected.append([float(proj_uv[0]), float(proj_uv[1])])
        else:
            errors.append(None)
            reprojected.append(None)
    result.update(
        reprojection_errors_px=errors,
        reprojected_pixels_xy=reprojected,
        in_front=in_front,
        ray_closest_distance_m=float(max(skew_distances)) if skew_distances else None,
    )
    if not all(in_front):
        result["reasons"].append("not_in_front_of_all_cameras")
    if any(e is None or e > MAX_REPROJECTION_ERROR_PX for e in errors):
        result["reasons"].append("inconsistent_reprojection")
    result["valid"] = not result["reasons"]
    if result["valid"]:
        result["point_xyz"] = point.tolist()
    return result
