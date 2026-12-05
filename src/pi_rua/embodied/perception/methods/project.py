"""Project locate method: schema, descriptions, and 3D-to-2D reprojection handler."""

from __future__ import annotations

import math
from typing import Any

from pi_rua.core.contracts import RequestRejected
from pi_rua.embodied.perception.methods.common import (
    LocateCallContext,
    LocateSchemaContext,
    _reject_extra_args,
)
from pi_rua.embodied.perception.reprojection import (
    draw_reprojection_markers,
    project_world_points,
)
from pi_rua.embodied.perception.snapshots import ViewRequest, mixed_snapshot_metadata
from pi_rua.runtime.tools.presentation import round_physical
from pi_rua.runtime.tools.toolkit import ImageAttachment, ToolOutput


def _project_descriptions(_ctx: LocateSchemaContext) -> list[str]:
    return [
        "method=project projects 1-4 world-frame 3D points points_xyz=[[x,y,z],...] into calibrated cameras "
        "(optional cameras=[...], defaulting to all calibrated cameras in snapshot_id) using pinhole calibration. "
        "Returns per-camera projections with pixel_rc=[row,col], in_front, in_bounds, and depth_m plus numbered "
        "crosshair overlays (1..N) so you can visually verify candidate 3D coordinates before calling move."
    ]


def _validate_project_points(points_xyz: Any) -> list[list[float]]:
    if not isinstance(points_xyz, (list, tuple)) or not 1 <= len(points_xyz) <= 4:
        raise RequestRejected("project requires points_xyz with 1-4 world [x, y, z] points")
    normalized: list[list[float]] = []
    for pt in points_xyz:
        if not isinstance(pt, (list, tuple)) or len(pt) != 3:
            raise RequestRejected("Each entry in points_xyz must be a 3-element [x, y, z] list")
        coords: list[float] = []
        for coord in pt:
            if isinstance(coord, bool) or not isinstance(coord, (int, float)):
                raise RequestRejected("points_xyz coordinates must be finite real numbers")
            val = float(coord)
            if not math.isfinite(val):
                raise RequestRejected("points_xyz coordinates must be finite real numbers")
            coords.append(val)
        normalized.append(coords)
    return normalized


def _execute_project(ctx: LocateCallContext) -> ToolOutput:
    args = ctx.arguments
    _reject_extra_args(
        args,
        ("camera", "prompt", "point", "points", "observations", "target_camera", "target_snapshot_id"),
        "project accepts snapshot_id, points_xyz, and optional cameras only",
    )
    points_xyz = _validate_project_points(args.get("points_xyz"))
    req_cameras = args.get("cameras")

    full_sid, manifest = ctx.resolver.get_manifest(ctx.requested_snapshot_id)
    available_in_snap = manifest["cameras"]
    if req_cameras is None:
        selected_cameras = [
            name
            for name, cam in ctx.cameras.items()
            if cam.has_calibration and name in available_in_snap
        ]
        if not selected_cameras:
            raise RequestRejected("No calibrated cameras are available in this snapshot")
    else:
        if not isinstance(req_cameras, (list, tuple)) or not req_cameras:
            raise RequestRejected("cameras must be a non-empty list of distinct calibrated camera names")
        if len(set(req_cameras)) != len(req_cameras):
            raise RequestRejected("cameras must contain distinct camera names")
        selected_cameras = []
        for name in req_cameras:
            if name not in ctx.cameras or not ctx.cameras[name].has_calibration:
                raise RequestRejected(f"Camera {name!r} is not a calibrated environment camera")
            if name not in available_in_snap:
                raise RequestRejected(f"Camera {name!r} is absent from the snapshot")
            selected_cameras.append(name)

    views = ctx.resolver.load_views(
        [ViewRequest(snapshot_id=ctx.requested_snapshot_id, camera=cam) for cam in selected_cameras],
        load_depth=False,
        require_distinct_pairs=True,
    )
    frames_by_camera = {v.camera: v.frame for v in views}
    projections = project_world_points(frames_by_camera, points_xyz)

    images: list[ImageAttachment] = []
    overlays: dict[str, dict[str, str]] = {}
    for view in views:
        rendered = draw_reprojection_markers(view.rgb_bytes, projections[view.camera])
        ref = ctx.episode.artifacts.put_bytes(rendered, "image/png")
        overlays[view.camera] = {"artifact_id": ref["artifact_id"]}
        images.append(ImageAttachment(rendered, name=f"project_{view.camera}"))

    meta = mixed_snapshot_metadata(views, completed_state_version=ctx.completed_state_version)
    payload: dict[str, Any] = {
        "method": "project",
        "snapshot_id": full_sid,
        **ctx.alias_meta,
        **meta,
        "coordinate_order": "row_col",
        "points_xyz": points_xyz,
        "projections": projections,
        "overlays": overlays,
        "image_cameras": [im.name for im in images],
        "message": "Numbered crosshairs (1..N) show pinhole reprojections of points_xyz in each camera.",
    }
    extra = payload if ctx.raw_outputs else {k: round_physical(v) for k, v in payload.items()}
    return ToolOutput(extra=extra, images=images)
