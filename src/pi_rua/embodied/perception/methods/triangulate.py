"""Triangulate locate method: schema, descriptions, and multi-view triangulation handler."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PIL import Image, ImageDraw

from pi_rua.core.contracts import RequestRejected
from pi_rua.embodied.perception.epipolar import correspondence_guide, draw_guide
from pi_rua.embodied.perception.geometry import fit_plane
from pi_rua.embodied.perception.methods.common import (
    LocateCallContext,
    LocateSchemaContext,
    _reject_extra_args,
)
from pi_rua.embodied.perception.overlay import encode_png_bytes
from pi_rua.embodied.perception.snapshots import (
    CROSS_SNAPSHOT_NOTE,
    MIN_CROSS_SNAPSHOT_BASELINE_M,
    ViewRequest,
    mixed_snapshot_metadata,
)
from pi_rua.embodied.perception.triangulation import triangulate
from pi_rua.embodied.presentation import round_locate_payload
from pi_rua.runtime.tools.toolkit import ImageAttachment, ToolOutput


def _triangulate_descriptions(ctx: LocateSchemaContext) -> list[str]:
    out = [
        "method=triangulate requires 2-3 observations from distinct (snapshot_id, camera) views, "
        "each {camera, pixel:[x,y], snapshot_id?} identifying the SAME physical point "
        "(per-view snapshot_id falls back to top-level snapshot_id; cross-snapshot stereo requires distinct camera poses on a static feature). "
        "Top-level snapshot_id may be omitted for method=triangulate only when every observation includes its own snapshot_id. "
        "Omit camera, points, prompt and point. Uses RGB pinhole calibration to return geometry.valid, "
        "reasons, ray_angle_deg, reprojection_errors_px, reprojected_pixels_xy, and ray_closest_distance_m; "
        "point_xyz exists only when valid. "
        "No automatic correspondence matching: low reprojection error does not prove identity. "
        "Do not match independent mask centers. Use distinct viewpoints and undistorted images."
    ]
    if ctx.scene_geometry:
        out.append(
            "Alternatively supply correspondences=[observations,...] for multiple points; "
            "fit_table=true fits at least three valid non-collinear world points. Do not also supply observations."
        )
    return out


def _triangulate_one(
    ctx: LocateCallContext,
    observations: Any,
    *,
    image_prefix: str = "triangulate",
) -> ToolOutput:
    if not isinstance(observations, list) or not 2 <= len(observations) <= 3:
        raise RequestRejected("triangulate requires 2-3 distinct (snapshot_id, camera) observations")

    view_requests: list[ViewRequest] = []
    pixels: list[Any] = []
    explicit_obs_sids: list[bool] = []
    for item in observations:
        if not isinstance(item, Mapping) or "camera" not in item or "pixel" not in item:
            raise RequestRejected("Each triangulation observation requires camera and pixel")
        cam_name = item["camera"]
        if cam_name not in ctx.cameras:
            raise RequestRejected("triangulate requires distinct available cameras")
        if not ctx.cameras[cam_name].has_calibration:
            raise RequestRejected("triangulate requires cameras with calibration enabled")
        obs_sid = item.get("snapshot_id")
        if obs_sid is not None:
            if not isinstance(obs_sid, str) or not obs_sid.strip():
                raise RequestRejected("Observation snapshot_id must be a non-empty string")
            req_sid = obs_sid
            explicit_obs_sids.append(True)
        else:
            req_sid = ctx.requested_snapshot_id
            explicit_obs_sids.append(False)
        view_requests.append(ViewRequest(snapshot_id=req_sid, camera=cam_name))
        pixels.append(item["pixel"])

    views = ctx.resolver.load_views(
        view_requests,
        load_depth=False,
        require_distinct_pairs=True,
        min_cross_snapshot_baseline_m=MIN_CROSS_SNAPSHOT_BASELINE_M,
    )
    distinct_snapshots = len({v.snapshot_id for v in views}) > 1
    normalized_observations: list[dict[str, Any]] = []
    for item, view, had_explicit_sid in zip(observations, views, explicit_obs_sids, strict=True):
        entry: dict[str, Any] = {"camera": view.camera, "pixel": item["pixel"]}
        if distinct_snapshots or had_explicit_sid:
            entry["snapshot_id"] = view.snapshot_id
        normalized_observations.append(entry)

    frames = [v.frame for v in views]
    geometry: dict[str, Any] = dict(triangulate(frames, pixels))
    guide = correspondence_guide(frames, normalized_observations, geometry) if ctx.epipolar_guidance else None
    if guide:
        geometry["epipolar_guide"] = guide

    names = [v.camera for v in views]
    has_duplicate_camera = len(set(names)) != len(names)
    images: list[ImageAttachment] = []
    overlays: dict[str, dict[str, str]] = {}
    for idx, (view, (x, y)) in enumerate(zip(views, pixels, strict=True)):
        overlay = Image.fromarray(view.frame.rgb)
        if guide and idx == 1:
            draw_guide(overlay, guide)
        draw = ImageDraw.Draw(overlay)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline="red", width=2)
        data = encode_png_bytes(overlay)
        if has_duplicate_camera:
            overlay_key = f"{view.camera}_{idx + 1}"
            image_name = f"{image_prefix}_{view.camera}_{idx + 1}"
        else:
            overlay_key = view.camera
            image_name = f"{image_prefix}_{view.camera}"
        overlays[overlay_key] = {
            "artifact_id": ctx.episode.artifacts.put_bytes(data, "image/png")["artifact_id"]
        }
        images.append(ImageAttachment(data, name=image_name))

    meta = mixed_snapshot_metadata(views, completed_state_version=ctx.completed_state_version)
    payload: dict[str, Any] = {
        "method": "triangulate",
        "snapshot_id": ctx.snapshot_id,
        **ctx.alias_meta,
        **meta,
        "coordinate_order": "xy",
        "observations": normalized_observations,
        "geometry": geometry,
        "overlays": overlays,
        "image_cameras": [image.name for image in images],
        "message": "Inspect both markers: geometric consistency does not verify that they depict the same physical point.",
    }
    extra = payload if ctx.raw_outputs else round_locate_payload(payload)
    return ToolOutput(extra=extra, images=images)


def _execute_triangulate(ctx: LocateCallContext) -> ToolOutput:
    args = ctx.arguments
    _reject_extra_args(
        args,
        ("camera", "prompt", "point", "points", "target_camera", "target_snapshot_id", "points_xyz", "cameras"),
        "triangulate requires observations only, without single-camera arguments",
    )
    observations = args.get("observations")
    correspondences = args.get("correspondences")
    fit_table = bool(args.get("fit_table", False))
    if correspondences is not None:
        if observations is not None or not isinstance(correspondences, list) or not 1 <= len(correspondences) <= 64:
            raise RequestRejected("Provide 1-64 correspondences without observations")
        results = [
            _triangulate_one(ctx, item, image_prefix=f"triangulate_p{idx}")
            for idx, item in enumerate(correspondences)
        ]
        all_images = [image for result in results for image in result.images]
        payload: dict[str, Any] = {
            "snapshot_id": ctx.snapshot_id,
            **ctx.alias_meta,
            "method": "triangulate",
            "coordinate_order": "xy",
            "state_version": max(r.extra["state_version"] for r in results),
            "points": [r.extra for r in results],
            "image_cameras": [image.name for image in all_images],
        }
        if any("cross_snapshot_note" in r.extra for r in results):
            payload["cross_snapshot_note"] = CROSS_SNAPSHOT_NOTE
        if any(r.extra.get("snapshot_is_historical") for r in results):
            payload["snapshot_is_historical"] = True
            if ctx.completed_state_version is not None:
                payload["latest_completed_state_version"] = ctx.completed_state_version
        if fit_table:
            if any(not r.extra["geometry"]["valid"] for r in results):
                raise RequestRejected("Plane fitting requires valid correspondences")
            payload["table_plane"] = fit_plane([r.extra["geometry"]["point_xyz"] for r in results])
        extra = payload if ctx.raw_outputs else round_locate_payload(payload)
        return ToolOutput(
            extra=extra,
            images=all_images,
        )
    if fit_table:
        raise RequestRejected("Plane fitting requires a batch of correspondences")
    return _triangulate_one(ctx, observations)
