"""Epipolar locate method: schema, descriptions, and epipolar-preview handler."""

from __future__ import annotations

from typing import Any

from PIL import Image, ImageDraw

from pi_rua.core.contracts import RequestRejected
from pi_rua.embodied.perception.epipolar import (
    anchor_segment,
    annotate_sample_points,
    draw_guide,
    sample_segment,
    supports_sample_ticks,
)
from pi_rua.embodied.perception.methods.common import (
    LocateCallContext,
    LocateSchemaContext,
    _reject_extra_args,
)
from pi_rua.embodied.perception.overlay import encode_png_bytes
from pi_rua.embodied.perception.snapshots import (
    MIN_CROSS_SNAPSHOT_BASELINE_M,
    ViewRequest,
    mixed_snapshot_metadata,
)
from pi_rua.runtime.tools.presentation import round_physical
from pi_rua.runtime.tools.toolkit import ImageAttachment, ToolOutput


def _epipolar_descriptions(ctx: LocateSchemaContext) -> list[str]:
    has_project = "project" in ctx.enabled_methods
    has_triangulate = "triangulate" in ctx.enabled_methods
    flow_steps = (
        "method=epipolar FIRST -> optional method=project -> move"
        if has_project
        else "method=epipolar FIRST -> move"
    )
    triangulate_flow = (
        " (follow with method=triangulate only when sub-tick precision is needed)."
        if has_triangulate
        else "."
    )
    verify_step = (
        "Optionally verify the candidate 3D point with method=project before calling move"
        if has_project
        else "Use a valid sample's point_xyz directly for move"
    )
    triangulate_verify = (
        ", or follow with one method=triangulate call when sub-tick precision is needed. "
        if has_triangulate
        else ". "
    )
    return [
        f"Canonical 3D localization flow: call {flow_steps}{triangulate_flow} "
        "Give camera, point=[row,col] on one clear feature, target_camera, and optional target_snapshot_id "
        "(defaults to snapshot_id; supports cross-snapshot stereo when the camera moved on a static feature). "
        "Inspect the anchor marker and find the same visible feature along the cyan line in the target view "
        "(numbered ticks match the returned samples [row,col] anchors; valid samples already include calibrated 3D point_xyz for direct reading). "
        + verify_step
        + triangulate_verify
        + "If the feature is hidden, change viewpoint. "
        "Each sample's point_xyz is calibrated for that tick pixel only and does not verify target surface identity."
    ]


def _execute_epipolar(ctx: LocateCallContext) -> ToolOutput:
    args = ctx.arguments
    _reject_extra_args(
        args,
        ("prompt", "points", "observations", "points_xyz", "cameras"),
        "epipolar requires camera, point and target_camera",
    )
    camera = args.get("camera")
    point = args.get("point")
    target_camera = args.get("target_camera")
    target_snapshot_id = args.get("target_snapshot_id")
    if point is None or camera is None or target_camera is None:
        raise RequestRejected("epipolar requires camera, point and target_camera")
    if any(n not in ctx.cameras or not ctx.cameras[n].has_calibration for n in (camera, target_camera)):
        raise RequestRejected("Select calibrated cameras for epipolar preview")
    if target_snapshot_id is not None and (not isinstance(target_snapshot_id, str) or not target_snapshot_id.strip()):
        raise RequestRejected("target_snapshot_id must be a non-empty string")

    req_target_sid = target_snapshot_id if target_snapshot_id is not None else ctx.requested_snapshot_id
    views = ctx.resolver.load_views(
        [
            ViewRequest(snapshot_id=ctx.requested_snapshot_id, camera=camera),
            ViewRequest(snapshot_id=req_target_sid, camera=target_camera),
        ],
        load_depth=False,
        require_distinct_pairs=True,
        min_cross_snapshot_baseline_m=MIN_CROSS_SNAPSHOT_BASELINE_M,
    )
    anchor_view, target_view = views[0], views[1]
    segment = anchor_segment(anchor_view.frame, target_view.frame, point)
    samples = (
        annotate_sample_points(anchor_view.frame, target_view.frame, point, sample_segment(segment))
        if segment and supports_sample_ticks(target_view.frame.rgb.shape[:2], segment)
        else []
    )
    anchor_image = Image.fromarray(anchor_view.frame.rgb)
    target_image = Image.fromarray(target_view.frame.rgb)
    row, col = point
    ImageDraw.Draw(anchor_image).ellipse((col - 4, row - 4, col + 4, row + 4), outline="red", width=2)
    if segment:
        draw_guide(target_image, {"segment_row_col": segment, "samples": samples})

    if camera == target_camera:
        image_names = (f"epipolar_anchor_{camera}", f"epipolar_target_{target_camera}")
        overlay_keys = (f"{camera}_anchor", f"{target_camera}_target")
    else:
        image_names = (f"epipolar_{camera}", f"epipolar_{target_camera}")
        overlay_keys = (camera, target_camera)
    images: list[ImageAttachment] = []
    overlays: dict[str, dict[str, str]] = {}
    for name, overlay_key, image in zip(
        image_names, overlay_keys, (anchor_image, target_image), strict=True
    ):
        data = encode_png_bytes(image)
        ref = ctx.episode.artifacts.put_bytes(data, "image/png")
        overlays[overlay_key] = {"artifact_id": ref["artifact_id"]}
        images.append(ImageAttachment(data, name=name))

    has_xyz = any("point_xyz" in s for s in samples)
    meta = mixed_snapshot_metadata(views, completed_state_version=ctx.completed_state_version)
    payload: dict[str, Any] = {
        "method": "epipolar",
        "snapshot_id": anchor_view.snapshot_id,
        **ctx.alias_meta,
        **(
            {"target_snapshot_id": target_view.snapshot_id}
            if target_snapshot_id is not None or target_view.snapshot_id != anchor_view.snapshot_id
            else {}
        ),
        **meta,
        "coordinate_order": "row_col",
        "anchor_camera": camera,
        "anchor_pixel": point,
        "target_camera": target_camera,
        "segment_row_col": segment,
        **({"samples": samples} if samples else {}),
        "overlays": overlays,
        "image_cameras": [im.name for im in images],
        **({"reason": "no_visible_epipolar_segment"} if segment is None else {}),
        "message": (
            "Select the same visible physical feature along the numbered cyan epipolar line; "
            "valid samples include calibrated 3D point_xyz for direct reading or sub-tick refinement with triangulate."
            if has_xyz
            else "Select the same visible physical feature along the numbered cyan epipolar line for triangulation."
            if samples
            else "Select the same visible physical feature on the target image for triangulation."
            if segment
            else "No visible epipolar segment. Select another anchor or change viewpoint."
        ),
    }
    extra = payload if ctx.raw_outputs else {k: round_physical(v) for k, v in payload.items()}
    return ToolOutput(extra=extra, images=images)
