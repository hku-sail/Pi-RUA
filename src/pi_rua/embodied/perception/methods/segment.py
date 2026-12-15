"""Segment locate method: schema, descriptions, and SAM execution handler."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.perception_contracts import PointQuery, TextQuery
from pi_rua.embodied.perception.geometry import _pixels_xy, mask_geometry_quality, project_mask
from pi_rua.embodied.perception.methods.common import (
    LocateCallContext,
    LocateSchemaContext,
    _reject_extra_args,
)
from pi_rua.embodied.perception.overlay import encode_png_bytes
from pi_rua.embodied.perception.snapshots import ViewRequest, mixed_snapshot_metadata
from pi_rua.embodied.presentation import round_locate_payload, round_locate_value
from pi_rua.runtime.tools.toolkit import ImageAttachment, ToolOutput


def _segment_descriptions(ctx: LocateSchemaContext) -> list[str]:
    return [
        (
            "method=segment accepts exactly one text prompt or mask-refinement point=[x,y]. "
            "When found=true, inspect overlays, geometry_valid and geometry_quality; "
            "an unmatched result has found=false, reason and score, without geometry quality."
            if ctx.depth_cameras
            else "method=segment requires camera and exactly one text prompt or refinement point=[x,y]. "
            "Returns found, score, a 2D box and overlay; inspect identity in the overlay."
        ),
        "A returned segment box uses [x_min,y_min,x_max,y_max] (xyxy): "
        "x is column, y is row. Input points use absolute pixels [x,y].",
    ]


def _execute_segment(ctx: LocateCallContext) -> ToolOutput:
    args = ctx.arguments
    _reject_extra_args(
        args,
        ("points", "observations", "target_camera", "target_snapshot_id", "points_xyz", "cameras"),
        "segment requires camera and exactly one nonempty prompt or point",
    )
    camera = args.get("camera")
    prompt = args.get("prompt")
    point = args.get("point")
    min_score = args.get("min_score", 0.2)
    if not isinstance(camera, str) or camera not in ctx.cameras:
        raise RequestRejected("Select an available camera for segment or pixels")
    if bool(prompt and str(prompt).strip()) == (point is not None):
        raise RequestRejected("segment requires exactly one nonempty prompt or point, and no points")
    if ctx.perception is None:
        raise RequestRejected("Segmentation requires a configured SAM service")

    depth_enabled = ctx.cameras[camera].has_depth and ctx.cameras[camera].has_calibration
    view = ctx.resolver.load_view(
        ViewRequest(snapshot_id=ctx.requested_snapshot_id, camera=camera),
        load_depth=depth_enabled,
    )
    meta = mixed_snapshot_metadata([view], completed_state_version=ctx.completed_state_version)
    common = {
        "snapshot_id": view.snapshot_id,
        **ctx.alias_meta,
        **meta,
        "camera": camera,
        "method": "segment",
        "coordinate_order": "xy",
    }
    if point is None:
        if not isinstance(prompt, str):
            raise RequestRejected("segment requires exactly one nonempty prompt or point, and no points")
        query: TextQuery | PointQuery = TextQuery(text=prompt)
    else:
        height, width = view.frame.rgb.shape[:2]
        px_xy = _pixels_xy([point], width=width, height=height)[0]
        # Boundary conversion: model-facing input `point` is [x, y] (col, row), while
        # remote SAM3 (protocol_version=2) consumes PointQuery in (row, col) = (y, x) order.
        query = PointQuery(point=(int(px_xy[1]), int(px_xy[0])))
    result = ctx.perception.segment(view.rgb_bytes, query=query, min_score=min_score)
    if result.status != "matched":
        return ToolOutput(extra={
            **common,
            "found": False,
            "reason": result.reason,
            "score": result.score if ctx.raw_outputs else round_locate_value(result.score, key="score"),
        })
    mask = np.asarray(result.mask, dtype=bool)
    if mask.shape != view.frame.rgb.shape[:2] or not mask.any():
        raise RequestRejected("Matched mask must be nonempty and match the captured RGB grid")
    pixels = view.frame.rgb.copy()
    pixels[mask, 0] = 255
    pixels[mask, 1:] = (pixels[mask, 1:] * 0.5).astype(np.uint8)
    overlay = Image.fromarray(pixels)
    # Output contract: `coordinate_order="xyxy"` describes the returned bounding box
    # `box` = [x_min, y_min, x_max, y_max] (while input `point` is [x, y] above).
    payload: dict[str, Any] = {
        **common,
        "coordinate_order": "xyxy",
        "found": True,
        "score": result.score,
        "box": result.box_xyxy,
    }
    if depth_enabled:
        geometry = project_mask(view.frame, mask)
        quality = mask_geometry_quality(
            geometry,
            workspace_bounds=ctx.episode.description.environment.metadata.get("workspace_bounds"),
        )
        payload.update(geometry=geometry, geometry_valid=quality["valid"], geometry_quality=quality)
    data = encode_png_bytes(overlay)
    ref = ctx.episode.artifacts.put_bytes(data, "image/png")
    payload.update({"overlay": {"artifact_id": ref["artifact_id"]}, "image_cameras": ["locate_overlay"]})
    extra = payload if ctx.raw_outputs else round_locate_payload(payload)
    return ToolOutput(
        extra=extra,
        images=[ImageAttachment(data, name="locate_overlay")],
    )
