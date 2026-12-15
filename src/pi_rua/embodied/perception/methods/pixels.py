"""Pixels locate method: schema, descriptions, and depth-projection handler."""

from __future__ import annotations

from PIL import Image, ImageDraw

from pi_rua.core.contracts import RequestRejected
from pi_rua.embodied.perception.geometry import project_pixels
from pi_rua.embodied.perception.methods.common import (
    LocateCallContext,
    LocateSchemaContext,
    _reject_extra_args,
)
from pi_rua.embodied.perception.overlay import encode_png_bytes
from pi_rua.embodied.perception.snapshots import ViewRequest, mixed_snapshot_metadata
from pi_rua.embodied.presentation import round_locate_payload
from pi_rua.runtime.tools.toolkit import ImageAttachment, ToolOutput


def _pixels_descriptions(ctx: LocateSchemaContext) -> list[str]:
    out = [
        "Locate a feature in a snapshot from the declared scene-capture tool. method=pixels accepts 1–4 interior points=[[x,y],...]. "
        "Coordinates start at top-left. Inspect geometry.valid and geometry.valid_count; "
        "geometry.points_xyz corresponds to geometry.input_pixels for valid entries only."
    ]
    if "segment" not in ctx.enabled_methods:
        out.append("Segmentation is unavailable in this session.")
    if set(ctx.depth_cameras) != set(ctx.cameras):
        out.append(f"Depth geometry is available only on cameras: {', '.join(ctx.depth_cameras)}.")
    return out


def _execute_pixels(ctx: LocateCallContext) -> ToolOutput:
    args = ctx.arguments
    _reject_extra_args(
        args,
        ("prompt", "point", "observations", "target_camera", "target_snapshot_id", "points_xyz", "cameras"),
        "pixels requires camera and points only",
    )
    camera = args.get("camera")
    points = args.get("points")
    if not isinstance(camera, str) or camera not in ctx.cameras:
        raise RequestRejected("Select an available camera for segment or pixels")
    depth_enabled = ctx.cameras[camera].has_depth and ctx.cameras[camera].has_calibration
    if not depth_enabled:
        raise RequestRejected("pixels is unavailable for this camera")
    if points is None:
        raise RequestRejected("pixels requires points only")

    view = ctx.resolver.load_view(
        ViewRequest(snapshot_id=ctx.requested_snapshot_id, camera=camera),
        load_depth=True,
    )
    geometry = project_pixels(view.frame, points)
    overlay = Image.fromarray(view.frame.rgb)
    draw = ImageDraw.Draw(overlay)
    for index, (x, y) in enumerate(points, 1):
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline="red", width=2)
        draw.text((x + 5, y), str(index), fill="red", stroke_width=1, stroke_fill="white")
    data = encode_png_bytes(overlay)
    ref = ctx.episode.artifacts.put_bytes(data, "image/png")
    meta = mixed_snapshot_metadata([view], completed_state_version=ctx.completed_state_version)
    payload = {
        "snapshot_id": view.snapshot_id,
        **ctx.alias_meta,
        **meta,
        "camera": camera,
        "method": "pixels",
        "coordinate_order": "xy",
        "geometry": geometry,
        "input_pixels": points,
        "image_size_wh": [overlay.width, overlay.height],
        "overlay": {"artifact_id": ref["artifact_id"]},
        "image_cameras": ["locate_overlay"],
        "message": "Numbered markers follow input [x,y] order. Depth validity does not verify object identity.",
    }
    extra = payload if ctx.raw_outputs else round_locate_payload(payload)
    return ToolOutput(
        extra=extra,
        images=[ImageAttachment(data, name="locate_overlay")],
    )
