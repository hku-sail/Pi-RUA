"""SAM inference and calibrated geometry over immutable remote snapshots."""

from __future__ import annotations

import math
from io import BytesIO
from typing import Any

from PIL import Image, ImageDraw

from pi_rua.core.contracts import RequestRejected
from pi_rua.embodied.perception.methods import execute_locate
from pi_rua.embodied.perception.snapshots import (
    frame_and_image as _snapshot_frame_and_image,
)
from pi_rua.embodied.perception.snapshots import (
    manifest_camera_size_wh,
)
from pi_rua.embodied.perception.snapshots import (
    resolve_snapshot_token as _resolve_snapshot_token,
)
from pi_rua.embodied.presentation import round_locate_payload
from pi_rua.runtime.tools.presentation import round_compact
from pi_rua.runtime.tools.toolkit import ImageAttachment, ToolOutput


def snapshot_images(client, manifest, cameras=None, *, mirror):
    available = manifest["cameras"]
    selected = list(available) if cameras is None else cameras
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(available):
        raise RequestRejected("Requested cameras must be distinct and available in the recorded snapshot")
    return [ImageAttachment(mirror.store.read_bytes(mirror.mirror_ref(available[name]["rgb"])["artifact_id"]),
                            mime_type="image/png", name=name) for name in selected]


def snapshot_metadata(manifest, cameras, *, mirror, raw: bool = False):
    """Project only the attached image grids; never substitute live calibration.

    When raw=True (Harness v2 dual-plane path), retain full float64 K/T and raw
    captured_at in ToolOutput.extra so offline events remain lossless; quantization
    is applied strictly by ModelPayloadProjector on the model-facing wire.
    """
    return {
        "snapshot_id": manifest["snapshot_id"],
        "image_state_version": manifest["state_version"],
        "captured_at": manifest["captured_at"] if raw else round_compact(manifest["captured_at"], 0),
        "camera_calibration": {name: {
            # Wire boundary: emit explicit [width, height] (internal manifest stores [H, W]).
            "image_size_wh": list(manifest_camera_size_wh(manifest["cameras"][name])),
            "intrinsic_K": (
                manifest["cameras"][name].get("intrinsic_K")
                if raw
                else round_compact(manifest["cameras"][name].get("intrinsic_K"), 1)
            ),
            "T_world_from_optical": (
                manifest["cameras"][name].get("T_world_from_optical")
                if raw
                else round_compact(manifest["cameras"][name].get("T_world_from_optical"), 4)
            ),
            "image_path": str(mirror.local_path(manifest["cameras"][name]["rgb"])),
            **({"calibration": {key: value for key, value in manifest["cameras"][name]["calibration"].items()
                                if key in ("status", "source", "reason", "pixel_coordinates")
                                or (manifest["state"].get("kind") == "devices" and key in (
                                    "rgb_timestamp_unix", "depth_timestamp_unix", "received_at_unix",
                                    "synchronized", "calibration_id", "max_pair_skew_s", "distortion_model"))}}
               if manifest["cameras"][name].get("calibration") else {}),
        } for name in cameras},
    }


def load_frame(client, manifest, camera, *, mirror, load_depth=True):
    return _frame_and_image(client, manifest, camera, mirror=mirror, load_depth=load_depth)[0]


def _frame_and_image(client, manifest, camera, *, mirror, load_depth=True):
    return _snapshot_frame_and_image(manifest, camera, mirror=mirror, load_depth=load_depth)


def locate(
    episode,
    *,
    perception,
    method,
    snapshot_id=None,
    camera=None,
    prompt=None,
    point=None,
    points=None,
    observations=None,
    min_score=0.2,
    correspondences=None,
    fit_table=False,
    target_camera=None,
    target_snapshot_id=None,
    points_xyz=None,
    cameras=None,
    raw_outputs: bool = False,
    epipolar_guidance: bool = False,
):
    """Localization cannot change the frozen scene or advance simulator state."""
    return execute_locate(
        episode,
        perception=perception,
        method=method,
        snapshot_id=snapshot_id,
        raw_outputs=raw_outputs,
        epipolar_guidance=epipolar_guidance,
        camera=camera,
        prompt=prompt,
        point=point,
        points=points,
        observations=observations,
        min_score=min_score,
        correspondences=correspondences,
        fit_table=fit_table,
        target_camera=target_camera,
        target_snapshot_id=target_snapshot_id,
        points_xyz=points_xyz,
        cameras=cameras,
    )


MAX_CROP_ZOOM_BATCH = 4


def _parse_crop_box_xyxy(box_xyxy, *, width: int, height: int) -> tuple[int, int, int, int]:
    if not isinstance(box_xyxy, (list, tuple)) or len(box_xyxy) != 4:
        raise RequestRejected("box_xyxy must be [x_min, y_min, x_max, y_max]")
    try:
        vals = []
        for v in box_xyxy:
            if isinstance(v, bool):
                raise TypeError("boolean coordinate")
            num = float(v)
            if not math.isfinite(num):
                raise ValueError("non-finite coordinate")
            vals.append(int(round(num)))
        x_min, y_min, x_max, y_max = vals
    except (TypeError, ValueError, OverflowError) as exc:
        raise RequestRejected("box_xyxy entries must be finite numeric pixel coordinates") from exc
    if not (0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height):
        raise RequestRejected(f"box_xyxy {[x_min, y_min, x_max, y_max]} must lie within [0..{width}, 0..{height}]")
    if (x_max - x_min) < 8 or (y_max - y_min) < 8:
        raise RequestRejected("Crop region must be at least 8x8 pixels")
    return x_min, y_min, x_max, y_max


def _render_crop_png(
    rgb,
    box: tuple[int, int, int, int],
    *,
    draw_grid: bool,
    target_size: int,
) -> tuple[bytes, int, int, float, float]:
    x_min, y_min, x_max, y_max = box
    crop_w, crop_h = x_max - x_min, y_max - y_min
    scale = float(target_size) / float(max(crop_w, crop_h))
    out_w = max(8, int(round(crop_w * scale)))
    out_h = max(8, int(round(crop_h * scale)))
    src = Image.fromarray(rgb)
    zoomed = src.crop((x_min, y_min, x_max, y_max)).resize((out_w, out_h), Image.Resampling.BICUBIC)

    if draw_grid:
        draw = ImageDraw.Draw(zoomed)
        span = max(crop_w, crop_h)
        step = 4 if span <= 20 else (10 if span <= 60 else (20 if span <= 140 else 40))
        sx = out_w / crop_w
        sy = out_h / crop_h
        for x_orig in range(((x_min + step - 1) // step) * step, x_max, step):
            x = int(round((x_orig - x_min) * sx))
            draw.line([(x, 0), (x, out_h - 1)], fill=(255, 230, 0), width=1)
            label = f"x={x_orig}"
            lx = min(max(2, x + 2), max(2, out_w - len(label) * 6 - 4))
            draw.text((lx, 2), label, fill=(255, 230, 0), stroke_width=1, stroke_fill=(0, 0, 0))
        for y_orig in range(((y_min + step - 1) // step) * step, y_max, step):
            y = int(round((y_orig - y_min) * sy))
            draw.line([(0, y), (out_w - 1, y)], fill=(255, 230, 0), width=1)
            ly = max(14, min(y + 2 if y < 14 else y - 11, max(14, out_h - 12)))
            draw.text((2, ly), f"y={y_orig}", fill=(255, 230, 0), stroke_width=1, stroke_fill=(0, 0, 0))

    buffer = BytesIO()
    zoomed.save(buffer, format="PNG")
    return buffer.getvalue(), out_h, out_w, out_w / crop_w, out_h / crop_h


def crop_zoom(
    episode,
    *,
    snapshot_id,
    camera=None,
    box_xyxy=None,
    boxes=None,
    draw_grid=False,
    target_size=320,
    raw_outputs: bool = False,
):
    """Crop and magnify one or up to 4 ROIs from an immutable snapshot without advancing physics."""
    if (box_xyxy is None) == (boxes is None):
        raise RequestRejected("Specify exactly one of box_xyxy (single ROI) or boxes (1..4 ROIs)")

    requested_snapshot_id = snapshot_id
    snapshot_id = _resolve_snapshot_token(episode, snapshot_id)
    alias_meta = (
        {"requested_snapshot_id": requested_snapshot_id}
        if requested_snapshot_id != snapshot_id
        else {}
    )
    cameras = {item.name: item for item in episode.description.environment.cameras}

    # Validate cameras and batch structure BEFORE fetching the remote snapshot.
    raw_batch_items: list[tuple[str, Any, bool]] = []
    single_camera: str | None = None
    if box_xyxy is not None:
        if not isinstance(camera, str) or not camera or camera not in cameras:
            raise RequestRejected("Select an available camera for crop_zoom")
        single_camera = camera
    else:
        if not isinstance(boxes, (list, tuple)) or not (1 <= len(boxes) <= MAX_CROP_ZOOM_BATCH):
            raise RequestRejected(f"boxes must contain between 1 and {MAX_CROP_ZOOM_BATCH} crop specifications")
        for entry in boxes:
            if isinstance(entry, dict):
                item_cam = entry.get("camera") if entry.get("camera") is not None else camera
                item_box = entry.get("box_xyxy")
                item_grid = bool(draw_grid if entry.get("draw_grid") is None else entry.get("draw_grid"))
            elif isinstance(entry, (list, tuple)):
                item_cam = camera
                item_box = entry
                item_grid = bool(draw_grid)
            else:
                raise RequestRejected("Each boxes entry must be {box_xyxy, camera?, draw_grid?} or [x_min,y_min,x_max,y_max]")
            if not item_cam or item_cam not in cameras:
                raise RequestRejected("Select an available camera for each crop_zoom box")
            raw_batch_items.append((item_cam, item_box, item_grid))

    manifest = episode.env.snapshot(snapshot_id)
    frames_by_camera: dict[str, Any] = {}

    def _get_frame(cam_name: str):
        frame = frames_by_camera.get(cam_name)
        if frame is None:
            frame, _ = _frame_and_image(
                episode.env, manifest, cam_name, mirror=episode.artifact_mirror, load_depth=False
            )
            frames_by_camera[cam_name] = frame
        return frame

    if box_xyxy is not None and single_camera is not None:
        frame = _get_frame(single_camera)
        height, width = frame.rgb.shape[:2]
        x_min, y_min, x_max, y_max = _parse_crop_box_xyxy(box_xyxy, width=width, height=height)
        data, out_h, out_w, sx, sy = _render_crop_png(
            frame.rgb,
            (x_min, y_min, x_max, y_max),
            draw_grid=bool(draw_grid),
            target_size=target_size,
        )
        ref = episode.artifacts.put_bytes(data, "image/png")
        cam_label = f"crop_zoom_{single_camera}"
        payload = {
            "snapshot_id": snapshot_id,
            **alias_meta,
            "state_version": manifest["state_version"],
            "camera": single_camera,
            "coordinate_order": "xyxy",
            "source_image_size_wh": [width, height],
            "crop_box_xyxy": [x_min, y_min, x_max, y_max],
            "zoomed_image_size_wh": [out_w, out_h],
            "scale_xy": [sx, sy] if raw_outputs else [round(sx, 3), round(sy, 3)],
            "draw_grid": bool(draw_grid),
            "artifact": {"artifact_id": ref["artifact_id"]},
            "image_cameras": [cam_label],
            "message": "Zoomed ROI for visual inspection. If calling locate(), continue supplying full-image [x, y] coordinates.",
        }
        extra = payload if raw_outputs else round_locate_payload(payload)
        return ToolOutput(
            extra=extra,
            images=[ImageAttachment(data, name=cam_label)],
        )

    # Validate every crop item upfront before rendering or writing any artifact.
    validated_specs: list[tuple[str, tuple[int, int, int, int], bool, int, int]] = []
    for item_cam, item_box, item_grid in raw_batch_items:
        frame = _get_frame(item_cam)
        height, width = frame.rgb.shape[:2]
        parsed_box = _parse_crop_box_xyxy(item_box, width=width, height=height)
        validated_specs.append((item_cam, parsed_box, item_grid, height, width))

    crops_meta: list[dict[str, Any]] = []
    images: list[ImageAttachment] = []
    image_cameras: list[str] = []
    for idx, (item_cam, parsed_box, item_grid, height, width) in enumerate(validated_specs, start=1):
        frame = frames_by_camera[item_cam]
        data, out_h, out_w, sx, sy = _render_crop_png(
            frame.rgb,
            parsed_box,
            draw_grid=item_grid,
            target_size=target_size,
        )
        ref = episode.artifacts.put_bytes(data, "image/png")
        cam_label = f"crop_zoom_{idx}_{item_cam}"
        image_cameras.append(cam_label)
        images.append(ImageAttachment(data, name=cam_label))
        crops_meta.append({
            "index": idx,
            "camera": item_cam,
            "source_image_size_wh": [width, height],
            "crop_box_xyxy": list(parsed_box),
            "zoomed_image_size_wh": [out_w, out_h],
            "scale_xy": [sx, sy] if raw_outputs else [round(sx, 3), round(sy, 3)],
            "draw_grid": item_grid,
            "artifact": {"artifact_id": ref["artifact_id"]},
            "image_camera": cam_label,
        })

    payload = {
        "snapshot_id": snapshot_id,
        **alias_meta,
        "state_version": manifest["state_version"],
        "coordinate_order": "xyxy",
        "crops": crops_meta,
        "image_cameras": image_cameras,
        "message": "Zoomed ROIs for visual inspection. If calling locate(), continue supplying full-image [x, y] coordinates.",
    }
    extra = payload if raw_outputs else round_locate_payload(payload)
    return ToolOutput(
        extra=extra,
        images=images,
    )
