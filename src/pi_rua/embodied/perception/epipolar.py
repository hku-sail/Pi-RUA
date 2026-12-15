"""Draw the two-view correspondence constraint from a validated snapshot calibration."""

import numpy as np
from PIL import ImageDraw

from .geometry import _pixels_xy
from .overlay import LabelBox, place_label_non_overlapping
from .triangulation import pinhole_calibration, triangulate


def _visible_ray_segment(origin, direction, intrinsic, shape_hw):
    """Project the forward anchor ray after clipping it to the target camera frustum.

    The bounded parameter s in [0,1] represents distance s/(1-s) on the
    ray. In homogeneous camera coordinates its endpoints are the anchor
    camera centre and its ray direction at infinity. Every frustum test is
    therefore linear in s, including when the epipole lies inside the image.

    Returns endpoints in model-facing ``[x, y]`` pixel order.
    """
    last_row, last_col = shape_hw[0] - 1, shape_hw[1] - 1
    start, end = intrinsic @ origin, intrinsic @ direction

    def margins(pixel):
        u, v, z = pixel
        return (z - 1e-10, u, last_col * z - u, v, last_row * z - v)

    lo, hi = 0.0, 1.0
    for left, right in zip(margins(start), margins(end), strict=True):
        if left < 0 and right < 0:
            return None
        if left < 0:
            lo = max(lo, left / (left - right))
        elif right < 0:
            hi = min(hi, left / (left - right))
    if lo >= hi:
        return None
    endpoints = []
    for s in (lo, hi):
        u, v, z = (1 - s) * start + s * end
        endpoints.append([int(np.clip(round(u / z), 0, last_col)),
                          int(np.clip(round(v / z), 0, last_row))])
    return endpoints if endpoints[0] != endpoints[1] else None


def anchor_segment(anchor, target, pixel):
    """Visible portion in the second image of the forward ray through one anchor [x, y] pixel."""
    height, width = int(anchor.rgb.shape[0]), int(anchor.rgb.shape[1])
    x, y = _pixels_xy([pixel], width=width, height=height)[0]
    anchor_k, anchor_pose = pinhole_calibration(anchor)
    target_k, target_pose = pinhole_calibration(target)
    ray = anchor_pose[:3, :3] @ np.linalg.solve(anchor_k, [float(x), float(y), 1.0])
    world_to_target = target_pose[:3, :3].T
    origin = world_to_target @ (anchor_pose[:3, 3] - target_pose[:3, 3])
    direction = world_to_target @ ray
    return _visible_ray_segment(origin, direction, target_k, target.rgb.shape[:2])


_MIN_TICK_IMAGE_DIM = 120
_MIN_TICK_SEGMENT_LEN_PX = 20.0


def supports_sample_ticks(shape_hw, segment) -> bool:
    """Whether the target image and visible epipolar segment are large enough for numbered ticks."""
    if not segment or len(segment) != 2:
        return False
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if min(h, w) < _MIN_TICK_IMAGE_DIM:
        return False
    (x0, y0), (x1, y1) = segment
    return float(np.hypot(x1 - x0, y1 - y0)) >= _MIN_TICK_SEGMENT_LEN_PX


def sample_segment(segment, *, max_samples: int = 9, spacing_px: float = 32.0):
    """Return evenly spaced integer [x, y] anchors along a visible epipolar segment."""
    if not segment or len(segment) != 2 or int(max_samples) < 1:
        return []
    (x0, y0), (x1, y1) = segment
    length = float(np.hypot(x1 - x0, y1 - y0))
    if length < 1.0 or int(max_samples) == 1:
        mid_x = int(round((x0 + x1) / 2.0))
        mid_y = int(round((y0 + y1) / 2.0))
        return [{"id": 1, "pixel": [mid_x, mid_y]}]
    step = max(float(spacing_px), 1.0)
    count = max(2, min(int(max_samples), int(round(length / step)) + 1))
    samples = []
    for i in range(count):
        t = i / (count - 1)
        px = [int(round(x0 + t * (x1 - x0))), int(round(y0 + t * (y1 - y0)))]
        if not samples or samples[-1]["pixel"] != px:
            samples.append({"id": len(samples) + 1, "pixel": px})
    return samples


def annotate_sample_points(anchor, target, anchor_pixel, samples):
    """Attach calibrated 3D point_xyz to each geometrically valid epipolar sample."""
    annotated = []
    for item in samples:
        entry = dict(item)
        try:
            geom = triangulate([anchor, target], [anchor_pixel, item["pixel"]])
        except ValueError:
            geom = None
        if isinstance(geom, dict) and geom.get("valid") and geom.get("point_xyz") is not None:
            entry["point_xyz"] = geom["point_xyz"]
        annotated.append(entry)
    return annotated


def correspondence_guide(frames, observations, geometry):
    """Use view one's selected ray to constrain a fresh selection in view two."""
    if len(frames) != 2 or "inconsistent_reprojection" not in geometry.get("reasons", ()):
        return None
    segment = anchor_segment(frames[0], frames[1], observations[0]["pixel"])
    if segment is None:
        return None
    samples = (
        annotate_sample_points(frames[0], frames[1], observations[0]["pixel"], sample_segment(segment))
        if supports_sample_ticks(frames[1].rgb.shape[:2], segment)
        else []
    )
    has_xyz = any("point_xyz" in s for s in samples)
    hint = (
        (
            "Cyan line (with numbered anchors matching samples; valid samples include calibrated 3D point_xyz) "
            "in the second image corresponds to the first red marker. "
            "Identify the same visible landmark along the line, check depth plausibility via samples[].point_xyz, "
            "and interpolate its [x, y] for triangulate if sub-tick precision is needed. "
            "If occluded or the anchor is wrong, change view or anchor."
            if has_xyz
            else "Cyan line (with numbered anchors matching samples) in the second image corresponds to the first red marker. "
                 "Identify the same visible landmark along the line and interpolate its [x, y] from nearby samples. "
                 "If occluded or the anchor is wrong, change view or anchor."
        )
        if samples
        else "Cyan line in the second image corresponds to the first red marker. "
             "Identify the same visible landmark along the line. If occluded or the anchor is wrong, change view or anchor."
    )
    return {
        "anchor_camera": observations[0]["camera"],
        "target_camera": observations[1]["camera"],
        "segment_xy": segment,
        **({"samples": samples} if samples else {}),
        "hint": hint,
    }


def place_tick_labels(samples, segment, image_size_wh, *, draw=None):
    """Compute collision-free, in-bounds (lx, ly, label, bbox) placements for epipolar ticks.

    Prefers +7*n normal offset, flips to -7*n on collision/edge clipping, and shifts
    tangentially when ticks are closely packed.
    """
    w, h = int(image_size_wh[0]), int(image_size_wh[1])
    if not samples or not segment or len(segment) != 2:
        return []
    (x0, y0), (x1, y1) = segment
    dx, dy = float(x1 - x0), float(y1 - y0)
    norm = float(np.hypot(dx, dy))
    if norm < 1e-6:
        return []
    tx, ty = dx / norm, dy / norm
    nx, ny = -dy / norm, dx / norm

    candidate_nt: list[tuple[float, float]] = [
        (7.0, 0.0),
        (-7.0, 0.0),
        (14.0, 0.0),
        (-14.0, 0.0),
        (21.0, 0.0),
        (-21.0, 0.0),
    ]
    for tang in (8.0, -8.0, 16.0, -16.0, 24.0, -24.0, 32.0, -32.0):
        for norm_d in (7.0, -7.0, 14.0, -14.0, 21.0, -21.0):
            candidate_nt.append((norm_d, tang))
    candidate_xy = [(norm_d * nx + tang * tx, norm_d * ny + tang * ty) for norm_d, tang in candidate_nt]

    occupied: list[LabelBox] = []
    placements: list[tuple[int, int, str, tuple[int, int, int, int]]] = []
    for item in samples:
        x, y = item["pixel"]
        label = str(item["id"])
        if draw is not None:
            bx0, by0, bx1, by1 = draw.textbbox((0, 0), label, stroke_width=1)
            tw = max(8, int(bx1 - bx0))
            th = max(10, int(by1 - by0))
        else:
            tw = max(8, 7 * len(label) + 2)
            th = 12
        box = place_label_non_overlapping(
            (float(x), float(y)),
            (tw, th),
            (w, h),
            occupied,
            margin=2,
            candidate_offsets=candidate_xy,
            center_on_offset=True,
            pad=2,
        )
        placements.append((box.x0, box.y0, label, (box.x0, box.y0, box.x1, box.y1)))
    return placements


def draw_guide(image, guide):
    segment = guide["segment_xy"]
    endpoints = [(x, y) for x, y in segment]
    draw = ImageDraw.Draw(image)
    draw.line(endpoints, fill=(0, 255, 255), width=1)
    samples = guide.get("samples") or []
    w, h = image.size
    if not samples or not supports_sample_ticks((h, w), segment):
        return
    (x0, y0), (x1, y1) = segment
    dx, dy = float(x1 - x0), float(y1 - y0)
    norm = float(np.hypot(dx, dy))
    if norm < 1e-6:
        return
    # Unit normal pointing away from the epipolar line for tick marks.
    nx, ny = -dy / norm, dx / norm
    for item in samples:
        x, y = item["pixel"]
        # Compact 2px perpendicular tick intersecting the line.
        t0 = (int(round(x - 2 * nx)), int(round(y - 2 * ny)))
        t1 = (int(round(x + 2 * nx)), int(round(y + 2 * ny)))
        draw.line([t0, t1], fill=(0, 255, 255), width=1)
    for lx, ly, label, _ in place_tick_labels(samples, segment, (w, h), draw=draw):
        draw.text((lx, ly), label, fill=(0, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0))
