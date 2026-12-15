"""Shared non-overlapping label placement and PNG encoding for perception overlays."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO

from PIL import Image


@dataclass(frozen=True, slots=True)
class LabelBox:
    """Axis-aligned pixel bounding box ``[x0, y0, x1, y1]`` in image coordinates."""

    x0: int
    y0: int
    x1: int
    y1: int


def boxes_overlap(a: LabelBox, b: LabelBox, *, pad: int = 2) -> bool:
    """Return True if two label boxes overlap when separated by less than ``pad`` pixels."""
    return not (
        a.x1 + pad <= b.x0
        or b.x1 + pad <= a.x0
        or a.y1 + pad <= b.y0
        or b.y1 + pad <= a.y0
    )


def overlap_area(a: LabelBox, b: LabelBox, *, pad: int = 0) -> int:
    """Return pixel overlap area between two boxes (optionally inflated by ``pad``)."""
    half = pad / 2.0
    dx = min(a.x1 + half, b.x1 + half) - max(a.x0 - half, b.x0 - half)
    dy = min(a.y1 + half, b.y1 + half) - max(a.y0 - half, b.y0 - half)
    if dx <= 0 or dy <= 0:
        return 0
    return int(round(dx * dy))


def place_label_non_overlapping(
    anchor_xy: tuple[float, float],
    text_wh: tuple[int, int],
    image_wh: tuple[int, int],
    occupied: list[LabelBox],
    *,
    margin: int = 4,
    candidate_offsets: Sequence[tuple[float, float]] | None = None,
    center_on_offset: bool = False,
    pad: int = 2,
) -> LabelBox:
    """Place a text box near ``anchor_xy`` without colliding with ``occupied`` boxes.

    Evaluates ``candidate_offsets`` in order, preferring an unclamped non-overlapping
    placement, then any clamped non-overlapping placement, and finally the placement
    minimizing total overlap area. Appends the chosen ``LabelBox`` to ``occupied``.
    """
    ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
    tw, th = int(text_wh[0]), int(text_wh[1])
    w, h = int(image_wh[0]), int(image_wh[1])
    max_x = max(margin, w - tw - margin)
    max_y = max(margin, h - th - margin)

    offsets: Sequence[tuple[float, float]] = (
        candidate_offsets
        if candidate_offsets is not None
        else (
            (8.0, float(-th - 2)),
            (8.0, 6.0),
            (float(-tw - 8), float(-th - 2)),
            (float(-tw - 8), 6.0),
            (14.0, float(-(th // 2))),
            (float(-tw - 14), float(-(th // 2))),
        )
    )

    evaluated: list[tuple[bool, int, LabelBox]] = []
    chosen: LabelBox | None = None
    for ox, oy in offsets:
        if center_on_offset:
            raw_x = int(round(ax + ox - tw / 2.0))
            raw_y = int(round(ay + oy - th / 2.0))
        else:
            raw_x = int(round(ax + ox))
            raw_y = int(round(ay + oy))
        lx = max(margin, min(max_x, raw_x))
        ly = max(margin, min(max_y, raw_y))
        box = LabelBox(lx, ly, lx + tw, ly + th)
        collides = any(boxes_overlap(box, prev, pad=pad) for prev in occupied)
        natural = lx == raw_x and ly == raw_y
        if natural and not collides:
            chosen = box
            break
        area = sum(overlap_area(box, prev, pad=pad) for prev in occupied) if collides else 0
        evaluated.append((not collides, -area, box))

    if chosen is None:
        non_colliding = [entry for entry in evaluated if entry[0]]
        if non_colliding:
            chosen = non_colliding[0][2]
        elif evaluated:
            chosen = max(evaluated, key=lambda entry: entry[1])[2]
        else:
            lx = max(margin, min(max_x, int(round(ax))))
            ly = max(margin, min(max_y, int(round(ay))))
            chosen = LabelBox(lx, ly, lx + tw, ly + th)

    occupied.append(chosen)
    return chosen


def encode_png_bytes(image: Image.Image) -> bytes:
    """Encode a PIL Image as PNG bytes."""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


__all__ = [
    "LabelBox",
    "boxes_overlap",
    "encode_png_bytes",
    "overlap_area",
    "place_label_non_overlapping",
]
