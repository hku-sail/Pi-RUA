"""Isaac Camera 1.3.6 / Replicator 1.12.27 render calibration boundary.

Read CameraParams only during the existing calibrated image capture, on the native
owner thread. Ordinary tiled RGB observation never attaches parameter readers.
Camera.initialize's aperture K is not the rendered projection.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pi_rua.embodied.perception.calibration import PIXEL_COORDINATES_INTEGER_CENTERS
from pi_rua.envs.adapters._shared.camera import (
    intrinsic_from_replicator_projection,
    replicator_projection_metadata,
)

ANNOTATOR = "CameraParams"
PIXEL_COORDINATES = PIXEL_COORDINATES_INTEGER_CENTERS


class ProjectionUnavailable(ValueError):
    """The render data cannot calibrate the requested image grid."""


def projection_intrinsic(params: dict[str, Any], image_size: tuple[int, int]) -> np.ndarray:
    """Convert a USD row-vector perspective matrix to integer-pixel-center K."""
    try:
        return intrinsic_from_replicator_projection(params, image_size)
    except ValueError as exc:
        raise ProjectionUnavailable(str(exc)) from exc


def projection_metadata(params: dict[str, Any], product: Any, *, tiled: bool = False) -> dict[str, Any]:
    return replicator_projection_metadata(params, product, tiled=tiled)


def geometry_projection(camera: Any, annotator: Any, image_size: tuple[int, int]) -> tuple[np.ndarray, dict[str, Any]]:
    """Read the annotator attached for this capture, never the SDK aperture K."""
    params = annotator.get_data()
    resolution = tuple(params.get("renderProductResolution", ()))
    if resolution != tuple(reversed(image_size)):
        raise ProjectionUnavailable("Geometry projection and RGB dimensions differ")
    intrinsic = projection_intrinsic(params, image_size)
    return intrinsic, projection_metadata(params, camera.get_render_product_path())


def attach_geometry_projection(camera: Any) -> Any:
    # Read metadata after rendering, outside Camera's acquisition callback
    # and its synchronous render-graph evaluation.
    return _new_annotator(camera.get_render_product_path())


def _new_annotator(product: Any) -> Any:
    import omni.replicator.core as rep  # type: ignore[import-not-found]

    annotator = rep.annotators.get(ANNOTATOR)
    try:
        annotator.attach(product)
    except BaseException:
        annotator.detach()
        raise
    return annotator
