"""Modular Layer-2 locate method registry binding LocateMethodMeta to schemas & handlers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.spec import LOCATE_METHOD_META, LocateMethod
from pi_rua.core.tool_contracts import pydantic_model_to_input_schema
from pi_rua.embodied.perception.methods.common import (
    LocateCallContext,
    LocateMethodHandler,
    LocateSchemaContext,
)
from pi_rua.embodied.perception.methods.epipolar import (
    _epipolar_descriptions,
    _execute_epipolar,
)
from pi_rua.embodied.perception.methods.pixels import (
    _execute_pixels,
    _pixels_descriptions,
)
from pi_rua.embodied.perception.methods.project import (
    _execute_project,
    _project_descriptions,
)
from pi_rua.embodied.perception.methods.schemas import (
    METHOD_ARG_MODELS,
    LocateRequest,
    build_locate_adapter,
    build_locate_flat_model,
    infer_triangulate_snapshot_id,
)
from pi_rua.embodied.perception.methods.segment import (
    _execute_segment,
    _segment_descriptions,
)
from pi_rua.embodied.perception.methods.triangulate import (
    _execute_triangulate,
    _triangulate_descriptions,
)
from pi_rua.embodied.perception.snapshots import (
    SnapshotViewResolver,
    format_camera_sizes_wh_clause,
)
from pi_rua.runtime.tools.toolkit import ToolOutput, ToolSpec

_CANONICAL_METHOD_ORDER: tuple[LocateMethod, ...] = (
    "segment",
    "pixels",
    "triangulate",
    "epipolar",
    "project",
)

LOCATE_METHOD_REGISTRY: Mapping[LocateMethod, LocateMethodHandler] = MappingProxyType({
    "segment": LocateMethodHandler(
        meta=LOCATE_METHOD_META["segment"],
        build_descriptions=_segment_descriptions,
        execute=_execute_segment,
    ),
    "pixels": LocateMethodHandler(
        meta=LOCATE_METHOD_META["pixels"],
        build_descriptions=_pixels_descriptions,
        execute=_execute_pixels,
    ),
    "triangulate": LocateMethodHandler(
        meta=LOCATE_METHOD_META["triangulate"],
        build_descriptions=_triangulate_descriptions,
        execute=_execute_triangulate,
    ),
    "epipolar": LocateMethodHandler(
        meta=LOCATE_METHOD_META["epipolar"],
        build_descriptions=_epipolar_descriptions,
        execute=_execute_epipolar,
    ),
    "project": LocateMethodHandler(
        meta=LOCATE_METHOD_META["project"],
        build_descriptions=_project_descriptions,
        execute=_execute_project,
    ),
})


def resolve_enabled_locate_methods(
    *,
    segmentation_enabled: bool,
    depth_cameras: Sequence[str],
    calibrated_cameras: Sequence[str],
    scene_geometry: bool = False,
    allowed_locate_methods: Sequence[str] | None = None,
) -> list[LocateMethod]:
    """Determine enabled locate methods from capabilities and optional explicit allowlist."""
    if allowed_locate_methods is None:
        methods: list[LocateMethod] = []
        if segmentation_enabled:
            methods.append("segment")
        if depth_cameras:
            methods.append("pixels")
        if len(calibrated_cameras) >= 2 and (not depth_cameras or scene_geometry):
            methods.append("triangulate")
        return methods

    requested = set(allowed_locate_methods)
    candidates: list[LocateMethod] = []
    for name in _CANONICAL_METHOD_ORDER:
        if name not in requested:
            continue
        meta = LOCATE_METHOD_META[name]
        if meta.requires_sam3 and not segmentation_enabled:
            continue
        if meta.requires_depth and len(depth_cameras) < meta.min_calibrated_cameras:
            continue
        if meta.requires_calibration and len(calibrated_cameras) < meta.min_calibrated_cameras:
            continue
        candidates.append(name)

    enabled = set(candidates)
    while True:
        filtered: list[LocateMethod] = [
            m for m in candidates if all(dep in enabled for dep in LOCATE_METHOD_META[m].requires_methods)
        ]
        if len(filtered) == len(candidates):
            return filtered
        candidates = filtered
        enabled = set(candidates)


def build_locate_tool_spec(
    cameras: Sequence[str],
    *,
    segmentation_enabled: bool = True,
    depth_cameras: Sequence[str] = (),
    calibrated_cameras: Sequence[str] = (),
    scene_geometry: bool = False,
    allowed_locate_methods: Sequence[str] | None = None,
    camera_image_sizes_hw: Mapping[str, tuple[int, int]] | None = None,
) -> ToolSpec | None:
    """Build the locate ToolSpec dynamically from LOCATE_METHOD_META & LOCATE_METHOD_REGISTRY."""
    methods = resolve_enabled_locate_methods(
        segmentation_enabled=segmentation_enabled,
        depth_cameras=depth_cameras,
        calibrated_cameras=calibrated_cameras,
        scene_geometry=scene_geometry,
        allowed_locate_methods=allowed_locate_methods,
    )
    if not methods:
        return None

    ctx = LocateSchemaContext(
        cameras=tuple(cameras),
        depth_cameras=tuple(depth_cameras),
        calibrated_cameras=tuple(calibrated_cameras),
        scene_geometry=bool(scene_geometry),
        enabled_methods=frozenset(methods),
    )
    locate_model = build_locate_flat_model(
        methods,
        cameras=cameras,
        calibrated_cameras=calibrated_cameras,
        scene_geometry=bool(scene_geometry),
    )

    descriptions: list[str] = []
    # Keep pixels description first when depth-based localization is active.
    desc_order: list[LocateMethod] = (
        ["pixels", *[m for m in methods if m != "pixels"]]
        if "pixels" in methods
        else list(methods)
    )
    for m in desc_order:
        descriptions.extend(LOCATE_METHOD_REGISTRY[m].build_descriptions(ctx))

    coord_clause = (
        "All 2D image coordinates use absolute pixels [x, y] "
        "(x=column 0..width-1 rightward, y=row 0..height-1 downward; "
        "check image_sizes_wh [width, height])."
        + format_camera_sizes_wh_clause(camera_image_sizes_hw, cameras)
    )
    description = (
        f"{coord_clause} "
        + " ".join(descriptions)
        + " Geometry does not establish object identity or a safe grasp point."
        if depth_cameras
        else f"Locate a feature in immutable captured snapshots. {coord_clause} "
        + " ".join(descriptions)
        + " Geometry does not establish a safe grasp point."
    )
    return ToolSpec(
        "locate",
        description,
        pydantic_model_to_input_schema(locate_model),
        readonly=True,
        args_model=locate_model,
    )


def execute_locate(
    episode: Any,
    *,
    perception: Any,
    method: str,
    snapshot_id: str | None = None,
    raw_outputs: bool = False,
    epipolar_guidance: bool = False,
    **arguments: Any,
) -> ToolOutput:
    """Validate cross-cutting locate invariants and dispatch via LOCATE_METHOD_REGISTRY."""
    extended = episode.description.environment.metadata.get("scene_geometry", False)
    correspondences = arguments.get("correspondences")
    fit_table = bool(arguments.get("fit_table", False))
    if (correspondences is not None or fit_table) and not extended:
        raise RequestRejected("Batch scene geometry is not declared")
    if method != "triangulate" and (correspondences is not None or fit_table):
        raise RequestRejected("Batch correspondences and plane fitting require triangulate")
    if method != "epipolar" and (
        arguments.get("target_camera") is not None or arguments.get("target_snapshot_id") is not None
    ):
        raise RequestRejected("target_camera and target_snapshot_id are only used by epipolar preview")
    if method != "triangulate" and arguments.get("observations") is not None:
        raise RequestRejected("observations is only supported by triangulate")
    if method != "project" and (
        arguments.get("points_xyz") is not None or arguments.get("cameras") is not None
    ):
        raise RequestRejected("points_xyz and cameras are only used by project")

    handler = LOCATE_METHOD_REGISTRY.get(method)  # type: ignore[arg-type]
    if handler is None:
        raise RequestRejected(
            "method must be one of: " + ", ".join(_CANONICAL_METHOD_ORDER)
        )

    if snapshot_id is None:
        if method == "triangulate":
            snapshot_id = infer_triangulate_snapshot_id(
                arguments.get("observations"),
                correspondences,
            )
        if snapshot_id is None:
            raise RequestRejected(
                "snapshot_id is required (may be omitted for method='triangulate' only when "
                "every observation specifies snapshot_id)"
            )

    resolver = SnapshotViewResolver(episode)
    full_sid = resolver.resolve_id(snapshot_id)
    cameras = {item.name: item for item in episode.description.environment.cameras}
    ctx = LocateCallContext(
        episode=episode,
        perception=perception,
        snapshot_id=full_sid,
        requested_snapshot_id=snapshot_id,
        cameras=cameras,
        resolver=resolver,
        raw_outputs=raw_outputs,
        epipolar_guidance=epipolar_guidance,
        arguments=arguments,
    )
    return handler.execute(ctx)


__all__ = [
    "LOCATE_METHOD_REGISTRY",
    "LocateCallContext",
    "LocateMethodHandler",
    "LocateRequest",
    "LocateSchemaContext",
    "METHOD_ARG_MODELS",
    "build_locate_adapter",
    "build_locate_flat_model",
    "build_locate_tool_spec",
    "execute_locate",
    "resolve_enabled_locate_methods",
]
