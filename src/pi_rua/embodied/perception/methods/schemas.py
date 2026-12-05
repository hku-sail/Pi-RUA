"""Single-source Pydantic schemas and Discriminated Union adapter for `locate` methods."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    create_model,
    field_validator,
)

from pi_rua.core.contracts import Vector3
from pi_rua.core.spec import LOCATE_METHOD_META, LocateMethod
from pi_rua.core.types import StrictNonNegInt, reject_bool_as_float

Pixel2 = tuple[StrictNonNegInt, StrictNonNegInt]
MinScoreFloat = Annotated[float, Field(ge=0.0, le=1.0), BeforeValidator(reject_bool_as_float)]


class PixelObservation(BaseModel):
    """Single calibrated camera pixel observation for multi-view triangulation."""

    model_config = ConfigDict(extra="forbid")

    camera: str
    pixel: Pixel2
    snapshot_id: str | None = Field(default=None, min_length=1)


class _BaseLocateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    snapshot_id: str = Field(
        min_length=1,
        description="Immutable snapshot ID; defaults to the latest calibrated scene snapshot.",
    )


class SegmentLocateArgs(_BaseLocateArgs):
    method: Literal["segment"]
    camera: str
    prompt: str | None = None
    point: Pixel2 | None = None
    min_score: MinScoreFloat = 0.2


class PixelsLocateArgs(_BaseLocateArgs):
    method: Literal["pixels"]
    camera: str
    points: list[Pixel2] = Field(min_length=1, max_length=4)


class TriangulateLocateArgs(_BaseLocateArgs):
    method: Literal["triangulate"]
    observations: list[PixelObservation] | None = Field(default=None, min_length=2, max_length=3)
    correspondences: (
        list[Annotated[list[PixelObservation], Field(min_length=2, max_length=3)]] | None
    ) = Field(default=None, min_length=1, max_length=64)
    fit_table: bool = False


class EpipolarLocateArgs(_BaseLocateArgs):
    method: Literal["epipolar"]
    camera: str
    point: Pixel2
    target_camera: str
    target_snapshot_id: str | None = Field(default=None, min_length=1)


class ProjectLocateArgs(_BaseLocateArgs):
    method: Literal["project"]
    points_xyz: list[Vector3] = Field(min_length=1, max_length=4)
    cameras: list[str] | None = Field(default=None, min_length=1)

    @field_validator("cameras")
    @classmethod
    def _unique_cameras(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError("cameras must contain unique items")
        return value


METHOD_ARG_MODELS: dict[str, type[_BaseLocateArgs]] = {
    "segment": SegmentLocateArgs,
    "pixels": PixelsLocateArgs,
    "triangulate": TriangulateLocateArgs,
    "epipolar": EpipolarLocateArgs,
    "project": ProjectLocateArgs,
}

LocateRequest = Annotated[
    SegmentLocateArgs
    | PixelsLocateArgs
    | TriangulateLocateArgs
    | EpipolarLocateArgs
    | ProjectLocateArgs,
    Field(discriminator="method"),
]

_METHODS_USING_CAMERA = frozenset({"segment", "pixels", "epipolar"})


def build_locate_adapter(active_methods: tuple[str, ...]) -> TypeAdapter[Any]:
    """Build a single-source Discriminated Union TypeAdapter for the active locate methods."""
    if not active_methods:
        raise ValueError("active_methods must be non-empty")
    models = tuple(METHOD_ARG_MODELS[m] for m in active_methods)
    if len(models) == 1:
        return TypeAdapter(models[0])
    union_type: Any = Union[models]  # type: ignore[valid-type]  # noqa: UP007
    discriminated: Any = Annotated[union_type, Field(discriminator="method")]
    return TypeAdapter(discriminated)


def _cam_literal(cameras: Sequence[str]) -> Any:
    if not cameras:
        return str
    return Literal[tuple(cameras)]  # type: ignore[valid-type]


def build_locate_flat_model(
    active_methods: Sequence[LocateMethod],
    *,
    cameras: Sequence[str],
    calibrated_cameras: Sequence[str],
    scene_geometry: bool = False,
) -> type[BaseModel]:
    """Construct a flat, LLM-friendly Pydantic model derived directly from ``METHOD_ARG_MODELS``.

    Exports flat JSON Schema without ``$defs`` / ``oneOf`` / ``anyOf`` while sharing
    exact field types and constraints with the typed per-method Pydantic models.
    """
    methods = tuple(active_methods)
    if not methods:
        raise ValueError("active_methods must be non-empty")

    method_type: Any = Literal[methods]  # type: ignore[valid-type]
    cam_type = _cam_literal(cameras)
    cal_cam_type = _cam_literal(calibrated_cameras)
    max_cal = max(1, len(calibrated_cameras))
    all_single_camera = all(LOCATE_METHOD_META[m].requires_single_camera for m in methods)

    obs_model = create_model(
        "DynamicLocateObs",
        __config__=ConfigDict(extra="forbid"),
        camera=(cal_cam_type, ...),
        pixel=(Pixel2, ...),
        snapshot_id=(str | None, Field(default=None, min_length=1)),
    )

    class _BaseFlatLocateModel(BaseModel):
        model_config = ConfigDict(extra="forbid")

        @field_validator("cameras", check_fields=False)
        @classmethod
        def _unique_cameras(cls, value: list[str] | None) -> list[str] | None:
            if value is not None and len(set(value)) != len(value):
                raise ValueError("cameras must contain unique items")
            return value

    fields: dict[str, Any] = {
        "method": (method_type, ...),
        "snapshot_id": (str, Field(min_length=1)),
    }
    if any(m in _METHODS_USING_CAMERA for m in methods):
        fields["camera"] = (cam_type, ...) if all_single_camera else (cam_type | None, None)

    enabled_set = frozenset(methods)
    if "segment" in enabled_set:
        fields["prompt"] = (str | None, None)
        fields["point"] = (Pixel2 | None, None)
        fields["min_score"] = (MinScoreFloat, 0.2)
    if "pixels" in enabled_set:
        fields["points"] = (list[Pixel2] | None, Field(default=None, min_length=1, max_length=4))
    if "triangulate" in enabled_set:
        fields["observations"] = (
            list[obs_model] | None,
            Field(default=None, min_length=2, max_length=3),
        )
        if scene_geometry:
            fields["correspondences"] = (
                list[Annotated[list[obs_model], Field(min_length=2, max_length=3)]] | None,
                Field(default=None, min_length=1, max_length=64),
            )
            fields["fit_table"] = (bool, False)
    if "epipolar" in enabled_set:
        fields.setdefault("point", (Pixel2 | None, None))
        fields["target_camera"] = (cal_cam_type | None, None)
        fields["target_snapshot_id"] = (str | None, Field(default=None, min_length=1))
    if "project" in enabled_set:
        fields["points_xyz"] = (
            list[Vector3] | None,
            Field(default=None, min_length=1, max_length=4),
        )
        fields["cameras"] = (
            list[cal_cam_type] | None,
            Field(
                default=None,
                min_length=1,
                max_length=max_cal,
                json_schema_extra={"uniqueItems": True},
            ),
        )

    return create_model("DynamicLocateArgs", __base__=_BaseFlatLocateModel, **fields)


def normalize_locate_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """Normalize Pydantic-validated locate arguments into plain Python lists/dicts."""
    normalized: dict[str, Any] = {}
    for k, v in arguments.items():
        if v is None:
            continue
        if k == "observations" and isinstance(v, list):
            clean_obs: list[Any] = []
            for item in v:
                if isinstance(item, BaseModel):
                    dumped = item.model_dump(exclude_none=True)
                    if isinstance(dumped.get("pixel"), tuple):
                        dumped["pixel"] = list(dumped["pixel"])
                    clean_obs.append(dumped)
                elif isinstance(item, dict):
                    entry = dict(item)
                    if isinstance(entry.get("pixel"), tuple):
                        entry["pixel"] = list(entry["pixel"])
                    clean_obs.append(entry)
                else:
                    clean_obs.append(item)
            normalized[k] = clean_obs
        elif k == "correspondences" and isinstance(v, list):
            clean_corrs: list[Any] = []
            for group in v:
                if isinstance(group, list):
                    clean_group: list[Any] = []
                    for obs in group:
                        if isinstance(obs, BaseModel):
                            dumped = obs.model_dump(exclude_none=True)
                            if isinstance(dumped.get("pixel"), tuple):
                                dumped["pixel"] = list(dumped["pixel"])
                            clean_group.append(dumped)
                        elif isinstance(obs, dict):
                            entry = dict(obs)
                            if isinstance(entry.get("pixel"), tuple):
                                entry["pixel"] = list(entry["pixel"])
                            clean_group.append(entry)
                        else:
                            clean_group.append(obs)
                    clean_corrs.append(clean_group)
                else:
                    clean_corrs.append(group)
            normalized[k] = clean_corrs
        elif k in ("point", "box_xyxy") and isinstance(v, tuple):
            normalized[k] = list(v)
        elif k in ("points", "points_xyz") and isinstance(v, list):
            normalized[k] = [list(pt) if isinstance(pt, tuple) else pt for pt in v]
        else:
            normalized[k] = v
    return normalized


def normalize_crop_zoom_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """Normalize Pydantic-validated crop_zoom arguments into plain Python lists/dicts."""
    normalized = dict(arguments)
    if isinstance(normalized.get("box_xyxy"), tuple):
        normalized["box_xyxy"] = list(normalized["box_xyxy"])
    if isinstance(normalized.get("boxes"), (list, tuple)):
        clean_boxes: list[Any] = []
        for item in normalized["boxes"]:
            if isinstance(item, BaseModel):
                dumped = item.model_dump(exclude_none=True)
                if isinstance(dumped.get("box_xyxy"), tuple):
                    dumped["box_xyxy"] = list(dumped["box_xyxy"])
                clean_boxes.append(dumped)
            elif isinstance(item, dict):
                entry = dict(item)
                if isinstance(entry.get("box_xyxy"), tuple):
                    entry["box_xyxy"] = list(entry["box_xyxy"])
                clean_boxes.append(entry)
            elif isinstance(item, tuple):
                clean_boxes.append(list(item))
            else:
                clean_boxes.append(item)
        normalized["boxes"] = clean_boxes
    return normalized


__all__ = [
    "EpipolarLocateArgs",
    "LocateRequest",
    "METHOD_ARG_MODELS",
    "MinScoreFloat",
    "Pixel2",
    "PixelObservation",
    "PixelsLocateArgs",
    "ProjectLocateArgs",
    "SegmentLocateArgs",
    "TriangulateLocateArgs",
    "build_locate_adapter",
    "build_locate_flat_model",
    "normalize_crop_zoom_arguments",
    "normalize_locate_arguments",
]
