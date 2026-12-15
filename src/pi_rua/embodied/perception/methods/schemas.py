"""Single-source Pydantic schemas and Discriminated Union adapter for `locate` methods."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    create_model,
    field_validator,
    model_validator,
)
from pydantic_core import InitErrorDetails

from pi_rua.core.contracts import Vector3
from pi_rua.core.spec import LOCATE_METHOD_META, LocateMethod
from pi_rua.core.types import StrictNonNegInt, reject_bool_as_float

Pixel2 = tuple[StrictNonNegInt, StrictNonNegInt]
MinScoreFloat = Annotated[float, Field(ge=0.0, le=1.0), BeforeValidator(reject_bool_as_float)]
_SNAPSHOT_ID_DESC = (
    "Required immutable snapshot ID returned by capture_scene or an action receipt (no default)."
)
_SNAPSHOT_ID_TRIANGULATE_OPT_DESC = (
    "Required immutable snapshot ID returned by capture_scene or an action receipt (no default; "
    "may be omitted for method='triangulate' only when every observation includes snapshot_id)."
)


def _extract_obs_snapshot_id(item: Any) -> str | None:
    if isinstance(item, Mapping):
        sid = item.get("snapshot_id")
    else:
        sid = getattr(item, "snapshot_id", None)
    if isinstance(sid, str) and sid.strip():
        return sid
    return None


def infer_triangulate_snapshot_id(observations: Any, correspondences: Any) -> str | None:
    """Return the first observation snapshot_id iff every observation provides a non-empty snapshot_id."""
    if observations is not None and correspondences is not None:
        return None
    if isinstance(observations, list) and observations:
        sids = [_extract_obs_snapshot_id(item) for item in observations]
        if all(s is not None for s in sids):
            return sids[0]
        return None
    if isinstance(correspondences, list) and correspondences:
        first_sid: str | None = None
        for group in correspondences:
            if not isinstance(group, list) or not group:
                return None
            for item in group:
                sid = _extract_obs_snapshot_id(item)
                if sid is None:
                    return None
                if first_sid is None:
                    first_sid = sid
        return first_sid
    return None


def _raise_missing_snapshot_id(title: str, input_val: Any) -> None:
    raise ValidationError.from_exception_data(
        title,
        [InitErrorDetails(type="missing", loc=("snapshot_id",), input=input_val)],
    )


def _reject_blank_snapshot_id(value: str | None) -> str | None:
    if isinstance(value, str) and not value.strip():
        raise ValueError("snapshot_id must be a non-empty string")
    return value


class PixelObservation(BaseModel):
    """Single calibrated camera pixel observation for multi-view triangulation."""

    model_config = ConfigDict(extra="forbid")

    camera: str
    pixel: Pixel2
    snapshot_id: str | None = Field(default=None, min_length=1)

    @field_validator("snapshot_id")
    @classmethod
    def _non_blank_snapshot_id(cls, value: str | None) -> str | None:
        return _reject_blank_snapshot_id(value)


class _BaseLocateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    snapshot_id: str = Field(min_length=1, description=_SNAPSHOT_ID_DESC)

    @field_validator("snapshot_id")
    @classmethod
    def _non_blank_snapshot_id(cls, value: str) -> str:
        res = _reject_blank_snapshot_id(value)
        assert res is not None
        return res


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


class TriangulateLocateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    snapshot_id: str | None = Field(default=None, min_length=1, description=_SNAPSHOT_ID_TRIANGULATE_OPT_DESC)
    method: Literal["triangulate"]
    observations: list[PixelObservation] | None = Field(default=None, min_length=2, max_length=3)
    correspondences: (
        list[Annotated[list[PixelObservation], Field(min_length=2, max_length=3)]] | None
    ) = Field(default=None, min_length=1, max_length=64)
    fit_table: bool = False

    @field_validator("snapshot_id")
    @classmethod
    def _non_blank_snapshot_id(cls, value: str | None) -> str | None:
        return _reject_blank_snapshot_id(value)

    @model_validator(mode="after")
    def _ensure_snapshot_id(self) -> TriangulateLocateArgs:
        if self.snapshot_id is None:
            inferred = infer_triangulate_snapshot_id(self.observations, self.correspondences)
            if inferred is None:
                _raise_missing_snapshot_id("TriangulateLocateArgs", None)
            self.snapshot_id = inferred
        return self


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


METHOD_ARG_MODELS: dict[str, type[BaseModel]] = {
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

    class _BaseLocateObs(BaseModel):
        model_config = ConfigDict(extra="forbid")

        @field_validator("snapshot_id", check_fields=False)
        @classmethod
        def _non_blank_snapshot_id(cls, value: str | None) -> str | None:
            return _reject_blank_snapshot_id(value)

    obs_model = create_model(
        "DynamicLocateObs",
        __base__=_BaseLocateObs,
        camera=(cal_cam_type, ...),
        pixel=(Pixel2, ...),
        snapshot_id=(str | None, Field(default=None, min_length=1)),
    )

    enabled_set = frozenset(methods)
    triangulate_enabled = "triangulate" in enabled_set

    class _BaseFlatLocateModel(BaseModel):
        model_config = ConfigDict(extra="forbid")

        @field_validator("snapshot_id", check_fields=False)
        @classmethod
        def _non_blank_snapshot_id(cls, value: str | None) -> str | None:
            return _reject_blank_snapshot_id(value)

        @field_validator("cameras", check_fields=False)
        @classmethod
        def _unique_cameras(cls, value: list[str] | None) -> list[str] | None:
            if value is not None and len(set(value)) != len(value):
                raise ValueError("cameras must contain unique items")
            return value

        @model_validator(mode="after")
        def _resolve_snapshot_id(self):
            if getattr(self, "snapshot_id", None) is None:
                if getattr(self, "method", None) == "triangulate":
                    inferred = infer_triangulate_snapshot_id(
                        getattr(self, "observations", None),
                        getattr(self, "correspondences", None),
                    )
                    if inferred is not None:
                        self.snapshot_id = inferred
                        return self
                _raise_missing_snapshot_id("DynamicLocateArgs", None)
            return self

        @classmethod
        def format_validation_hint(
            cls,
            field_path: str,
            constraint: str,
            message: str,
            raw_arguments: Mapping[str, Any],
        ) -> str | None:
            del message
            req_method = raw_arguments.get("method")
            if field_path == "points_xyz" or field_path.startswith("points_xyz."):
                if constraint == "too_long":
                    return (
                        'method="project" accepts at most 4 points in points_xyz '
                        "(1..4 [x, y, z] items); split larger sets across calls."
                    )
                return 'method="project" expects points_xyz=[[x, y, z], ...] (1..4 3D world points).'
            if constraint == "extra_forbidden":
                if req_method == "pixels" and "pixels" in enabled_set and field_path in {"pixels", "points_2d"}:
                    return f'For method="pixels", pass points=[[x, y], ...] (1..4 pixels, not {field_path}).'
                if (
                    triangulate_enabled
                    and field_path in {"samples", "observation", "points_2d", "pixels"}
                    and (
                        req_method in (None, "triangulate")
                        or (field_path in {"samples", "observation"} and req_method != "pixels")
                    )
                ):
                    if scene_geometry:
                        return (
                            'For method="triangulate", pass observations=[{"camera": ..., "pixel": [x, y], '
                            f'"snapshot_id": ...}}] (2..3 views) or correspondences=[[...], ...] (not {field_path}).'
                        )
                    return (
                        'For method="triangulate", pass observations=[{"camera": ..., "pixel": [x, y], '
                        f'"snapshot_id": ...}}] (2..3 views, not {field_path}).'
                    )
                if field_path in {"anchor_camera", "anchor_pixel"} and "epipolar" in enabled_set:
                    return 'For method="epipolar", use camera and point=[x, y] (not anchor_camera / anchor_pixel).'
            if field_path == "snapshot_id" or field_path.endswith(".snapshot_id"):
                if triangulate_enabled:
                    return (
                        "Pass non-empty snapshot_id (required at top level for all methods; may be omitted at "
                        'top level for method="triangulate" only when every observation specifies snapshot_id).'
                    )
                return "Pass non-empty top-level snapshot_id returned by capture_scene or an action receipt."
            return None

    fields: dict[str, Any] = {
        "method": (method_type, ...),
        "snapshot_id": (
            (str | None, Field(default=None, min_length=1, description=_SNAPSHOT_ID_TRIANGULATE_OPT_DESC))
            if triangulate_enabled
            else (str, Field(min_length=1, description=_SNAPSHOT_ID_DESC))
        ),
    }
    if any(m in _METHODS_USING_CAMERA for m in methods):
        fields["camera"] = (cam_type, ...) if all_single_camera else (cam_type | None, None)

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
    "infer_triangulate_snapshot_id",
    "normalize_crop_zoom_arguments",
    "normalize_locate_arguments",
]
