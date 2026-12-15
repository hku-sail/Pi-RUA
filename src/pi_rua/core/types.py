"""Shared Layer-0 scalar guards, frozen map annotations, canonical metadata, and StrictModel.

Boundary rules:
- Pure stdlib + pydantic only (no numpy, PIL, FastAPI, or Agent SDK imports).
- StrictModel intentionally omits arbitrary_types_allowed=True; every custom container
  (MappingProxyType, ToolConfigRegistry, etc.) declares an explicit Pydantic v2 core schema.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import Annotated, Any, TypeGuard

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, GetCoreSchemaHandler, GetJsonSchemaHandler
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import core_schema

EMPTY_MAPPING: MappingProxyType[Any, Any] = MappingProxyType({})


def is_bool_like(value: Any) -> bool:
    """Return True for Python bool and duck-typed NumPy 1.x/2.x booleans without importing numpy."""
    return isinstance(value, bool) or type(value).__name__ in {"bool", "bool_"}


def is_real_number(value: Any) -> TypeGuard[int | float]:
    """Return True for finite non-boolean real scalars (including numpy float32/float64)."""
    if is_bool_like(value) or not isinstance(value, Real):
        return False
    if isinstance(value, int):
        return True
    return math.isfinite(float(value))


def reject_bool_as_int(value: Any) -> Any:
    """Reject Python/numpy booleans before Pydantic integer coercion."""
    if is_bool_like(value):
        raise ValueError("boolean values are not valid integers")
    return value


def reject_bool_as_float(value: Any) -> Any:
    """Reject Python/numpy booleans and non-finite real floats before Pydantic float coercion."""
    if is_bool_like(value):
        raise ValueError("boolean values are not valid numbers")
    if isinstance(value, Real) and not isinstance(value, int) and not math.isfinite(float(value)):
        raise ValueError("non-finite numbers (NaN/Inf) are not allowed")
    return value


# NOTE: Field(...) MUST precede BeforeValidator(...) in Annotated[...] so Pydantic v2
# preserves JSON Schema numeric bounds (minimum / exclusiveMinimum).
NonBoolInt = Annotated[int, BeforeValidator(reject_bool_as_int)]
NonBoolFloat = Annotated[
    float,
    Field(allow_inf_nan=False),
    BeforeValidator(reject_bool_as_float),
]
StrictPositiveInt = Annotated[int, Field(gt=0), BeforeValidator(reject_bool_as_int)]
StrictNonNegInt = Annotated[int, Field(ge=0), BeforeValidator(reject_bool_as_int)]
StrictPositiveFloat = Annotated[
    float,
    Field(gt=0, allow_inf_nan=False),
    BeforeValidator(reject_bool_as_float),
]
StrictNonNegFloat = Annotated[
    float,
    Field(ge=0, allow_inf_nan=False),
    BeforeValidator(reject_bool_as_float),
]


@dataclass(frozen=True, slots=True)
class CanonicalMeta:
    """Declarative canonicalization metadata attached to model fields via typing.Annotated.

    - omit_if_default: omit field from canonical_harness_dict() when value equals field default.
    - omit_when: optional predicate receiving the owning model instance; omits field when True.
    """

    omit_if_default: bool = False
    omit_when: Callable[[Any], bool] | None = None


def freeze_value(value: Any) -> Any:
    """Recursively convert mutable containers into immutable MappingProxyType/tuple/frozenset/bytes."""
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): freeze_value(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze_value(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(freeze_value(v) for v in value)
    if isinstance(value, bytearray):
        return bytes(value)
    return deepcopy(value)


def thaw_value(value: Any) -> Any:
    """Recursively convert frozen MappingProxyType/tuple/list containers back into plain dict/list."""
    if isinstance(value, Mapping):
        return {str(k): thaw_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [thaw_value(v) for v in value]
    return value


def _freeze_size_map(value: Any) -> MappingProxyType[str, tuple[int, int]]:
    if not isinstance(value, Mapping):
        raise ValueError("camera_image_sizes_hw must be a mapping")
    out: dict[str, tuple[int, int]] = {}
    for k, v in value.items():
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise ValueError(f"Invalid image size for camera {k!r}: {v!r}")
        if is_bool_like(v[0]) or is_bool_like(v[1]):
            raise ValueError(f"Boolean dimensions are not allowed for camera {k!r}")
        if not isinstance(v[0], int) or not isinstance(v[1], int):
            raise ValueError(f"Image size dimensions must be integers for camera {k!r}: {v!r}")
        h, w = v[0], v[1]
        if h <= 0 or w <= 0:
            raise ValueError(f"Image size must be positive for camera {k!r}: {(h, w)}")
        out[str(k)] = (h, w)
    return MappingProxyType(out)


def _freeze_str_map(value: Any) -> MappingProxyType[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError("expected a string mapping")
    return MappingProxyType({str(k): str(v) for k, v in value.items()})


def _freeze_any_map(value: Any) -> MappingProxyType[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("expected a mapping")
    return freeze_value(value)


def _freeze_object_map(value: Any) -> MappingProxyType[str, Any]:
    if isinstance(value, MappingProxyType):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType(dict(value))
    raise TypeError(f"expected a mapping, got {type(value).__name__}")


class _FrozenMapPydanticAnnotation:
    """Explicit Pydantic v2 schema adapter for MappingProxyType fields (no arbitrary_types_allowed)."""

    def __init__(
        self,
        *,
        validator: Callable[[Any], MappingProxyType[Any, Any]],
        serializer: Callable[[Any], dict[str, Any]],
        json_schema_target: Any,
    ) -> None:
        self._validator = validator
        self._serializer = serializer
        self._json_schema_target = json_schema_target

    def serialize_value(self, value: Any) -> dict[str, Any]:
        """Apply this field annotation's declared serializer (used by CanonicalModel projection)."""
        return self._serializer(value)

    def __get_pydantic_core_schema__(
        self,
        _source_type: Any,
        handler: GetCoreSchemaHandler,
    ) -> core_schema.CoreSchema:
        target_schema = handler.generate_schema(self._json_schema_target)
        return core_schema.no_info_plain_validator_function(
            self._validator,
            serialization=core_schema.plain_serializer_function_ser_schema(
                self._serializer,
                return_schema=core_schema.dict_schema(),
            ),
            metadata={"json_schema_target": target_schema},
        )

    def __get_pydantic_json_schema__(
        self,
        schema: core_schema.CoreSchema,
        handler: GetJsonSchemaHandler,
    ) -> JsonSchemaValue:
        meta = schema.get("metadata") if isinstance(schema, Mapping) else None
        target = meta.get("json_schema_target") if isinstance(meta, Mapping) else None
        return handler(target if target is not None else core_schema.dict_schema())


FrozenSizeMap = Annotated[
    Mapping[str, tuple[int, int]],
    _FrozenMapPydanticAnnotation(
        validator=_freeze_size_map,
        serializer=lambda m: {str(k): [int(v[0]), int(v[1])] for k, v in m.items()},
        json_schema_target=dict[str, tuple[int, int]],
    ),
]

FrozenStrMap = Annotated[
    Mapping[str, str],
    _FrozenMapPydanticAnnotation(
        validator=_freeze_str_map,
        serializer=lambda m: {str(k): str(v) for k, v in m.items()},
        json_schema_target=dict[str, str],
    ),
]

FrozenAnyMap = Annotated[
    Mapping[str, Any],
    _FrozenMapPydanticAnnotation(
        validator=_freeze_any_map,
        serializer=thaw_value,
        json_schema_target=dict[str, Any],
    ),
]

FrozenObjectMap = Annotated[
    Mapping[str, Any],
    _FrozenMapPydanticAnnotation(
        validator=_freeze_object_map,
        serializer=lambda m: dict(m),
        json_schema_target=dict[str, Any],
    ),
]


class StrictModel(BaseModel):
    """Immutable, extra-forbidding Pydantic v2 base model without arbitrary_types_allowed."""

    model_config = ConfigDict(extra="forbid", frozen=True)


__all__ = [
    "CanonicalMeta",
    "EMPTY_MAPPING",
    "FrozenAnyMap",
    "FrozenObjectMap",
    "FrozenSizeMap",
    "FrozenStrMap",
    "NonBoolFloat",
    "NonBoolInt",
    "StrictModel",
    "StrictNonNegFloat",
    "StrictNonNegInt",
    "StrictPositiveFloat",
    "StrictPositiveInt",
    "freeze_value",
    "is_bool_like",
    "is_real_number",
    "reject_bool_as_float",
    "reject_bool_as_int",
    "thaw_value",
]
