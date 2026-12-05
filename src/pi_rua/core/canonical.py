"""Declarative canonical serialization for Harness v2 cryptographic hashing.

Replaces hand-written @model_serializer overrides with pure metadata-driven
projection (CanonicalMeta / canonical_collapse_to_bool). All spec models keep
lossless Pydantic model_dump(canonical=False) / model_dump_full() while
canonical_harness_dict() (and CanonicalModel.model_dump(canonical=True)) produces
the exact baseline-compatible canonical payload for harness_sha256.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from pi_rua.core.types import CanonicalMeta, StrictModel


def _field_default_value(field_info: FieldInfo) -> tuple[bool, Any]:
    """Return (has_default, default_value) for a Pydantic FieldInfo."""
    if field_info.default is not PydanticUndefined:
        return True, field_info.default
    if field_info.default_factory is not None:
        factory: Any = field_info.default_factory
        return True, factory()
    return False, None


def _field_equals_default(field_info: FieldInfo, value: Any) -> bool:
    has_default, default_val = _field_default_value(field_info)
    if not has_default:
        return False
    return bool(value == default_val)


def _canonical_metas(field_info: FieldInfo) -> tuple[CanonicalMeta, ...]:
    return tuple(item for item in field_info.metadata if isinstance(item, CanonicalMeta))


def _apply_field_serializer(field_info: FieldInfo, value: Any) -> Any:
    """Invoke custom field-annotation serializer (e.g., FrozenSizeMap) when present."""
    for meta in field_info.metadata:
        serialize_fn = getattr(meta, "serialize_value", None)
        if callable(serialize_fn):
            return serialize_fn(value)
    return value


def resolve_include_exclude(
    fname: str,
    include: Any,
    exclude: Any,
) -> tuple[bool, Any, Any]:
    """Return (keep_field, sub_include, sub_exclude) for set- or dict-form include/exclude."""
    sub_include: Any = None
    if include is not None:
        if isinstance(include, Mapping):
            if fname not in include:
                return False, None, None
            inc_entry = include[fname]
            if inc_entry is False:
                return False, None, None
            sub_include = None if inc_entry is True else inc_entry
        elif fname not in include:
            return False, None, None

    sub_exclude: Any = None
    if exclude is not None:
        if isinstance(exclude, Mapping):
            exc_entry = exclude.get(fname)
            if exc_entry is True:
                return False, None, None
            sub_exclude = None if exc_entry in (None, False) else exc_entry
        elif fname in exclude:
            return False, None, None

    return True, sub_include, sub_exclude


def _should_omit_canonical_field(obj: BaseModel, finfo: FieldInfo, value: Any) -> bool:
    for meta in _canonical_metas(finfo):
        if meta.omit_if_default and _field_equals_default(finfo, value):
            return True
        if meta.omit_when is not None and meta.omit_when(obj):
            return True
    return False


def _can_collapse_to_bool(obj: BaseModel) -> bool:
    cls = type(obj)
    if not getattr(cls, "canonical_collapse_to_bool", False) or "enabled" not in cls.model_fields:
        return False
    for fname, finfo in cls.model_fields.items():
        if fname == "enabled" or finfo.exclude:
            continue
        if not _field_equals_default(finfo, getattr(obj, fname)):
            return False
    return True


def _project_model_fields(
    obj: BaseModel,
    *,
    mode: Literal["python", "json"],
    include: Any = None,
    exclude: Any = None,
    exclude_none: bool = False,
    exclude_unset: bool = False,
    exclude_defaults: bool = False,
) -> Any:
    if include is None and exclude is None and _can_collapse_to_bool(obj):
        return bool(getattr(obj, "enabled", False))

    cls = type(obj)
    out: dict[str, Any] = {}
    for fname, finfo in cls.model_fields.items():
        if finfo.exclude:
            continue
        keep, sub_include, sub_exclude = resolve_include_exclude(fname, include, exclude)
        if not keep:
            continue
        if exclude_unset and fname not in obj.model_fields_set:
            continue

        value = getattr(obj, fname)
        if exclude_none and value is None:
            continue
        if exclude_defaults and _field_equals_default(finfo, value):
            continue
        if _should_omit_canonical_field(obj, finfo, value):
            continue

        serialized = _apply_field_serializer(finfo, value)
        out[fname] = canonical_harness_dict(
            serialized,
            mode=mode,
            include=sub_include,
            exclude=sub_exclude,
            exclude_none=exclude_none,
            exclude_unset=exclude_unset,
            exclude_defaults=exclude_defaults,
        )
    return out


def _project_container_value(
    obj: Any,
    *,
    mode: Literal["python", "json"],
    recurse: Any,
) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): recurse(v, mode=mode) for k, v in obj.items()}
    if isinstance(obj, tuple):
        items = [recurse(item, mode=mode) for item in obj]
        return items if mode == "json" else tuple(items)
    if isinstance(obj, list):
        return [recurse(item, mode=mode) for item in obj]
    if isinstance(obj, (set, frozenset)):
        items = [recurse(item, mode=mode) for item in obj]
        if mode == "json":
            return items
        return set(items) if isinstance(obj, set) else frozenset(items)
    if isinstance(obj, Enum) and mode == "json":
        return recurse(obj.value, mode=mode)
    if isinstance(obj, Path) and mode == "json":
        return str(obj)
    return obj


def canonical_harness_dict(
    obj: Any,
    *,
    mode: Literal["python", "json"] = "json",
    include: Any = None,
    exclude: Any = None,
    exclude_none: bool = False,
    exclude_unset: bool = False,
    exclude_defaults: bool = False,
) -> Any:
    """Project a Harness v2 model tree into its canonical baseline-compatible representation."""
    if isinstance(obj, CanonicalModel):
        custom = getattr(type(obj), "_canonical_project", None)
        if custom is not None:
            return custom(
                obj,
                mode=mode,
                include=include,
                exclude=exclude,
                exclude_none=exclude_none,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
            )
        return _project_model_fields(
            obj,
            mode=mode,
            include=include,
            exclude=exclude,
            exclude_none=exclude_none,
            exclude_unset=exclude_unset,
            exclude_defaults=exclude_defaults,
        )

    if isinstance(obj, BaseModel):
        return obj.model_dump(
            mode=mode,
            include=include,
            exclude=exclude,
            exclude_none=exclude_none,
            exclude_unset=exclude_unset,
            exclude_defaults=exclude_defaults,
        )

    return _project_container_value(obj, mode=mode, recurse=canonical_harness_dict)


def lossless_harness_dict(
    obj: Any,
    *,
    mode: Literal["python", "json"] = "python",
    include: Any = None,
    exclude: Any = None,
    exclude_none: bool = False,
    exclude_unset: bool = False,
    exclude_defaults: bool = False,
) -> Any:
    """Lossless structural dump of a Harness v2 model tree (keeps all defaults and disabled entries)."""
    if isinstance(obj, CanonicalModel):
        custom = getattr(type(obj), "_lossless_project", None)
        if custom is not None:
            return custom(
                obj,
                mode=mode,
                include=include,
                exclude=exclude,
                exclude_none=exclude_none,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
            )
        out: dict[str, Any] = {}
        for fname, finfo in type(obj).model_fields.items():
            if finfo.exclude:
                continue
            keep, sub_include, sub_exclude = resolve_include_exclude(fname, include, exclude)
            if not keep:
                continue
            if exclude_unset and fname not in obj.model_fields_set:
                continue
            value = getattr(obj, fname)
            if exclude_none and value is None:
                continue
            if exclude_defaults and _field_equals_default(finfo, value):
                continue
            serialized = _apply_field_serializer(finfo, value)
            out[fname] = lossless_harness_dict(
                serialized,
                mode=mode,
                include=sub_include,
                exclude=sub_exclude,
                exclude_none=exclude_none,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
            )
        return out

    if isinstance(obj, BaseModel):
        return obj.model_dump(
            mode=mode,
            include=include,
            exclude=exclude,
            exclude_none=exclude_none,
            exclude_unset=exclude_unset,
            exclude_defaults=exclude_defaults,
        )

    return _project_container_value(obj, mode=mode, recurse=lossless_harness_dict)


class CanonicalModel(StrictModel):
    """StrictModel supporting declarative canonical_harness_dict() and lossless model_dump_full()."""

    canonical_collapse_to_bool: ClassVar[bool] = False

    def model_dump_full(
        self,
        *,
        mode: Literal["python", "json"] = "python",
        include: Any = None,
        exclude: Any = None,
        exclude_none: bool = False,
        exclude_unset: bool = False,
        exclude_defaults: bool = False,
    ) -> Any:
        """Lossless structural dump preserving all fields (including defaults and disabled tools)."""
        return lossless_harness_dict(
            self,
            mode=mode,
            include=include,
            exclude=exclude,
            exclude_none=exclude_none,
            exclude_unset=exclude_unset,
            exclude_defaults=exclude_defaults,
        )

    def model_dump(
        self,
        *,
        mode: Literal["json", "python"] | str = "python",
        include: Any = None,
        exclude: Any = None,
        canonical: bool = True,
        exclude_none: bool = False,
        exclude_unset: bool = False,
        exclude_defaults: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Dump in canonical hash-preserving form by default, or lossless when canonical=False."""
        normalized_mode: Literal["python", "json"] = "json" if mode == "json" else "python"
        if not canonical:
            if kwargs:
                return super().model_dump(
                    mode=mode,
                    include=include,
                    exclude=exclude,
                    exclude_none=exclude_none,
                    exclude_unset=exclude_unset,
                    exclude_defaults=exclude_defaults,
                    **kwargs,
                )
            return lossless_harness_dict(
                self,
                mode=normalized_mode,
                include=include,
                exclude=exclude,
                exclude_none=exclude_none,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
            )
        if kwargs:
            return super().model_dump(
                mode=mode,
                include=include,
                exclude=exclude,
                exclude_none=exclude_none,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
                **kwargs,
            )
        return canonical_harness_dict(
            self,
            mode=normalized_mode,
            include=include,
            exclude=exclude,
            exclude_none=exclude_none,
            exclude_unset=exclude_unset,
            exclude_defaults=exclude_defaults,
        )

    def model_dump_json(
        self,
        *,
        indent: int | None = None,
        include: Any = None,
        exclude: Any = None,
        canonical: bool = True,
        exclude_none: bool = False,
        exclude_unset: bool = False,
        exclude_defaults: bool = False,
        **kwargs: Any,
    ) -> str:
        """Serialize in canonical hash-preserving JSON by default, or lossless when canonical=False."""
        if kwargs:
            if not canonical:
                return super().model_dump_json(
                    indent=indent,
                    include=include,
                    exclude=exclude,
                    exclude_none=exclude_none,
                    exclude_unset=exclude_unset,
                    exclude_defaults=exclude_defaults,
                    **kwargs,
                )
            return super().model_dump_json(
                indent=indent,
                include=include,
                exclude=exclude,
                exclude_none=exclude_none,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
                **kwargs,
            )
        payload = self.model_dump(
            mode="json",
            include=include,
            exclude=exclude,
            canonical=canonical,
            exclude_none=exclude_none,
            exclude_unset=exclude_unset,
            exclude_defaults=exclude_defaults,
        )
        return json.dumps(payload, indent=indent, allow_nan=False)


__all__ = [
    "CanonicalModel",
    "canonical_harness_dict",
    "lossless_harness_dict",
    "resolve_include_exclude",
]
