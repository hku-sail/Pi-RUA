"""Pure tool contracts, attachments, schemas, metadata, and provider base classes."""

from __future__ import annotations

import functools
import inspect
import math
import operator
import struct
import types
import typing
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Mapping,
    MutableMapping,
    MutableSequence,
    MutableSet,
    Sequence,
)
from collections.abc import Set as AbstractSet
from copy import copy, deepcopy
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, get_args, get_origin, get_type_hints

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    ValidationError,
    create_model,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import core_schema

from pi_rua.core.types import (
    NonBoolFloat,
    NonBoolInt,
    reject_bool_as_float,
    reject_bool_as_int,
)

# Canonical Layer-0 tool taxonomy tags (consumed by runtime guardrails/projection/audits
# without hardcoding embodied domain tool names).
TOOL_TAG_PHYSICAL = "physical"
TOOL_TAG_OBSERVATION = "observation"
TOOL_TAG_COMPLETION = "completion"
TOOL_TAG_INITIAL_SCENE = "initial_scene"
TOOL_TAG_LOCALIZATION = "localization"
TOOL_TAG_MAIN_AGENT_ONLY = "main_agent_only"

CANONICAL_TOOL_TAGS: frozenset[str] = frozenset({
    TOOL_TAG_PHYSICAL,
    TOOL_TAG_OBSERVATION,
    TOOL_TAG_COMPLETION,
    TOOL_TAG_INITIAL_SCENE,
    TOOL_TAG_LOCALIZATION,
    TOOL_TAG_MAIN_AGENT_ONLY,
})

_TOOL_OUTPUT_RESERVED_KEYS: frozenset[str] = frozenset({"call_ok", "success", "error", "obs"})


@dataclass(frozen=True)
class ToolExecutionPolicy:
    """Tool return mode and execution placement; physical worlds normally use exclusive."""

    resource_key: str = "episode"
    return_mode: Literal["immediate", "background"] = "immediate"
    concurrency: Literal["exclusive", "parallel"] = "parallel"
    # Optional extensions use this to advance world versions; scheduling ignores it.
    mutates_world: bool = False


@dataclass(frozen=True)
class CompactContext:
    """Runtime options passed to a tool's compact_fn during model payload projection."""

    omit_image_path: bool = False
    state_version: int | None = None
    dedup_static_fields: bool = False


CompactFn = Callable[[dict[str, Any], CompactContext], dict[str, Any]]
PrepareFn = Callable[[Any, "ToolSpec"], "ToolSpec | None"]


@dataclass(frozen=True)
class ToolMetadata:
    """Self-describing tool metadata driving scheduling, guardrails, projection, groups, and permissions."""

    policy: ToolExecutionPolicy = field(default_factory=ToolExecutionPolicy)
    tags: frozenset[str] = frozenset()
    group: str | None = None
    compact_fn: CompactFn | None = None

    def has_tag(self, tag: str) -> bool:
        """Return True when this tool carries the requested taxonomy tag."""
        return tag in self.tags


@dataclass(frozen=True)
class ToolSpec:
    """A model-facing schema independent of the object handling the call."""

    name: str
    description: str
    input_schema: dict[str, Any]
    readonly: bool = False
    args_model: type[BaseModel] | None = None
    metadata: ToolMetadata = field(default_factory=ToolMetadata)


@dataclass
class ToolDef:
    """Runtime entry produced by binding a ToolSpec to its handler."""

    name: str
    spec: dict[str, Any]  # Tool name, description and JSON input_schema.
    handler: Callable[..., Any]
    readonly: bool = False
    provider_id: str = "unknown"
    metadata: ToolMetadata = field(default_factory=ToolMetadata)
    args_model: type[BaseModel] | None = None
    accepts_model: bool = False


_JPEG_SOF_MARKERS = frozenset({
    0xC0, 0xC1, 0xC2, 0xC3,
    0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB,
    0xCD, 0xCE, 0xCF,
})


def _parse_image_dimensions_wh(data: bytes) -> tuple[int, int] | None:
    """Extract (width, height) from PNG/JPEG/WebP binary headers without decoding pixels."""
    n = len(data)
    if n < 12:
        return None
    # PNG: 8-byte signature + 4-byte length + "IHDR" + uint32 width + uint32 height
    if data[:8] == b"\x89PNG\r\n\x1a\n" and n >= 24 and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        return (w, h) if w > 0 and h > 0 else None
    # WebP: RIFF....WEBP + VP8 / VP8L / VP8X chunk
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        chunk = data[12:16]
        if chunk == b"VP8 " and n >= 30 and data[23:26] == b"\x9d\x01\x2a":
            w = struct.unpack("<H", data[26:28])[0] & 0x3FFF
            h = struct.unpack("<H", data[28:30])[0] & 0x3FFF
            return (w, h) if w > 0 and h > 0 else None
        if chunk == b"VP8L" and n >= 25 and data[20] == 0x2F:
            bits = struct.unpack("<I", data[21:25])[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return (w, h) if w > 0 and h > 0 else None
        if chunk == b"VP8X" and n >= 30:
            w = int.from_bytes(data[24:27], "little") + 1
            h = int.from_bytes(data[27:30], "little") + 1
            return (w, h) if w > 0 and h > 0 else None
        return None
    # JPEG: walk SOI -> markers until SOF* frame header
    if data[:2] == b"\xff\xd8":
        pos = 2
        while pos + 1 < n:
            while pos < n and data[pos] != 0xFF:
                pos += 1
            while pos < n and data[pos] == 0xFF:
                pos += 1
            if pos >= n:
                return None
            marker = data[pos]
            pos += 1
            if marker in (0xD9, 0xDA):  # EOI / SOS
                return None
            if marker == 0x01 or 0xD0 <= marker <= 0xD8:  # standalone markers without length
                continue
            if pos + 2 > n:
                return None
            seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
            if seg_len < 2 or pos + seg_len > n:
                return None
            if marker in _JPEG_SOF_MARKERS:
                if seg_len < 7:
                    return None
                h, w = struct.unpack(">HH", data[pos + 3 : pos + 7])
                return (w, h) if w > 0 and h > 0 else None
            pos += seg_len
    return None


@dataclass(frozen=True)
class ImageAttachment:
    """Binary image attached to a tool result, kept outside the JSON payload."""

    data: bytes = field(repr=False)
    mime_type: str = "image/png"
    name: str | None = None
    width: int | None = None
    height: int | None = None

    def dimensions(self) -> tuple[int, int] | None:
        """Return (width, height) in pixels from explicit fields or lightweight header parsing."""
        if (
            self.width is not None
            and self.height is not None
            and self.width > 0
            and self.height > 0
        ):
            return (int(self.width), int(self.height))
        return _parse_image_dimensions_wh(self.data)


@dataclass
class ToolOutput:
    """Common return type for tool handlers.

    success means the call completed with a valid result, not that a subgoal or
    episode succeeded. Put domain outcomes and terminated/truncated state in extra.
    Common fields provide consistency; extra carries tool-specific fields.
    The framework serializes through .to_dict() before returning to the agent.
    """

    success: bool = True
    error: str | None = None
    obs: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    images: list[ImageAttachment] = field(default_factory=list)

    def to_dict(self, *, for_model: bool = False) -> dict[str, Any]:
        """Keep internal call status; name its meaning explicitly on the model wire.

        Reserved framework keys (call_ok, success, error, obs) are authoritative and
        can never be overwritten by tool-specific extra entries.
        """
        d: dict[str, Any] = {
            k: v for k, v in self.extra.items() if k not in _TOOL_OUTPUT_RESERVED_KEYS
        }
        if for_model:
            d["call_ok"] = self.success and not bool(self.error)
        else:
            d["success"] = self.success
        if self.error:
            d["error"] = self.error
        if self.obs is not None:
            d["obs"] = self.obs
        return d


@dataclass(frozen=True)
class ToolConfigSpec:
    """Declarative Harness YAML (mcp_tools.<name>) contract for a tool or tool family."""

    name: str
    options_model: type[BaseModel] | None = None
    resolved_model: type[BaseModel] | None = None
    default_enabled: bool = False
    is_baseline_v2: bool = False
    exposed_tool_names: tuple[str, ...] | None = None
    exposed_names_fn: Callable[[Any, Any], tuple[str, ...]] | None = None
    resolve_fn: Callable[[Any, Any], Any] | None = None
    validate_fn: Callable[[Any, Any], None] | None = None
    validate_env_fn: Callable[[Any, Any], None] | None = None

    def is_enabled(self, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        return bool(getattr(value, "enabled", False))

    def exposed_names(self, value: Any, *, episode: Any = None) -> tuple[str, ...]:
        if not self.is_enabled(value):
            return ()
        if self.exposed_names_fn is not None:
            return tuple(self.exposed_names_fn(value, episode))
        if self.exposed_tool_names is not None:
            return self.exposed_tool_names
        return (self.name,)


class ToolConfigRegistry:
    """Pure-data registry injected by outer layers into HarnessSpec validation and resolve_harness()."""

    def __init__(self, specs: Iterable[ToolConfigSpec] = ()) -> None:
        self._specs: dict[str, ToolConfigSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: ToolConfigSpec, *, replace: bool = False) -> None:
        if not replace and spec.name in self._specs and self._specs[spec.name] != spec:
            raise ValueError(f"ToolConfigSpec already registered for {spec.name!r}")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolConfigSpec | None:
        return self._specs.get(name)

    def specs(self) -> tuple[ToolConfigSpec, ...]:
        return tuple(self._specs.values())

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())

    def copy(self) -> ToolConfigRegistry:
        return ToolConfigRegistry(self._specs.values())

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def __iter__(self) -> typing.Iterator[ToolConfigSpec]:
        return iter(self._specs.values())

    def __len__(self) -> int:
        return len(self._specs)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ToolConfigRegistry):
            return NotImplemented
        return self._specs == other._specs

    @classmethod
    def __get_pydantic_core_schema__(
        cls,
        _source_type: Any,
        _handler: GetCoreSchemaHandler,
    ) -> core_schema.CoreSchema:
        return core_schema.is_instance_schema(cls)

    @classmethod
    def __get_pydantic_json_schema__(
        cls,
        _core_schema: core_schema.CoreSchema,
        _handler: GetJsonSchemaHandler,
    ) -> JsonSchemaValue:
        return {"type": "object"}


def schema(properties: dict[str, Any], required: Iterable[str] = ()) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


def constraint_summary(input_schema: Mapping[str, Any]) -> str:
    """Keep bounds visible in descriptions when a client simplifies JSON Schema."""
    rows: list[str] = []

    def visit(node: Mapping[str, Any], path: str) -> None:
        labels: list[str] = []
        for key, label in (
            ("minimum", ">="),
            ("exclusiveMinimum", ">"),
            ("maximum", "<="),
            ("exclusiveMaximum", "<"),
            ("minItems", "min items="),
            ("maxItems", "max items="),
            ("minLength", "min length="),
            ("maxLength", "max length="),
        ):
            if key in node:
                labels.append(f"{label}{node[key]}")
        if node.get("uniqueItems"):
            labels.append("unique items")
        if labels:
            rows.append(f"{path or 'arguments'}: {', '.join(labels)}")
        props = node.get("properties")
        if isinstance(props, Mapping):
            for name, child in props.items():
                if isinstance(child, Mapping):
                    visit(child, f"{path}.{name}" if path else str(name))
        items = node.get("items")
        if isinstance(items, Mapping):
            visit(items, path + "[]")

    visit(input_schema, "")
    return " Parameter constraints: " + "; ".join(rows) + "." if rows else ""


def _make_annotated(base: Any, metadata: tuple[Any, ...]) -> Any:
    """Build Annotated[base, *metadata] without dynamic subscript type-checker errors."""
    annotated_cls: Any = Annotated
    return annotated_cls[(base, *metadata)]


def _reject_non_finite_float(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("non-finite float values (NaN/Inf) are not allowed")
    return value


_SINGLE_ARG_CONTAINER_ORIGINS = (
    list,
    set,
    frozenset,
    Sequence,
    MutableSequence,
    Iterable,
    Collection,
    AbstractSet,
    MutableSet,
)

_MAPPING_ORIGINS = (dict, Mapping, MutableMapping)


def _strictify_annotated_scalar(base: Any, meta: list[Any], original: Any) -> Any:
    validator_fn = reject_bool_as_int if base is int else reject_bool_as_float
    extra_meta: list[Any] = []
    has_bool_guard = any(
        isinstance(m, BeforeValidator)
        and m.func in (reject_bool_as_int, reject_bool_as_float)
        for m in meta
    )
    if not has_bool_guard:
        extra_meta.append(BeforeValidator(validator_fn))
    if base is float:
        has_finite_guard = any(
            (isinstance(m, AfterValidator) and m.func is _reject_non_finite_float)
            or getattr(m, "allow_inf_nan", None) is False
            for m in meta
        )
        if not has_finite_guard:
            extra_meta.append(AfterValidator(_reject_non_finite_float))
    if not extra_meta:
        return original
    # Place validators AFTER Field(...) metadata so Pydantic emits JSON Schema minimum/maximum.
    return _make_annotated(base, (*meta, *extra_meta))


def _strictify_model_type(
    model_cls: type[BaseModel],
    seen: dict[type[BaseModel], type[BaseModel]],
) -> type[BaseModel]:
    if model_cls in seen:
        return seen[model_cls]
    # Insert placeholder to break self-referential model cycles cleanly.
    seen[model_cls] = model_cls
    changed_fields: dict[str, Any] = {}
    for fname, finfo in model_cls.model_fields.items():
        field_ann = finfo.annotation
        if field_ann is None:
            continue
        meta_list = list(finfo.metadata)
        if field_ann in (int, float):
            strict_ann = _strictify_annotated_scalar(field_ann, meta_list, field_ann)
            if strict_ann is field_ann:
                continue
            fi = copy(finfo)
            fi.metadata = []
            changed_fields[fname] = (strict_ann, fi)
            continue
        strict_ann = _strictify_annotation(field_ann, _seen=seen)
        if strict_ann is not field_ann:
            changed_fields[fname] = (strict_ann, copy(finfo))
    if not changed_fields:
        return model_cls
    strict_cls = create_model(model_cls.__name__, __base__=model_cls, **changed_fields)
    seen[model_cls] = strict_cls
    return strict_cls


def _strictify_annotation(
    ann: Any,
    *,
    _seen: dict[type[BaseModel], type[BaseModel]] | None = None,
) -> Any:
    """Wrap bare int/float annotations recursively so Pydantic rejects booleans and NaN/Inf."""
    seen = _seen if _seen is not None else {}
    if ann is int:
        return NonBoolInt
    if ann is float:
        return NonBoolFloat
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        return _strictify_model_type(ann, seen)

    origin = get_origin(ann)
    if origin is None:
        return ann
    args = get_args(ann)
    if not args:
        return ann

    if origin is Annotated:
        base, *meta = args
        if base in (int, float):
            return _strictify_annotated_scalar(base, meta, ann)
        strict_base = _strictify_annotation(base, _seen=seen)
        if strict_base is not base:
            return _make_annotated(strict_base, tuple(meta))
        return ann

    if origin in _SINGLE_ARG_CONTAINER_ORIGINS:
        strict_elem = _strictify_annotation(args[0], _seen=seen)
        if strict_elem is args[0]:
            return ann
        return types.GenericAlias(origin, (strict_elem,))

    if origin is tuple:
        if len(args) == 1 and args[0] == ():
            return ann
        new_tuple_args = tuple(
            a if a is Ellipsis else _strictify_annotation(a, _seen=seen) for a in args
        )
        if new_tuple_args == args:
            return ann
        return types.GenericAlias(tuple, new_tuple_args)

    if origin in _MAPPING_ORIGINS:
        if len(args) == 2:
            new_map_args = (
                _strictify_annotation(args[0], _seen=seen),
                _strictify_annotation(args[1], _seen=seen),
            )
            if new_map_args == args:
                return ann
            return types.GenericAlias(origin, new_map_args)
        return ann

    if origin in (typing.Union, types.UnionType):
        new_union_args = tuple(_strictify_annotation(a, _seen=seen) for a in args)
        if new_union_args == args:
            return ann
        return functools.reduce(operator.or_, new_union_args)

    return ann


def _get_parameter_type_hints(
    fn: Callable[..., Any],
    *,
    localns: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve parameter type hints without failing on TYPE_CHECKING-only return annotations."""
    raw = getattr(fn, "__annotations__", None)
    if not raw:
        return {}
    param_annotations = {k: v for k, v in raw.items() if k != "return"}
    if not param_annotations:
        return {}
    proxy = type("_ParamAnnotationProxy", (), {"__annotations__": param_annotations})
    globalns = getattr(fn, "__globals__", None)
    return get_type_hints(proxy, globalns=globalns, localns=localns, include_extras=True)


def _build_args_model_from_callable(fn: Callable[..., Any], tool_name: str) -> type[BaseModel]:
    """Derive a strict Pydantic input model from a handler's Python type annotations."""
    sig = inspect.signature(fn)
    try:
        hints = _get_parameter_type_hints(fn)
    except Exception as exc:
        raise TypeError(
            f"Failed to resolve parameter type annotations for tool {tool_name!r} "
            f"({getattr(fn, '__qualname__', fn)!r}): {exc}"
        ) from exc

    fields: dict[str, Any] = {}
    for idx, (param_name, param) in enumerate(sig.parameters.items()):
        if idx == 0 and param_name == "self":
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        ann = hints.get(param_name, Any)
        ann = _strictify_annotation(ann)
        if param.default is inspect.Parameter.empty:
            fields[param_name] = (ann, ...)
        else:
            fields[param_name] = (ann, param.default)
    model_name = "".join(part.capitalize() for part in tool_name.split("_")) + "Args"
    return create_model(
        model_name,
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


_PYDANTIC_BOUND_MAP = {
    "ge": "minimum",
    "le": "maximum",
    "gt": "exclusiveMinimum",
    "lt": "exclusiveMaximum",
}


def _collapse_optional_any_of(
    node: dict[str, Any],
    transform_fn: Callable[[Any, frozenset[str]], Any],
    visiting: frozenset[str],
) -> dict[str, Any] | None:
    any_of = node.get("anyOf")
    if not isinstance(any_of, list):
        return None
    non_null = [item for item in any_of if item != {"type": "null"}]
    if len(non_null) == 1 and len(non_null) < len(any_of):
        collapsed = transform_fn(non_null[0], visiting)
        for k, v in node.items():
            if k in ("anyOf", "title") or (k == "default" and v is None):
                continue
            if k in ("description", "default") or k not in collapsed:
                collapsed[k] = deepcopy(v)
        return collapsed
    node["anyOf"] = [transform_fn(item, visiting) for item in any_of]
    return None


def _normalize_object_schema(
    node: dict[str, Any],
    transform_fn: Callable[[Any, frozenset[str]], Any],
    visiting: frozenset[str],
) -> None:
    node["type"] = "object"
    if "properties" in node:
        props = node.get("properties", {})
        node["properties"] = {k: transform_fn(v, visiting) for k, v in props.items()}
        node["required"] = list(node.get("required", ()))
        if isinstance(node.get("additionalProperties"), dict):
            node["additionalProperties"] = transform_fn(node["additionalProperties"], visiting)
        elif "additionalProperties" not in node:
            node["additionalProperties"] = False
    elif isinstance(node.get("additionalProperties"), dict):
        node["additionalProperties"] = transform_fn(node["additionalProperties"], visiting)
    elif node.get("additionalProperties") is not True:
        node["properties"] = {}
        node["required"] = list(node.get("required", ()))
        node["additionalProperties"] = False


def pydantic_model_to_input_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Export a flat, LLM-friendly JSON Schema from a Pydantic BaseModel (inlining $defs/anyOf-null)."""
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})

    def transform(node: Any, visiting: frozenset[str] = frozenset()) -> Any:
        if not isinstance(node, dict):
            return deepcopy(node)
        if "$ref" in node:
            ref_name = node["$ref"].rsplit("/", 1)[-1]
            resolved: dict[str, Any] = (
                {"type": "object"}
                if ref_name in visiting
                else transform(defs.get(ref_name, {}), visiting | {ref_name})
            )
            for k in ("description", "default"):
                if k in node:
                    resolved[k] = deepcopy(node[k])
            return resolved

        node = dict(node)
        node.pop("title", None)
        for src_key, dst_key in _PYDANTIC_BOUND_MAP.items():
            if src_key in node:
                node.setdefault(dst_key, node.pop(src_key))

        collapsed = _collapse_optional_any_of(node, transform, visiting)
        if collapsed is not None:
            return collapsed

        if "const" in node and "enum" not in node:
            val = node.pop("const")
            node["enum"] = [val]
            if "type" not in node and isinstance(val, str):
                node["type"] = "string"

        if "prefixItems" in node and isinstance(node["prefixItems"], list) and node["prefixItems"]:
            transformed_prefix = [transform(item, visiting) for item in node.pop("prefixItems")]
            if all(item == transformed_prefix[0] for item in transformed_prefix):
                node["items"] = transformed_prefix[0]
            else:
                node["prefixItems"] = transformed_prefix

        if "items" in node and isinstance(node["items"], dict):
            node["items"] = transform(node["items"], visiting)

        if node.get("type") == "object" or "properties" in node:
            _normalize_object_schema(node, transform, visiting)

        return node

    out = transform(raw)
    if out.get("type") != "object":
        return schema({})
    return out


def validate_tool_arguments(
    tool_def: ToolDef,
    arguments: Mapping[str, Any],
) -> tuple[Any, ToolOutput | None]:
    """Validate raw tool arguments once; return (validated_payload, None) or (None, error_output)."""
    if tool_def.args_model is None:
        return dict(arguments), None
    try:
        validated = tool_def.args_model.model_validate(dict(arguments))
    except ValidationError as exc:
        err = exc.errors()[0] if exc.errors() else {"loc": (), "msg": str(exc), "type": "validation_error"}
        field_path = ".".join(str(part) for part in err.get("loc", ())) or "arguments"
        constraint = str(err.get("type", "validation_error"))
        msg = str(err.get("msg", str(exc)))
        hint_fn = getattr(tool_def.args_model, "format_validation_hint", None)
        raw_hint = hint_fn(field_path, constraint, msg, arguments) if callable(hint_fn) else None
        hint = raw_hint.strip() if isinstance(raw_hint, str) else ""
        validation_info: dict[str, Any] = {
            "field": field_path,
            "constraint": constraint,
            "message": msg,
            "received": err.get("input"),
        }
        if hint:
            validation_info["hint"] = hint
        error_text = f"{field_path}: {msg}" + (f" Hint: {hint}" if hint else "")
        return None, ToolOutput(
            success=False,
            error=error_text,
            extra={
                "no_execution": True,
                "validation": validation_info,
            },
        )
    if tool_def.accepts_model:
        return validated, None
    kwargs = {name: getattr(validated, name) for name in type(validated).model_fields}
    return kwargs, None


@dataclass(frozen=True)
class _ToolDescriptor:
    method_name: str
    tool_name: str
    description: str | None
    args_model: type[BaseModel] | None
    policy: ToolExecutionPolicy
    tags: frozenset[str]
    group: str | None
    readonly: bool
    prepare: PrepareFn | None
    compact: CompactFn | None


def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    args_model: type[BaseModel] | None = None,
    policy: ToolExecutionPolicy | None = None,
    tags: Iterable[str] = (),
    group: str | None = None,
    readonly: bool = False,
    prepare: PrepareFn | None = None,
    compact: CompactFn | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Declare a ToolProvider method as a self-describing model-facing tool."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or fn.__name__
        descriptor = _ToolDescriptor(
            method_name=fn.__name__,
            tool_name=tool_name,
            description=description,
            args_model=args_model,
            policy=policy or ToolExecutionPolicy(),
            tags=frozenset(tags),
            group=group,
            readonly=bool(readonly),
            prepare=prepare,
            compact=compact,
        )
        fn.__dict__["_tool_descriptor"] = descriptor
        return fn

    return decorator


def _handler_accepts_model(fn: Callable[..., Any], args_model: type[BaseModel] | None) -> bool:
    if args_model is None:
        return False
    sig = inspect.signature(fn)
    params = [
        p
        for idx, p in enumerate(sig.parameters.values())
        if not (idx == 0 and p.name == "self")
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if len(params) != 1:
        return False
    try:
        hints = _get_parameter_type_hints(fn, localns={args_model.__name__: args_model})
    except Exception:
        hints = {}
    ann = hints.get(params[0].name)
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        return True
    raw_ann = params[0].annotation
    if isinstance(raw_ann, type) and issubclass(raw_ann, BaseModel):
        return True
    if isinstance(raw_ann, str) and raw_ann.strip() == args_model.__name__:
        return True
    return False


def extract_tool_descriptors(cls: type) -> tuple[tuple[_ToolDescriptor, Callable[..., Any]], ...]:
    """Collect @tool descriptors on a ToolProvider class in declaration order."""
    seen: set[str] = set()
    ordered: list[tuple[_ToolDescriptor, Callable[..., Any]]] = []
    # Walk MRO from base to subclass so subclasses can override methods cleanly.
    for base in reversed(cls.__mro__):
        for attr_name, value in base.__dict__.items():
            desc = getattr(value, "_tool_descriptor", None)
            if isinstance(desc, _ToolDescriptor):
                if attr_name in seen:
                    ordered = [pair for pair in ordered if pair[0].method_name != attr_name]
                seen.add(attr_name)
                ordered.append((desc, value))
    return tuple(ordered)


def _iter_tool_descriptors(cls: type) -> list[tuple[_ToolDescriptor, Callable[..., Any]]]:
    """Backward-compatible list alias for extract_tool_descriptors()."""
    return list(extract_tool_descriptors(cls))


class ToolProvider:
    """Supply explicitly bound tools, metadata, policies, lifecycle hooks, and instructions."""

    provider_id: str = "unknown"
    group: str | None = None
    _active_tool_names: frozenset[str] | None = None

    def _invoke_tool(self, handler: Callable[..., Any], *args: Any, **arguments: Any) -> Any:
        """Override to wrap tool execution (e.g., episode.invoke lock/error translation)."""
        return handler(*args, **arguments)

    @property
    def prompt_contributions(self) -> tuple[Any, ...]:
        """Optional instructions owned by this tool provider."""
        return ()

    def _build_tool_defs(self, *, include_hidden: bool = False) -> list[ToolDef]:
        descriptors = extract_tool_descriptors(type(self))
        if not descriptors:
            raise NotImplementedError(
                f"{type(self).__name__} must either decorate methods with @tool or override get_tools()"
            )
        tools: list[ToolDef] = []
        for desc, raw_fn in descriptors:
            effective_group = desc.group if desc.group is not None else self.group
            metadata = ToolMetadata(
                policy=desc.policy,
                tags=desc.tags,
                group=effective_group,
                compact_fn=desc.compact,
            )
            args_model = desc.args_model or _build_args_model_from_callable(raw_fn, desc.tool_name)
            input_schema = pydantic_model_to_input_schema(args_model)
            description = (
                desc.description
                if desc.description is not None
                else (inspect.getdoc(raw_fn) or "")
            )
            base_spec = ToolSpec(
                name=desc.tool_name,
                description=description,
                input_schema=input_schema,
                readonly=desc.readonly,
                args_model=args_model,
                metadata=metadata,
            )
            if desc.prepare is not None:
                prepared = desc.prepare(self, base_spec)
                if prepared is None:
                    if not include_hidden:
                        continue
                    spec = base_spec
                else:
                    spec = prepared
            else:
                spec = base_spec

            bound_method = getattr(self, desc.method_name)
            accepts_model = _handler_accepts_model(raw_fn, spec.args_model)

            def _make_handler(
                fn: Callable[..., Any] = bound_method,
                invoke: Callable[..., Any] = self._invoke_tool,
            ) -> Callable[..., Any]:
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    return invoke(fn, *args, **kwargs)

                return _wrapped

            tools.append(
                ToolDef(
                    name=spec.name,
                    spec={
                        "name": spec.name,
                        "description": spec.description + constraint_summary(spec.input_schema),
                        "input_schema": deepcopy(spec.input_schema),
                    },
                    handler=_make_handler(),
                    readonly=spec.readonly,
                    provider_id=self.provider_id,
                    metadata=spec.metadata,
                    args_model=spec.args_model,
                    accepts_model=accepts_model,
                )
            )
        return tools

    def get_tools(self) -> list[ToolDef]:
        """Collect all @tool-decorated methods, run prepare() hooks, and bind handlers."""
        return self._build_tool_defs(include_hidden=False)

    def get_declared_tools(self) -> list[ToolDef]:
        """Declare selectable bindings without enabling optional backends or permissions."""
        if extract_tool_descriptors(type(self)):
            return self._build_tool_defs(include_hidden=True)
        return self.get_tools()

    def tool_policies(self) -> dict[str, ToolExecutionPolicy]:
        """Aggregate execution policies from tool metadata."""
        return {item.name: item.metadata.policy for item in self.get_tools()}

    def set_active_tool_names(self, names: frozenset[str]) -> None:
        """Called by the session assembler after all tool filtering completes."""
        self._active_tool_names = frozenset(names)

    def lifecycle_listeners(self, episode: Any) -> tuple[Any, ...]:
        """Return lifecycle listeners / before_execute interceptors to attach to ParallelToolExecutor."""
        return ()

    @classmethod
    def declared_tool_descriptors(cls) -> tuple[_ToolDescriptor, ...]:
        """Inspect @tool declarations on a ToolProvider class without instantiating it."""
        return tuple(desc for desc, _ in extract_tool_descriptors(cls))

    @classmethod
    def declared_tool_names(cls) -> tuple[str, ...]:
        """Return all @tool names declared on this ToolProvider class."""
        return tuple(desc.tool_name for desc, _ in extract_tool_descriptors(cls))

    @classmethod
    def declared_tool_specs_static(cls) -> list[ToolSpec]:
        """Build raw ToolSpecs (without constraint_summary) from class-level @tool declarations."""
        specs: list[ToolSpec] = []
        for desc, raw_fn in extract_tool_descriptors(cls):
            effective_group = desc.group if desc.group is not None else cls.group
            metadata = ToolMetadata(
                policy=desc.policy,
                tags=desc.tags,
                group=effective_group,
                compact_fn=desc.compact,
            )
            args_model = desc.args_model or _build_args_model_from_callable(raw_fn, desc.tool_name)
            input_schema = pydantic_model_to_input_schema(args_model)
            description = (
                desc.description
                if desc.description is not None
                else (inspect.getdoc(raw_fn) or "")
            )
            specs.append(
                ToolSpec(
                    name=desc.tool_name,
                    description=description,
                    input_schema=input_schema,
                    readonly=desc.readonly,
                    args_model=args_model,
                    metadata=metadata,
                )
            )
        return specs

    @classmethod
    def declared_tool_defs_static(cls) -> list[ToolDef]:
        """Build static ToolDefs (with metadata & schemas) from class-level @tool declarations."""
        tools: list[ToolDef] = []
        for (_desc, raw_fn), spec in zip(
            extract_tool_descriptors(cls),
            cls.declared_tool_specs_static(),
            strict=True,
        ):
            tools.append(
                ToolDef(
                    name=spec.name,
                    spec={
                        "name": spec.name,
                        "description": spec.description + constraint_summary(spec.input_schema),
                        "input_schema": deepcopy(spec.input_schema),
                    },
                    handler=raw_fn,
                    readonly=spec.readonly,
                    provider_id=cls.provider_id,
                    metadata=spec.metadata,
                    args_model=spec.args_model,
                    accepts_model=_handler_accepts_model(raw_fn, spec.args_model),
                )
            )
        return tools


__all__ = [
    "CANONICAL_TOOL_TAGS",
    "CompactContext",
    "CompactFn",
    "ImageAttachment",
    "PrepareFn",
    "TOOL_TAG_COMPLETION",
    "TOOL_TAG_INITIAL_SCENE",
    "TOOL_TAG_LOCALIZATION",
    "TOOL_TAG_MAIN_AGENT_ONLY",
    "TOOL_TAG_OBSERVATION",
    "TOOL_TAG_PHYSICAL",
    "ToolConfigRegistry",
    "ToolConfigSpec",
    "ToolDef",
    "ToolExecutionPolicy",
    "ToolMetadata",
    "ToolOutput",
    "ToolProvider",
    "ToolSpec",
    "constraint_summary",
    "extract_tool_descriptors",
    "pydantic_model_to_input_schema",
    "schema",
    "tool",
    "validate_tool_arguments",
]
