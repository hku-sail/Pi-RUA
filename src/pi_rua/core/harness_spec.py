"""Pure declarative, resolved, frozen, and effective Harness v2 configuration models.

Boundary rules:
- Pure data models only: no environment startup, no file I/O, no Agent SDK imports.
- Every nested model inherits StrictModel / CanonicalModel (extra="forbid", frozen=True,
  NO arbitrary_types_allowed=True).
- Runtime models use deeply immutable containers (tuple / MappingProxyType).
- Canonical hash serialization is purely declarative via CanonicalMeta and
  canonical_harness_dict() — zero @model_serializer overrides.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_validator,
)

from pi_rua.core.canonical import (
    CanonicalModel,
    canonical_harness_dict,
    lossless_harness_dict,
    resolve_include_exclude,
)
from pi_rua.core.contracts import is_agent_finish_chain
from pi_rua.core.tool_contracts import ToolConfigRegistry, ToolConfigSpec
from pi_rua.core.types import (
    CanonicalMeta,
    FrozenAnyMap,
    FrozenObjectMap,
    FrozenSizeMap,
    FrozenStrMap,
    StrictModel,
    StrictNonNegInt,
    StrictPositiveFloat,
    StrictPositiveInt,
    is_bool_like,
    reject_bool_as_float,
    reject_bool_as_int,
)

BUNDLE_FORMAT_VERSION: Literal[1] = 1

CapabilityName = Literal["shell", "file_read", "file_write", "image_view", "subagents"]
LocateMethod = Literal["segment", "pixels", "triangulate", "epipolar", "project"]
AgentBackendName = Literal["codex", "claude_code", "pi_agent"]
DeclaredAgentBackend = Literal["auto", "codex", "claude_code", "pi_agent"]
InteractionMode = Literal["tool_calling"]
SdkToolsMode = Literal["mcp_only", "allowlist", "unrestricted"]
ImageFormat = Literal["lossless_webp", "png", "jpeg"]
DisclosureMode = Literal["mcp_unified", "native_sdk"]
PresentationMode = Literal["compact", "raw"]
CalibrationDeltaMode = Literal["off", "unchanged_marker"]
ToolReturnMode = Literal["immediate", "background"]
ResourceScheduling = Literal["per-resource", "global-serial"]
ContextPolicyName = Literal["identity", "sliding_window", "memory"]
TelemetryLevel = Literal["off", "standard", "debug"]
ClaudeEffortLevel = Literal["low", "medium", "high", "max"]
PiThinkingLevel = Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"]


@dataclass(frozen=True)
class LocateMethodMeta:
    """Layer-0 declarative capability metadata for one locate method."""

    name: LocateMethod
    requires_calibration: bool
    requires_depth: bool
    requires_sam3: bool
    min_calibrated_cameras: int
    requires_methods: tuple[LocateMethod, ...] = ()
    requires_single_camera: bool = False


LOCATE_METHOD_META: Mapping[LocateMethod, LocateMethodMeta] = MappingProxyType({
    "segment": LocateMethodMeta(
        name="segment",
        requires_calibration=False,
        requires_depth=False,
        requires_sam3=True,
        min_calibrated_cameras=0,
        requires_methods=(),
        requires_single_camera=True,
    ),
    "pixels": LocateMethodMeta(
        name="pixels",
        requires_calibration=True,
        requires_depth=True,
        requires_sam3=False,
        min_calibrated_cameras=1,
        requires_methods=(),
        requires_single_camera=True,
    ),
    "triangulate": LocateMethodMeta(
        name="triangulate",
        requires_calibration=True,
        requires_depth=False,
        requires_sam3=False,
        min_calibrated_cameras=1,
        requires_methods=(),
        requires_single_camera=False,
    ),
    "epipolar": LocateMethodMeta(
        name="epipolar",
        requires_calibration=True,
        requires_depth=False,
        requires_sam3=False,
        min_calibrated_cameras=1,
        requires_methods=("triangulate",),
        requires_single_camera=False,
    ),
    "project": LocateMethodMeta(
        name="project",
        requires_calibration=True,
        requires_depth=False,
        requires_sam3=False,
        min_calibrated_cameras=1,
        requires_methods=(),
        requires_single_camera=False,
    ),
})


# ---------------------------------------------------------------------------
# A. Agent side policies
# ---------------------------------------------------------------------------


class SdkToolsPolicy(CanonicalModel):
    mode: SdkToolsMode = "mcp_only"
    allow_capabilities: tuple[CapabilityName, ...] = ()
    allow_builtins: tuple[str, ...] = ()
    lockdown_native_sandbox: bool = True

    @field_validator("allow_builtins")
    @classmethod
    def _validate_builtin_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: list[str] = []
        for item in value:
            name = item.strip()
            if not name:
                raise ValueError("allow_builtins entries must be non-empty strings")
            cleaned.append(name)
        return tuple(dict.fromkeys(cleaned))


class CodexBackendOptions(CanonicalModel):
    isolated: bool = True
    base_prompt: Literal["robot", "default"] = "robot"
    web_search: Literal["disabled", "cached", "live"] = "disabled"
    mcp_timeout_s: StrictPositiveInt = 10800
    mcp_parallel_dispatch: bool = False


class ClaudeCodeBackendOptions(CanonicalModel):
    effort: Literal["inherit", "low", "medium", "high", "max"] = "inherit"
    max_budget_usd: StrictPositiveFloat | None = None


class ResolvedClaudeCodeBackendOptions(CanonicalModel):
    """Concrete Claude Code options with 'inherit' eliminated."""

    effort: ClaudeEffortLevel | None = None
    max_budget_usd: StrictPositiveFloat | None = None


class PiAgentBackendOptions(CanonicalModel):
    """Declarative Pi Coding Agent (`@earendil-works/pi-coding-agent`) runtime options."""

    thinking_level: Literal["inherit", "off", "minimal", "low", "medium", "high", "xhigh", "max"] = "inherit"
    binary: str | None = None
    startup_timeout_s: StrictPositiveFloat = 60.0
    mcp_timeout_s: StrictPositiveInt = 10800
    auto_compaction: bool | None = None

    @field_validator("binary")
    @classmethod
    def _validate_binary(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = value.strip()
        if not text:
            raise ValueError("pi_agent.binary must be a non-empty string when specified")
        return text


class ResolvedPiAgentBackendOptions(CanonicalModel):
    """Concrete Pi Coding Agent options with 'inherit' eliminated."""

    thinking_level: PiThinkingLevel = "off"
    binary: str | None = None
    startup_timeout_s: StrictPositiveFloat = 60.0
    mcp_timeout_s: StrictPositiveInt = 10800
    auto_compaction: bool | None = None


class AgentPolicy(CanonicalModel):
    backend: DeclaredAgentBackend = "auto"
    interaction_mode: InteractionMode = "tool_calling"
    sdk_tools: SdkToolsPolicy = Field(default_factory=SdkToolsPolicy)
    image_format: ImageFormat = "lossless_webp"
    codex: CodexBackendOptions = Field(default_factory=CodexBackendOptions)
    claude_code: ClaudeCodeBackendOptions = Field(default_factory=ClaudeCodeBackendOptions)
    pi_agent: Annotated[
        PiAgentBackendOptions,
        CanonicalMeta(omit_if_default=True),
    ] = Field(default_factory=PiAgentBackendOptions)


class ResolvedAgentPolicy(CanonicalModel):
    backend: AgentBackendName
    interaction_mode: InteractionMode = "tool_calling"
    sdk_tools: SdkToolsPolicy = Field(default_factory=SdkToolsPolicy)
    image_format: ImageFormat = "lossless_webp"
    codex: CodexBackendOptions = Field(default_factory=CodexBackendOptions)
    claude_code: ResolvedClaudeCodeBackendOptions = Field(default_factory=ResolvedClaudeCodeBackendOptions)
    pi_agent: Annotated[
        ResolvedPiAgentBackendOptions,
        CanonicalMeta(omit_if_default=True),
    ] = Field(default_factory=ResolvedPiAgentBackendOptions)


class PromptsPolicy(CanonicalModel):
    core_file: Annotated[
        str | None,
        CanonicalMeta(omit_if_default=True),
    ] = Field(
        default=None,
        description=(
            "Optional domain common-core Markdown file frozen into the bundle "
            "and prepended before system_files."
        ),
    )
    system_files: tuple[str, ...] = Field(
        default=(),
        description="Ordered workspace-relative or absolute Markdown files appended to the system prompt.",
    )
    hint: str | None = Field(
        default=None,
        description="Optional short inline guidance appended to the end of the system prompt after system_files.",
    )

    @field_validator("core_file")
    @classmethod
    def _validate_core_file(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = value.strip()
        if not text:
            raise ValueError("prompts.core_file must be a non-empty path or null")
        return text

    @field_validator("hint")
    @classmethod
    def _validate_hint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = value.strip()
        return text or None

    @field_validator("system_files")
    @classmethod
    def _validate_system_files(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: list[str] = []
        for item in value:
            text = item.strip()
            if not text:
                raise ValueError("prompts.system_files entries must be non-empty paths")
            cleaned.append(text)
        return tuple(cleaned)


class SkillsPolicy(CanonicalModel):
    enabled: bool = True
    writing: bool = False
    root: str = "context/skills"
    disclosure_mode: DisclosureMode = "mcp_unified"
    auto_filter_by_capabilities: bool = True
    select: Literal["all"] | tuple[str, ...] = ()
    event_routing: Annotated[bool, CanonicalMeta(omit_if_default=True)] = False

    @field_validator("root")
    @classmethod
    def _validate_root(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("skills.root must be non-empty")
        return text

    @field_validator("select")
    @classmethod
    def _validate_select(cls, value: Literal["all"] | tuple[str, ...]) -> Literal["all"] | tuple[str, ...]:
        if value == "all":
            return value
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            text = item.strip()
            if not text:
                raise ValueError("skills.select entries must be non-empty")
            if text in seen:
                raise ValueError(f"Duplicate entry in skills.select: {text!r}")
            seen.add(text)
            cleaned.append(text)
        return tuple(cleaned)


class _LocateOptions(CanonicalModel):
    enabled: bool = True
    sam3: bool = False
    epipolar_guidance: Annotated[bool, CanonicalMeta(omit_if_default=True)] = False


class LocateToolConfig(_LocateOptions):
    methods: Literal["auto"] | tuple[LocateMethod, ...] = "auto"


class ResolvedLocateToolConfig(_LocateOptions):
    """Concrete locate tool configuration with 'auto' eliminated."""

    methods: tuple[LocateMethod, ...] = ()


class MoveToolConfig(CanonicalModel):
    enabled: bool = True
    max_steps_per_call: Annotated[int, Field(ge=1, le=200), BeforeValidator(reject_bool_as_int)] = 24


class CropZoomToolConfig(CanonicalModel):
    canonical_collapse_to_bool: ClassVar[bool] = True

    enabled: bool = False
    batch_boxes: bool = False

    @model_validator(mode="after")
    def _validate_batch_boxes(self) -> CropZoomToolConfig:
        if self.batch_boxes and not self.enabled:
            raise ValueError(
                "mcp_tools.crop_zoom.batch_boxes requires mcp_tools.crop_zoom.enabled=true"
            )
        return self

    def __bool__(self) -> bool:
        return self.enabled


def _resolve_locate_config(
    locate: LocateToolConfig,
    resolved_sensors: Any,
) -> ResolvedLocateToolConfig:
    if not locate.enabled:
        return ResolvedLocateToolConfig(
            enabled=False,
            methods=(),
            sam3=locate.sam3,
            epipolar_guidance=locate.epipolar_guidance,
        )
    if locate.methods == "auto":
        methods: list[LocateMethod] = []
        if locate.sam3:
            methods.append("segment")
        if (
            resolved_sensors.depth
            and resolved_sensors.calibration.intrinsics
            and resolved_sensors.calibration.extrinsics
        ):
            methods.append("pixels")
        elif (
            resolved_sensors.calibration.intrinsics
            and resolved_sensors.calibration.extrinsics
            and len(resolved_sensors.cameras) >= 2
        ):
            methods.append("triangulate")
        if not methods:
            raise ValueError(
                "mcp_tools.locate is enabled with methods='auto', but no locate method is feasible "
                "under resolved sensors/sam3; disable locate or enable calibration/depth/sam3."
            )
        return ResolvedLocateToolConfig(
            enabled=True,
            methods=tuple(methods),
            sam3=locate.sam3,
            epipolar_guidance=locate.epipolar_guidance,
        )
    if not locate.methods:
        raise ValueError("mcp_tools.locate.methods cannot be empty when locate.enabled is true")
    return ResolvedLocateToolConfig(
        enabled=True,
        methods=tuple(dict.fromkeys(locate.methods)),
        sam3=locate.sam3,
        epipolar_guidance=locate.epipolar_guidance,
    )


def _validate_locate_invariants(locate: ResolvedLocateToolConfig, resolved: Any) -> None:
    if locate.epipolar_guidance and (not locate.enabled or "triangulate" not in locate.methods):
        raise ValueError("epipolar_guidance requires an enabled triangulate method")
    if not locate.enabled:
        return
    if not locate.methods:
        raise ValueError("mcp_tools.locate.methods cannot be empty when locate.enabled is true")
    cal = resolved.sensors.calibration
    methods = set(locate.methods)
    has_full_calibration = bool(cal.intrinsics and cal.extrinsics)
    calibrated_count = len(resolved.sensors.cameras) if has_full_calibration else 0
    for method_name in locate.methods:
        meta = LOCATE_METHOD_META.get(method_name)
        if meta is None:
            raise ValueError(f"Unknown locate method: {method_name!r}")
        if meta.requires_sam3 and not locate.sam3:
            raise ValueError(
                f"mcp_tools.locate.methods includes {method_name!r} but locate.sam3 is false"
            )
        if meta.requires_depth and not resolved.sensors.depth:
            raise ValueError(
                f"mcp_tools.locate.methods includes {method_name!r} but sensors.depth is false"
            )
        if meta.requires_calibration and not has_full_calibration:
            raise ValueError(
                f"mcp_tools.locate.methods includes {method_name!r} but camera calibration is disabled"
            )
        if calibrated_count < meta.min_calibrated_cameras:
            raise ValueError(
                f"mcp_tools.locate.methods includes {method_name!r} which requires at least "
                f"{meta.min_calibrated_cameras} calibrated camera(s), got {calibrated_count}"
            )
        for dep in meta.requires_methods:
            if dep not in methods:
                raise ValueError(
                    f"mcp_tools.locate.methods includes {method_name!r} which requires {dep!r}"
                )


def _validate_locate_env(locate: ResolvedLocateToolConfig, actual_capabilities: Any) -> None:
    if locate.enabled and locate.sam3 and not actual_capabilities.has_sam3:
        raise ValueError("Resolved harness enables locate.sam3, but SAM3 perception service is unavailable")


def _finish_exposed_names(val: Any, episode: Any) -> tuple[str, ...]:
    if not val:
        return ()
    if episode is not None and is_agent_finish_chain(episode):
        return ("finish", "submit_subtask")
    return ("finish",)


BASELINE_V2_TOOL_CONFIG_SPECS: tuple[ToolConfigSpec, ...] = (
    ToolConfigSpec(name="view_env_state", default_enabled=True, is_baseline_v2=True),
    ToolConfigSpec(name="capture_scene", default_enabled=True, is_baseline_v2=True),
    ToolConfigSpec(
        name="locate",
        options_model=LocateToolConfig,
        resolved_model=ResolvedLocateToolConfig,
        default_enabled=True,
        is_baseline_v2=True,
        resolve_fn=_resolve_locate_config,
        validate_fn=_validate_locate_invariants,
        validate_env_fn=_validate_locate_env,
    ),
    ToolConfigSpec(
        name="crop_zoom",
        options_model=CropZoomToolConfig,
        default_enabled=False,
        is_baseline_v2=True,
    ),
    ToolConfigSpec(
        name="move",
        options_model=MoveToolConfig,
        default_enabled=True,
        is_baseline_v2=True,
    ),
    ToolConfigSpec(name="grasp", default_enabled=True, is_baseline_v2=True),
    ToolConfigSpec(name="release", default_enabled=True, is_baseline_v2=True),
    ToolConfigSpec(name="hold", default_enabled=True, is_baseline_v2=True),
    ToolConfigSpec(
        name="finish",
        default_enabled=True,
        is_baseline_v2=True,
        exposed_names_fn=_finish_exposed_names,
    ),
)


def baseline_tool_config_registry() -> ToolConfigRegistry:
    """Return a fresh registry populated with the 9 historical Harness v2 baseline tools."""
    return ToolConfigRegistry(BASELINE_V2_TOOL_CONFIG_SPECS)


def _default_for_tool_spec(spec: ToolConfigSpec, model_cls: type[BaseModel] | None) -> Any:
    if model_cls is None:
        return bool(spec.default_enabled)
    instance = model_cls()
    if (
        "enabled" in model_cls.model_fields
        and bool(getattr(instance, "enabled", False)) != bool(spec.default_enabled)
    ):
        return model_cls(enabled=spec.default_enabled)
    return instance


def _validate_tool_entry(spec: ToolConfigSpec, model_cls: type[BaseModel] | None, value: Any) -> Any:
    if model_cls is None:
        if not isinstance(value, bool):
            raise ValueError(f"mcp_tools.{spec.name} must be a boolean, got {value!r}")
        return value
    if isinstance(value, bool):
        return model_cls.model_validate({"enabled": value})
    if isinstance(value, model_cls):
        return value
    return model_cls.model_validate(value)


class _BaseMcpToolsPolicy(CanonicalModel):
    """Registry-driven MCP tools policy with declarative canonical hash projection."""

    entries: FrozenObjectMap = Field(default_factory=lambda: MappingProxyType({}))
    registry: ToolConfigRegistry = Field(
        default_factory=baseline_tool_config_registry,
        exclude=True,
        repr=False,
    )

    @classmethod
    def _model_for_spec(cls, spec: ToolConfigSpec) -> type[BaseModel] | None:
        raise NotImplementedError

    @model_validator(mode="before")
    @classmethod
    def _parse_flat_mapping(cls, data: Any, info: ValidationInfo) -> Any:
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise ValueError("mcp_tools must be a mapping")

        raw = dict(data)
        ctx_registry = (info.context or {}).get("tool_registry") if info.context else None
        explicit_registry = (
            raw.pop("registry", None)
            if isinstance(raw.get("registry"), ToolConfigRegistry)
            else None
        )
        # Explicitly supplied registries (even empty ToolConfigRegistry()) take precedence.
        if explicit_registry is not None:
            registry = explicit_registry
        elif ctx_registry is not None:
            registry = ctx_registry
        else:
            registry = baseline_tool_config_registry()

        if (
            "entries" in raw
            and set(raw.keys()) == {"entries"}
            and registry.get("entries") is None
            and isinstance(raw["entries"], Mapping)
        ):
            raw = dict(raw["entries"])

        unknown = [key for key in raw if registry.get(key) is None]
        if unknown:
            raise ValueError(f"Unknown mcp_tools entry: {unknown[0]!r}")

        validated: dict[str, Any] = {}
        for spec in registry.specs():
            model_cls = cls._model_for_spec(spec)
            if spec.name in raw:
                validated[spec.name] = _validate_tool_entry(spec, model_cls, raw[spec.name])
            else:
                validated[spec.name] = _default_for_tool_spec(spec, model_cls)
        return {"entries": MappingProxyType(validated), "registry": registry}

    @classmethod
    def from_entries(
        cls,
        entries: Mapping[str, Any],
        *,
        registry: ToolConfigRegistry,
    ) -> Any:
        return cls.model_validate(dict(entries), context={"tool_registry": registry})

    def config_for(self, name: str, default: Any = None) -> Any:
        return self.entries.get(name, default)

    def is_enabled(self, name: str) -> bool:
        spec = self.registry.get(name)
        val = self.entries.get(name)
        if val is None:
            return False
        if spec is not None:
            return spec.is_enabled(val)
        return val if isinstance(val, bool) else bool(getattr(val, "enabled", False))

    def __getattr__(self, name: str) -> Any:
        try:
            entries = object.__getattribute__(self, "entries")
        except AttributeError as exc:
            raise AttributeError(name) from exc
        if name in entries:
            return entries[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Any:
        if update:
            reserved = {"entries", "registry"}
            tool_updates = {k: v for k, v in update.items() if k not in reserved}
            other_updates = {k: v for k, v in update.items() if k in reserved}
            if tool_updates:
                reg = other_updates.get("registry", self.registry)
                new_entries = dict(other_updates.get("entries", self.entries))
                for key, val in tool_updates.items():
                    spec = reg.get(key)
                    if spec is None:
                        raise ValueError(f"Unknown mcp_tools entry: {key!r}")
                    model_cls = type(self)._model_for_spec(spec)
                    new_entries[key] = _validate_tool_entry(spec, model_cls, val)
                other_updates["entries"] = MappingProxyType(new_entries)
                update = other_updates
            elif "entries" in other_updates and not isinstance(other_updates["entries"], MappingProxyType):
                other_updates["entries"] = MappingProxyType(dict(other_updates["entries"]))
                update = other_updates
        return super().model_copy(update=update, deep=deep)

    def _lossless_project(
        self,
        *,
        mode: Literal["python", "json"] = "python",
        include: Any = None,
        exclude: Any = None,
        exclude_none: bool = False,
        exclude_unset: bool = False,
        exclude_defaults: bool = False,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for spec in self.registry.specs():
            if spec.name not in self.entries:
                continue
            keep, sub_include, sub_exclude = resolve_include_exclude(spec.name, include, exclude)
            if not keep:
                continue
            val = self.entries[spec.name]
            if exclude_none and val is None:
                continue
            out[spec.name] = lossless_harness_dict(
                val,
                mode=mode,
                include=sub_include,
                exclude=sub_exclude,
                exclude_none=exclude_none,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
            )
        return out

    def _canonical_project(
        self,
        *,
        mode: Literal["python", "json"] = "json",
        include: Any = None,
        exclude: Any = None,
        exclude_none: bool = False,
        exclude_unset: bool = False,
        exclude_defaults: bool = False,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for spec in self.registry.specs():
            if spec.name not in self.entries:
                continue
            keep, sub_include, sub_exclude = resolve_include_exclude(spec.name, include, exclude)
            if not keep:
                continue
            val = self.entries[spec.name]
            if not spec.is_baseline_v2 and not spec.is_enabled(val):
                continue
            if exclude_none and val is None:
                continue
            out[spec.name] = canonical_harness_dict(
                val,
                mode=mode,
                include=sub_include,
                exclude=sub_exclude,
                exclude_none=exclude_none,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
            )
        return out

    def dump_all_entries(self, *, mode: Literal["python", "json"] = "python") -> dict[str, Any]:
        """Serialize every registered entry (including disabled non-baseline options) for merge/override."""
        return self._lossless_project(mode=mode)

    def enabled_tool_names(self, *, episode: Any = None) -> frozenset[str]:
        enabled: set[str] = set()
        for spec in self.registry.specs():
            val = self.entries.get(spec.name)
            if val is None:
                continue
            enabled.update(spec.exposed_names(val, episode=episode))
        return frozenset(enabled)


class McpToolsPolicy(_BaseMcpToolsPolicy):
    @classmethod
    def _model_for_spec(cls, spec: ToolConfigSpec) -> type[BaseModel] | None:
        return spec.options_model


class ResolvedMcpToolsPolicy(_BaseMcpToolsPolicy):
    @classmethod
    def _model_for_spec(cls, spec: ToolConfigSpec) -> type[BaseModel] | None:
        return spec.resolved_model or spec.options_model


# ---------------------------------------------------------------------------
# B. Environment & observation side policies
# ---------------------------------------------------------------------------


class CalibrationPolicy(CanonicalModel):
    intrinsics: bool = True
    extrinsics: bool = True


class SensorsPolicy(CanonicalModel):
    cameras: Literal["inherit"] | tuple[str, ...] = "inherit"
    image_size: Literal["inherit"] | int = 320
    strict_image_size_check: bool = True
    depth: bool = False
    calibration: CalibrationPolicy = Field(default_factory=CalibrationPolicy)

    @field_validator("cameras")
    @classmethod
    def _validate_cameras(
        cls, value: Literal["inherit"] | tuple[str, ...]
    ) -> Literal["inherit"] | tuple[str, ...]:
        if value == "inherit":
            return value
        if not value:
            raise ValueError("sensors.cameras must be 'inherit' or a non-empty list of camera names")
        cleaned = tuple(item.strip() for item in value)
        if any(not item for item in cleaned):
            raise ValueError("sensors.cameras entries must be non-empty strings")
        return tuple(dict.fromkeys(cleaned))

    @field_validator("image_size", mode="before")
    @classmethod
    def _validate_image_size(cls, value: Any) -> Any:
        if is_bool_like(value):
            raise ValueError("sensors.image_size must be 'inherit' or a positive integer")
        if value != "inherit":
            if not isinstance(value, int) or value <= 0:
                raise ValueError("sensors.image_size must be 'inherit' or a positive integer")
        return value


class ResolvedSensorsPolicy(CanonicalModel):
    cameras: tuple[str, ...] = Field(min_length=1)
    image_size: StrictPositiveInt
    strict_image_size_check: bool = True
    depth: bool = False
    calibration: CalibrationPolicy = Field(default_factory=CalibrationPolicy)


def _yaml_off_literal(value: Any) -> Any:
    """Normalize PyYAML 1.1 unquoted `off` (parsed as False) back to 'off'."""
    if value is False:
        return "off"
    return value


class PresentationPolicy(CanonicalModel):
    mode: PresentationMode = "compact"
    calibration_delta: Annotated[CalibrationDeltaMode, BeforeValidator(_yaml_off_literal)] = "off"
    short_snapshot_ids: bool = True
    dedup_static_fields: Annotated[bool, CanonicalMeta(omit_if_default=True)] = False


# ---------------------------------------------------------------------------
# C. Runtime governance policies
# ---------------------------------------------------------------------------


class ContextWindowOptions(CanonicalModel):
    max_input_tokens: StrictPositiveInt | None = None
    target_input_tokens: StrictPositiveInt | None = None
    keep_recent_blocks: StrictNonNegInt = 4
    keep_observation_blocks: StrictNonNegInt = 1
    min_recent_tool_images: StrictNonNegInt = 3
    image_eviction_batch_size: StrictPositiveInt = 20
    min_recent_reasoning_items: Annotated[
        StrictNonNegInt | None,
        CanonicalMeta(omit_if_default=True),
    ] = None
    reasoning_eviction_batch_size: Annotated[
        StrictPositiveInt,
        CanonicalMeta(
            omit_when=lambda m: m.min_recent_reasoning_items is None
            and m.reasoning_eviction_batch_size == 8
        ),
    ] = 8
    ephemeral_image_tools: Annotated[
        tuple[str, ...],
        CanonicalMeta(omit_if_default=True),
    ] = ()
    ephemeral_image_scope: Annotated[
        Literal["turn", "state_version"],
        CanonicalMeta(omit_if_default=True),
    ] = "turn"

    @field_validator("ephemeral_image_tools", mode="before")
    @classmethod
    def _normalize_ephemeral_image_tools(cls, value: Any) -> tuple[str, ...]:
        if value is None or value == "":
            return ()
        if isinstance(value, str):
            raw = [part.strip() for part in value.split(",") if part.strip()]
        elif isinstance(value, (list, tuple)):
            raw = []
            for entry in value:
                if not isinstance(entry, str) or not entry.strip():
                    raise ValueError("ephemeral_image_tools entries must be non-empty strings")
                raw.append(entry.strip())
        else:
            raise ValueError("ephemeral_image_tools must be a list/tuple of tool names")
        return tuple(dict.fromkeys(raw))

    @model_validator(mode="after")
    def _validate_ephemeral_scope(self) -> ContextWindowOptions:
        if self.ephemeral_image_scope != "turn" and not self.ephemeral_image_tools:
            raise ValueError(
                "ephemeral_image_scope='state_version' requires non-empty ephemeral_image_tools"
            )
        return self


DETERMINISTIC_MEMORY_MODES = frozenset({"facts", "structured_facts", "native_pruning"})

_StrictRemainingRatio = Annotated[
    float,
    Field(ge=0.0, lt=1.0, allow_inf_nan=False),
    BeforeValidator(reject_bool_as_float),
]


class HeadPinConfig(StrictModel):
    """Pin head rounds until a specified tool fires or round/token caps are reached."""

    until_tool: str | None = None
    max_rounds: Annotated[int, Field(ge=0, le=8), BeforeValidator(reject_bool_as_int)] = 0
    max_tokens: StrictNonNegInt = 0

    @field_validator("until_tool")
    @classmethod
    def _validate_until_tool(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = value.strip()
        if not text:
            raise ValueError("pin_head.until_tool must be a non-empty tool name")
        return text

    @model_validator(mode="after")
    def _validate_head_pin(self) -> HeadPinConfig:
        if self.max_tokens > 0 and self.until_tool is None and self.max_rounds <= 0:
            raise ValueError("pin_head_max_tokens requires pin_head_until_tool or pin_head_max_rounds > 0")
        return self


class FixedRoundTrigger(StrictModel):
    """Fixed-round handoff trigger policy."""

    policy: Literal["fixed_round"] = "fixed_round"
    first_round: StrictPositiveInt = 24
    interval: StrictPositiveInt = 16
    keep_recent: StrictPositiveInt = 8
    note_interval: StrictPositiveInt = 4
    min_remaining_steps_for_handoff: StrictNonNegInt = 0
    min_remaining_ratio_for_handoff: _StrictRemainingRatio = 0.0

    @model_validator(mode="after")
    def _validate_fixed_round(self) -> FixedRoundTrigger:
        if self.first_round <= self.keep_recent:
            raise ValueError("first_round must exceed keep_recent")
        return self


class HighWaterMarkTrigger(StrictModel):
    """Token/image high-water-mark handoff trigger policy."""

    policy: Literal["high_water_mark"] = "high_water_mark"
    soft_input_tokens: StrictPositiveInt = 140_000
    hard_input_tokens: StrictPositiveInt = 180_000
    soft_images: StrictPositiveInt = 48
    hard_images: StrictPositiveInt = 64
    min_rounds_between_handoffs: StrictPositiveInt = 12
    keep_recent: StrictPositiveInt = 8
    keep_recent_max_tokens: StrictNonNegInt = 0
    min_keep_recent: StrictPositiveInt = 3
    min_remaining_steps_for_handoff: StrictNonNegInt = 0
    min_remaining_ratio_for_handoff: _StrictRemainingRatio = 0.0
    head_pin: HeadPinConfig = Field(default_factory=HeadPinConfig)

    @model_validator(mode="after")
    def _validate_water_marks(self) -> HighWaterMarkTrigger:
        if self.soft_input_tokens >= self.hard_input_tokens:
            raise ValueError("soft_input_tokens must be strictly less than hard_input_tokens")
        if self.soft_images >= self.hard_images:
            raise ValueError("soft_images must be strictly less than hard_images")
        if self.head_pin.max_tokens > 0 and self.head_pin.max_tokens >= self.soft_input_tokens // 2:
            raise ValueError("pin_head_max_tokens must be strictly less than soft_input_tokens // 2")
        if self.keep_recent_max_tokens > 0:
            if self.min_keep_recent > self.keep_recent:
                raise ValueError("min_keep_recent must be <= keep_recent when keep_recent_max_tokens > 0")
            if self.keep_recent_max_tokens >= self.soft_input_tokens:
                raise ValueError("keep_recent_max_tokens must be strictly less than soft_input_tokens")
        elif self.min_keep_recent != 3:
            raise ValueError("min_keep_recent requires keep_recent_max_tokens > 0")
        return self


TriggerConfig = Annotated[
    FixedRoundTrigger | HighWaterMarkTrigger,
    Field(discriminator="policy"),
]


class KeyframeRetentionConfig(StrictModel):
    """Keyframe retention policy across handoffs."""

    preserve_initial_frame: bool = False
    max_keyframes: StrictPositiveInt | None = None
    max_milestone_keyframes: StrictNonNegInt = 0


class AuxLlmConfig(StrictModel):
    """Auxiliary LLM settings used by notes/summary memory modes."""

    aux_model: str = Field(default="deepseek-flash", min_length=1)
    aux_effort: Literal["none", "low", "high"] = "none"
    aux_max_output_tokens: StrictPositiveInt = 4096

    @model_validator(mode="before")
    @classmethod
    def _accept_short_aliases(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        if any(k in data for k in ("model", "effort", "max_output_tokens")):
            out = dict(data)
            if "model" in out and "aux_model" not in out:
                out["aux_model"] = out.pop("model")
            if "effort" in out and "aux_effort" not in out:
                out["aux_effort"] = out.pop("effort")
            if "max_output_tokens" in out and "aux_max_output_tokens" not in out:
                out["aux_max_output_tokens"] = out.pop("max_output_tokens")
            return out
        return data


_STRICT_POSITIVE_INT_ADAPTER: TypeAdapter[int] = TypeAdapter(StrictPositiveInt)
_STRICT_NON_NEG_INT_ADAPTER: TypeAdapter[int] = TypeAdapter(StrictNonNegInt)

_STRUCTURED_MEMORY_KEYS = frozenset({"mode", "trigger", "keyframes", "aux", "card_layout"})
_TRIGGER_FLAT_MEMORY_KEYS = frozenset({
    "trigger_policy",
    "first_round",
    "interval",
    "keep_recent",
    "keep_recent_max_tokens",
    "min_keep_recent",
    "note_interval",
    "soft_input_tokens",
    "hard_input_tokens",
    "soft_images",
    "hard_images",
    "min_rounds_between_handoffs",
    "min_remaining_steps_for_handoff",
    "min_remaining_ratio_for_handoff",
    "pin_head_until_tool",
    "pin_head_max_rounds",
    "pin_head_max_tokens",
})
_KEYFRAMES_FLAT_MEMORY_KEYS = frozenset({
    "preserve_initial_frame",
    "max_keyframes",
    "max_milestone_keyframes",
})
_AUX_FLAT_MEMORY_KEYS = frozenset({
    "aux_model",
    "aux_effort",
    "aux_max_output_tokens",
})
_LEGACY_FLAT_MEMORY_KEYS = (
    _TRIGGER_FLAT_MEMORY_KEYS | _KEYFRAMES_FLAT_MEMORY_KEYS | _AUX_FLAT_MEMORY_KEYS
)


def _validate_fixed_round_legacy_flat(raw: Mapping[str, Any]) -> None:
    """Validate inactive high-water-mark keys supplied in a legacy-flat fixed_round memory dict."""
    hwm_bound_keys = (
        "soft_input_tokens",
        "hard_input_tokens",
        "soft_images",
        "hard_images",
        "min_rounds_between_handoffs",
    )
    if any(k in raw for k in hwm_bound_keys):
        HighWaterMarkTrigger.model_validate({
            "policy": "high_water_mark",
            "soft_input_tokens": raw.get("soft_input_tokens", 140_000),
            "hard_input_tokens": raw.get("hard_input_tokens", 180_000),
            "soft_images": raw.get("soft_images", 48),
            "hard_images": raw.get("hard_images", 64),
            "min_rounds_between_handoffs": raw.get("min_rounds_between_handoffs", 12),
        })
    if raw.get("pin_head_until_tool") is not None:
        raise ValueError("pin_head_until_tool requires trigger_policy='high_water_mark'")
    for field_name, positive_msg in (
        ("pin_head_max_rounds", "pin_head_max_rounds requires trigger_policy='high_water_mark'"),
        ("pin_head_max_tokens", "pin_head_max_tokens requires pin_head_until_tool or pin_head_max_rounds > 0"),
        ("keep_recent_max_tokens", "keep_recent_max_tokens requires trigger_policy='high_water_mark'"),
    ):
        if field_name not in raw:
            continue
        parsed_val = _STRICT_NON_NEG_INT_ADAPTER.validate_python(raw[field_name])
        if parsed_val > 0:
            raise ValueError(positive_msg)
    if "min_keep_recent" in raw:
        parsed_min_kr = _STRICT_POSITIVE_INT_ADAPTER.validate_python(raw["min_keep_recent"])
        if parsed_min_kr != 3:
            raise ValueError("min_keep_recent requires keep_recent_max_tokens > 0")


def _validate_hwm_legacy_flat(raw: Mapping[str, Any]) -> None:
    """Validate inactive fixed_round keys supplied in a legacy-flat high_water_mark memory dict."""
    for field_name in ("first_round", "interval", "note_interval"):
        if field_name in raw:
            _STRICT_POSITIVE_INT_ADAPTER.validate_python(raw[field_name])


def _build_legacy_trigger_dict(raw: Mapping[str, Any], policy: str) -> dict[str, Any]:
    if policy == "fixed_round":
        _validate_fixed_round_legacy_flat(raw)
        fixed_keys = (
            "first_round",
            "interval",
            "keep_recent",
            "note_interval",
            "min_remaining_steps_for_handoff",
            "min_remaining_ratio_for_handoff",
        )
        return {"policy": "fixed_round", **{k: raw[k] for k in fixed_keys if k in raw}}

    _validate_hwm_legacy_flat(raw)
    hwm_keys = (
        "soft_input_tokens",
        "hard_input_tokens",
        "soft_images",
        "hard_images",
        "min_rounds_between_handoffs",
        "keep_recent",
        "keep_recent_max_tokens",
        "min_keep_recent",
        "min_remaining_steps_for_handoff",
        "min_remaining_ratio_for_handoff",
    )
    trigger_dict: dict[str, Any] = {
        "policy": "high_water_mark",
        **{k: raw[k] for k in hwm_keys if k in raw},
    }
    head_pin_map = (
        ("pin_head_until_tool", "until_tool"),
        ("pin_head_max_rounds", "max_rounds"),
        ("pin_head_max_tokens", "max_tokens"),
    )
    head_pin = {dst: raw[src] for src, dst in head_pin_map if src in raw}
    if head_pin:
        trigger_dict["head_pin"] = head_pin
    return trigger_dict


def normalize_memory_dict(
    raw: Mapping[str, Any],
    *,
    default_policy: str = "fixed_round",
    partial_override: bool = False,
) -> dict[str, Any]:
    """Normalize a legacy-flat execution.memory mapping into structured {mode, trigger, keyframes, aux, card_layout}.

    When ``partial_override=True`` (used during harness dict merging), missing ``mode`` or
    trigger keys are omitted rather than defaulted so base fields remain intact.
    """
    data = dict(raw)
    has_structured = any(k in data for k in ("trigger", "keyframes", "aux"))
    flat_present = [k for k in data if k in _LEGACY_FLAT_MEMORY_KEYS]
    if not flat_present:
        return data
    if has_structured:
        raise ValueError(
            f"Cannot mix nested memory sections with legacy flat keys: {sorted(flat_present)}"
        )
    if any(k not in _STRUCTURED_MEMORY_KEYS and k not in _LEGACY_FLAT_MEMORY_KEYS for k in data):
        # Let Pydantic extra='forbid' report unknown fields with standard error details.
        return data

    policy = data.get("trigger_policy", default_policy)
    if policy not in ("fixed_round", "high_water_mark"):
        raise ValueError(f"Unsupported trigger_policy: {policy!r}")

    structured: dict[str, Any] = {}
    if "mode" in data:
        structured["mode"] = data["mode"]
    elif not partial_override:
        structured["mode"] = None

    has_trigger_flat = any(k in data for k in _TRIGGER_FLAT_MEMORY_KEYS)
    if has_trigger_flat or not partial_override:
        structured["trigger"] = _build_legacy_trigger_dict(data, policy)

    keyframes_dict = {k: data[k] for k in _KEYFRAMES_FLAT_MEMORY_KEYS if k in data}
    if keyframes_dict:
        structured["keyframes"] = keyframes_dict
    aux_dict = {k: data[k] for k in _AUX_FLAT_MEMORY_KEYS if k in data}
    if aux_dict:
        structured["aux"] = aux_dict
    if "card_layout" in data:
        structured["card_layout"] = data["card_layout"]
    return structured


class MemoryOptions(CanonicalModel):
    """Mode-structured memory context policy with backward-compatible flat YAML coercion."""

    mode: Literal["facts", "structured_facts", "native_pruning", "notes", "summary"]
    trigger: TriggerConfig = Field(default_factory=FixedRoundTrigger)
    keyframes: KeyframeRetentionConfig = Field(default_factory=KeyframeRetentionConfig)
    aux: AuxLlmConfig = Field(default_factory=AuxLlmConfig)
    card_layout: Literal["text_then_frames", "interleaved_timeline"] = Field(
        default="text_then_frames",
        description=(
            "Handoff card layout for structured_facts mode: "
            "'text_then_frames' (legacy summary card followed by trailing keyframes) or "
            "'interleaved_timeline' (top state/anchor/taboo overview followed by a "
            "chronological timeline with keyframes interleaved next to their events)."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_legacy_flat_memory(cls, data: Any) -> Any:
        if isinstance(data, cls) or not isinstance(data, Mapping):
            return data
        return normalize_memory_dict(data, default_policy="fixed_round", partial_override=False)

    @model_validator(mode="after")
    def _validate_mode_invariants(self) -> MemoryOptions:
        if self.mode == "notes":
            if not isinstance(self.trigger, FixedRoundTrigger):
                raise ValueError("trigger_policy='high_water_mark' does not support mode='notes'")
            if (
                (self.trigger.first_round - self.trigger.keep_recent) % self.trigger.note_interval
                or self.trigger.interval % self.trigger.note_interval
            ):
                raise ValueError("note_interval must align with every expired prefix boundary")
        if self.card_layout != "text_then_frames" and self.mode != "structured_facts":
            raise ValueError("card_layout='interleaved_timeline' requires mode='structured_facts'")
        return self

    # ---- Read-only legacy flat attribute accessors (used by runtime/context/policies/memory.py) ----

    @property
    def trigger_policy(self) -> Literal["fixed_round", "high_water_mark"]:
        return self.trigger.policy

    @property
    def first_round(self) -> int:
        return self.trigger.first_round if isinstance(self.trigger, FixedRoundTrigger) else 24

    @property
    def interval(self) -> int:
        return self.trigger.interval if isinstance(self.trigger, FixedRoundTrigger) else 16

    @property
    def keep_recent(self) -> int:
        return self.trigger.keep_recent

    @property
    def keep_recent_max_tokens(self) -> int:
        return self.trigger.keep_recent_max_tokens if isinstance(self.trigger, HighWaterMarkTrigger) else 0

    @property
    def min_keep_recent(self) -> int:
        return self.trigger.min_keep_recent if isinstance(self.trigger, HighWaterMarkTrigger) else 3

    @property
    def note_interval(self) -> int:
        return self.trigger.note_interval if isinstance(self.trigger, FixedRoundTrigger) else 4

    @property
    def soft_input_tokens(self) -> int:
        return self.trigger.soft_input_tokens if isinstance(self.trigger, HighWaterMarkTrigger) else 140_000

    @property
    def hard_input_tokens(self) -> int:
        return self.trigger.hard_input_tokens if isinstance(self.trigger, HighWaterMarkTrigger) else 180_000

    @property
    def soft_images(self) -> int:
        return self.trigger.soft_images if isinstance(self.trigger, HighWaterMarkTrigger) else 48

    @property
    def hard_images(self) -> int:
        return self.trigger.hard_images if isinstance(self.trigger, HighWaterMarkTrigger) else 64

    @property
    def min_rounds_between_handoffs(self) -> int:
        return self.trigger.min_rounds_between_handoffs if isinstance(self.trigger, HighWaterMarkTrigger) else 12

    @property
    def preserve_initial_frame(self) -> bool:
        return self.keyframes.preserve_initial_frame

    @property
    def max_keyframes(self) -> int | None:
        return self.keyframes.max_keyframes

    @property
    def max_milestone_keyframes(self) -> int:
        return self.keyframes.max_milestone_keyframes

    @property
    def min_remaining_steps_for_handoff(self) -> int:
        return self.trigger.min_remaining_steps_for_handoff

    @property
    def min_remaining_ratio_for_handoff(self) -> float:
        return self.trigger.min_remaining_ratio_for_handoff

    @property
    def pin_head_until_tool(self) -> str | None:
        return self.trigger.head_pin.until_tool if isinstance(self.trigger, HighWaterMarkTrigger) else None

    @property
    def pin_head_max_rounds(self) -> int:
        return self.trigger.head_pin.max_rounds if isinstance(self.trigger, HighWaterMarkTrigger) else 0

    @property
    def pin_head_max_tokens(self) -> int:
        return self.trigger.head_pin.max_tokens if isinstance(self.trigger, HighWaterMarkTrigger) else 0

    @property
    def aux_model(self) -> str:
        return self.aux.aux_model

    @property
    def aux_effort(self) -> Literal["none", "low", "high"]:
        return self.aux.aux_effort

    @property
    def aux_max_output_tokens(self) -> int:
        return self.aux.aux_max_output_tokens

    def _canonical_project(
        self,
        *,
        mode: Literal["python", "json"] = "json",
        include: Any = None,
        exclude: Any = None,
        exclude_none: bool = False,
        exclude_unset: bool = False,
        exclude_defaults: bool = False,
    ) -> dict[str, Any]:
        """Project to exact legacy flat canonical dict so flat & nested configs hash identically."""
        del mode, exclude_unset, exclude_defaults
        data: dict[str, Any] = {
            "mode": self.mode,
            "first_round": self.first_round,
            "interval": self.interval,
            "keep_recent": self.keep_recent,
            "note_interval": self.note_interval,
            "aux_model": self.aux_model,
            "aux_effort": self.aux_effort,
            "aux_max_output_tokens": self.aux_max_output_tokens,
        }
        optional_fields: tuple[tuple[str, Any, Any], ...] = (
            ("trigger_policy", self.trigger_policy, "fixed_round"),
            ("keep_recent_max_tokens", self.keep_recent_max_tokens, 0),
            ("min_keep_recent", self.min_keep_recent, 3),
            ("soft_input_tokens", self.soft_input_tokens, 140_000),
            ("hard_input_tokens", self.hard_input_tokens, 180_000),
            ("soft_images", self.soft_images, 48),
            ("hard_images", self.hard_images, 64),
            ("min_rounds_between_handoffs", self.min_rounds_between_handoffs, 12),
            ("preserve_initial_frame", self.preserve_initial_frame, False),
            ("max_keyframes", self.max_keyframes, None),
            ("min_remaining_steps_for_handoff", self.min_remaining_steps_for_handoff, 0),
            ("min_remaining_ratio_for_handoff", self.min_remaining_ratio_for_handoff, 0.0),
            ("max_milestone_keyframes", self.max_milestone_keyframes, 0),
            ("pin_head_until_tool", self.pin_head_until_tool, None),
            ("pin_head_max_rounds", self.pin_head_max_rounds, 0),
            ("pin_head_max_tokens", self.pin_head_max_tokens, 0),
            ("card_layout", self.card_layout, "text_then_frames"),
        )
        for key, value, default in optional_fields:
            if value != default:
                data[key] = value

        if include is not None or exclude is not None or exclude_none:
            filtered: dict[str, Any] = {}
            for k, v in data.items():
                keep, _, _ = resolve_include_exclude(k, include, exclude)
                if not keep:
                    continue
                if exclude_none and v is None:
                    continue
                filtered[k] = v
            return filtered
        return data


class ExecutionPolicy(CanonicalModel):
    tool_return_mode: ToolReturnMode = "immediate"
    resource_scheduling: ResourceScheduling = "per-resource"
    model_parallel_tool_calls: bool = True
    max_turns: StrictNonNegInt = 0
    episode_timeout_s: StrictNonNegInt = 10800
    observation_profile: str = "none"
    context_policy: ContextPolicyName = "identity"
    context_options: ContextWindowOptions = Field(default_factory=ContextWindowOptions)
    memory: Annotated[MemoryOptions | None, CanonicalMeta(omit_if_default=True)] = None
    working_state: Annotated[
        bool,
        CanonicalMeta(omit_if_default=True),
    ] = Field(
        default=False,
        description=(
            "Enable deterministic Tier-1 online working state tail alerts "
            "(repeated motion failure/empty grasp taboo ledger and stale 3D anchor tracking). "
            "Append-only on tool receipts; zero KV-cache prefix mutation."
        ),
    )
    stop_on_episode_ended: Annotated[
        bool,
        CanonicalMeta(omit_if_default=True),
    ] = Field(
        default=False,
        description=(
            "Stop the agent loop immediately once any tool response reports that the "
            "environment episode has ended natively (state.ended=true, remaining_steps=0, "
            "or feedback.stop_reason='native_end'), instead of waiting for an explicit finish call."
        ),
    )

    @model_validator(mode="after")
    def validate_memory(self) -> ExecutionPolicy:
        if (self.context_policy == "memory") != (self.memory is not None):
            raise ValueError("execution.memory is required exactly for context_policy=memory")
        return self


class GuardrailsPolicy(CanonicalModel):
    require_observation_after_motion: bool = False
    oracle_require_native_ended: bool = False
    max_stagnant_calls: StrictPositiveInt | None = None


class TelemetryPolicy(CanonicalModel):
    level: Annotated[TelemetryLevel, BeforeValidator(_yaml_off_literal)] = "standard"
    save_exchanges: bool = True
    strict_startup_audit: bool = True


# ---------------------------------------------------------------------------
# Top-level lifecycle models:
#   HarnessSpec (declared) -> ResolvedHarness (concrete)
#   -> FrozenHarnessBundle (immutable on-disk contract) -> EffectiveHarness (post-startup facts)
# ---------------------------------------------------------------------------


class HarnessSpec(CanonicalModel):
    """User-declared protocol spec (schema_version: 2). May contain auto/inherit."""

    schema_version: Literal[2] = 2
    name: str = Field(min_length=1)
    description: str = ""
    # A. Agent side
    agent: AgentPolicy = Field(default_factory=AgentPolicy)
    prompts: PromptsPolicy = Field(default_factory=PromptsPolicy)
    skills: SkillsPolicy = Field(default_factory=SkillsPolicy)
    mcp_tools: McpToolsPolicy = Field(default_factory=McpToolsPolicy)
    # B. Environment & observation side
    sensors: SensorsPolicy = Field(default_factory=SensorsPolicy)
    presentation: PresentationPolicy = Field(default_factory=PresentationPolicy)
    # C. Runtime governance side
    execution: ExecutionPolicy = Field(default_factory=ExecutionPolicy)
    guardrails: GuardrailsPolicy = Field(default_factory=GuardrailsPolicy)
    telemetry: TelemetryPolicy = Field(default_factory=TelemetryPolicy)

    @model_validator(mode="before")
    @classmethod
    def _ensure_mcp_tools_uses_context_registry(cls, data: Any, info: ValidationInfo) -> Any:
        if (
            isinstance(data, Mapping)
            and "mcp_tools" not in data
            and info.context
            and info.context.get("tool_registry") is not None
        ):
            copied = dict(data)
            copied["mcp_tools"] = {}
            return copied
        return data


class EffectiveBackendPolicy(CanonicalModel):
    """Backend-resolved native tool permissions and execution constraints."""

    backend: AgentBackendName
    sdk_tools_mode: SdkToolsMode
    allowed_native_tools: tuple[str, ...] = ()
    lockdown_native_sandbox: bool = True
    can_execute_shell: bool = False
    can_read_files: bool = False
    can_read_native_skills: bool = False
    resolved_claude_effort: ClaudeEffortLevel | None = None
    resolved_pi_thinking_level: Annotated[
        PiThinkingLevel | None,
        CanonicalMeta(omit_if_default=True),
    ] = None
    notes: tuple[str, ...] = ()


class ResolvedHarness(CanonicalModel):
    """Fully concrete pre-launch configuration: no auto/inherit remains."""

    schema_version: Literal[2] = 2
    coord_convention: Literal["xy_abs_wh"] = "xy_abs_wh"
    name: str = Field(min_length=1)
    description: str = ""
    agent: ResolvedAgentPolicy
    backend_policy: EffectiveBackendPolicy
    prompts: PromptsPolicy
    skills: SkillsPolicy
    mcp_tools: ResolvedMcpToolsPolicy
    sensors: ResolvedSensorsPolicy
    presentation: PresentationPolicy
    execution: ExecutionPolicy
    guardrails: GuardrailsPolicy
    telemetry: TelemetryPolicy


class FrozenAssetEntry(CanonicalModel):
    """One immutable file copied into frozen_assets/."""

    kind: Literal["prompt", "skill", "skill_reference"]
    logical_id: str
    frozen_relpath: str
    sha256: str = Field(min_length=64, max_length=64)
    size_bytes: StrictNonNegInt


class FrozenAssetManifest(CanonicalModel):
    """Path-independent inventory of frozen prompt and skill assets."""

    format_version: Literal[1] = BUNDLE_FORMAT_VERSION
    core_prompt: Annotated[FrozenAssetEntry | None, CanonicalMeta(omit_if_default=True)] = None
    prompt_files: tuple[FrozenAssetEntry, ...] = ()
    skill_files: tuple[FrozenAssetEntry, ...] = ()
    selected_skills: tuple[str, ...] = ()


class FrozenHarnessBundle(CanonicalModel):
    """On-disk frozen contract shared between exp_runner, Supervisor, and Evaluator."""

    bundle_format_version: Literal[1] = BUNDLE_FORMAT_VERSION
    harness_sha256: str = Field(min_length=64, max_length=64)
    resolved: ResolvedHarness
    assets: FrozenAssetManifest = Field(default_factory=FrozenAssetManifest)


class EffectiveCapabilities(CanonicalModel):
    """Actual environment sensor/hardware capabilities observed after startup."""

    cameras: tuple[str, ...] = ()
    # Internal per-camera rendered sizes in explicit (height, width) order.
    camera_image_sizes_hw: FrozenSizeMap = Field(default_factory=lambda: MappingProxyType({}))
    depth_cameras: tuple[str, ...] = ()
    calibrated_cameras: tuple[str, ...] = ()
    arm_count: StrictNonNegInt = 1
    has_depth: bool = False
    has_calibration: bool = False
    has_intrinsics: bool | None = None
    has_extrinsics: bool | None = None
    has_sam3: bool = False
    # Runtime capability flags for L3 skill/reference gating.
    has_metric_opening: bool = False
    has_file_tools: bool = False
    locate_methods: tuple[str, ...] = ()

    def capability_tags(self) -> frozenset[str]:
        tags: set[str] = set()
        if self.has_depth:
            tags.add("depth")
        extrinsics = self.has_extrinsics if self.has_extrinsics is not None else self.has_calibration
        if extrinsics:
            tags.add("calibrated_pose")
        if self.arm_count >= 2:
            tags.add("bimanual")
        if self.has_sam3:
            tags.add("sam3")
        if self.has_metric_opening:
            tags.add("metric_opening")
        if self.has_file_tools:
            tags.add("file_tools")
        for method in ("epipolar", "project"):
            if method in self.locate_methods:
                tags.add(method)
        return frozenset(tags)


class EffectiveHarness(CanonicalModel):
    """Post-startup empirical record written to session_dir/effective_harness.json."""

    bundle_format_version: Literal[1] = BUNDLE_FORMAT_VERSION
    coord_convention: str = "xy_abs_wh"
    resolved_harness_sha256: str
    effective_tools_sha256: str
    effective_prompt_sha256: str
    capabilities: EffectiveCapabilities
    visible_mcp_tools: tuple[str, ...] = ()
    allowed_native_tools: tuple[str, ...] = ()
    effective_skills: tuple[str, ...] = ()
    filtered_out_skills: FrozenStrMap = Field(default_factory=lambda: MappingProxyType({}))
    oracle_assisted: bool = False
    provenance: FrozenAnyMap = Field(default_factory=lambda: MappingProxyType({}))


__all__ = [
    "AgentBackendName",
    "AgentPolicy",
    "AuxLlmConfig",
    "BASELINE_V2_TOOL_CONFIG_SPECS",
    "BUNDLE_FORMAT_VERSION",
    "CalibrationDeltaMode",
    "CalibrationPolicy",
    "CapabilityName",
    "ClaudeCodeBackendOptions",
    "ClaudeEffortLevel",
    "CodexBackendOptions",
    "ContextPolicyName",
    "ContextWindowOptions",
    "CropZoomToolConfig",
    "DETERMINISTIC_MEMORY_MODES",
    "DeclaredAgentBackend",
    "DisclosureMode",
    "EffectiveBackendPolicy",
    "EffectiveCapabilities",
    "EffectiveHarness",
    "ExecutionPolicy",
    "FixedRoundTrigger",
    "FrozenAssetEntry",
    "FrozenAssetManifest",
    "FrozenHarnessBundle",
    "GuardrailsPolicy",
    "HarnessSpec",
    "HeadPinConfig",
    "HighWaterMarkTrigger",
    "ImageFormat",
    "InteractionMode",
    "KeyframeRetentionConfig",
    "LOCATE_METHOD_META",
    "LocateMethod",
    "LocateMethodMeta",
    "LocateToolConfig",
    "McpToolsPolicy",
    "MemoryOptions",
    "MoveToolConfig",
    "PresentationMode",
    "PresentationPolicy",
    "PromptsPolicy",
    "ResolvedAgentPolicy",
    "ResolvedClaudeCodeBackendOptions",
    "ResolvedHarness",
    "ResolvedLocateToolConfig",
    "ResolvedMcpToolsPolicy",
    "ResolvedSensorsPolicy",
    "ResourceScheduling",
    "SdkToolsMode",
    "SdkToolsPolicy",
    "SensorsPolicy",
    "SkillsPolicy",
    "TelemetryLevel",
    "TelemetryPolicy",
    "ToolReturnMode",
    "TriggerConfig",
    "_BaseMcpToolsPolicy",
    "_LocateOptions",
    "baseline_tool_config_registry",
    "normalize_memory_dict",
]
