"""Deterministic Harness v2 resolution, normalization, merge, and validation.

Shared single source of truth used by both exp_runner and pi_rua CLI/API.
Strictly enforces the resolution order:
  schema defaults -> protocol -> harness_overrides -> explicit CLI overrides
  -> resolve auto/inherit -> cross-field & backend validation.

Backend-specific policy rules are injectable via BackendPolicyResolverProtocol
(implemented in Layer-1 pi_rua.runtime.agents.policy and registered into Layer 0).
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Protocol, runtime_checkable

from pi_rua.core.harness_spec import (
    DETERMINISTIC_MEMORY_MODES,
    AgentBackendName,
    AgentPolicy,
    ClaudeEffortLevel,
    ContextWindowOptions,
    EffectiveBackendPolicy,
    EffectiveCapabilities,
    HarnessSpec,
    PiThinkingLevel,
    ResolvedAgentPolicy,
    ResolvedClaudeCodeBackendOptions,
    ResolvedHarness,
    ResolvedMcpToolsPolicy,
    ResolvedPiAgentBackendOptions,
    ResolvedSensorsPolicy,
    baseline_tool_config_registry,
    normalize_memory_dict,
)
from pi_rua.core.tool_contracts import ToolConfigRegistry
from pi_rua.core.types import is_bool_like

SUPPORTED_BACKENDS: frozenset[str] = frozenset({"codex", "claude_code", "pi_agent"})

CLAUDE_NATIVE_ALL: tuple[str, ...] = (
    "Bash",
    "Read",
    "Write",
    "Edit",
    "Glob",
    "Grep",
    "Skill",
    "Agent",
)

CLAUDE_NATIVE_SET: frozenset[str] = frozenset(CLAUDE_NATIVE_ALL)

CLAUDE_CAPABILITY_MAP: Mapping[str, tuple[str, ...]] = {
    "shell": ("Bash",),
    "file_read": ("Read", "Glob", "Grep"),
    "file_write": ("Write", "Edit"),
    "image_view": ("Read",),
    "subagents": ("Agent",),
}

PI_AGENT_NATIVE_ALL: tuple[str, ...] = (
    "read",
    "bash",
    "edit",
    "write",
    "grep",
    "find",
    "ls",
)

PI_AGENT_NATIVE_SET: frozenset[str] = frozenset(PI_AGENT_NATIVE_ALL)

PI_AGENT_CAPABILITY_MAP: Mapping[str, tuple[str, ...]] = {
    "shell": ("bash",),
    "file_read": ("read", "grep", "find", "ls"),
    "file_write": ("write", "edit"),
    "image_view": ("read",),
}

CODEX_CAPABILITY_MAP: Mapping[str, tuple[str, ...]] = {
    "shell": ("exec_command", "write_stdin"),
    "image_view": ("view_image",),
    "subagents": ("multi_agent_v1",),
}

EFFORT_FROM_REASONING: Mapping[str, ClaudeEffortLevel | None] = {
    "none": None,
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "max",
    "max": "max",
}

PI_THINKING_FROM_REASONING: Mapping[str, PiThinkingLevel] = {
    "none": "off",
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}


@runtime_checkable
class BackendPolicyResolverProtocol(Protocol):
    """Layer-0 inversion interface for resolving backend selection and native tool permissions."""

    @property
    def supported_backends(self) -> frozenset[str]: ...

    def resolve_backend_name(
        self,
        declared: str,
        model: Mapping[str, Any] | None,
    ) -> AgentBackendName: ...

    def resolve_backend_policy(
        self,
        agent_policy: AgentPolicy,
        *,
        backend: AgentBackendName,
        model: Mapping[str, Any] | None = None,
    ) -> EffectiveBackendPolicy: ...


def resolve_claude_effort(
    agent_policy: AgentPolicy,
    model: Mapping[str, Any] | None,
) -> ClaudeEffortLevel | None:
    """Resolve concrete Claude effort level from AgentPolicy + model metadata."""
    declared = agent_policy.claude_code.effort
    if declared != "inherit":
        return declared
    if not model:
        return None
    if model.get("claude_effort"):
        effort = str(model["claude_effort"]).strip()
        if effort not in {"low", "medium", "high", "max"}:
            raise ValueError(f"Unsupported claude_effort {effort!r} in model config")
        return effort  # type: ignore[return-value]
    reasoning = model.get("reasoning_effort")
    if reasoning is None:
        return None
    key = str(reasoning).strip().lower()
    if key not in EFFORT_FROM_REASONING:
        raise ValueError(f"Cannot map reasoning_effort {reasoning!r} to Claude effort")
    return EFFORT_FROM_REASONING[key]


def resolve_pi_thinking_level(
    agent_policy: AgentPolicy,
    model: Mapping[str, Any] | None,
) -> PiThinkingLevel:
    """Resolve concrete Pi Coding Agent thinking level from AgentPolicy + model metadata."""
    declared = agent_policy.pi_agent.thinking_level
    if declared != "inherit":
        return declared
    if not model:
        return "off"
    if model.get("pi_thinking_level"):
        level = str(model["pi_thinking_level"]).strip().lower()
        if level not in {"off", "minimal", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError(f"Unsupported pi_thinking_level {level!r} in model config")
        return level  # type: ignore[return-value]
    reasoning = model.get("reasoning_effort")
    if reasoning is None:
        return "off"
    key = str(reasoning).strip().lower()
    if key not in PI_THINKING_FROM_REASONING:
        raise ValueError(f"Cannot map reasoning_effort {reasoning!r} to Pi Agent thinking level")
    return PI_THINKING_FROM_REASONING[key]


class DefaultBackendPolicyResolver:
    """Single canonical baseline implementation of BackendPolicyResolverProtocol."""

    @property
    def supported_backends(self) -> frozenset[str]:
        return SUPPORTED_BACKENDS

    def resolve_backend_name(
        self,
        declared: str,
        model: Mapping[str, Any] | None,
    ) -> AgentBackendName:
        if declared != "auto":
            if declared not in SUPPORTED_BACKENDS:
                raise ValueError(
                    f"Agent backend {declared!r} is not supported by Harness v2 "
                    f"(supported: {sorted(SUPPORTED_BACKENDS)})"
                )
            return declared  # type: ignore[return-value]
        if model and model.get("agent_backend"):
            chosen = str(model["agent_backend"]).strip()
        elif model and str(model.get("provider_profile") or "").endswith(".messages"):
            chosen = "claude_code"
        else:
            chosen = "codex"
        if chosen not in SUPPORTED_BACKENDS:
            raise ValueError(
                f"Resolved agent backend {chosen!r} (from backend='auto') is not supported "
                f"(supported: {sorted(SUPPORTED_BACKENDS)})"
            )
        return chosen  # type: ignore[return-value]

    def resolve_backend_policy(
        self,
        agent_policy: AgentPolicy,
        *,
        backend: AgentBackendName,
        model: Mapping[str, Any] | None = None,
    ) -> EffectiveBackendPolicy:
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(
                f"Agent backend {backend!r} is not supported by Harness v2 "
                f"(supported: {sorted(SUPPORTED_BACKENDS)})"
            )

        sdk_tools = agent_policy.sdk_tools
        mode = sdk_tools.mode
        caps = set(sdk_tools.allow_capabilities)
        builtins = list(sdk_tools.allow_builtins)

        if mode == "mcp_only":
            if caps or builtins:
                raise ValueError(
                    "agent.sdk_tools.allow_capabilities / allow_builtins cannot be non-empty when mode='mcp_only'"
                )
            return EffectiveBackendPolicy(
                backend=backend,
                sdk_tools_mode=mode,
                allowed_native_tools=(),
                lockdown_native_sandbox=sdk_tools.lockdown_native_sandbox,
                can_execute_shell=False,
                can_read_files=False,
                can_read_native_skills=False,
                resolved_claude_effort=(
                    resolve_claude_effort(agent_policy, model) if backend == "claude_code" else None
                ),
                resolved_pi_thinking_level=(
                    resolve_pi_thinking_level(agent_policy, model) if backend == "pi_agent" else None
                ),
            )

        if mode == "unrestricted":
            if caps or builtins:
                raise ValueError(
                    "agent.sdk_tools.allow_capabilities / allow_builtins must be empty when mode='unrestricted'"
                )
            if backend == "codex":
                return EffectiveBackendPolicy(
                    backend="codex",
                    sdk_tools_mode=mode,
                    allowed_native_tools=(),
                    lockdown_native_sandbox=False,
                    can_execute_shell=True,
                    can_read_files=True,
                    can_read_native_skills=True,
                    notes=("unrestricted_native_tools",),
                )
            if backend == "pi_agent":
                return EffectiveBackendPolicy(
                    backend="pi_agent",
                    sdk_tools_mode=mode,
                    allowed_native_tools=PI_AGENT_NATIVE_ALL,
                    lockdown_native_sandbox=False,
                    can_execute_shell=True,
                    can_read_files=True,
                    can_read_native_skills=True,
                    resolved_pi_thinking_level=resolve_pi_thinking_level(agent_policy, model),
                    notes=("unrestricted_native_tools",),
                )
            return EffectiveBackendPolicy(
                backend="claude_code",
                sdk_tools_mode=mode,
                allowed_native_tools=CLAUDE_NATIVE_ALL,
                lockdown_native_sandbox=False,
                can_execute_shell=True,
                can_read_files=True,
                can_read_native_skills=True,
                resolved_claude_effort=resolve_claude_effort(agent_policy, model),
                notes=("unrestricted_native_tools",),
            )

        # mode == "allowlist"
        if backend == "codex":
            if ("file_read" in caps or "file_write" in caps) and "shell" not in caps:
                raise ValueError(
                    "On backend='codex', allow_capabilities 'file_read'/'file_write' cannot be safely guaranteed "
                    "without shell execution; explicitly include 'shell' or switch backend/mode."
                )
            allowed: list[str] = []
            for cap in sdk_tools.allow_capabilities:
                if cap in CODEX_CAPABILITY_MAP:
                    allowed.extend(CODEX_CAPABILITY_MAP[cap])
                elif cap == "file_write":
                    allowed.append("apply_patch")
            for bname in builtins:
                if bname in CLAUDE_NATIVE_SET:
                    raise ValueError(
                        f"Claude Code native tool {bname!r} is invalid in allow_builtins for backend='codex'"
                    )
                allowed.append(bname)
            deduped = tuple(dict.fromkeys(allowed))
            can_shell = "exec_command" in deduped
            return EffectiveBackendPolicy(
                backend="codex",
                sdk_tools_mode=mode,
                allowed_native_tools=deduped,
                lockdown_native_sandbox=sdk_tools.lockdown_native_sandbox and not can_shell,
                can_execute_shell=can_shell,
                can_read_files=can_shell,
                can_read_native_skills=can_shell,
            )

        if backend == "pi_agent":
            resolved_thinking = resolve_pi_thinking_level(agent_policy, model)
            allowed = []
            for cap in sdk_tools.allow_capabilities:
                if cap not in PI_AGENT_CAPABILITY_MAP:
                    raise ValueError(
                        f"Capability {cap!r} is not supported as a native builtin on backend='pi_agent' "
                        f"(supported: {sorted(PI_AGENT_CAPABILITY_MAP)})"
                    )
                allowed.extend(PI_AGENT_CAPABILITY_MAP[cap])
            for bname in builtins:
                if bname not in PI_AGENT_NATIVE_SET:
                    raise ValueError(
                        f"Unknown or unsupported Pi Agent native tool {bname!r} in allow_builtins "
                        f"(allowed: {sorted(PI_AGENT_NATIVE_SET)})"
                    )
                allowed.append(bname)
            deduped = tuple(dict.fromkeys(allowed))
            allowed_set = set(deduped)
            return EffectiveBackendPolicy(
                backend="pi_agent",
                sdk_tools_mode=mode,
                allowed_native_tools=deduped,
                lockdown_native_sandbox=sdk_tools.lockdown_native_sandbox,
                can_execute_shell="bash" in allowed_set,
                can_read_files=bool({"read", "bash"} & allowed_set),
                can_read_native_skills="read" in allowed_set,
                resolved_pi_thinking_level=resolved_thinking,
            )

        # backend == "claude_code", mode == "allowlist"
        resolved_effort = resolve_claude_effort(agent_policy, model)
        allowed = []
        for cap in sdk_tools.allow_capabilities:
            allowed.extend(CLAUDE_CAPABILITY_MAP[cap])
        for bname in builtins:
            if bname not in CLAUDE_NATIVE_SET:
                raise ValueError(
                    f"Unknown or unsupported Claude Code native tool {bname!r} in allow_builtins "
                    f"(allowed: {sorted(CLAUDE_NATIVE_SET)})"
                )
            allowed.append(bname)
        deduped = tuple(dict.fromkeys(allowed))
        allowed_set = set(deduped)
        return EffectiveBackendPolicy(
            backend="claude_code",
            sdk_tools_mode=mode,
            allowed_native_tools=deduped,
            lockdown_native_sandbox=sdk_tools.lockdown_native_sandbox,
            can_execute_shell="Bash" in allowed_set,
            can_read_files=bool({"Read", "Bash"} & allowed_set),
            can_read_native_skills="Skill" in allowed_set and "Read" in allowed_set,
            resolved_claude_effort=resolved_effort,
        )


_DefaultBackendPolicyResolver = DefaultBackendPolicyResolver
_DEFAULT_BACKEND_POLICY_RESOLVER: BackendPolicyResolverProtocol = DefaultBackendPolicyResolver()


def register_default_backend_policy_resolver(resolver: BackendPolicyResolverProtocol) -> None:
    """Register the Layer-1 backend policy resolver implementation."""
    global _DEFAULT_BACKEND_POLICY_RESOLVER
    _DEFAULT_BACKEND_POLICY_RESOLVER = resolver


def get_default_backend_policy_resolver() -> BackendPolicyResolverProtocol:
    """Return the active default backend policy resolver."""
    return _DEFAULT_BACKEND_POLICY_RESOLVER


def resolve_backend_policy(
    agent_policy: AgentPolicy,
    *,
    backend: AgentBackendName,
    model: Mapping[str, Any] | None = None,
    backend_policy_resolver: BackendPolicyResolverProtocol | None = None,
) -> EffectiveBackendPolicy:
    """Resolve semantic sdk_tools policy into concrete backend native permissions."""
    resolver = backend_policy_resolver or _DEFAULT_BACKEND_POLICY_RESOLVER
    return resolver.resolve_backend_policy(agent_policy, backend=backend, model=model)


def _resolve_backend_name(
    declared: str,
    model: Mapping[str, Any] | None,
    *,
    backend_policy_resolver: BackendPolicyResolverProtocol | None = None,
) -> AgentBackendName:
    resolver = backend_policy_resolver or _DEFAULT_BACKEND_POLICY_RESOLVER
    return resolver.resolve_backend_name(declared, model)


def normalize_harness_dict(
    raw: Mapping[str, Any],
    *,
    tool_registry: ToolConfigRegistry | None = None,
    default_memory_policy: str = "fixed_round",
    partial_memory_override: bool = False,
) -> dict[str, Any]:
    """Normalize shorthand forms (<tool>: bool -> {'enabled': bool}) and legacy-flat execution.memory."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"Expected a mapping for harness config, got {type(raw).__name__}")
    registry = tool_registry if tool_registry is not None else baseline_tool_config_registry()
    data = deepcopy(dict(raw))
    mcp_tools = data.get("mcp_tools")
    if isinstance(mcp_tools, Mapping):
        mcp_tools_dict = dict(mcp_tools)
        for spec in registry.specs():
            if spec.options_model is not None and isinstance(mcp_tools_dict.get(spec.name), bool):
                mcp_tools_dict[spec.name] = {"enabled": mcp_tools_dict[spec.name]}
        data["mcp_tools"] = mcp_tools_dict
    execution = data.get("execution")
    if isinstance(execution, Mapping) and isinstance(execution.get("memory"), Mapping):
        exec_dict = dict(execution)
        exec_dict["memory"] = normalize_memory_dict(
            execution["memory"],
            default_policy=default_memory_policy,
            partial_override=partial_memory_override,
        )
        data["execution"] = exec_dict
    return data


def _deep_merge_mappings(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Single-pass recursive mapping merge (lists replaced wholesale; explicit nulls preserved)."""
    result = dict(base)
    for key, value in override.items():
        existing = result.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            result[key] = _deep_merge_mappings(existing, value)
        else:
            result[key] = deepcopy(value)
    return result


def _strip_overridden_disabled_tools(
    result: dict[str, Any],
    override: Mapping[str, Any],
    registry: ToolConfigRegistry,
) -> None:
    """Drop base sub-options when override disables an option-model tool via scalar False or {enabled: False}."""
    raw_override_mcp = override.get("mcp_tools")
    base_mcp = result.get("mcp_tools")
    if not isinstance(raw_override_mcp, Mapping) or not isinstance(base_mcp, dict):
        return
    for spec in registry.specs():
        if spec.options_model is None or spec.name not in raw_override_mcp:
            continue
        ov_val = raw_override_mcp[spec.name]
        if ov_val is False or (isinstance(ov_val, Mapping) and ov_val.get("enabled") is False):
            base_mcp.pop(spec.name, None)


def _prepare_execution_transition(
    result: dict[str, Any],
    override: Mapping[str, Any],
) -> str:
    """Clear stale context_options/memory on context_policy switches; return base memory trigger policy."""
    base_exec = result.get("execution")
    override_exec = override.get("execution")
    if isinstance(base_exec, dict) and isinstance(override_exec, Mapping):
        if "context_policy" in override_exec:
            new_policy = override_exec.get("context_policy")
            if base_exec.get("context_policy") == "sliding_window" and new_policy != "sliding_window":
                base_exec.pop("context_options", None)
            if new_policy != "memory":
                base_exec.pop("memory", None)

    if isinstance(base_exec, Mapping):
        base_mem = base_exec.get("memory")
        if isinstance(base_mem, Mapping) and isinstance(base_mem.get("trigger"), Mapping):
            return str(base_mem["trigger"].get("policy") or "fixed_round")
    return "fixed_round"


def _strip_stale_memory_trigger_on_policy_switch(
    result: dict[str, Any],
    norm_override: Mapping[str, Any],
) -> None:
    """Replace execution.memory.trigger wholesale when override switches trigger.policy."""
    base_exec = result.get("execution")
    ov_exec = norm_override.get("execution")
    if not isinstance(base_exec, dict) or not isinstance(ov_exec, Mapping):
        return
    base_mem = base_exec.get("memory")
    ov_mem = ov_exec.get("memory")
    if not isinstance(base_mem, dict) or not isinstance(ov_mem, Mapping):
        return
    base_trigger = base_mem.get("trigger")
    ov_trigger = ov_mem.get("trigger")
    if not isinstance(base_trigger, Mapping) or not isinstance(ov_trigger, Mapping):
        return
    ov_policy = ov_trigger.get("policy")
    if ov_policy is not None and ov_policy != base_trigger.get("policy"):
        base_mem.pop("trigger", None)


def merge_harness_dicts(
    base: Mapping[str, Any],
    override: Mapping[str, Any] | None,
    *,
    tool_registry: ToolConfigRegistry | None = None,
) -> dict[str, Any]:
    """Recursively merge harness mappings, handling shorthand normalization and policy transitions.

    - Legacy-flat ``execution.memory`` mappings are normalized to structured sections before merging
      so flat and nested representations compose cleanly, and switching ``trigger.policy`` replaces
      ``trigger`` wholesale.
    - Disabling an option-model tool via scalar ``False`` or ``{'enabled': False}`` clears inherited
      enabled-only sub-options from ``base`` while preserving any contradictory keys in ``override``
      for strict validation.
    - Switching ``execution.context_policy`` away from ``sliding_window`` or ``memory`` discards
      stale inherited ``context_options`` or ``memory`` sections from ``base``.
    """
    if not isinstance(base, Mapping):
        raise TypeError(f"Expected mapping for base harness config, got {type(base).__name__}")
    registry = tool_registry if tool_registry is not None else baseline_tool_config_registry()
    result = normalize_harness_dict(base, tool_registry=registry)
    if override is None:
        return result
    if not isinstance(override, Mapping):
        raise TypeError(f"Expected mapping or None for harness override, got {type(override).__name__}")
    if not override:
        return result

    _strip_overridden_disabled_tools(result, override, registry)
    base_memory_policy = _prepare_execution_transition(result, override)
    norm_override = normalize_harness_dict(
        override,
        tool_registry=registry,
        default_memory_policy=base_memory_policy,
        partial_memory_override=True,
    )
    _strip_stale_memory_trigger_on_policy_switch(result, norm_override)
    return _deep_merge_mappings(result, norm_override)


def _resolve_sensors(
    spec: HarnessSpec,
    benchmark: Mapping[str, Any] | None,
) -> ResolvedSensorsPolicy:
    sensors = spec.sensors
    if sensors.cameras == "inherit":
        raw_cams = benchmark.get("cameras") if benchmark else None
        if not raw_cams or not isinstance(raw_cams, (list, tuple)):
            raise ValueError(
                "sensors.cameras='inherit' requires benchmark configuration to supply a non-empty 'cameras' list"
            )
        cameras = tuple(dict.fromkeys(str(c).strip() for c in raw_cams if str(c).strip()))
        if not cameras:
            raise ValueError("Resolved sensors.cameras from benchmark cannot be empty")
    else:
        cameras = sensors.cameras

    if sensors.image_size == "inherit":
        raw_size = benchmark.get("image_size") if benchmark else None
        if raw_size is None or is_bool_like(raw_size) or not isinstance(raw_size, int) or raw_size <= 0:
            raise ValueError(
                "sensors.image_size='inherit' requires benchmark configuration to specify a positive integer "
                "'image_size' (or declare an explicit integer in the protocol YAML)"
            )
        image_size = raw_size
    else:
        image_size = sensors.image_size

    return ResolvedSensorsPolicy(
        cameras=cameras,
        image_size=image_size,
        strict_image_size_check=sensors.strict_image_size_check,
        depth=sensors.depth,
        calibration=sensors.calibration,
    )


def _resolve_mcp_tools(
    spec: HarnessSpec,
    resolved_sensors: ResolvedSensorsPolicy,
    tool_registry: ToolConfigRegistry,
) -> ResolvedMcpToolsPolicy:
    resolved_entries: dict[str, Any] = {}
    for cfg_spec in tool_registry.specs():
        declared_val = spec.mcp_tools.config_for(cfg_spec.name)
        if cfg_spec.resolve_fn is not None:
            resolved_entries[cfg_spec.name] = cfg_spec.resolve_fn(declared_val, resolved_sensors)
        else:
            resolved_entries[cfg_spec.name] = declared_val
    return ResolvedMcpToolsPolicy.from_entries(resolved_entries, registry=tool_registry)


def validate_resolved_invariants(resolved: ResolvedHarness) -> None:
    """Validate all cross-field and backend invariants on a concrete ResolvedHarness."""
    backend = resolved.agent.backend
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported agent backend {backend!r} in resolved harness (supported: {sorted(SUPPORTED_BACKENDS)})"
        )
    bp = resolved.backend_policy
    if bp.backend != backend:
        raise ValueError(f"backend_policy.backend={bp.backend!r} disagrees with agent.backend={backend!r}")

    # 1. Sensor invariants
    cal = resolved.sensors.calibration
    if not cal.intrinsics and cal.extrinsics:
        raise ValueError(
            "sensors.calibration with intrinsics=false and extrinsics=true is not supported"
        )
    if resolved.sensors.depth and not (cal.intrinsics and cal.extrinsics):
        raise ValueError("sensors.depth=true requires both calibration.intrinsics and calibration.extrinsics")

    # 2. Skills invariants (checked AFTER backend resolution)
    if resolved.skills.enabled and resolved.skills.disclosure_mode == "native_sdk":
        if not bp.can_read_native_skills:
            raise ValueError(
                f"skills.disclosure_mode='native_sdk' on backend={backend!r} requires native skill/file read "
                "capability to be actually authorized (not just mode='allowlist')."
            )
        if resolved.skills.writing:
            raise ValueError("skills.disclosure_mode='native_sdk' with skills.writing=true is not supported in M1a")
    if resolved.skills.event_routing:
        if not resolved.skills.enabled:
            raise ValueError("skills.event_routing=true requires skills.enabled=true")
        if resolved.skills.disclosure_mode != "mcp_unified":
            raise ValueError(
                "skills.event_routing=true requires skills.disclosure_mode='mcp_unified' "
                "(native_sdk skill reads cannot be observed reliably by the MCP tool listener)"
            )

    # 3. Context policy & backend compatibility
    if resolved.execution.context_policy == "memory" and backend != "codex":
        raise ValueError("execution.context_policy=memory requires the Codex Responses backend")
    if resolved.execution.context_policy == "sliding_window":
        if backend == "claude_code":
            raise ValueError("backend='claude_code' currently supports only execution.context_policy='identity'")
        opts = resolved.execution.context_options
        if opts.max_input_tokens is None or opts.target_input_tokens is None:
            raise ValueError(
                "execution.context_policy='sliding_window' requires context_options.max_input_tokens "
                "and context_options.target_input_tokens"
            )
        if opts.target_input_tokens >= opts.max_input_tokens:
            raise ValueError("context_options.target_input_tokens must be strictly less than max_input_tokens")
    elif resolved.execution.context_options != ContextWindowOptions():
        raise ValueError(
            "execution.context_options sliding-window/reasoning settings require execution.context_policy='sliding_window'"
        )

    # 4. Presentation invariants
    if resolved.presentation.calibration_delta != "off":
        raise ValueError(
            "presentation.calibration_delta != 'off' is disabled in M1a until request-level calibration "
            "dependency tracking and native compaction visibility are implemented."
        )
    if resolved.presentation.mode == "raw":
        if (
            resolved.presentation.short_snapshot_ids
            or resolved.presentation.calibration_delta != "off"
            or resolved.presentation.dedup_static_fields
        ):
            raise ValueError(
                "presentation.mode='raw' forbids short_snapshot_ids=true, "
                "calibration_delta!='off', or dedup_static_fields=true"
            )
    if (
        resolved.presentation.dedup_static_fields
        and resolved.execution.context_policy != "identity"
    ):
        raise ValueError(
            "presentation.dedup_static_fields=true currently requires execution.context_policy='identity' "
            "so Turn-1 static calibration and metadata remain in context."
        )

    # 5. Registered MCP tool invariants (driven by ToolConfigSpec.validate_fn)
    for cfg_spec in resolved.mcp_tools.registry.specs():
        if cfg_spec.validate_fn is not None:
            cfg_spec.validate_fn(resolved.mcp_tools.config_for(cfg_spec.name), resolved)


def resolve_harness(
    spec_or_dict: HarnessSpec | Mapping[str, Any],
    *,
    benchmark: Mapping[str, Any] | None = None,
    model: Mapping[str, Any] | None = None,
    harness_overrides: Mapping[str, Any] | None = None,
    explicit_cli_overrides: Mapping[str, Any] | None = None,
    tool_registry: ToolConfigRegistry | None = None,
    backend_policy_resolver: BackendPolicyResolverProtocol | None = None,
) -> ResolvedHarness:
    """Merge, validate, resolve auto/inherit, and verify backend & cross-field invariants."""
    if isinstance(spec_or_dict, HarnessSpec):
        registry = tool_registry if tool_registry is not None else spec_or_dict.mcp_tools.registry
        base_dict = spec_or_dict.model_dump_full(mode="python")
    else:
        registry = tool_registry if tool_registry is not None else baseline_tool_config_registry()
        base_dict = dict(spec_or_dict)

    merged = merge_harness_dicts(base_dict, harness_overrides, tool_registry=registry)
    merged = merge_harness_dicts(merged, explicit_cli_overrides, tool_registry=registry)
    declared = HarnessSpec.model_validate(merged, context={"tool_registry": registry})

    effective_profile = (model.get("provider_profile") if model else None) or "passthrough.responses"
    if (
        declared.execution.memory
        and declared.execution.memory.mode not in DETERMINISTIC_MEMORY_MODES
        and model
        and effective_profile != "passthrough.responses"
    ):
        raise ValueError("memory notes/summary requires passthrough.responses")

    resolver = backend_policy_resolver or _DEFAULT_BACKEND_POLICY_RESOLVER
    backend = resolver.resolve_backend_name(declared.agent.backend, model)
    backend_policy = resolver.resolve_backend_policy(declared.agent, backend=backend, model=model)
    resolved_claude = ResolvedClaudeCodeBackendOptions(
        effort=backend_policy.resolved_claude_effort if backend == "claude_code" else None,
        max_budget_usd=declared.agent.claude_code.max_budget_usd,
    )
    resolved_pi_agent = ResolvedPiAgentBackendOptions(
        thinking_level=(
            backend_policy.resolved_pi_thinking_level
            if backend == "pi_agent" and backend_policy.resolved_pi_thinking_level is not None
            else "off"
        ),
        binary=declared.agent.pi_agent.binary,
        startup_timeout_s=declared.agent.pi_agent.startup_timeout_s,
        mcp_timeout_s=declared.agent.pi_agent.mcp_timeout_s,
        auto_compaction=declared.agent.pi_agent.auto_compaction,
    )
    resolved_agent = ResolvedAgentPolicy(
        backend=backend,
        interaction_mode=declared.agent.interaction_mode,
        sdk_tools=declared.agent.sdk_tools,
        image_format=declared.agent.image_format,
        codex=declared.agent.codex,
        claude_code=resolved_claude,
        pi_agent=resolved_pi_agent,
    )
    resolved_sensors = _resolve_sensors(declared, benchmark)
    resolved_mcp_tools = _resolve_mcp_tools(declared, resolved_sensors, registry)

    resolved = ResolvedHarness(
        schema_version=2,
        name=declared.name,
        description=declared.description,
        agent=resolved_agent,
        backend_policy=backend_policy,
        prompts=declared.prompts,
        skills=declared.skills,
        mcp_tools=resolved_mcp_tools,
        sensors=resolved_sensors,
        presentation=declared.presentation,
        execution=declared.execution,
        guardrails=declared.guardrails,
        telemetry=declared.telemetry,
    )
    validate_resolved_invariants(resolved)
    return resolved


def validate_environment(
    resolved: ResolvedHarness,
    actual_capabilities: EffectiveCapabilities,
) -> EffectiveCapabilities:
    """Fail-fast check that actual started environment satisfies resolved sensor/service contract."""
    actual_cams = set(actual_capabilities.cameras)
    missing_cams = [cam for cam in resolved.sensors.cameras if cam not in actual_cams]
    if missing_cams:
        raise ValueError(
            f"Environment missing required cameras {missing_cams}; available: {sorted(actual_cams)}"
        )

    if resolved.sensors.strict_image_size_check:
        expected = (resolved.sensors.image_size, resolved.sensors.image_size)
        for cam in resolved.sensors.cameras:
            size = actual_capabilities.camera_image_sizes_hw.get(cam)
            if size is None:
                raise ValueError(
                    f"Camera {cam!r} did not report rendered image size (required {expected}, "
                    "strict_image_size_check=true)"
                )
            if tuple(size) != expected:
                raise ValueError(
                    f"Camera {cam!r} rendered size {tuple(size)} != required {expected} "
                    "(strict_image_size_check=true)"
                )

    if resolved.sensors.depth and not actual_capabilities.has_depth:
        raise ValueError("Resolved harness requires depth, but environment reported has_depth=false")

    actual_intrinsics = (
        actual_capabilities.has_intrinsics
        if actual_capabilities.has_intrinsics is not None
        else actual_capabilities.has_calibration
    )
    actual_extrinsics = (
        actual_capabilities.has_extrinsics
        if actual_capabilities.has_extrinsics is not None
        else actual_capabilities.has_calibration
    )
    if resolved.sensors.calibration.intrinsics and not actual_intrinsics:
        raise ValueError("Resolved harness requires camera intrinsics, but environment reported intrinsics unavailable")
    if resolved.sensors.calibration.extrinsics and not actual_extrinsics:
        raise ValueError("Resolved harness requires camera extrinsics, but environment reported extrinsics unavailable")

    for cfg_spec in resolved.mcp_tools.registry.specs():
        if cfg_spec.validate_env_fn is not None:
            cfg_spec.validate_env_fn(resolved.mcp_tools.config_for(cfg_spec.name), actual_capabilities)

    return actual_capabilities


__all__ = [
    "BackendPolicyResolverProtocol",
    "CLAUDE_CAPABILITY_MAP",
    "CLAUDE_NATIVE_ALL",
    "CLAUDE_NATIVE_SET",
    "CODEX_CAPABILITY_MAP",
    "DefaultBackendPolicyResolver",
    "EFFORT_FROM_REASONING",
    "PI_AGENT_CAPABILITY_MAP",
    "PI_AGENT_NATIVE_ALL",
    "PI_AGENT_NATIVE_SET",
    "PI_THINKING_FROM_REASONING",
    "SUPPORTED_BACKENDS",
    "_resolve_backend_name",
    "get_default_backend_policy_resolver",
    "merge_harness_dicts",
    "normalize_harness_dict",
    "register_default_backend_policy_resolver",
    "resolve_backend_policy",
    "resolve_claude_effort",
    "resolve_harness",
    "resolve_pi_thinking_level",
    "validate_environment",
    "validate_resolved_invariants",
]
