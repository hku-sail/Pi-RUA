"""Single-source BackendPolicyCompiler and tag-driven completion tool fallback registry.

Translates ``EffectiveBackendPolicy`` into backend-specific SDK/CLI options and
gateway filter rules from one pure Layer-1 source of truth.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass

from pi_rua.core.harness_spec import EffectiveBackendPolicy
from pi_rua.runtime.agents.policy import CLAUDE_NATIVE_ALL, PI_AGENT_NATIVE_ALL


@dataclass(frozen=True)
class CompiledCodexPolicy:
    """Compiled Codex SDK configuration and gateway native-tool permissions."""

    config_overrides: tuple[str, ...]
    approval_policy: str
    allow_shell: bool
    allow_file_read: bool
    allow_view_image: bool
    gateway_allowed_native_tools: frozenset[str]


@dataclass(frozen=True)
class CompiledClaudePolicy:
    """Compiled Claude Agent SDK configuration and gateway native-tool permissions."""

    allowed_native_tools: tuple[str, ...]
    disallowed_native_tools: tuple[str, ...]
    allowed_mcp_tools: tuple[str, ...]
    permission_mode: str
    setting_sources: tuple[str, ...]
    gateway_allowed_native_tools: frozenset[str]


@dataclass(frozen=True)
class CompiledPiAgentPolicy:
    """Compiled Pi Coding Agent CLI/extension options and gateway native-tool permissions."""

    allowed_native_tools: tuple[str, ...]
    disallowed_native_tools: tuple[str, ...]
    allowed_mcp_tools: tuple[str, ...]
    no_builtin_tools: bool
    allow_shell: bool
    allow_file_read: bool
    native_skills_enabled: bool
    gateway_allowed_native_tools: frozenset[str]


class BackendPolicyCompiler:
    """Single source compiling EffectiveBackendPolicy for Codex, Claude Code, Pi Agent, and Gateway."""

    @staticmethod
    def compile_codex(
        policy: EffectiveBackendPolicy | None,
        *,
        allowed_mcp_names: frozenset[str] = frozenset(),
        native_skills_enabled: bool = False,
        default_shell_tools: bool = True,
    ) -> CompiledCodexPolicy:
        """Compile EffectiveBackendPolicy into Codex runtime flags and gateway allowlist."""
        del allowed_mcp_names  # Codex receives MCP tool names through its local MCP server.
        if policy is None:
            allow_shell = bool(default_shell_tools)
            allow_view_image = bool(default_shell_tools)
            overrides = (
                f"features.shell_tool={'true' if allow_shell else 'false'}",
                f"features.view_image={'true' if allow_view_image else 'false'}",
            )
            return CompiledCodexPolicy(
                config_overrides=overrides,
                approval_policy="never",
                allow_shell=allow_shell,
                allow_file_read=allow_shell,
                allow_view_image=allow_view_image,
                gateway_allowed_native_tools=frozenset(),
            )

        if policy.backend != "codex":
            raise ValueError(f"Expected codex backend policy, got {policy.backend!r}")

        allowed_native = frozenset(policy.allowed_native_tools)
        is_unrestricted = policy.sdk_tools_mode == "unrestricted"
        allow_shell = bool(policy.can_execute_shell)
        allow_file_read = bool(policy.can_read_files)
        allow_view_image = is_unrestricted or ("view_image" in allowed_native)
        allow_multi_agent = is_unrestricted or ("multi_agent_v1" in allowed_native)

        overrides_list = [
            f"features.shell_tool={'true' if allow_shell else 'false'}",
            f"features.view_image={'true' if allow_view_image else 'false'}",
            f"features.multi_agent={'true' if allow_multi_agent else 'false'}",
        ]
        if policy.lockdown_native_sandbox:
            overrides_list.append('sandbox_mode="read-only"')
        if native_skills_enabled:
            overrides_list.append("features.skills=true")

        return CompiledCodexPolicy(
            config_overrides=tuple(overrides_list),
            approval_policy="never",
            allow_shell=allow_shell,
            allow_file_read=allow_file_read,
            allow_view_image=allow_view_image,
            gateway_allowed_native_tools=allowed_native,
        )

    @staticmethod
    def compile_claude_code(
        policy: EffectiveBackendPolicy | None,
        *,
        allowed_mcp_names: frozenset[str] = frozenset(),
        native_skills_enabled: bool = False,
        default_native_tools: tuple[str, ...] = CLAUDE_NATIVE_ALL,
    ) -> CompiledClaudePolicy:
        """Compile EffectiveBackendPolicy into Claude Agent SDK options and gateway allowlist."""
        if policy is None:
            allowed_native = tuple(default_native_tools)
        else:
            if policy.backend != "claude_code":
                raise ValueError(f"Expected claude_code backend policy, got {policy.backend!r}")
            allowed_native = tuple(policy.allowed_native_tools)

        allowed_set = frozenset(allowed_native)
        disallowed = tuple(tool for tool in CLAUDE_NATIVE_ALL if tool not in allowed_set)
        return CompiledClaudePolicy(
            allowed_native_tools=allowed_native,
            disallowed_native_tools=disallowed,
            allowed_mcp_tools=tuple(sorted(allowed_mcp_names)),
            permission_mode="dontAsk",
            setting_sources=("project",) if native_skills_enabled else (),
            gateway_allowed_native_tools=allowed_set,
        )

    @staticmethod
    def compile_pi_agent(
        policy: EffectiveBackendPolicy | None,
        *,
        allowed_mcp_names: frozenset[str] = frozenset(),
        native_skills_enabled: bool = False,
        default_native_tools: tuple[str, ...] = (),
    ) -> CompiledPiAgentPolicy:
        """Compile EffectiveBackendPolicy into Pi Coding Agent CLI/extension options and gateway allowlist."""
        if policy is None:
            allowed_native = tuple(default_native_tools)
            allowed_set = frozenset(allowed_native)
            allow_shell = "bash" in allowed_set
            allow_file_read = bool({"read", "bash"} & allowed_set)
        else:
            if policy.backend != "pi_agent":
                raise ValueError(f"Expected pi_agent backend policy, got {policy.backend!r}")
            allowed_native = tuple(policy.allowed_native_tools)
            allowed_set = frozenset(allowed_native)
            allow_shell = bool(policy.can_execute_shell)
            allow_file_read = bool(policy.can_read_files)

        disallowed = tuple(tool for tool in PI_AGENT_NATIVE_ALL if tool not in allowed_set)
        return CompiledPiAgentPolicy(
            allowed_native_tools=allowed_native,
            disallowed_native_tools=disallowed,
            allowed_mcp_tools=tuple(sorted(allowed_mcp_names)),
            no_builtin_tools=len(allowed_native) == 0,
            allow_shell=allow_shell,
            allow_file_read=allow_file_read,
            native_skills_enabled=bool(native_skills_enabled),
            gateway_allowed_native_tools=allowed_set,
        )


_COMPLETION_LOCK = threading.Lock()
_COMPLETION_TOOL_FALLBACKS: dict[str, bool] = {}


def register_completion_tool_fallback(
    tool_name: str,
    *,
    requires_ended_flag: bool = False,
) -> None:
    """Register a domain completion tool name for metadata-absent fallback resolution.

    Primary completion discovery always reads ``TOOL_TAG_COMPLETION`` from ``ToolMetadata``.
    Layer 2 domains register fallback names here so Layer 1 agents stay free of domain
    string literals even when unit tests omit ``ToolMetadata``.
    """
    normalized = str(tool_name).strip().lower()
    if not normalized:
        raise ValueError("tool_name must be a non-empty string")
    with _COMPLETION_LOCK:
        _COMPLETION_TOOL_FALLBACKS[normalized] = bool(requires_ended_flag)


def get_completion_tool_fallbacks() -> Mapping[str, bool]:
    """Return a snapshot mapping bare completion tool name -> ``requires_ended_flag``."""
    with _COMPLETION_LOCK:
        return dict(_COMPLETION_TOOL_FALLBACKS)


__all__ = [
    "BackendPolicyCompiler",
    "CompiledClaudePolicy",
    "CompiledCodexPolicy",
    "CompiledPiAgentPolicy",
    "get_completion_tool_fallbacks",
    "register_completion_tool_fallback",
]
