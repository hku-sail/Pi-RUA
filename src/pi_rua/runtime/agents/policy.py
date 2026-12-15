"""Layer-1 agent backend policy resolution (Codex, Claude Code, and Pi Agent native tool rules).

Implements pi_rua.core.resolver.BackendPolicyResolverProtocol by inheriting the
single canonical DefaultBackendPolicyResolver implementation in Layer 0 and
registering it on import (strict downward dependency 1 -> 0, zero duplicated rules).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pi_rua.core.harness_spec import (
    AgentBackendName,
    AgentPolicy,
    EffectiveBackendPolicy,
)
from pi_rua.core.resolver import (
    CLAUDE_CAPABILITY_MAP,
    CLAUDE_NATIVE_ALL,
    CLAUDE_NATIVE_SET,
    CODEX_CAPABILITY_MAP,
    EFFORT_FROM_REASONING,
    PI_AGENT_CAPABILITY_MAP,
    PI_AGENT_NATIVE_ALL,
    PI_AGENT_NATIVE_SET,
    PI_THINKING_FROM_REASONING,
    SUPPORTED_BACKENDS,
    BackendPolicyResolverProtocol,
    DefaultBackendPolicyResolver,
    register_default_backend_policy_resolver,
    resolve_claude_effort,
    resolve_pi_thinking_level,
)


class BackendPolicyResolver(DefaultBackendPolicyResolver):
    """Concrete Layer-1 policy resolver inheriting the single canonical rule table from Layer 0."""


DEFAULT_BACKEND_POLICY_RESOLVER: BackendPolicyResolverProtocol = BackendPolicyResolver()
register_default_backend_policy_resolver(DEFAULT_BACKEND_POLICY_RESOLVER)


def resolve_backend_policy(
    agent_policy: AgentPolicy,
    *,
    backend: AgentBackendName,
    model: Mapping[str, Any] | None = None,
) -> EffectiveBackendPolicy:
    """Resolve semantic sdk_tools policy using the canonical Layer-1 BackendPolicyResolver."""
    return DEFAULT_BACKEND_POLICY_RESOLVER.resolve_backend_policy(
        agent_policy,
        backend=backend,
        model=model,
    )


__all__ = [
    "BackendPolicyResolver",
    "CLAUDE_CAPABILITY_MAP",
    "CLAUDE_NATIVE_ALL",
    "CLAUDE_NATIVE_SET",
    "CODEX_CAPABILITY_MAP",
    "DEFAULT_BACKEND_POLICY_RESOLVER",
    "EFFORT_FROM_REASONING",
    "EffectiveBackendPolicy",
    "PI_AGENT_CAPABILITY_MAP",
    "PI_AGENT_NATIVE_ALL",
    "PI_AGENT_NATIVE_SET",
    "PI_THINKING_FROM_REASONING",
    "SUPPORTED_BACKENDS",
    "resolve_backend_policy",
    "resolve_claude_effort",
    "resolve_pi_thinking_level",
]
