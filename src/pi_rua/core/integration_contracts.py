"""Minimal lifecycle contracts for one integration run."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import BaseModel, ConfigDict

from pi_rua.core.tool_contracts import ToolProvider

if TYPE_CHECKING:
    from pi_rua.core.harness_spec import EffectiveCapabilities


def _add_no_cli_args(_parser: argparse.ArgumentParser) -> None:
    """Default implementation for integrations without environment-specific arguments."""


def _validate_no_cli_args(_args: Any) -> None:
    """Default integrations impose no additional argument-combination constraints."""


class IntegrationOptions(BaseModel):
    """Typed options for Python callers; integrations extend this schema locally."""

    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass(frozen=True)
class SensorCapabilitiesSpec:
    """Declarative static sensor and calibration capabilities advertised by an integration.

    ``None`` indicates the capability is delegated to the integration's deployment validator
    rather than statically overridden at Layer-4 config resolution.
    """

    supports_depth: bool | None = None
    supports_calibration: bool | None = None
    supports_extrinsics_toggle: bool | None = None
    supports_sam3: bool | None = None


@dataclass
class IntegrationSpec:
    """Static integration configuration and its single session entry point."""

    name: str
    create_session: Callable[[Any], Any]
    add_cli_args: Callable[[argparse.ArgumentParser], None] = _add_no_cli_args
    eval_tool_names: tuple[str, ...] = ()
    tool_policies: Mapping[str, Any] = field(default_factory=dict)
    validate_cli: Callable[[Any], None] = _validate_no_cli_args
    allow_automatic_retry: bool = True
    requires_env_url: bool = True
    deployment_module: str | None = None
    config_model: type[IntegrationOptions] = IntegrationOptions
    sensor_capabilities: SensorCapabilitiesSpec = field(default_factory=SensorCapabilitiesSpec)


@dataclass(frozen=True)
class IntegrationContext:
    """Runtime information supplied by the harness to an integration."""

    args: Any
    session_dir: Path
    artifacts: Any
    tracer: Any


NON_ACCEPTED_FAILURE_CATEGORIES = frozenset(
    {
        "agent_error",
        "user_interrupted",
        "interrupted",
        "cancelled",
        "execution_uncertain",
        "session_finalize_failed",
        "session_start_failed",
        "deployment_failed",
        "environment_error",
        "environment_failed",
        "environment_result_unavailable",
        "robolab_result_unavailable",
        "provider_error",
        "provider_transport",
        "provider_client_error",
        "context_policy_error",
        "rate_limit",
        "provider_rate_limit",
        "provider_timeout",
        "env_transient",
        "service_transient",
        "connection_error",
        "auth_error",
        "authentication_error",
        "permission_error",
        "invalid_api_key",
        "unauthorized",
        "forbidden",
        "quota_exceeded",
        "provider_auth_or_config",
        "config_error",
        "invalid_config",
        "validation_error",
        "task_config_error",
        "harness_config_error",
    }
)


@dataclass(frozen=True)
class EpisodeOutcome:
    """Official episode outcome after finalization."""

    success: bool | None
    accepted: bool = True
    retryable: bool = False
    failure_category: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.retryable and self.accepted:
            raise ValueError("retryable outcome must not enter the evaluation denominator")
        if self.accepted:
            if type(self.success) is not bool:
                raise ValueError("accepted outcome must have boolean task_success")
            if self.success is True and self.failure_category is not None:
                raise ValueError("accepted success outcome must not carry failure_category")
            if self.failure_category in NON_ACCEPTED_FAILURE_CATEGORIES:
                raise ValueError(
                    f"accepted outcome must not carry non-accepted failure_category={self.failure_category!r}"
                )


class IntegrationSession(Protocol):
    """Own environment and model connections, toolkits, and the episode lifecycle."""

    @property
    def tool_providers(self) -> tuple[ToolProvider, ...]: ...

    @property
    def episode(self) -> Any: ...

    def task_succeeded(self) -> bool | None: ...

    def start(self) -> None: ...

    def finalize(self, *, agent_result: Any, error: str | None) -> EpisodeOutcome: ...

    def close(self) -> None: ...


class RuntimeCapableIntegrationSession(IntegrationSession, Protocol):
    """Typed optional runtime bindings exposed by integration sessions without private _ attributes."""

    @property
    def capabilities(self) -> EffectiveCapabilities | None: ...

    @property
    def effective_capabilities(self) -> EffectiveCapabilities | None: ...

    @property
    def skill_catalog(self) -> Any: ...

    @property
    def skill_router(self) -> Any: ...

    @property
    def working_state(self) -> Any: ...

    @property
    def stagnation_checker(self) -> Any: ...

    def bind_runtime(
        self,
        *,
        effective_capabilities: EffectiveCapabilities | None = None,
        skill_catalog: Any = None,
        skill_router: Any = None,
        working_state: Any = None,
        stagnation_checker: Any = None,
    ) -> None: ...


@dataclass
class IntegrationSessionRuntimeState:
    """Reusable typed holder for optional IntegrationSession runtime bindings."""

    effective_capabilities: EffectiveCapabilities | None = None
    skill_catalog: Any = None
    skill_router: Any = None
    working_state: Any = None
    stagnation_checker: Any = None

    @property
    def capabilities(self) -> EffectiveCapabilities | None:
        return self.effective_capabilities


def read_session_binding(session: Any, name: str, *, legacy_episode_attr: str | None = None) -> Any:
    """Read a typed binding from an IntegrationSession, with legacy fallback to session.episode."""
    value = getattr(session, name, None)
    if value is not None:
        return value
    episode = getattr(session, "episode", None)
    if episode is None:
        return None
    value = getattr(episode, name, None)
    if value is not None:
        return value
    if legacy_episode_attr:
        return getattr(episode, legacy_episode_attr, None)
    return None


__all__ = [
    "EpisodeOutcome",
    "IntegrationContext",
    "IntegrationOptions",
    "IntegrationSession",
    "IntegrationSessionRuntimeState",
    "IntegrationSpec",
    "NON_ACCEPTED_FAILURE_CATEGORIES",
    "RuntimeCapableIntegrationSession",
    "SensorCapabilitiesSpec",
    "_add_no_cli_args",
    "_validate_no_cli_args",
    "read_session_binding",
]
