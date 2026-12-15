"""Resolve and validate EpisodeRunSpec / SessionConfig into immutable ResolvedSessionConfig."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

import pi_rua.runtime.agents.policy as _agent_policy_registration  # noqa: F401 - register Layer-1 backend policy resolver
from pi_rua.core.env import (
    _nonnegative,
    _positive,
    public_config,
    runtime_env,
    sanitize_public_url,
)
from pi_rua.core.episode_spec import EpisodeRunSpec, LocalDeploySpec, ReasoningEffortLevel
from pi_rua.core.harness_spec import (
    DETERMINISTIC_MEMORY_MODES,
    ContextPolicyName,
    ContextWindowOptions,
    FrozenHarnessBundle,
    MemoryOptions,
    PiThinkingLevel,
    ResolvedHarness,
    TelemetryLevel,
)
from pi_rua.core.types import (
    FrozenAnyMap,
    NonBoolInt,
    StrictModel,
    StrictNonNegFloat,
    StrictNonNegInt,
    StrictPositiveFloat,
    StrictPositiveInt,
    thaw_value,
)
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.runtime.artifacts.assets import load_and_verify_bundle
from pi_rua.runtime.context.prompt import get_prompt_builder


class VerifiedBundleRef(StrictModel):
    """Immutable reference to a cryptographically verified FrozenHarnessBundle."""

    bundle: FrozenHarnessBundle
    path: Path
    sha256: str = Field(min_length=1)
    name: str = Field(min_length=1)

    @classmethod
    def from_bundle(cls, bundle: FrozenHarnessBundle, path: Path | str) -> VerifiedBundleRef:
        resolved_path = Path(path).expanduser().resolve()
        return cls(
            bundle=bundle,
            path=resolved_path,
            sha256=bundle.harness_sha256,
            name=bundle.resolved.name,
        )

    @property
    def resolved(self) -> ResolvedHarness:
        return self.bundle.resolved

    def to_bundle_dict(self) -> dict[str, Any]:
        return self.bundle.model_dump(mode="json")


class ResolvedEndpointConfig(StrictModel):
    """Model endpoint & transport settings; credentials excluded from dump/repr."""

    model: str = Field(min_length=1)
    provider_url: str | None = None
    provider_profile: str | None = None
    api_key: str | None = Field(default=None, exclude=True, repr=False)
    timeout_s: StrictPositiveFloat = 600.0
    retries: StrictNonNegInt = 2
    retry_backoff_s: StrictNonNegFloat = 5.0
    reasoning_effort: ReasoningEffortLevel | None = None
    parallel_tool_calls: bool = True
    context_window: StrictPositiveInt | None = None
    auto_compact_token_limit: StrictPositiveInt | None = None


class ResolvedCodexRuntime(StrictModel):
    agent_python: str | None = None
    base_prompt: Literal["default", "robot"] = "robot"
    isolated: bool = False
    web_search: Literal["disabled", "cached", "live"] | None = None
    shell_tools: bool = False
    context_window: StrictPositiveInt | None = None
    auto_compact_token_limit: StrictPositiveInt | None = None
    mcp_parallel_dispatch: bool = False
    mcp_timeout_s: StrictPositiveInt | None = None


class ResolvedClaudeRuntime(StrictModel):
    effort: Literal["low", "medium", "high", "max"] | None = None
    max_budget_usd: StrictPositiveFloat | None = None


class ResolvedPiAgentRuntime(StrictModel):
    thinking_level: PiThinkingLevel = "off"
    binary: str | None = None
    startup_timeout_s: StrictPositiveFloat = 60.0
    mcp_timeout_s: StrictPositiveInt = 10800
    auto_compaction: bool | None = None
    context_window: StrictPositiveInt | None = None
    auto_compact_token_limit: StrictPositiveInt | None = None


class ResolvedAgentRuntime(StrictModel):
    """Built-in planner runtime settings; None on ResolvedSessionConfig when agent is disabled."""

    backend: Literal["codex", "claude_code", "pi_agent"]
    max_turns: StrictNonNegInt = 0
    context_policy: ContextPolicyName = "identity"
    context_options: ContextWindowOptions = Field(default_factory=ContextWindowOptions)
    memory: MemoryOptions | None = None
    working_state: bool = False
    stop_on_episode_ended: bool = False
    codex: ResolvedCodexRuntime | None = None
    claude_code: ResolvedClaudeRuntime | None = None
    pi_agent: ResolvedPiAgentRuntime | None = None

    @model_validator(mode="after")
    def _validate_backend_section(self) -> ResolvedAgentRuntime:
        if self.backend == "codex" and (self.claude_code is not None or self.pi_agent is not None):
            raise ValueError("non-codex runtime sections are forbidden when backend='codex'")
        if self.backend == "claude_code" and (self.codex is not None or self.pi_agent is not None):
            raise ValueError("non-claude_code runtime sections are forbidden when backend='claude_code'")
        if self.backend == "pi_agent" and (self.codex is not None or self.claude_code is not None):
            raise ValueError("non-pi_agent runtime sections are forbidden when backend='pi_agent'")
        return self


class ResolvedLocalDeployment(StrictModel):
    """Typed local deployment launch settings (when deploy='local')."""

    backend: Literal["local_venv", "docker"] = "local_venv"
    runtime_python: Path | None = None
    runtime_profile: str | None = None
    docker_image: str | None = None
    overlay_dir: Path | None = None
    worker_python: Path | None = None
    native_root: Path | None = None
    assets_dir: Path | None = None
    cache_dir: Path | None = None
    deploy_gpu: StrictNonNegInt = 0
    port: StrictPositiveInt | None = None
    host: str = "127.0.0.1"
    startup_timeout_s: StrictPositiveFloat = 900.0
    shutdown_timeout_s: StrictPositiveFloat = 30.0
    runtime_env: tuple[str, ...] = ()
    camera_calibration: bool | None = None
    camera_extrinsics: bool | None = None


class ResolvedLaunchConfig(StrictModel):
    """Per-episode process, environment, and artifact launch parameters."""

    env_url: str | None = None
    task: str | None = None
    seed: NonBoolInt | None = None
    instruction: str | None = None
    sam3_url: str | None = None
    no_sam3: bool = True
    output_dir: Path = Path("outputs")
    log_level: str = "INFO"
    session_dir: Path | None = None
    run_id: str | None = None
    episode_timeout_s: StrictNonNegInt = 10800
    episode_deadline_monotonic: float | None = Field(default=None, exclude=True)
    episode_identity: FrozenAnyMap | None = None
    deployment: FrozenAnyMap | None = None
    camera_depth_enabled: FrozenAnyMap | None = None
    local_deploy: ResolvedLocalDeployment | None = None
    tool_debug: bool = False
    skill_writing: bool = False
    save_exchanges: bool = True
    telemetry: TelemetryLevel = "standard"
    extra_tools: tuple[str, ...] = ()
    episode_run_spec: EpisodeRunSpec | None = Field(default=None, exclude=True, repr=False)


class _MutableRuntimeBridge:
    """Thin mutable boundary adapter for legacy Layer-3 callers that write runtime fields onto args.

    Reads delegate to the immutable ResolvedSessionConfig; writes are captured locally in
    ``_overrides`` so the underlying ResolvedSessionConfig remains strictly frozen.
    """

    def __init__(self, config: ResolvedSessionConfig) -> None:
        object.__setattr__(self, "_config", config)
        object.__setattr__(self, "_overrides", {})

    def __getattr__(self, name: str) -> Any:
        overrides: dict[str, Any] = object.__getattribute__(self, "_overrides")
        if name in overrides:
            return overrides[name]
        config: ResolvedSessionConfig = object.__getattribute__(self, "_config")
        return getattr(config, name)

    def __setattr__(self, name: str, value: Any) -> None:
        overrides: dict[str, Any] = object.__getattribute__(self, "_overrides")
        overrides[name] = value

    def to_public_dict(self) -> dict[str, Any]:
        return self.apply_back().to_public_dict()

    def apply_back(self) -> ResolvedSessionConfig:
        config: ResolvedSessionConfig = object.__getattribute__(self, "_config")
        overrides: dict[str, Any] = object.__getattribute__(self, "_overrides")
        launch_updates: dict[str, Any] = {}
        if "_episode_identity" in overrides:
            launch_updates["episode_identity"] = overrides["_episode_identity"]
        if "_deployment" in overrides:
            launch_updates["deployment"] = overrides["_deployment"]
        if "camera_depth_enabled" in overrides:
            launch_updates["camera_depth_enabled"] = overrides["camera_depth_enabled"]
        if "_session_dir" in overrides and overrides["_session_dir"] is not None:
            launch_updates["session_dir"] = Path(overrides["_session_dir"])
        if "run_id" in overrides:
            launch_updates["run_id"] = overrides["run_id"]
        if "env_url" in overrides:
            launch_updates["env_url"] = overrides["env_url"]
        if "instruction" in overrides:
            launch_updates["instruction"] = overrides["instruction"]
        return config.with_launch(**launch_updates) if launch_updates else config


class ResolvedSessionConfig(StrictModel):
    """Single strongly-typed, immutable configuration object passed across interfaces/ -> runtime/ -> envs/."""

    integration: str = Field(min_length=1)
    bundle: VerifiedBundleRef
    integration_options: BaseModel
    endpoint: ResolvedEndpointConfig | None = None
    agent_runtime: ResolvedAgentRuntime | None = None
    launch: ResolvedLaunchConfig = Field(default_factory=ResolvedLaunchConfig)

    @property
    def agent_enabled(self) -> bool:
        return self.endpoint is not None and self.agent_runtime is not None

    @model_validator(mode="after")
    def _validate_agent_pair(self) -> ResolvedSessionConfig:
        if (self.endpoint is None) != (self.agent_runtime is None):
            raise ValueError("endpoint and agent_runtime must either both be set or both be None")
        return self

    def with_launch(self, **updates: Any) -> ResolvedSessionConfig:
        """Pure copy helper replacing in-place mutations while re-validating and freezing launch fields."""
        if not updates:
            return self
        launch_data = {name: getattr(self.launch, name) for name in ResolvedLaunchConfig.model_fields}
        launch_data.update(updates)
        validated_launch = ResolvedLaunchConfig.model_validate(launch_data)
        return self.model_copy(update={"launch": validated_launch})

    def to_mutable_bridge(self) -> _MutableRuntimeBridge:
        """Create an isolated mutable bridge for unmigrated Layer-3 deployment/adapter callers."""
        return _MutableRuntimeBridge(self)

    def to_public_dict(self) -> dict[str, Any]:
        """Sanitized secret-free snapshot for run.json, --print-config, and effective_harness.json."""
        endpoint_dump = self.endpoint.model_dump(mode="json") if self.endpoint else None
        if endpoint_dump is not None and endpoint_dump.get("provider_url"):
            endpoint_dump["provider_url"] = sanitize_public_url(endpoint_dump["provider_url"])
        launch_dump = self.launch.model_dump(mode="json")
        for url_key in ("env_url", "sam3_url"):
            if launch_dump.get(url_key):
                launch_dump[url_key] = sanitize_public_url(launch_dump[url_key])
        return {
            "integration": self.integration,
            "harness_name": self.bundle.name,
            "harness_sha256": self.bundle.sha256,
            "harness_path": str(self.bundle.path),
            "integration_options": self.integration_options.model_dump(mode="json"),
            "endpoint": endpoint_dump,
            "agent_runtime": self.agent_runtime.model_dump(mode="json") if self.agent_runtime else None,
            "launch": launch_dump,
            # Backward-compatible flat public summary fields (no secrets / no private keys).
            "agent_backend": self.agent_backend,
            "model": self.model,
            "claude_effort": self.claude_effort,
            "claude_max_budget_usd": self.claude_max_budget_usd,
            "reasoning_effort": self.reasoning_effort,
            "provider_profile": self.provider_profile,
            "provider_url": sanitize_public_url(self.provider_url) if self.provider_url else None,
            "env_url": sanitize_public_url(self.env_url) if self.env_url else None,
            "sam3_url": sanitize_public_url(self.sam3_url) if self.sam3_url else None,
            "no_sam3": self.no_sam3,
            "task": self.task,
            "seed": self.seed,
            "instruction": self.instruction,
            "output_dir": str(self.launch.output_dir),
            "context_policy": self.context_policy,
            "max_turns": self.max_turns,
            "episode_timeout_s": self.episode_timeout_s,
            "telemetry": self.telemetry,
        }

    # --- Read-only compatibility accessors bridging Layer 1-3 consumers until full migration ---

    @property
    def command(self) -> str:
        return "run"

    @property
    def service(self) -> str:
        return "env"

    @property
    def harness_spec(self) -> str:
        return str(self.bundle.path)

    @property
    def _verified_harness_bundle(self) -> FrozenHarnessBundle:
        return self.bundle.bundle

    @property
    def _harness_bundle_path(self) -> str:
        return str(self.bundle.path)

    @property
    def _harness_sha256(self) -> str:
        return self.bundle.sha256

    @property
    def _harness_bundle_dict(self) -> dict[str, Any]:
        return self.bundle.to_bundle_dict()

    @property
    def _episode_run_spec(self) -> EpisodeRunSpec | None:
        return self.launch.episode_run_spec

    @property
    def _session_dir(self) -> str | None:
        return str(self.launch.session_dir) if self.launch.session_dir is not None else None

    @property
    def _episode_identity(self) -> dict[str, Any] | None:
        return thaw_value(self.launch.episode_identity) if self.launch.episode_identity is not None else None

    @property
    def _deployment(self) -> dict[str, Any] | None:
        return thaw_value(self.launch.deployment) if self.launch.deployment is not None else None

    @property
    def camera_depth_enabled(self) -> dict[str, Any] | None:
        return (
            thaw_value(self.launch.camera_depth_enabled)
            if self.launch.camera_depth_enabled is not None
            else None
        )

    @property
    def _episode_deadline(self) -> float | None:
        return self.launch.episode_deadline_monotonic

    @property
    def _api_key(self) -> str | None:
        return self.endpoint.api_key if self.endpoint is not None else None

    @property
    def task(self) -> str | None:
        return self.launch.task

    @property
    def seed(self) -> int | None:
        return self.launch.seed

    @property
    def run_id(self) -> str | None:
        return self.launch.run_id

    @property
    def instruction(self) -> str | None:
        return self.launch.instruction

    @property
    def output_dir(self) -> str:
        return str(self.launch.output_dir)

    @property
    def log_level(self) -> str:
        return self.launch.log_level

    @property
    def env_url(self) -> str | None:
        return self.launch.env_url

    @property
    def sam3_url(self) -> str | None:
        return self.launch.sam3_url

    @property
    def no_sam3(self) -> bool:
        return self.launch.no_sam3

    @property
    def deploy(self) -> str | None:
        return "local" if self.launch.local_deploy is not None else None

    @property
    def backend(self) -> str:
        return self.launch.local_deploy.backend if self.launch.local_deploy is not None else "local_venv"

    @property
    def runtime_python(self) -> Path | None:
        return self.launch.local_deploy.runtime_python if self.launch.local_deploy is not None else None

    @property
    def runtime_profile(self) -> str | None:
        return self.launch.local_deploy.runtime_profile if self.launch.local_deploy is not None else None

    @property
    def docker_image(self) -> str | None:
        return self.launch.local_deploy.docker_image if self.launch.local_deploy is not None else None

    @property
    def overlay_dir(self) -> Path | None:
        return self.launch.local_deploy.overlay_dir if self.launch.local_deploy is not None else None

    @property
    def worker_python(self) -> Path | None:
        return self.launch.local_deploy.worker_python if self.launch.local_deploy is not None else None

    @property
    def native_root(self) -> Path | None:
        return self.launch.local_deploy.native_root if self.launch.local_deploy is not None else None

    @property
    def assets_dir(self) -> Path | None:
        return self.launch.local_deploy.assets_dir if self.launch.local_deploy is not None else None

    @property
    def cache_dir(self) -> Path | None:
        return self.launch.local_deploy.cache_dir if self.launch.local_deploy is not None else None

    @property
    def deploy_gpu(self) -> int:
        return self.launch.local_deploy.deploy_gpu if self.launch.local_deploy is not None else 0

    @property
    def port(self) -> int | None:
        return self.launch.local_deploy.port if self.launch.local_deploy is not None else None

    @property
    def host(self) -> str:
        return self.launch.local_deploy.host if self.launch.local_deploy is not None else "127.0.0.1"

    @property
    def startup_timeout_s(self) -> float:
        return self.launch.local_deploy.startup_timeout_s if self.launch.local_deploy is not None else 900.0

    @property
    def shutdown_timeout_s(self) -> float:
        return self.launch.local_deploy.shutdown_timeout_s if self.launch.local_deploy is not None else 30.0

    @property
    def runtime_env(self) -> list[str]:
        return list(self.launch.local_deploy.runtime_env) if self.launch.local_deploy is not None else []

    @property
    def camera_calibration(self) -> bool | None:
        return self.launch.local_deploy.camera_calibration if self.launch.local_deploy is not None else None

    @property
    def camera_extrinsics(self) -> bool | None:
        return self.launch.local_deploy.camera_extrinsics if self.launch.local_deploy is not None else None

    @property
    def cameras(self) -> list[str]:
        return list(self.bundle.resolved.sensors.cameras)

    @property
    def depth(self) -> bool:
        return self.bundle.resolved.sensors.depth

    @property
    def agent_backend(self) -> Literal["codex", "claude_code", "pi_agent"] | None:
        return self.agent_runtime.backend if self.agent_runtime is not None else None

    @property
    def model(self) -> str | None:
        return self.endpoint.model if self.endpoint is not None else None

    @property
    def reasoning_effort(self) -> ReasoningEffortLevel | None:
        return self.endpoint.reasoning_effort if self.endpoint is not None else None

    @property
    def provider_profile(self) -> str | None:
        return self.endpoint.provider_profile if self.endpoint is not None else None

    @property
    def provider_url(self) -> str | None:
        return self.endpoint.provider_url if self.endpoint is not None else None

    @property
    def provider_timeout_s(self) -> float:
        return self.endpoint.timeout_s if self.endpoint is not None else 600.0

    @property
    def provider_retries(self) -> int:
        return self.endpoint.retries if self.endpoint is not None else 2

    @property
    def provider_retry_backoff_s(self) -> float:
        return self.endpoint.retry_backoff_s if self.endpoint is not None else 5.0

    @property
    def model_parallel_tool_calls(self) -> bool:
        return (
            self.endpoint.parallel_tool_calls
            if self.endpoint is not None
            else self.bundle.resolved.execution.model_parallel_tool_calls
        )

    @property
    def model_context_window(self) -> int | None:
        return self.endpoint.context_window if self.endpoint is not None else None

    @property
    def model_auto_compact_token_limit(self) -> int | None:
        return self.endpoint.auto_compact_token_limit if self.endpoint is not None else None

    @property
    def codex_context_window(self) -> int | None:
        if self.agent_runtime is not None and self.agent_runtime.codex is not None:
            return self.agent_runtime.codex.context_window
        return None

    @property
    def codex_auto_compact_token_limit(self) -> int | None:
        if self.agent_runtime is not None and self.agent_runtime.codex is not None:
            return self.agent_runtime.codex.auto_compact_token_limit
        return None

    @property
    def agent_python(self) -> str | None:
        if self.agent_runtime is not None and self.agent_runtime.codex is not None:
            return self.agent_runtime.codex.agent_python
        return None

    @property
    def codex_isolated(self) -> bool:
        if self.agent_runtime is not None and self.agent_runtime.codex is not None:
            return self.agent_runtime.codex.isolated
        return self.bundle.resolved.agent.codex.isolated

    @property
    def codex_base_prompt(self) -> Literal["default", "robot"]:
        if self.agent_runtime is not None and self.agent_runtime.codex is not None:
            return self.agent_runtime.codex.base_prompt
        return self.bundle.resolved.agent.codex.base_prompt

    @property
    def codex_web_search(self) -> Literal["disabled", "cached", "live"] | None:
        if self.agent_runtime is not None and self.agent_runtime.codex is not None:
            return self.agent_runtime.codex.web_search
        return self.bundle.resolved.agent.codex.web_search

    @property
    def codex_shell_tools(self) -> bool:
        if self.agent_runtime is not None and self.agent_runtime.codex is not None:
            return self.agent_runtime.codex.shell_tools
        return bool(self.bundle.resolved.backend_policy.can_execute_shell)

    @property
    def mcp_timeout_s(self) -> int:
        if self.agent_runtime is not None:
            if self.agent_runtime.codex is not None and self.agent_runtime.codex.mcp_timeout_s is not None:
                return self.agent_runtime.codex.mcp_timeout_s
            if self.agent_runtime.pi_agent is not None:
                return self.agent_runtime.pi_agent.mcp_timeout_s
        if self.bundle.resolved.agent.backend == "pi_agent":
            return self.bundle.resolved.agent.pi_agent.mcp_timeout_s
        return self.bundle.resolved.agent.codex.mcp_timeout_s

    @property
    def mcp_parallel_dispatch(self) -> bool:
        if self.agent_runtime is not None and self.agent_runtime.codex is not None:
            return self.agent_runtime.codex.mcp_parallel_dispatch
        return self.bundle.resolved.agent.codex.mcp_parallel_dispatch

    @property
    def claude_effort(self) -> Literal["low", "medium", "high", "max"] | None:
        if self.agent_runtime is not None and self.agent_runtime.claude_code is not None:
            return self.agent_runtime.claude_code.effort
        return None

    @property
    def claude_max_budget_usd(self) -> float | None:
        if self.agent_runtime is not None and self.agent_runtime.claude_code is not None:
            return self.agent_runtime.claude_code.max_budget_usd
        return None

    @property
    def pi_thinking_level(self) -> PiThinkingLevel:
        if self.agent_runtime is not None and self.agent_runtime.pi_agent is not None:
            return self.agent_runtime.pi_agent.thinking_level
        return self.bundle.resolved.agent.pi_agent.thinking_level

    @property
    def pi_binary(self) -> str | None:
        if self.agent_runtime is not None and self.agent_runtime.pi_agent is not None:
            return self.agent_runtime.pi_agent.binary
        return self.bundle.resolved.agent.pi_agent.binary

    @property
    def pi_startup_timeout_s(self) -> float:
        if self.agent_runtime is not None and self.agent_runtime.pi_agent is not None:
            return self.agent_runtime.pi_agent.startup_timeout_s
        return self.bundle.resolved.agent.pi_agent.startup_timeout_s

    @property
    def pi_mcp_timeout_s(self) -> int:
        if self.agent_runtime is not None and self.agent_runtime.pi_agent is not None:
            return self.agent_runtime.pi_agent.mcp_timeout_s
        return self.bundle.resolved.agent.pi_agent.mcp_timeout_s

    @property
    def pi_auto_compaction(self) -> bool | None:
        if self.agent_runtime is not None and self.agent_runtime.pi_agent is not None:
            return self.agent_runtime.pi_agent.auto_compaction
        return self.bundle.resolved.agent.pi_agent.auto_compaction

    @property
    def pi_context_window(self) -> int | None:
        if self.agent_runtime is not None and self.agent_runtime.pi_agent is not None:
            return self.agent_runtime.pi_agent.context_window
        return None

    @property
    def pi_auto_compact_token_limit(self) -> int | None:
        if self.agent_runtime is not None and self.agent_runtime.pi_agent is not None:
            return self.agent_runtime.pi_agent.auto_compact_token_limit
        return None

    @property
    def interaction_mode(self) -> str:
        return self.bundle.resolved.agent.interaction_mode

    @property
    def tool_return_mode(self) -> str:
        return self.bundle.resolved.execution.tool_return_mode

    @property
    def resource_scheduling(self) -> str:
        return self.bundle.resolved.execution.resource_scheduling

    @property
    def max_turns(self) -> int:
        return self.bundle.resolved.execution.max_turns

    @property
    def episode_timeout_s(self) -> int:
        return self.launch.episode_timeout_s

    @property
    def stop_on_episode_ended(self) -> bool:
        if self.agent_runtime is not None:
            return self.agent_runtime.stop_on_episode_ended
        return self.bundle.resolved.execution.stop_on_episode_ended

    @property
    def observation_profile(self) -> str:
        return self.bundle.resolved.execution.observation_profile

    @property
    def context_policy(self) -> ContextPolicyName:
        return self.bundle.resolved.execution.context_policy

    @property
    def context_memory(self) -> dict[str, Any] | None:
        mem = self.bundle.resolved.execution.memory
        return mem.model_dump() if mem is not None else None

    @property
    def context_max_input_tokens(self) -> int | None:
        return self.bundle.resolved.execution.context_options.max_input_tokens

    @property
    def context_target_input_tokens(self) -> int | None:
        return self.bundle.resolved.execution.context_options.target_input_tokens

    @property
    def context_keep_recent_blocks(self) -> int:
        return self.bundle.resolved.execution.context_options.keep_recent_blocks

    @property
    def context_keep_observation_blocks(self) -> int:
        return self.bundle.resolved.execution.context_options.keep_observation_blocks

    @property
    def context_min_recent_tool_images(self) -> int:
        return self.bundle.resolved.execution.context_options.min_recent_tool_images

    @property
    def context_image_eviction_batch_size(self) -> int:
        return self.bundle.resolved.execution.context_options.image_eviction_batch_size

    @property
    def context_min_recent_reasoning_items(self) -> int | None:
        return self.bundle.resolved.execution.context_options.min_recent_reasoning_items

    @property
    def context_reasoning_eviction_batch_size(self) -> int:
        return self.bundle.resolved.execution.context_options.reasoning_eviction_batch_size

    @property
    def context_ephemeral_image_tools(self) -> tuple[str, ...]:
        return self.bundle.resolved.execution.context_options.ephemeral_image_tools

    @property
    def context_ephemeral_image_scope(self) -> Literal["turn", "state_version"]:
        return self.bundle.resolved.execution.context_options.ephemeral_image_scope

    @property
    def telemetry(self) -> TelemetryLevel:
        return self.launch.telemetry

    @property
    def save_exchanges(self) -> bool:
        return self.launch.save_exchanges

    @property
    def skill_writing(self) -> bool:
        return self.launch.skill_writing

    @property
    def crop_zoom(self) -> bool:
        return bool(self.bundle.resolved.mcp_tools.config_for("crop_zoom", False))

    @property
    def tool_debug(self) -> bool:
        return self.launch.tool_debug

    @property
    def tools(self) -> list[str]:
        return list(self.launch.extra_tools)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        opts = object.__getattribute__(self, "integration_options")
        if name in type(opts).model_fields:
            return getattr(opts, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


def _resolve_local_calibration_flags(
    resolved: ResolvedHarness,
    *,
    integration_name: str,
    integration_spec: Any | None = None,
) -> tuple[bool | None, bool | None]:
    """Translate resolved.sensors.calibration into local deployment flags (fail-closed)."""
    cal = resolved.sensors.calibration
    if not cal.intrinsics and not cal.extrinsics:
        return False, None
    if cal.intrinsics and not cal.extrinsics:
        sensor_caps = getattr(integration_spec, "sensor_capabilities", None)
        supports_ext_toggle = getattr(sensor_caps, "supports_extrinsics_toggle", None)
        if supports_ext_toggle is not True:
            raise ValueError(
                f"sensors.calibration={{intrinsics: true, extrinsics: false}} is not supported "
                f"on integration {integration_name!r}"
            )
        return None, False
    return None, None


def _resolve_integration_spec_optional(integration_name: str, integration_spec: Any | None) -> Any | None:
    if integration_spec is not None or not integration_name:
        return integration_spec
    try:
        from pi_rua.envs.adapters import load_integration

        return load_integration(integration_name).get_integration_spec()
    except ValueError:
        return None


def apply_frozen_bundle_to_args(
    bundle: FrozenHarnessBundle,
    bundle_path: Path,
    args: Any,
    *,
    agent_enabled: bool = True,
    integration_spec: Any | None = None,
) -> None:
    """Populate mutable legacy runtime args strictly from a verified FrozenHarnessBundle.

    When ``agent_enabled=False`` (e.g. ``SessionConfig(agent=None, harness_spec=...)``),
    ``args.agent_backend`` is preserved as ``None`` rather than overwritten by the bundle.
    """
    resolved = bundle.resolved
    backend = resolved.agent.backend
    bp = resolved.backend_policy

    if agent_enabled:
        args.agent_backend = backend
    else:
        args.agent_backend = None
    args.interaction_mode = resolved.agent.interaction_mode
    args.tool_return_mode = resolved.execution.tool_return_mode
    args.resource_scheduling = resolved.execution.resource_scheduling
    args.model_parallel_tool_calls = resolved.execution.model_parallel_tool_calls
    args.max_turns = resolved.execution.max_turns
    args.episode_timeout_s = resolved.execution.episode_timeout_s
    args.stop_on_episode_ended = resolved.execution.stop_on_episode_ended
    args.observation_profile = resolved.execution.observation_profile
    args.context_policy = resolved.execution.context_policy
    args.context_memory = resolved.execution.memory.model_dump() if resolved.execution.memory else None
    if resolved.execution.context_policy == "sliding_window":
        opts = resolved.execution.context_options
        args.context_max_input_tokens = opts.max_input_tokens
        args.context_target_input_tokens = opts.target_input_tokens
        args.context_keep_recent_blocks = opts.keep_recent_blocks
        args.context_keep_observation_blocks = opts.keep_observation_blocks
        args.context_min_recent_tool_images = opts.min_recent_tool_images
        args.context_image_eviction_batch_size = opts.image_eviction_batch_size
        args.context_min_recent_reasoning_items = opts.min_recent_reasoning_items
        args.context_reasoning_eviction_batch_size = opts.reasoning_eviction_batch_size
        args.context_ephemeral_image_tools = opts.ephemeral_image_tools
        args.context_ephemeral_image_scope = opts.ephemeral_image_scope

    args.telemetry = resolved.telemetry.level
    args.save_exchanges = resolved.telemetry.save_exchanges
    args.skill_writing = resolved.skills.writing
    args.crop_zoom = bool(resolved.mcp_tools.config_for("crop_zoom", False))

    locate_cfg = resolved.mcp_tools.config_for("locate")
    if not (locate_cfg is not None and getattr(locate_cfg, "sam3", False)):
        if getattr(args, "sam3_url", None):
            raise ValueError("sam3_url cannot be set when the frozen harness bundle disables mcp_tools.locate.sam3")
        args.no_sam3 = True
        args.sam3_url = None
    else:
        args.no_sam3 = False

    args.depth = resolved.sensors.depth
    args.cameras = list(resolved.sensors.cameras)
    if getattr(args, "deploy", None) == "local":
        integration_name = str(getattr(args, "integration", "") or "")
        cal_flag, ext_flag = _resolve_local_calibration_flags(
            resolved,
            integration_name=integration_name,
            integration_spec=_resolve_integration_spec_optional(integration_name, integration_spec),
        )
        args.camera_calibration = cal_flag
        args.camera_extrinsics = ext_flag

    if agent_enabled:
        if backend == "codex":
            args.codex_isolated = resolved.agent.codex.isolated
            args.codex_base_prompt = resolved.agent.codex.base_prompt
            args.codex_web_search = resolved.agent.codex.web_search
            args.mcp_timeout_s = resolved.agent.codex.mcp_timeout_s
            args.mcp_parallel_dispatch = resolved.agent.codex.mcp_parallel_dispatch
            args.codex_shell_tools = bp.can_execute_shell
        elif backend == "claude_code":
            args.reasoning_effort = "none"
            args.claude_effort = resolved.agent.claude_code.effort
            args.claude_max_budget_usd = resolved.agent.claude_code.max_budget_usd
        elif backend == "pi_agent":
            args.pi_thinking_level = resolved.agent.pi_agent.thinking_level
            args.pi_binary = resolved.agent.pi_agent.binary
            args.pi_startup_timeout_s = resolved.agent.pi_agent.startup_timeout_s
            args.pi_mcp_timeout_s = resolved.agent.pi_agent.mcp_timeout_s
            args.pi_auto_compaction = resolved.agent.pi_agent.auto_compaction
            args.mcp_timeout_s = resolved.agent.pi_agent.mcp_timeout_s

    resolved_path = str(bundle_path.expanduser().resolve())
    args.harness_spec = resolved_path
    args._harness_bundle_path = resolved_path
    args._harness_bundle_dict = bundle.model_dump(mode="json")
    args._harness_sha256 = bundle.harness_sha256
    args._verified_harness_bundle = bundle


def restore_verified_bundle(args: Any) -> FrozenHarnessBundle:
    """Return the verified FrozenHarnessBundle attached to config/args, reloading from disk if needed."""
    from pi_rua.runtime.artifacts.assets import compute_harness_sha256

    if isinstance(args, ResolvedSessionConfig):
        return args.bundle.bundle

    bundle = getattr(args, "_verified_harness_bundle", None)
    if isinstance(bundle, FrozenHarnessBundle):
        return bundle
    bundle_path = getattr(args, "_harness_bundle_path", None)
    if not bundle_path:
        raise ValueError(
            "Session requires a frozen Harness v2 bundle (_harness_bundle_path); "
            "legacy v1 execution has been removed"
        )
    registry = default_tool_config_registry()
    verified = load_and_verify_bundle(bundle_path, tool_registry=registry)
    expected_sha = getattr(args, "_harness_sha256", None)
    if expected_sha and verified.harness_sha256 != expected_sha:
        raise ValueError(
            f"Bundle hash mismatch: expected {expected_sha!r}, loaded {verified.harness_sha256!r}"
        )
    bundle_dict = getattr(args, "_harness_bundle_dict", None)
    if isinstance(bundle_dict, dict):
        embedded = FrozenHarnessBundle.model_validate(bundle_dict, context={"tool_registry": registry})
        recomputed = compute_harness_sha256(embedded.resolved, embedded.assets)
        if recomputed != embedded.harness_sha256 or embedded.harness_sha256 != verified.harness_sha256:
            raise ValueError(
                "Embedded _harness_bundle_dict failed integrity check against frozen bundle on disk"
            )
    args._verified_harness_bundle = verified
    args._harness_bundle_path = str(Path(bundle_path).expanduser().resolve())
    args._harness_bundle_dict = verified.model_dump(mode="json")
    args._harness_sha256 = verified.harness_sha256
    return verified


def _validate_service_url(name: str, value: str | None) -> None:
    if not value:
        return
    try:
        url = urlsplit(value)
        valid = (
            url.scheme in {"http", "https", "socket", "tcp", "ws", "wss"}
            and bool(url.hostname)
            and (url.port is None or url.port > 0)
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(f"--{name.replace('_', '-')} must be a valid absolute service URL")


@dataclass(frozen=True)
class _EndpointInput:
    """Normalized model transport inputs shared between EpisodeRunSpec and SessionConfig."""

    model: str
    provider_url: str | None = None
    provider_profile: str | None = None
    api_key: str | None = None
    timeout_s: float = 600.0
    retries: int = 2
    retry_backoff_s: float = 5.0
    reasoning_effort: ReasoningEffortLevel | None = None
    context_window: int | None = None
    auto_compact_token_limit: int | None = None
    agent_python: str | None = None
    codex_context_window: int | None = None
    codex_auto_compact_token_limit: int | None = None
    pi_thinking_level: PiThinkingLevel | None = None
    pi_binary: str | None = None
    pi_startup_timeout_s: float | None = None
    pi_mcp_timeout_s: int | None = None
    pi_auto_compaction: bool | None = None
    explicit_fields: frozenset[str] = frozenset()


def _resolve_sam3_flags(
    resolved: ResolvedHarness,
    *,
    sam3_url: str | None,
    no_sam3: bool | None,
) -> tuple[str | None, bool]:
    locate_cfg = resolved.mcp_tools.config_for("locate")
    sam3_enabled_by_bundle = bool(locate_cfg is not None and getattr(locate_cfg, "sam3", False))
    if not sam3_enabled_by_bundle:
        if sam3_url:
            raise ValueError(
                "sam3_url cannot be set when the frozen harness bundle disables mcp_tools.locate.sam3"
            )
        return None, True
    if no_sam3:
        raise ValueError(
            "no_sam3=True conflicts with frozen harness bundle enabling mcp_tools.locate.sam3"
        )
    effective_sam3_url = sam3_url if sam3_url is not None else runtime_env("SAM3_URL")
    return effective_sam3_url, False


def _resolve_agent_runtime_pair(
    *,
    integration: str,
    bundle_ref: VerifiedBundleRef,
    resolved: ResolvedHarness,
    validated_opts: BaseModel,
    endpoint_input: _EndpointInput,
    launch_cfg: ResolvedLaunchConfig,
) -> tuple[ResolvedEndpointConfig, ResolvedAgentRuntime]:
    from pi_rua.runtime.agents.registry import get_agent_backend
    from pi_rua.runtime.agents.runtime import resolve_model_context_spec
    from pi_rua.runtime.provider.registry import validate_provider_profile

    backend = resolved.agent.backend
    if backend != "codex" and any(
        name == "agent_python" or name.startswith(("codex_", "mcp_"))
        for name in endpoint_input.explicit_fields
    ):
        raise ValueError("Codex settings require agent_backend='codex'")
    if backend != "claude_code" and any(
        name.startswith("claude_") for name in endpoint_input.explicit_fields
    ):
        raise ValueError("Claude settings require agent_backend='claude_code'")
    if backend != "pi_agent" and any(
        name.startswith("pi_") for name in endpoint_input.explicit_fields
    ):
        raise ValueError("Pi Agent settings require agent_backend='pi_agent'")

    agent_backend = get_agent_backend(backend)
    raw_provider_url = (
        endpoint_input.provider_url
        if endpoint_input.provider_url is not None
        else runtime_env("PROVIDER_URL")
    )
    raw_api_key = endpoint_input.api_key or runtime_env("API_KEY")
    initial_reasoning: ReasoningEffortLevel | None = (
        "none" if backend == "claude_code" else endpoint_input.reasoning_effort
    )
    codex_rt: ResolvedCodexRuntime | None = None
    claude_rt: ResolvedClaudeRuntime | None = None
    pi_agent_rt: ResolvedPiAgentRuntime | None = None
    if backend == "codex":
        codex_rt = ResolvedCodexRuntime(
            agent_python=endpoint_input.agent_python,
            base_prompt=resolved.agent.codex.base_prompt,
            isolated=resolved.agent.codex.isolated,
            web_search=resolved.agent.codex.web_search,
            shell_tools=bool(resolved.backend_policy.can_execute_shell),
            context_window=endpoint_input.codex_context_window,
            auto_compact_token_limit=endpoint_input.codex_auto_compact_token_limit,
            mcp_parallel_dispatch=resolved.agent.codex.mcp_parallel_dispatch,
            mcp_timeout_s=resolved.agent.codex.mcp_timeout_s,
        )
    elif backend == "pi_agent":
        pi_opts = resolved.agent.pi_agent
        pi_agent_rt = ResolvedPiAgentRuntime(
            thinking_level=(
                endpoint_input.pi_thinking_level
                if endpoint_input.pi_thinking_level is not None
                else pi_opts.thinking_level
            ),
            binary=(
                endpoint_input.pi_binary
                if endpoint_input.pi_binary is not None
                else pi_opts.binary
            ),
            startup_timeout_s=(
                endpoint_input.pi_startup_timeout_s
                if endpoint_input.pi_startup_timeout_s is not None
                else pi_opts.startup_timeout_s
            ),
            mcp_timeout_s=(
                endpoint_input.pi_mcp_timeout_s
                if endpoint_input.pi_mcp_timeout_s is not None
                else pi_opts.mcp_timeout_s
            ),
            auto_compaction=(
                endpoint_input.pi_auto_compaction
                if endpoint_input.pi_auto_compaction is not None
                else pi_opts.auto_compaction
            ),
            context_window=endpoint_input.context_window,
            auto_compact_token_limit=endpoint_input.auto_compact_token_limit,
        )
    else:
        claude_rt = ResolvedClaudeRuntime(
            effort=resolved.agent.claude_code.effort,
            max_budget_usd=resolved.agent.claude_code.max_budget_usd,
        )

    provisional = ResolvedSessionConfig(
        integration=integration,
        bundle=bundle_ref,
        integration_options=validated_opts,
        endpoint=ResolvedEndpointConfig(
            model=endpoint_input.model,
            provider_url=raw_provider_url,
            provider_profile=endpoint_input.provider_profile,
            api_key=raw_api_key,
            timeout_s=endpoint_input.timeout_s,
            retries=endpoint_input.retries,
            retry_backoff_s=endpoint_input.retry_backoff_s,
            reasoning_effort=initial_reasoning,
            parallel_tool_calls=resolved.execution.model_parallel_tool_calls,
            context_window=endpoint_input.context_window,
            auto_compact_token_limit=endpoint_input.auto_compact_token_limit,
        ),
        agent_runtime=ResolvedAgentRuntime(
            backend=backend,
            max_turns=resolved.execution.max_turns,
            context_policy=resolved.execution.context_policy,
            context_options=resolved.execution.context_options,
            memory=resolved.execution.memory,
            working_state=resolved.execution.working_state,
            stop_on_episode_ended=resolved.execution.stop_on_episode_ended,
            codex=codex_rt,
            claude_code=claude_rt,
            pi_agent=pi_agent_rt,
        ),
        launch=launch_cfg,
    )

    bridge = provisional.to_mutable_bridge()
    agent_backend.resolve_defaults(bridge)
    if getattr(bridge, "provider_url", None) is None:
        bridge.provider_url = runtime_env("PROVIDER_URL")
    _validate_service_url("provider_url", bridge.provider_url)
    resolve_model_context_spec(bridge)
    effective_profile = bridge.provider_profile or f"passthrough.{agent_backend.model_protocol}"
    bridge.provider_profile = effective_profile
    validate_provider_profile(effective_profile, client_protocol=agent_backend.model_protocol)
    agent_backend.validate_config(bridge, set())
    if resolved.execution.context_policy != "identity" and not bridge.provider_url:
        raise ValueError("context_policy requires provider_url or PI_RUA_PROVIDER_URL")
    context = resolve_context_config(bridge)
    if resolved.execution.context_policy == "sliding_window":
        from pi_rua.runtime.context.history import create_context_policy

        create_context_policy(resolved.execution.context_policy, **context["context_options"])

    resolved_endpoint = ResolvedEndpointConfig(
        model=endpoint_input.model,
        provider_url=bridge.provider_url,
        provider_profile=effective_profile,
        api_key=raw_api_key,
        timeout_s=endpoint_input.timeout_s,
        retries=endpoint_input.retries,
        retry_backoff_s=endpoint_input.retry_backoff_s,
        reasoning_effort=bridge.reasoning_effort,
        parallel_tool_calls=resolved.execution.model_parallel_tool_calls,
        context_window=endpoint_input.context_window,
        auto_compact_token_limit=endpoint_input.auto_compact_token_limit,
    )
    if backend == "codex":
        assert codex_rt is not None
        codex_rt = codex_rt.model_copy(
            update={"agent_python": bridge.agent_python, "mcp_timeout_s": bridge.mcp_timeout_s}
        )
    elif backend == "pi_agent":
        assert pi_agent_rt is not None
        pi_agent_rt = pi_agent_rt.model_copy(
            update={
                "thinking_level": bridge.pi_thinking_level,
                "binary": bridge.pi_binary,
                "startup_timeout_s": bridge.pi_startup_timeout_s,
                "mcp_timeout_s": bridge.pi_mcp_timeout_s,
                "auto_compaction": bridge.pi_auto_compaction,
            }
        )
    else:
        assert claude_rt is not None
        claude_rt = claude_rt.model_copy(
            update={"effort": bridge.claude_effort, "max_budget_usd": bridge.claude_max_budget_usd}
        )
    resolved_agent_runtime = ResolvedAgentRuntime(
        backend=backend,
        max_turns=resolved.execution.max_turns,
        context_policy=resolved.execution.context_policy,
        context_options=resolved.execution.context_options,
        memory=resolved.execution.memory,
        working_state=resolved.execution.working_state,
        stop_on_episode_ended=resolved.execution.stop_on_episode_ended,
        codex=codex_rt,
        claude_code=claude_rt,
        pi_agent=pi_agent_rt,
    )
    return resolved_endpoint, resolved_agent_runtime


def _resolve_integration_options_and_identity(
    integration_spec: Any,
    integration_options: Mapping[str, Any],
    *,
    task: str | None,
    seed: int | None,
) -> tuple[BaseModel, str | None, int | None, str | None]:
    raw_opts = dict(integration_options) if integration_options else {}
    config_fields = integration_spec.config_model.model_fields
    if task is not None and "task" not in raw_opts and "task" in config_fields:
        raw_opts["task"] = task
    if seed is not None and "seed" not in raw_opts and "seed" in config_fields:
        raw_opts["seed"] = seed
    validated_opts = integration_spec.config_model.model_validate(raw_opts)

    opt_fields = type(validated_opts).model_fields
    effective_task = task
    if effective_task is None and "task" in opt_fields:
        opt_task = getattr(validated_opts, "task", None)
        if opt_task is not None:
            effective_task = str(opt_task)

    effective_seed: int | None = seed
    if effective_seed is None and "seed" in opt_fields:
        opt_seed = getattr(validated_opts, "seed", None)
        if isinstance(opt_seed, int) and not isinstance(opt_seed, bool):
            effective_seed = opt_seed

    effective_run_id: str | None = None
    if "run_id" in opt_fields:
        opt_run_id = getattr(validated_opts, "run_id", None)
        if opt_run_id is not None:
            effective_run_id = str(opt_run_id)

    return validated_opts, effective_task, effective_seed, effective_run_id


def build_resolved_session_config(
    *,
    integration: str,
    harness_bundle_path: Path | str,
    integration_options: Mapping[str, Any] = (),  # type: ignore[assignment]
    task: str | None = None,
    seed: int | None = None,
    output_dir: Path | str | None = None,
    env_url: str | None = None,
    sam3_url: str | None = None,
    no_sam3: bool | None = None,
    instruction: str | None = None,
    log_level: str = "INFO",
    tool_debug: bool = False,
    extra_tools: Sequence[str] = (),
    deploy: LocalDeploySpec | None = None,
    endpoint_input: _EndpointInput | None = None,
    episode_run_spec: EpisodeRunSpec | None = None,
) -> ResolvedSessionConfig:
    """Single canonical builder turning EpisodeRunSpec or SessionConfig into ResolvedSessionConfig."""
    from pi_rua.envs.adapters import load_integration

    bundle_path = Path(harness_bundle_path).expanduser().resolve()
    bundle = load_and_verify_bundle(bundle_path, tool_registry=default_tool_config_registry())
    bundle_ref = VerifiedBundleRef.from_bundle(bundle, bundle_path)
    resolved = bundle.resolved

    integration_spec = load_integration(integration).get_integration_spec()
    validated_opts, effective_task, effective_seed, effective_run_id = (
        _resolve_integration_options_and_identity(
            integration_spec,
            integration_options,
            task=task,
            seed=seed,
        )
    )

    effective_env_url = env_url if env_url is not None else runtime_env("ENV_URL")
    effective_output_dir = Path(
        str(output_dir) if output_dir is not None else (runtime_env("OUTPUT_DIR") or "outputs")
    )
    effective_sam3_url, effective_no_sam3 = _resolve_sam3_flags(
        resolved, sam3_url=sam3_url, no_sam3=no_sam3
    )

    _validate_service_url("env_url", effective_env_url)
    _validate_service_url("sam3_url", effective_sam3_url)
    if effective_env_url and urlsplit(effective_env_url).scheme not in {"http", "https"}:
        raise ValueError("--env-url must be a prepared episode HTTP(S) URL")

    local_deploy: ResolvedLocalDeployment | None = None
    if deploy is not None:
        if effective_env_url:
            raise ValueError("deploy and env_url (including PI_RUA_ENV_URL) are mutually exclusive")
        cal_flag, ext_flag = _resolve_local_calibration_flags(
            resolved,
            integration_name=integration,
            integration_spec=integration_spec,
        )
        local_deploy = ResolvedLocalDeployment(
            backend=deploy.backend,
            runtime_python=Path(deploy.runtime_python) if deploy.runtime_python else None,
            runtime_profile=deploy.runtime_profile,
            docker_image=deploy.docker_image,
            overlay_dir=Path(deploy.overlay_dir) if deploy.overlay_dir else None,
            worker_python=Path(deploy.worker_python) if deploy.worker_python else None,
            native_root=Path(deploy.native_root) if deploy.native_root else None,
            assets_dir=Path(deploy.assets_dir) if deploy.assets_dir else None,
            cache_dir=Path(deploy.cache_dir) if deploy.cache_dir else None,
            deploy_gpu=deploy.env_gpu,
            port=deploy.env_port,
            host=deploy.host,
            startup_timeout_s=deploy.startup_timeout_s,
            shutdown_timeout_s=deploy.shutdown_timeout_s,
            runtime_env=tuple(f"{k}={v}" for k, v in deploy.runtime_env.items()),
            camera_calibration=cal_flag,
            camera_extrinsics=ext_flag,
        )
    elif not effective_env_url:
        raise ValueError("env_url or PI_RUA_ENV_URL is required (or specify deploy)")

    if resolved.execution.observation_profile != "none":
        if resolved.execution.resource_scheduling != "per-resource":
            raise ValueError("observation_profile requires resource_scheduling='per-resource'")
        if resolved.execution.observation_profile != integration:
            raise ValueError("observation_profile must match integration or be 'none'")
        from pi_rua.envs.observation import load_observation_profile

        load_observation_profile(resolved.execution.observation_profile)

    launch_cfg = ResolvedLaunchConfig(
        env_url=effective_env_url,
        task=effective_task,
        seed=effective_seed,
        run_id=effective_run_id,
        instruction=instruction,
        sam3_url=effective_sam3_url,
        no_sam3=effective_no_sam3,
        output_dir=effective_output_dir,
        log_level=log_level,
        episode_timeout_s=resolved.execution.episode_timeout_s,
        local_deploy=local_deploy,
        tool_debug=tool_debug,
        skill_writing=resolved.skills.writing,
        save_exchanges=resolved.telemetry.save_exchanges,
        telemetry=resolved.telemetry.level,
        extra_tools=tuple(extra_tools),
        episode_run_spec=episode_run_spec,
    )

    resolved_endpoint: ResolvedEndpointConfig | None = None
    resolved_agent_runtime: ResolvedAgentRuntime | None = None
    if endpoint_input is not None:
        resolved_endpoint, resolved_agent_runtime = _resolve_agent_runtime_pair(
            integration=integration,
            bundle_ref=bundle_ref,
            resolved=resolved,
            validated_opts=validated_opts,
            endpoint_input=endpoint_input,
            launch_cfg=launch_cfg,
        )

    final_config = ResolvedSessionConfig(
        integration=integration,
        bundle=bundle_ref,
        integration_options=validated_opts,
        endpoint=resolved_endpoint,
        agent_runtime=resolved_agent_runtime,
        launch=launch_cfg,
    )

    if local_deploy is not None:
        from pi_rua.envs.deployment.config import validate_deployment

        validate_deployment(final_config)

    get_prompt_builder(integration)
    integration_spec.validate_cli(final_config)
    return final_config


def _base_runtime_defaults() -> dict[str, Any]:
    """Legacy default dictionary retained for backward-compatible tests."""
    return {
        "command": "run",
        "service": "env",
        "integration": None,
        "harness_spec": None,
        "task": None,
        "seed": 0,
        "run_id": None,
        "instruction": None,
        "output_dir": "outputs",
        "log_level": "INFO",
        "env_url": None,
        "sam3_url": None,
        "no_sam3": True,
        "deploy": None,
        "backend": "local_venv",
        "runtime_python": None,
        "runtime_profile": None,
        "docker_image": None,
        "overlay_dir": None,
        "worker_python": None,
        "native_root": None,
        "assets_dir": None,
        "cache_dir": None,
        "deploy_gpu": 0,
        "port": None,
        "host": "127.0.0.1",
        "startup_timeout_s": 900.0,
        "shutdown_timeout_s": 30.0,
        "runtime_env": [],
        "checkpoint": None,
        "checkpoint_sha256": None,
        "layout": None,
        "layout_sha256": None,
        "task_dir": None,
        "cameras": None,
        "depth": False,
        "camera_calibration": None,
        "camera_extrinsics": None,
        "agent_backend": None,
        "model": None,
        "reasoning_effort": None,
        "provider_profile": None,
        "provider_url": None,
        "provider_timeout_s": 600,
        "provider_retries": 2,
        "provider_retry_backoff_s": 5,
        "model_parallel_tool_calls": True,
        "model_context_window": None,
        "model_auto_compact_token_limit": None,
        "codex_context_window": None,
        "codex_auto_compact_token_limit": None,
        "agent_python": None,
        "codex_isolated": True,
        "codex_base_prompt": "robot",
        "codex_web_search": "disabled",
        "codex_shell_tools": False,
        "mcp_timeout_s": 10800,
        "mcp_parallel_dispatch": False,
        "claude_effort": None,
        "claude_max_budget_usd": None,
        "pi_thinking_level": "off",
        "pi_binary": None,
        "pi_startup_timeout_s": 60.0,
        "pi_mcp_timeout_s": 10800,
        "pi_auto_compaction": None,
        "interaction_mode": "tool_calling",
        "tool_return_mode": "immediate",
        "resource_scheduling": "per-resource",
        "max_turns": 0,
        "episode_timeout_s": 10800,
        "stop_on_episode_ended": False,
        "observation_profile": "none",
        "context_policy": "identity",
        "context_memory": None,
        "context_max_input_tokens": None,
        "context_target_input_tokens": None,
        "context_keep_recent_blocks": 4,
        "context_keep_observation_blocks": 1,
        "context_min_recent_tool_images": 3,
        "context_image_eviction_batch_size": 20,
        "context_min_recent_reasoning_items": None,
        "context_reasoning_eviction_batch_size": 8,
        "context_ephemeral_image_tools": (),
        "context_ephemeral_image_scope": "turn",
        "telemetry": "standard",
        "save_exchanges": True,
        "skill_writing": False,
        "crop_zoom": False,
        "tool_debug": False,
        "tools": [],
        "_api_key": None,
        "_episode_run_spec": None,
    }


def resolve_episode_spec(
    spec: EpisodeRunSpec,
    *,
    api_key: str | None = None,
) -> ResolvedSessionConfig:
    """Validate an EpisodeRunSpec against its frozen Harness v2 bundle and integration contract."""
    model = spec.model
    endpoint_input = _EndpointInput(
        model=model.model,
        provider_url=model.provider_url,
        provider_profile=model.provider_profile,
        api_key=api_key,
        timeout_s=model.provider_timeout_s if model.provider_timeout_s is not None else 600.0,
        retries=model.provider_retries if model.provider_retries is not None else 2,
        retry_backoff_s=model.provider_retry_backoff_s if model.provider_retry_backoff_s is not None else 5.0,
        reasoning_effort=model.reasoning_effort,
        context_window=model.context_window,
        auto_compact_token_limit=model.auto_compact_token_limit,
        agent_python=model.agent_python,
    )
    explicit_seed = (
        spec.seed
        if ("seed" in spec.model_fields_set or "seed" not in spec.integration_options)
        else None
    )
    return build_resolved_session_config(
        integration=spec.integration,
        harness_bundle_path=spec.harness_bundle_path,
        integration_options=spec.integration_options,
        task=spec.task,
        seed=explicit_seed,
        output_dir=spec.output_dir,
        env_url=spec.env_url,
        sam3_url=spec.sam3_url,
        instruction=spec.instruction,
        log_level=spec.log_level,
        deploy=spec.deploy,
        endpoint_input=endpoint_input,
        episode_run_spec=spec,
    )


def resolve_context_config(args: Any) -> dict[str, Any]:
    """Collect context policy settings independently of SDK selection."""
    policy = getattr(args, "context_policy", "identity")

    options: dict[str, Any] = {}
    memory = getattr(args, "context_memory", None)
    if policy == "memory":
        if args.agent_backend != "codex":
            raise ValueError("memory requires Codex backend")
        validated_memory = MemoryOptions.model_validate(memory)
        if (
            validated_memory.mode not in DETERMINISTIC_MEMORY_MODES
            and args.provider_profile != "passthrough.responses"
        ):
            raise ValueError("memory notes/summary requires Codex with passthrough.responses")
        options = validated_memory.model_dump()
    elif memory is not None:
        raise ValueError("context_memory requires the memory policy")
    if policy == "sliding_window":
        maximum = getattr(args, "context_max_input_tokens", None)
        target = getattr(args, "context_target_input_tokens", None)
        if maximum is None or target is None:
            raise ValueError(
                "sliding_window requires max_input_tokens and target_input_tokens"
            )
        options = {
            "max_estimated_input_tokens": maximum,
            "target_estimated_input_tokens": target,
            "reserve_output_tokens": 0,
            "keep_recent_blocks": args.context_keep_recent_blocks,
            "keep_observation_blocks": args.context_keep_observation_blocks,
            "min_recent_tool_images": args.context_min_recent_tool_images,
            "image_eviction_batch_size": args.context_image_eviction_batch_size,
            "min_recent_reasoning_items": getattr(args, "context_min_recent_reasoning_items", None),
            "reasoning_eviction_batch_size": getattr(args, "context_reasoning_eviction_batch_size", 8),
            "ephemeral_image_tools": tuple(getattr(args, "context_ephemeral_image_tools", ()) or ()),
            "ephemeral_image_scope": getattr(args, "context_ephemeral_image_scope", "turn"),
        }
    return {"context_policy": policy, "context_options": options}


@dataclass(frozen=True)
class AgentModelConfig:
    """Resolved main-agent transport settings, separate from SDK options."""

    base_url: str | None
    api_key: str | None
    adapter: str
    request_timeout_s: float
    max_retries: int
    retry_backoff_initial_s: float
    parallel_tool_calls: bool


def resolve_agent_model_config(args: Any) -> AgentModelConfig:
    if isinstance(args, ResolvedSessionConfig):
        if args.endpoint is None:
            raise ValueError("resolve_agent_model_config requires an enabled agent endpoint")
        return AgentModelConfig(
            base_url=args.endpoint.provider_url,
            api_key=args.endpoint.api_key,
            adapter=args.endpoint.provider_profile or "",
            request_timeout_s=args.endpoint.timeout_s,
            max_retries=args.endpoint.retries,
            retry_backoff_initial_s=args.endpoint.retry_backoff_s,
            parallel_tool_calls=args.endpoint.parallel_tool_calls,
        )
    return AgentModelConfig(
        base_url=args.provider_url,
        api_key=args._api_key,
        adapter=args.provider_profile,
        request_timeout_s=args.provider_timeout_s,
        max_retries=args.provider_retries,
        retry_backoff_initial_s=args.provider_retry_backoff_s,
        parallel_tool_calls=args.model_parallel_tool_calls,
    )


class AgentConfig(BaseModel):
    """Built-in planner settings; credentials are excluded from serialized configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    model: str = Field(min_length=1)
    agent_backend: str = "codex"
    reasoning_effort: ReasoningEffortLevel | None = None
    max_turns: int = Field(default=0, ge=0)
    provider_url: str | None = None
    provider_profile: str | None = None
    api_key: str | None = Field(default=None, exclude=True, repr=False)
    provider_timeout_s: float = Field(default=600, gt=0)
    provider_retries: int = Field(default=2, ge=0)
    provider_retry_backoff_s: float = Field(default=5, ge=0)
    model_parallel_tool_calls: bool = True
    model_context_window: int | None = Field(default=None, gt=0)
    model_auto_compact_token_limit: int | None = Field(default=None, gt=0)
    context_policy: Literal["identity", "sliding_window", "memory"] = "identity"
    context_memory: MemoryOptions | None = None
    context_max_input_tokens: int | None = Field(default=None, gt=0)
    context_target_input_tokens: int | None = Field(default=None, gt=0)
    context_keep_recent_blocks: int = Field(default=4, ge=0)
    context_keep_observation_blocks: int = Field(default=1, ge=0)
    context_min_recent_tool_images: int = Field(default=3, ge=0)
    context_image_eviction_batch_size: int = Field(default=20, gt=0)
    context_min_recent_reasoning_items: int | None = Field(default=None, ge=0)
    context_reasoning_eviction_batch_size: int = Field(default=8, gt=0)
    context_ephemeral_image_tools: tuple[str, ...] = ()
    context_ephemeral_image_scope: Literal["turn", "state_version"] = "turn"
    agent_python: str | None = None
    codex_base_prompt: Literal["default", "robot"] = "robot"
    codex_isolated: bool = False
    codex_web_search: Literal["disabled", "cached", "live"] | None = None
    codex_context_window: int | None = Field(default=None, gt=0)
    codex_auto_compact_token_limit: int | None = Field(default=None, gt=0)
    mcp_parallel_dispatch: bool = False
    mcp_timeout_s: int | None = Field(default=None, gt=0)
    claude_max_budget_usd: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    claude_effort: Literal["low", "medium", "high", "max"] | None = None
    pi_thinking_level: PiThinkingLevel | None = None
    pi_binary: str | None = None
    pi_startup_timeout_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    pi_mcp_timeout_s: int | None = Field(default=None, gt=0)
    pi_auto_compaction: bool | None = None
    stop_on_episode_ended: bool = False


class SessionConfig(BaseModel):
    """Thin Python SDK configuration wrapper for one prepared episode."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    integration: str = Field(min_length=1)
    harness_spec: Path | str
    env_url: str | None = None
    agent: AgentConfig | None = None
    integration_options: dict[str, Any] = Field(default_factory=dict, repr=False)
    instruction: str | None = None
    sam3_url: str | None = None
    no_sam3: bool = False
    output_dir: Path | None = None
    episode_timeout_s: int = Field(default=10800, ge=0)
    interaction_mode: Literal["tool_calling"] = "tool_calling"
    tool_return_mode: Literal["immediate", "background"] = "immediate"
    resource_scheduling: Literal["per-resource", "global-serial"] = "per-resource"
    observation_profile: str = "none"
    skill_writing: bool = False
    tool_debug: bool = False
    tools: list[str] = Field(default_factory=list)
    save_exchanges: bool = True
    telemetry: Literal["off", "standard", "debug"] = "standard"

    def resolve(self) -> ResolvedSessionConfig:
        """Validate offline and return the immutable ResolvedSessionConfig."""
        agent = self.agent
        endpoint_input: _EndpointInput | None = None
        if agent is not None:
            endpoint_input = _EndpointInput(
                model=agent.model,
                provider_url=agent.provider_url,
                provider_profile=agent.provider_profile,
                api_key=agent.api_key,
                timeout_s=agent.provider_timeout_s,
                retries=agent.provider_retries,
                retry_backoff_s=agent.provider_retry_backoff_s,
                reasoning_effort=agent.reasoning_effort,
                context_window=agent.model_context_window,
                auto_compact_token_limit=agent.model_auto_compact_token_limit,
                agent_python=agent.agent_python,
                codex_context_window=agent.codex_context_window,
                codex_auto_compact_token_limit=agent.codex_auto_compact_token_limit,
                pi_thinking_level=agent.pi_thinking_level,
                pi_binary=agent.pi_binary,
                pi_startup_timeout_s=agent.pi_startup_timeout_s,
                pi_mcp_timeout_s=agent.pi_mcp_timeout_s,
                pi_auto_compaction=agent.pi_auto_compaction,
                explicit_fields=frozenset(agent.model_fields_set),
            )
        return build_resolved_session_config(
            integration=self.integration,
            harness_bundle_path=self.harness_spec,
            integration_options=self.integration_options,
            output_dir=self.output_dir,
            env_url=self.env_url,
            sam3_url=self.sam3_url,
            no_sam3=self.no_sam3,
            instruction=self.instruction,
            tool_debug=self.tool_debug,
            extra_tools=self.tools,
            endpoint_input=endpoint_input,
        )


__all__ = [
    "AgentConfig",
    "AgentModelConfig",
    "ResolvedAgentRuntime",
    "ResolvedClaudeRuntime",
    "ResolvedCodexRuntime",
    "ResolvedEndpointConfig",
    "ResolvedLaunchConfig",
    "ResolvedLocalDeployment",
    "ResolvedPiAgentRuntime",
    "ResolvedSessionConfig",
    "SessionConfig",
    "VerifiedBundleRef",
    "_base_runtime_defaults",
    "_nonnegative",
    "_positive",
    "apply_frozen_bundle_to_args",
    "build_resolved_session_config",
    "public_config",
    "resolve_agent_model_config",
    "resolve_context_config",
    "resolve_episode_spec",
    "restore_verified_bundle",
    "runtime_env",
]
