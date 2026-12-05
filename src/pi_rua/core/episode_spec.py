"""Typed episode execution contracts shared between exp_runner and pi_rua.run."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, Field, field_validator, model_validator

from pi_rua.core.env import validate_non_secret_env_keys
from pi_rua.core.types import (
    FrozenAnyMap,
    FrozenStrMap,
    StrictModel,
    StrictNonNegFloat,
    StrictNonNegInt,
    StrictPositiveFloat,
    StrictPositiveInt,
    is_bool_like,
    reject_bool_as_int,
)

ReasoningEffortLevel = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


def _normalize_deploy_backend(value: Any) -> Any:
    if value == "local":
        return "local_venv"
    return value


def _coerce_gpu_index(value: Any) -> int:
    if value is None:
        return 0
    if is_bool_like(value):
        raise ValueError("boolean values are not valid GPU indices")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    raise ValueError(f"env_gpu must be a nonnegative integer GPU index, got {value!r}")


class ModelEndpointSpec(StrictModel):
    """Per-episode model endpoint configuration.

    NOTE: api_key is intentionally excluded; credentials travel strictly via
    the PI_RUA_API_KEY environment variable and are never persisted.
    """

    model: str = Field(min_length=1)
    provider_profile: str = "passthrough.responses"
    provider_url: str | None = None
    provider_timeout_s: StrictPositiveFloat | None = None
    provider_retries: StrictNonNegInt | None = None
    provider_retry_backoff_s: StrictNonNegFloat | None = None
    reasoning_effort: ReasoningEffortLevel | None = None
    context_window: StrictPositiveInt | None = None
    auto_compact_token_limit: StrictPositiveInt | None = None
    agent_python: str | None = None


class LocalDeploySpec(StrictModel):
    """Self-managed local_venv or Docker environment service launch contract."""

    backend: Annotated[
        Literal["local_venv", "docker"],
        BeforeValidator(_normalize_deploy_backend),
    ] = "local_venv"
    runtime_python: str | None = None
    runtime_profile: str | None = None
    docker_image: str | None = None
    overlay_dir: str | None = None
    worker_python: str | None = None
    native_root: str | None = None
    assets_dir: str | None = None
    cache_dir: str | None = None
    env_gpu: Annotated[int, Field(ge=0), BeforeValidator(_coerce_gpu_index)] = 0
    env_port: Annotated[int, Field(ge=1, le=65535), BeforeValidator(reject_bool_as_int)] | None = None
    host: str = "127.0.0.1"
    startup_timeout_s: StrictPositiveFloat = 900.0
    shutdown_timeout_s: StrictPositiveFloat = 30.0
    runtime_env: FrozenStrMap = Field(default_factory=lambda: MappingProxyType({}))

    @field_validator("runtime_env")
    @classmethod
    def _reject_secret_runtime_env(cls, value: Mapping[str, str]) -> Mapping[str, str]:
        return validate_non_secret_env_keys(value, context="deploy.runtime_env")


class EpisodeRunSpec(StrictModel):
    """Typed subprocess launch specification referencing a frozen Harness v2 bundle."""

    harness_bundle_path: str = Field(min_length=1)
    integration: str = Field(min_length=1)
    task: str = Field(min_length=1)
    seed: StrictNonNegInt = 0
    output_dir: str = Field(min_length=1)
    model: ModelEndpointSpec
    env_url: str | None = None
    deploy: LocalDeploySpec | None = None
    sam3_url: str | None = None
    instruction: str | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    integration_options: FrozenAnyMap = Field(default_factory=lambda: MappingProxyType({}))

    @model_validator(mode="after")
    def _validate_env_target(self) -> EpisodeRunSpec:
        if self.env_url and self.deploy is not None:
            raise ValueError("EpisodeRunSpec cannot set both env_url and deploy")
        return self


__all__ = [
    "EpisodeRunSpec",
    "LocalDeploySpec",
    "ModelEndpointSpec",
    "ReasoningEffortLevel",
]
