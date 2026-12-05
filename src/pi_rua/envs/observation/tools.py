"""Declarative tools backed by an ``ObservationHub``."""

from __future__ import annotations

import json
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.tool_contracts import TOOL_TAG_OBSERVATION, ToolExecutionPolicy
from pi_rua.core.types import NonBoolInt, reject_bool_as_float
from pi_rua.envs.observation.hub import ObservationHub
from pi_rua.runtime.tools.toolkit import (
    ToolDef,
    ToolOutput,
    ToolProvider,
    ToolSpec,
    tool,
)

# Field(...) MUST precede BeforeValidator(...) so Pydantic v2 emits JSON Schema minimum/maximum.
ConfidenceFloat = Annotated[
    float,
    Field(ge=0, le=1, allow_inf_nan=False),
    BeforeValidator(reject_bool_as_float),
]


class _EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _ObservationIdArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observation_id: str


class _ListObservationsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    after_seq: NonBoolInt = Field(default=0, ge=0)
    limit: NonBoolInt = Field(default=20, ge=1, le=200)


class _PublishInsightArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observer_id: str
    observation_id: str
    world_version: NonBoolInt
    facts: list[str]
    changes: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    confidence: ConfidenceFloat | None = None
    summary: str | None = None


class _ObserverIdArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observer_id: str


class _ReadInsightUpdatesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observer_id: str
    after_seq: NonBoolInt = Field(default=0, ge=0)
    limit: NonBoolInt = Field(default=20, ge=1, le=200)


def tool_specs() -> list[ToolSpec]:
    return ObservationTools.declared_tool_specs_static()


class ObservationTools(ToolProvider):
    """Expose lightweight observation and insight operations as agent tools."""

    provider_id = "observation"
    group = "@observation"

    def __init__(self, hub: ObservationHub | None) -> None:
        self._hub = hub

    def _require_hub(self) -> ObservationHub:
        hub = self._hub
        if hub is None:
            raise RequestRejected("Observation profile is disabled")
        return hub

    def _invoke_tool(self, handler, *args, **arguments):
        if self._hub is None:
            return ToolOutput(
                success=False,
                error="Observation profile is disabled",
                extra={"no_execution": True},
            )
        try:
            return handler(*args, **arguments)
        except RequestRejected as exc:
            return ToolOutput(
                success=False,
                error=str(exc),
                extra={"no_execution": True},
            )

    @tool(
        description="Read and persist a consistent published environment observation, including during motion.",
        args_model=_EmptyArgs,
        policy=ToolExecutionPolicy(resource_key="observation", return_mode="immediate", concurrency="parallel"),
        tags=(TOOL_TAG_OBSERVATION,),
        readonly=True,
    )
    def capture_observation(self) -> ToolOutput:
        return ToolOutput(extra=self._require_hub().capture_observation())

    @tool(
        description="Read the latest shared observation and its freshness and world version.",
        args_model=_EmptyArgs,
        tags=(TOOL_TAG_OBSERVATION,),
        readonly=True,
    )
    def get_latest_observation(self) -> ToolOutput:
        return ToolOutput(extra=self._require_hub().latest_observation())

    @tool(
        description="Read a historical environment observation by observation ID.",
        args_model=_ObservationIdArgs,
        tags=(TOOL_TAG_OBSERVATION,),
        readonly=True,
    )
    def get_observation(self, observation_id: str) -> ToolOutput:
        try:
            return ToolOutput(extra=self._require_hub().get_observation(observation_id))
        except KeyError as exc:
            message = exc.args[0] if exc.args else str(exc)
            raise RequestRejected(str(message)) from exc

    @tool(
        description="List environment observations after a given sequence number.",
        args_model=_ListObservationsArgs,
        tags=(TOOL_TAG_OBSERVATION,),
        readonly=True,
    )
    def list_observations(self, after_seq: int = 0, limit: int = 20) -> ToolOutput:
        if isinstance(after_seq, bool) or after_seq < 0:
            raise RequestRejected(f"after_seq must be >= 0, got {after_seq!r}")
        if isinstance(limit, bool) or limit < 1:
            raise RequestRejected(f"limit must be >= 1, got {limit!r}")
        return ToolOutput(extra={
            "observations": self._require_hub().list_observations(
                after_seq=after_seq,
                limit=limit,
            ),
        })

    @tool(
        description="Publish a structured insight linked to an observation and world version.",
        args_model=_PublishInsightArgs,
    )
    def publish_insight(
        self,
        observer_id: str,
        observation_id: str,
        world_version: int,
        facts: list[str],
        changes: list[str] | tuple[str, ...] = (),
        risks: list[str] | tuple[str, ...] = (),
        confidence: float | None = None,
        summary: str | None = None,
    ) -> ToolOutput:
        try:
            return ToolOutput(extra={
                "insight": self._require_hub().publish_insight(
                    observer_id=observer_id,
                    observation_id=observation_id,
                    world_version=world_version,
                    facts=facts,
                    changes=changes,
                    risks=risks,
                    confidence=confidence,
                    summary=summary,
                ),
            })
        except json.JSONDecodeError:
            raise
        except (TypeError, ValueError) as exc:
            raise RequestRejected(str(exc)) from exc

    @tool(
        description="Read the latest insight published by an observer.",
        args_model=_ObserverIdArgs,
        tags=(TOOL_TAG_OBSERVATION,),
        readonly=True,
    )
    def get_latest_insight(self, observer_id: str) -> ToolOutput:
        try:
            return ToolOutput(extra={
                "insight": self._require_hub().latest_insight(observer_id),
            })
        except json.JSONDecodeError:
            raise
        except ValueError as exc:
            raise RequestRejected(str(exc)) from exc

    @tool(
        description="Read new observer insights after a cursor.",
        args_model=_ReadInsightUpdatesArgs,
        tags=(TOOL_TAG_OBSERVATION,),
        readonly=True,
    )
    def read_insight_updates(
        self,
        observer_id: str,
        after_seq: int = 0,
        limit: int = 20,
    ) -> ToolOutput:
        if isinstance(after_seq, bool) or after_seq < 0:
            raise RequestRejected(f"after_seq must be >= 0, got {after_seq!r}")
        if isinstance(limit, bool) or limit < 1:
            raise RequestRejected(f"limit must be >= 1, got {limit!r}")
        try:
            insights = self._require_hub().read_insight_updates(
                observer_id,
                after_seq=after_seq,
                limit=limit,
            )
        except json.JSONDecodeError:
            raise
        except ValueError as exc:
            raise RequestRejected(str(exc)) from exc
        next_cursor = insights[-1]["insight_seq"] if insights else after_seq
        return ToolOutput(extra={
            "insights": insights,
            "next_cursor": next_cursor,
        })


def build_observation_tools(hub: ObservationHub) -> list[ToolDef]:
    """Build observation tools in their stable public order."""
    return ObservationTools(hub).get_tools()
