"""Shared types, schemas, and helpers for modular Layer-2 locate methods."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.spec import LocateMethod, LocateMethodMeta
from pi_rua.embodied.perception.snapshots import SnapshotViewResolver
from pi_rua.runtime.tools.toolkit import ToolOutput


@dataclass(frozen=True)
class LocateSchemaContext:
    """Environment/policy capability context used to build the locate JSON schema."""

    cameras: tuple[str, ...]
    depth_cameras: tuple[str, ...]
    calibrated_cameras: tuple[str, ...]
    scene_geometry: bool = False
    enabled_methods: frozenset[LocateMethod] = frozenset()


@dataclass(frozen=True)
class LocateCallContext:
    """Normalized runtime context for executing a single locate method."""

    episode: Any
    perception: Any
    snapshot_id: str
    requested_snapshot_id: str
    cameras: Mapping[str, Any]
    resolver: SnapshotViewResolver
    raw_outputs: bool = False
    epipolar_guidance: bool = False
    arguments: Mapping[str, Any] = field(default_factory=dict)

    @property
    def alias_meta(self) -> dict[str, str]:
        if self.requested_snapshot_id != self.snapshot_id:
            return {"requested_snapshot_id": self.requested_snapshot_id}
        return {}

    @property
    def completed_state_version(self) -> int | None:
        return getattr(getattr(self.episode, "state", None), "state_version", None)


@dataclass(frozen=True)
class LocateMethodHandler:
    """Binds a Layer-0 LocateMethodMeta to its description builder and runtime executor."""

    meta: LocateMethodMeta
    build_descriptions: Callable[[LocateSchemaContext], list[str]]
    execute: Callable[[LocateCallContext], ToolOutput]


def _reject_extra_args(arguments: Mapping[str, Any], forbidden: Sequence[str], message: str) -> None:
    if any(arguments.get(key) is not None for key in forbidden):
        raise RequestRejected(message)
