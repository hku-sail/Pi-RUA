"""Shared artifact storage and remote artifact mirroring."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pi_rua.runtime.artifacts.mirror import RemoteArtifactMirror

__all__ = ["RemoteArtifactMirror"]


def __getattr__(name: str) -> Any:
    if name == "RemoteArtifactMirror":
        from pi_rua.runtime.artifacts.mirror import RemoteArtifactMirror

        return RemoteArtifactMirror
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
