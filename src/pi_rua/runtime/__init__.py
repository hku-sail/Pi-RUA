"""Layer 1 runtime helpers: runner lifecycle and startup audit."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pi_rua.runtime.runner import close_resource, finish_artifacts

__all__ = [
    "close_resource",
    "finish_artifacts",
]


def __getattr__(name: str) -> Any:
    if name in {"close_resource", "finish_artifacts"}:
        from pi_rua.runtime import runner

        value = getattr(runner, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
