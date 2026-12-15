"""Multi-benchmark YAML experiment orchestrator, batch ledger metrics, and global registry."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .batch import BatchReader
    from .config import ResolvedExperiment, resolve_experiment
    from .metrics import attempt_requests, normalize_usage, summarize, summarize_attempts
    from .pool_runner import run_prepared_pool
    from .reconcile import provider_response, reconcile
    from .registry import render_experiments_markdown, scan_all_runs, set_run_metadata
    from .slot_pool import SharedSlotPool, SlotPermit

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BatchReader": (".batch", "BatchReader"),
    "ResolvedExperiment": (".config", "ResolvedExperiment"),
    "SharedSlotPool": (".slot_pool", "SharedSlotPool"),
    "SlotPermit": (".slot_pool", "SlotPermit"),
    "attempt_requests": (".metrics", "attempt_requests"),
    "normalize_usage": (".metrics", "normalize_usage"),
    "provider_response": (".reconcile", "provider_response"),
    "reconcile": (".reconcile", "reconcile"),
    "render_experiments_markdown": (".registry", "render_experiments_markdown"),
    "resolve_experiment": (".config", "resolve_experiment"),
    "run_prepared_pool": (".pool_runner", "run_prepared_pool"),
    "scan_all_runs": (".registry", "scan_all_runs"),
    "set_run_metadata": (".registry", "set_run_metadata"),
    "summarize": (".metrics", "summarize"),
    "summarize_attempts": (".metrics", "summarize_attempts"),
}

__all__ = [
    "BatchReader",
    "ResolvedExperiment",
    "SharedSlotPool",
    "SlotPermit",
    "attempt_requests",
    "normalize_usage",
    "provider_response",
    "reconcile",
    "render_experiments_markdown",
    "resolve_experiment",
    "run_prepared_pool",
    "scan_all_runs",
    "set_run_metadata",
    "summarize",
    "summarize_attempts",
]


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
