"""Async dynamic batch coordinator, SlotExecutor protocol, and cold-start subprocess executor."""

from __future__ import annotations

from .async_store import AsyncAttemptStoreFacade
from .cleanup import (
    CleanupSafetyGuardError,
    OwnedServiceRecord,
    _default_disk_free_bytes,
    _directory_size_bytes,
    _discover_owned_service_from_deployment,
    _is_protected_pgid,
    _pgid_exists,
    _protected_pgids,
    _remove_docker_container,
    _send_pgid_signal,
    _send_pid_signal,
    _terminate_owned_process_group,
    discover_owned_services_from_deployments,
    protected_pgids,
    send_pgid_signal_safe,
)
from .contracts import (
    AttemptArchiver,
    AttemptContext,
    CleanupResult,
    DynamicRunnerConfig,
    ExecutionEvent,
    RawOutcome,
    RunnerLogFn,
    ScratchBackpressureConfig,
    SlotExecutor,
    SlotHandle,
    SlotSpec,
    _runner_log,
)
from .executor import ColdStartSubprocessExecutor
from .runner import (
    DynamicBatchRunner,
    _build_runtime_env,
    _runner_config_from_runtime,
    run_dynamic_experiment,
)

__all__ = [
    "AsyncAttemptStoreFacade",
    "AttemptArchiver",
    "AttemptContext",
    "CleanupResult",
    "CleanupSafetyGuardError",
    "ColdStartSubprocessExecutor",
    "DynamicBatchRunner",
    "DynamicRunnerConfig",
    "ExecutionEvent",
    "OwnedServiceRecord",
    "RawOutcome",
    "RunnerLogFn",
    "ScratchBackpressureConfig",
    "SlotExecutor",
    "SlotHandle",
    "SlotSpec",
    "_build_runtime_env",
    "_default_disk_free_bytes",
    "_directory_size_bytes",
    "_discover_owned_service_from_deployment",
    "_is_protected_pgid",
    "_pgid_exists",
    "_protected_pgids",
    "_remove_docker_container",
    "_runner_config_from_runtime",
    "_runner_log",
    "_send_pgid_signal",
    "_send_pid_signal",
    "_terminate_owned_process_group",
    "discover_owned_services_from_deployments",
    "protected_pgids",
    "run_dynamic_experiment",
    "send_pgid_signal_safe",
]
