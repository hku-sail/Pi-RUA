"""Protocols, immutable execution contexts, runner configs, and logging helpers for slot execution."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from ..archive import ArchiveReceipt, FinishedAttempt
from ..log_utils import log_line


class RunnerLogFn(Protocol):
    """Structured runner log callback injected into DynamicBatchRunner and SlotExecutor."""

    def __call__(self, tag: str, msg: str, *, log_path: Path | None = None) -> None: ...


def _runner_log(tag: str, msg: str, *, log_path: Path | None = None) -> None:
    log_line(tag, msg)
    if log_path is not None:
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%H:%M:%S")
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"[{ts}] [{tag}] {msg}\n")
        except OSError:
            pass


@dataclass(frozen=True)
class ScratchBackpressureConfig:
    """Centralized disk watermark settings for scratch backpressure (§6.2)."""

    min_free_bytes: int = 2 * 1024 * 1024 * 1024  # 2 GiB free floor
    max_scratch_bytes: int | None = None  # optional cap on run's own scratch tree


@dataclass(frozen=True)
class DynamicRunnerConfig:
    """Centralized runtime configuration for DynamicBatchRunner (§6.2)."""

    heartbeat_interval_s: float = 20.0
    poll_interval_s: float = 0.25
    archive_workers: int = 4
    startup_timeout_s: float = 600.0
    default_episode_timeout_s: float = 10800.0
    shutdown_timeout_s: float = 30.0
    escalated_shutdown_timeout_s: float = 5.0
    port_scan_span: int = 256
    port_normal_cooldown_s: float = 15.0
    port_tainted_cooldown_s: float = 120.0
    view_flush_interval_s: float = 0.15
    scratch_backpressure: ScratchBackpressureConfig = field(default_factory=ScratchBackpressureConfig)


@dataclass(frozen=True)
class SlotSpec:
    """Static resource specification for opening one execution slot."""

    slot_id: str
    slot_index: int
    gpu: int
    base_port: int
    log_path: Path


@dataclass
class SlotHandle:
    """Live slot resource handle owned by SlotExecutor across attempts."""

    slot_id: str
    slot_index: int
    gpu: int
    log_path: Path
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AttemptContext:
    """Immutable per-attempt execution context passed to `SlotExecutor.run_attempt()` (§7.2)."""

    run_id: str
    job_id: str
    attempt_id: str
    attempt_number: int
    run_generation: int
    slot_id: str
    gpu: int
    unit_key: str
    raw_task_id: str
    suite: str
    seed: int
    repeat: int
    max_steps: int | None
    integration: str | None
    allow_automatic_retry: bool | None
    unit: dict[str, Any]
    attempt_dir: Path
    scratch_dir: Path
    startup_timeout_s: float
    episode_timeout_s: float
    shutdown_timeout_s: float
    command_args: list[str] | None = None
    command_builder: Callable[[int], list[str]] | None = None
    env: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionEvent:
    """Lifecycle registration callback emitted by SlotExecutor to DynamicBatchRunner."""

    kind: Literal["spawning", "started", "service_registered", "ready", "heartbeat"]
    port: int | None = None
    pid: int | None = None
    pgid: int | None = None
    process_identity: str | None = None
    service_pid: int | None = None
    service_pgid: int | None = None
    service_identity: str | None = None
    service_container_name: str | None = None
    owned_services: tuple[dict[str, Any], ...] = ()
    command_args: list[str] | None = None
    deployment_s: float | None = None
    detail: str | None = None


@dataclass(frozen=True)
class CleanupResult:
    """Verified outcome of stopping an attempt's or slot's owned resources (§5.2, §7.2)."""

    confirmed: bool
    forced: bool = False
    remaining_pids: tuple[int, ...] = ()
    detail: str | None = None


@dataclass(frozen=True)
class RawOutcome:
    """Structured raw execution facts returned by `SlotExecutor.run_attempt()` before OutcomePolicy."""

    exit_code: int | None = None
    cancelled: bool = False
    timed_out: bool = False
    spawn_succeeded: bool = True
    pid_registered: bool = True
    confirmed_not_started: bool = False
    pre_start_error: str | None = None
    pre_start_failure_code: str | None = None
    port: int | None = None
    port_tainted: bool = False
    cleanup_confirmed: bool = True
    cleanup_detail: str | None = None
    elapsed_s: float = 0.0
    deployment_s: float | None = None
    executor_verified: bool = True


class SlotExecutor(Protocol):
    """Execution abstraction separating scheduling from slot/port/process lifecycle (§7.2)."""

    async def open_slot(self, spec: SlotSpec) -> SlotHandle: ...

    async def run_attempt(
        self,
        slot: SlotHandle,
        attempt: AttemptContext,
        on_event: Callable[[ExecutionEvent], Awaitable[None]],
    ) -> RawOutcome: ...

    async def cancel_attempt(self, slot: SlotHandle, *, reason: str, escalate: bool = False) -> CleanupResult: ...

    async def close_slot(self, slot: SlotHandle) -> CleanupResult: ...


class AttemptArchiver(Protocol):
    """Archiver protocol consumed by DynamicBatchRunner (§7.2)."""

    async def archive(
        self,
        attempt: FinishedAttempt,
        required_outputs: tuple[str, ...],
    ) -> ArchiveReceipt: ...

    async def clean_scratch(
        self,
        attempt: FinishedAttempt,
        *,
        archive_commit_verified: bool,
    ) -> bool: ...
