"""Single-coordinator asyncio DynamicBatchRunner and high-level `run_dynamic_experiment` entrypoint."""

from __future__ import annotations

import asyncio
import logging
import random
import signal
import time
import traceback
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..archive import (
    ArchiveReceipt,
    CompositeAttemptArchiver,
    FinishedAttempt,
    LocalRawArchiver,
    OutputArchiveReceipt,
    TrajStoreAtifHandler,
    run_traj_store_compact,
)
from ..config import (
    build_episode_command,
    find_workspace_root,
    load_env_file_vars,
    resolve_model_credentials,
    resolve_traj_tools_python,
)
from ..outcome import (
    OutcomeDecision,
    RawAttemptObservation,
    collect_raw_attempt_observation,
    evaluate_attempt_outcome,
)
from ..port_pool import PortLeasePool
from ..run_store import (
    AttemptStore,
    HostIdentity,
    PersistenceFailureError,
    RecoveryReport,
    RunOwner,
    resolve_lock_dir,
)
from ..utils import (
    build_no_proxy,
    clean_env,
    filter_clean_env_vars,
    format_tokens,
    read_json_optional,
    read_json_strict,
)
from ..worklist import (
    AttemptState,
    ClaimProposal,
    CommittedEvent,
    JobRecord,
    SlotRecord,
    WorklistConfig,
    WorklistScheduler,
)
from .async_store import AsyncAttemptStoreFacade
from .cleanup import _default_disk_free_bytes, _directory_size_bytes
from .contracts import (
    AttemptArchiver,
    AttemptContext,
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

logger = logging.getLogger(__name__)


async def _cancel_task_safely(task: asyncio.Task[Any] | None, *, label: str = "task") -> None:
    """Cancel an asyncio task if still running and await its termination without propagating cancellation."""
    if task is None:
        return
    if not task.done():
        task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception) as exc:
        logger.debug("%s terminated during shutdown: %s", label, exc)


def _validate_topology_overrides(
    *,
    concurrency_override: int | None,
    gpus_override: tuple[int, ...] | None,
    base_port_override: int | None,
) -> None:
    if concurrency_override is not None:
        if isinstance(concurrency_override, bool) or concurrency_override < 1:
            raise ValueError(f"concurrency_override must be >= 1, got {concurrency_override!r}")
    if gpus_override is not None:
        if not gpus_override:
            raise ValueError("gpus_override must contain at least one GPU id")
        for g in gpus_override:
            if isinstance(g, bool) or int(g) < 0:
                raise ValueError(f"Invalid GPU id in gpus_override: {g!r}")
    if base_port_override is not None:
        if isinstance(base_port_override, bool) or not (1024 <= int(base_port_override) <= 65500):
            raise ValueError(f"base_port_override must be in [1024, 65500], got {base_port_override!r}")


class DynamicBatchRunner:
    """Single-coordinator asyncio dynamic worklist runner (§2.2, §3.3, §4.3, §6.2)."""

    def __init__(
        self,
        *,
        store: AttemptStore,
        executor: SlotExecutor,
        archiver: AttemptArchiver | None = None,
        runner_config: DynamicRunnerConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        random_source: random.Random | Callable[[], float] | None = None,
        command_builder: Callable[[dict[str, Any], int, int, Path], list[str]] | None = None,
        env_builder: Callable[[], dict[str, str]] | None = None,
        on_heartbeat: Callable[[Path], Any] | None = None,
        on_finish: Callable[[Path], Any] | None = None,
        disk_free_fn: Callable[[Path], int] | None = None,
        host_identity: HostIdentity | None = None,
        verify_frozen_assets: bool = True,
        install_signal_handlers: bool = False,
        log_fn: RunnerLogFn | None = None,
        slot_pool: Any | None = None,
        slot_priority: int = 0,
        slot_owner_key: str | None = None,
    ) -> None:
        self.store = store
        self.executor = executor
        self.runner_config = runner_config or DynamicRunnerConfig()
        self._owns_archiver = archiver is None
        self.archiver: AttemptArchiver = archiver or LocalRawArchiver(
            max_workers=self.runner_config.archive_workers
        )
        self._clock = clock
        self._wall_clock = wall_clock
        self._random_source = random_source
        self._command_builder = command_builder
        self._env_builder = env_builder
        self._on_heartbeat = on_heartbeat
        self._on_finish = on_finish
        self._disk_free_fn = disk_free_fn or _default_disk_free_bytes
        self._host_identity = host_identity
        self._verify_frozen_assets = verify_frozen_assets
        self._install_signal_handlers = install_signal_handlers
        self._log: RunnerLogFn = log_fn or _runner_log
        self._slot_pool = slot_pool
        self._slot_priority = int(slot_priority)
        self._slot_owner_key = slot_owner_key or str(store.run_dir.name)

        self._coord_lock = asyncio.Lock()
        self._outcome_commit_lock = asyncio.Lock()
        self._wakeup = asyncio.Event()
        self._bp_probe_seq = 0
        self._bp_applied_seq = 0
        self._pending_block_commits = 0
        self._cleaning_slots: set[str] = set()
        self._tracked_tasks: set[asyncio.Task[Any]] = set()
        self._stop_signal_count = 0
        self._cancel_requested = False
        self._escalated_cancel = False
        self._persistence_halted = False
        self._persistence_error: str | None = None
        self._slot_handles: dict[str, SlotHandle] = {}
        self._scheduler: WorklistScheduler | None = None
        self._owner: RunOwner | None = None
        self._async_store: AsyncAttemptStoreFacade | None = None
        self._verified_harness_bundle: Any | None = None
        self._pool_waiters: int = 0
        self._pool_pending_claims: int = 0
        self._pool_abort_event: asyncio.Event | None = None
        self._initial_dispatch_event: asyncio.Event | None = None
        self._initial_check_remaining: int = 0

    @property
    def initial_dispatch_ready(self) -> asyncio.Event:
        """Event set once every opened slot has attempted its first dispatch check (or runner exited)."""
        if self._initial_dispatch_event is None:
            self._initial_dispatch_event = asyncio.Event()
        return self._initial_dispatch_event

    def _mark_initial_slot_checked(self) -> None:
        if self._initial_check_remaining > 0:
            self._initial_check_remaining -= 1
            if self._initial_check_remaining == 0 and self._initial_dispatch_event is not None:
                self._initial_dispatch_event.set()

    def current_demand(self) -> int:
        """Return currently runnable slot demand (`min(healthy_slots, active_or_archiving + ready_jobs)`)."""
        sched = self._scheduler
        if sched is None or self._persistence_halted or self._cancel_requested:
            return 0
        healthy_slots = sum(1 for s in sched.slots.values() if s.healthy and not s.archive_backpressure)
        if healthy_slots <= 0:
            return 0
        active_or_archiving = sum(
            1 for s in sched.slots.values() if s.active_attempt_id or s.archiving_attempt_id
        )
        ready = sched.count_ready_jobs()
        return min(healthy_slots, active_or_archiving + ready)

    def live_snapshot(self) -> dict[str, Any] | None:
        """Return an in-memory scheduler snapshot while the runner is active, or None before recovery."""
        sched = self._scheduler
        return sched.snapshot() if sched is not None else None

    def _notify_wakeup(self) -> None:
        """Generation-swapped wakeup notification preventing lost-wakeup races across slots."""
        old = self._wakeup
        self._wakeup = asyncio.Event()
        old.set()

    def _spawn_tracked(self, coro: Coroutine[Any, Any, Any], *, name: str) -> asyncio.Task[Any]:
        """Spawn a background asyncio task tracked for graceful drain on runner exit."""
        task = asyncio.get_running_loop().create_task(coro, name=name)
        self._tracked_tasks.add(task)

        def _on_done(done_task: asyncio.Task[Any]) -> None:
            self._tracked_tasks.discard(done_task)
            if done_task.cancelled():
                return
            exc = done_task.exception()
            if exc is not None:
                logger.warning("Tracked background task %s failed: %s: %s", name, type(exc).__name__, exc)

        task.add_done_callback(_on_done)
        return task

    async def _drain_tracked_tasks(self, *, timeout_s: float = 30.0) -> None:
        """Await all tracked background tasks before releasing RunOwner."""
        if not self._tracked_tasks:
            return
        pending = list(self._tracked_tasks)
        try:
            await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=timeout_s)
        except TimeoutError:
            logger.warning("Timed out draining %d tracked task(s) after %.1fs; cancelling", len(pending), timeout_s)
            for task in pending:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    def _require_async_store(self) -> AsyncAttemptStoreFacade:
        if self._async_store is None:
            raise RuntimeError("AsyncAttemptStoreFacade is not initialized outside DynamicBatchRunner.run()")
        return self._async_store

    def _mark_persistence_failure(self, scheduler: WorklistScheduler, exc: PersistenceFailureError) -> None:
        self._persistence_halted = True
        self._persistence_error = str(exc)
        if self._pool_abort_event is not None:
            self._pool_abort_event.set()
        scheduler.apply_committed(
            CommittedEvent(kind="run_control_updated", dispatch_blocked=True, block_reason=f"persistence_failure:{exc}")
        )
        self._notify_wakeup()

    async def _publish_views(
        self,
        owner: RunOwner,
        scheduler: WorklistScheduler,
        *,
        immediate: bool = False,
    ) -> None:
        """Publish derived views via AsyncAttemptStoreFacade (coalesced unless immediate/terminal/blocked)."""
        async_store = self._require_async_store()
        must_flush = (
            immediate
            or async_store.view_flush_interval_s <= 0.0
            or scheduler.dispatch_blocked
            or scheduler.draining
            or scheduler.interrupted
            or scheduler.is_complete()
        )
        if must_flush:
            async with self._coord_lock:
                snap = scheduler.snapshot()
            try:
                await async_store.flush_views_now(owner, snap)
            except PersistenceFailureError as exc:
                async with self._coord_lock:
                    self._mark_persistence_failure(scheduler, exc)
            return

        async_store.mark_views_dirty(
            owner,
            scheduler.snapshot,
            on_persistence_error=lambda exc: self._mark_persistence_failure(scheduler, exc),
        )

    async def _safe_archive(
        self,
        fin: FinishedAttempt,
        required_outputs: tuple[str, ...],
    ) -> ArchiveReceipt:
        try:
            return await self.archiver.archive(fin, required_outputs)
        except asyncio.CancelledError:
            wait_copy_fn = getattr(self.archiver, "wait_for_copy_idle", None)
            if callable(wait_copy_fn):
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    None, lambda: wait_copy_fn(fin.job_id, fin.attempt_id, timeout_s=30.0)
                )
            raise
        except Exception as exc:
            return ArchiveReceipt(
                job_id=fin.job_id,
                attempt_id=fin.attempt_id,
                slot_id=fin.slot_id,
                outputs={
                    out: OutputArchiveReceipt(
                        output_type=out,
                        state="failed",
                        error=f"Archiver raised {type(exc).__name__}: {exc}",
                    )
                    for out in required_outputs
                },
            )

    def notify_clock_advanced(self) -> None:
        """Wake waiting slots after a test advances an injected fake clock."""
        self._notify_wakeup()

    def request_drain(self, *, reason: str = "drain_requested") -> None:
        """Stop dispatching new jobs while letting in-flight attempts finish naturally (§4.3)."""
        if self._scheduler is not None:
            self._scheduler.apply_committed(CommittedEvent(kind="run_control_updated", draining=True, reason=reason))
        if self._pool_abort_event is not None:
            self._pool_abort_event.set()
        self._notify_wakeup()

    def request_cancel(self, *, reason: str = "user_signal") -> None:
        """Two-stage cancellation: 1st signal stops dispatch & cancels gracefully; 2nd escalates cleanup (§4.3)."""
        self._stop_signal_count += 1
        self._cancel_requested = True
        if self._pool_abort_event is not None:
            self._pool_abort_event.set()
        escalate = self._stop_signal_count >= 2
        if escalate:
            self._escalated_cancel = True
        if self._scheduler is not None:
            self._scheduler.apply_committed(
                CommittedEvent(kind="run_control_updated", draining=True, interrupted=True, reason=reason)
            )
        self._notify_wakeup()
        try:
            asyncio.get_running_loop()
            for handle in list(self._slot_handles.values()):
                self._spawn_tracked(
                    self.executor.cancel_attempt(handle, reason=reason, escalate=escalate),
                    name=f"cancel-{handle.slot_id}",
                )
        except RuntimeError:
            pass

    def _safe_observer_refresh(self) -> dict[str, Any] | None:
        if self._on_heartbeat is None:
            return None
        try:
            res = self._on_heartbeat(self.store.run_dir)
            return res if isinstance(res, dict) else None
        except Exception as exc:
            self._log("dynamic_runner", f"Observer refresh failed (non-fatal): {type(exc).__name__}: {exc}")
            traceback.print_exc()
            return None

    async def _check_scratch_backpressure(self, scratch_root: Path) -> bool:
        bp = self.runner_config.scratch_backpressure
        loop = asyncio.get_running_loop()

        def _probe() -> bool:
            try:
                free_bytes = self._disk_free_fn(scratch_root)
                if free_bytes < bp.min_free_bytes:
                    return True
                if bp.max_scratch_bytes is not None:
                    if _directory_size_bytes(scratch_root) >= bp.max_scratch_bytes:
                        return True
                return False
            except OSError:
                return True

        return await loop.run_in_executor(None, _probe)

    async def _compensate_pending_archives_and_cleanups(
        self,
        owner: RunOwner,
        scheduler: WorklistScheduler,
        report: RecoveryReport,
    ) -> None:
        req_outputs = report.config.required_archive_outputs
        async_store = self._require_async_store()

        for fin in report.scratch_cleanups:
            cleaned = await self.archiver.clean_scratch(fin, archive_commit_verified=True)
            if cleaned:
                await async_store.call(self.store.mark_scratch_cleaned, owner, fin.job_id, fin.attempt_id)
                async with self._coord_lock:
                    job = scheduler.jobs.get(fin.job_id)
                    if job and fin.attempt_id in job.attempts:
                        job.attempts[fin.attempt_id].scratch_cleaned = True

        for fin in report.pending_archives:
            archive_start = self._clock()
            receipt = await self._safe_archive(fin, req_outputs)
            archive_s = self._clock() - archive_start
            all_committed = receipt.all_required_committed(req_outputs)
            arch_ev = await async_store.call(
                self.store.commit_archive,
                owner,
                receipt,
                required_outputs=req_outputs,
                archive_s=archive_s,
                scratch_cleaned=False,
            )
            async with self._coord_lock:
                scheduler.apply_committed(arch_ev)
            if all_committed:
                cleaned = await self.archiver.clean_scratch(fin, archive_commit_verified=True)
                if cleaned:
                    await async_store.call(self.store.mark_scratch_cleaned, owner, fin.job_id, fin.attempt_id)
                    async with self._coord_lock:
                        job = scheduler.jobs.get(fin.job_id)
                        if job and fin.attempt_id in job.attempts:
                            job.attempts[fin.attempt_id].scratch_cleaned = True

    async def _apply_resume_operations(
        self,
        owner: RunOwner,
        scheduler: WorklistScheduler,
        *,
        resume_mode: bool,
        target_jobs: tuple[str, ...] | None,
        add_attempts: int,
        retry_blocked: bool,
        reason: str,
        op_id: str | None,
    ) -> None:
        async_store = self._require_async_store()
        all_job_ids = tuple(scheduler.jobs.keys())
        selected = target_jobs if target_jobs else all_job_ids
        for jid in selected:
            if jid not in scheduler.jobs:
                raise ValueError(f"Unknown job_id in resume selection: {jid!r}")

        current_commit_seq = max(0, scheduler._next_commit_seq - 1)
        if add_attempts > 0:
            if not target_jobs:
                raise ValueError("--add-attempts requires explicit --jobs selection (§5.3)")
            actual_op_id = op_id or f"add_attempts_{uuid4().hex[:12]}"
            snap_res = {jid: scheduler.jobs[jid].reserved_attempts for jid in selected}
            inserted = await async_store.call(
                self.store.append_control_operation,
                owner,
                kind="budget_added",
                op_id=actual_op_id,
                job_ids=selected,
                job_reserved_at_op=snap_res,
                at_commit_seq=current_commit_seq,
                add_attempts=add_attempts,
                reason=reason,
            )
            if inserted:
                scheduler.apply_committed(
                    CommittedEvent(
                        kind="budget_added",
                        op_id=actual_op_id,
                        job_ids=selected,
                        add_attempts=add_attempts,
                        reason=reason,
                    )
                )

        if retry_blocked:
            if not target_jobs:
                raise ValueError("--retry-blocked requires explicit --jobs selection (§5.3)")
            actual_op_id = (
                f"{op_id}_unblock"
                if (op_id and add_attempts > 0)
                else (op_id or f"retry_blocked_{uuid4().hex[:12]}")
            )
            snap_res = {jid: scheduler.jobs[jid].reserved_attempts for jid in selected}
            inserted = await async_store.call(
                self.store.append_control_operation,
                owner,
                kind="blocked_retried",
                op_id=actual_op_id,
                job_ids=selected,
                job_reserved_at_op=snap_res,
                at_commit_seq=current_commit_seq,
                reason=reason,
            )
            if inserted:
                scheduler.apply_committed(
                    CommittedEvent(
                        kind="blocked_retried",
                        op_id=actual_op_id,
                        job_ids=selected,
                        reason=reason,
                    )
                )
            if not scheduler.dispatch_blocked:
                await async_store.call(
                    self.store.update_run_control, owner, dispatch_blocked=False, block_reason=None
                )

        if resume_mode and (scheduler.interrupted or any(j.state == "INTERRUPTED" for j in scheduler.jobs.values())):
            resume_op_id = f"resume_int_{owner.run_generation}_{uuid4().hex[:8]}"
            int_jobs = tuple(j.job_id for j in scheduler.jobs.values() if j.state == "INTERRUPTED")
            snap_res = {jid: scheduler.jobs[jid].reserved_attempts for jid in int_jobs}
            await async_store.call(
                self.store.append_control_operation,
                owner,
                kind="interrupted_resumed",
                op_id=resume_op_id,
                job_ids=int_jobs,
                job_reserved_at_op=snap_res,
                at_commit_seq=current_commit_seq,
                reason=reason or "user_resume",
            )
            scheduler.apply_committed(
                CommittedEvent(
                    kind="interrupted_resumed",
                    op_id=resume_op_id,
                    job_ids=int_jobs,
                    reason=reason or "user_resume",
                )
            )
            await async_store.call(self.store.update_run_control, owner, interrupted=False, draining=False)

    async def _apply_topology_overrides(
        self,
        owner: RunOwner,
        scheduler: WorklistScheduler,
        manifest: dict[str, Any],
        *,
        concurrency_override: int | None,
        gpus_override: tuple[int, ...] | None,
        base_port_override: int | None,
        reason: str,
    ) -> tuple[list[dict[str, Any]], int]:
        """Apply resume-only hardware topology overrides without mutating immutable manifest.json."""
        runtime_cfg = manifest.get("runtime") or {}
        eff_base_port = int(base_port_override if base_port_override is not None else runtime_cfg.get("base_port", 19500))
        if concurrency_override is None and gpus_override is None and base_port_override is None:
            return list(manifest["slots"]), eff_base_port

        _validate_topology_overrides(
            concurrency_override=concurrency_override,
            gpus_override=gpus_override,
            base_port_override=base_port_override,
        )
        manifest_gpus = [int(g) for g in (runtime_cfg.get("gpus") or [0])]
        eff_gpus = [int(g) for g in gpus_override] if gpus_override is not None else manifest_gpus
        remaining_jobs = sum(
            1 for j in scheduler.jobs.values() if j.state not in ("COMPLETED_VALID", "EXHAUSTED_INVALID")
        )
        default_conc = len(manifest["slots"])
        if concurrency_override is not None:
            eff_conc = min(int(concurrency_override), max(1, remaining_jobs)) if remaining_jobs > 0 else int(concurrency_override)
        else:
            eff_conc = default_conc

        eff_slots = [
            {"slot_id": f"slot_{idx:02d}", "slot_index": idx, "gpu": int(eff_gpus[idx % len(eff_gpus)])}
            for idx in range(eff_conc)
        ]
        prev_slots = scheduler.slots
        new_slots: dict[str, SlotRecord] = {}
        for s in eff_slots:
            sid = str(s["slot_id"])
            existing = prev_slots.get(sid)
            if existing is not None:
                new_slots[sid] = SlotRecord(
                    slot_id=sid,
                    slot_index=int(s["slot_index"]),
                    gpu=int(s["gpu"]),
                    healthy=existing.healthy,
                    isolated_reason=existing.isolated_reason,
                    consecutive_failures=existing.consecutive_failures,
                    active_job_id=existing.active_job_id,
                    active_attempt_id=existing.active_attempt_id,
                    archiving_job_id=existing.archiving_job_id,
                    archiving_attempt_id=existing.archiving_attempt_id,
                    archive_backpressure=existing.archive_backpressure,
                )
            else:
                new_slots[sid] = SlotRecord(slot_id=sid, slot_index=int(s["slot_index"]), gpu=int(s["gpu"]))
        scheduler.slots = new_slots
        async_store = self._require_async_store()
        topo_op_id = f"topology_{owner.run_generation}_{uuid4().hex[:8]}"
        await async_store.call(
            self.store.append_control_operation,
            owner,
            kind="topology_updated",
            op_id=topo_op_id,
            job_ids=(),
            job_reserved_at_op={},
            at_commit_seq=max(0, scheduler._next_commit_seq - 1),
            reason=reason or "resume_topology_override",
            extra={
                "gpus": eff_gpus,
                "concurrency": eff_conc,
                "requested_concurrency": concurrency_override,
                "base_port": eff_base_port,
            },
        )
        return eff_slots, eff_base_port

    def _emit_heartbeat_summary(
        self,
        snap: dict[str, Any],
        *,
        summary: dict[str, Any] | None,
        started_mono: float,
    ) -> None:
        counts = snap.get("counts") or {}
        slots = snap.get("slots") or {}
        total_slots = len(slots)
        healthy_slots = sum(1 for s in slots.values() if s.get("healthy"))
        active_slots = sum(1 for s in slots.values() if s.get("active_attempt_id") or s.get("archiving_attempt_id"))

        extra_parts: list[str] = []
        for label, key in (
            ("retry_wait", "retry_wait_jobs"),
            ("blocked", "blocked_jobs"),
            ("needs_review", "needs_review_jobs"),
            ("archive_pending", "archive_pending"),
        ):
            if counts.get(key, 0):
                extra_parts.append(f"{label}={counts[key]}")
        extra_str = (", " + ", ".join(extra_parts)) if extra_parts else ""

        usage_str = ""
        if isinstance(summary, dict) and isinstance(summary.get("usage"), dict):
            usage = summary["usage"]
            usage_str = (
                f" | rounds={usage.get('model_rounds') or 0} (http={usage.get('http_attempts') or 0})"
                f" | tokens={format_tokens(usage.get('total_tokens'))}"
                f" (cached={format_tokens(usage.get('cached_tokens'))}, out={format_tokens(usage.get('output_tokens'))})"
            )

        dash_meta = read_json_optional(self.store.run_dir / "dashboard.json")
        dash_hint = f" | dashboard={dash_meta['url']}" if dash_meta.get("url") else ""
        elapsed_s = max(0.0, float(self._clock()) - started_mono)
        self._log(
            "dynamic_runner",
            f"Batch heartbeat | slots={healthy_slots}/{total_slots} (active={active_slots}) | "
            f"jobs: running={counts.get('running_jobs', 0)}, "
            f"completed_valid={counts.get('valid_jobs', 0)}/{counts.get('planned_jobs', 0)} "
            f"(success={counts.get('success_jobs', 0)}, fail={counts.get('task_failure_jobs', 0)}, "
            f"invalid={counts.get('terminal_invalid_jobs', 0)}), "
            f"pending={counts.get('pending_jobs', 0)}{extra_str}{usage_str} | elapsed={elapsed_s:.0f}s{dash_hint}",
        )

    async def _heartbeat_loop(
        self,
        owner: RunOwner,
        scheduler: WorklistScheduler,
        stop_event: asyncio.Event,
        *,
        started_mono: float,
    ) -> None:
        interval = max(0.05, float(self.runner_config.heartbeat_interval_s))
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
                break
            except TimeoutError:
                pass
            if self._persistence_halted:
                break
            await self._publish_views(owner, scheduler, immediate=True)
            if self._persistence_halted:
                break
            async with self._coord_lock:
                snap = scheduler.snapshot()
            loop = asyncio.get_running_loop()
            summary = await loop.run_in_executor(None, self._safe_observer_refresh)
            try:
                await loop.run_in_executor(
                    None,
                    lambda _snap=snap, _summary=summary: self._emit_heartbeat_summary(
                        _snap, summary=_summary, started_mono=started_mono
                    ),
                )
            except Exception as exc:
                self._log("dynamic_runner", f"Heartbeat summary formatting failed (non-fatal): {type(exc).__name__}: {exc}")

    async def _refresh_backpressure(self, scratch_root: Path, scheduler: WorklistScheduler, slot_handle: SlotHandle) -> None:
        self._bp_probe_seq += 1
        my_seq = self._bp_probe_seq
        bp_active = await self._check_scratch_backpressure(scratch_root)
        async with self._coord_lock:
            if my_seq < self._bp_applied_seq:
                return
            self._bp_applied_seq = my_seq
            if bp_active != scheduler.scratch_backpressure:
                scheduler.apply_committed(
                    CommittedEvent(kind="run_control_updated", scratch_backpressure=bp_active)
                )
                if bp_active:
                    self._log(
                        slot_handle.slot_id,
                        f"Scratch disk backpressure active on {scratch_root}; pausing new dispatch",
                        log_path=slot_handle.log_path,
                    )
                else:
                    self._notify_wakeup()

    # ---- Decomposed `_run_slot_loop` stages ----

    async def _claim_next_attempt(
        self,
        owner: RunOwner,
        scheduler: WorklistScheduler,
        slot_handle: SlotHandle,
        config: WorklistConfig,
        scratch_root: Path,
    ) -> tuple[ClaimProposal | None, Path | None, bool, float | None, asyncio.Event | None]:
        """Propose next job under fast in-memory lock, then persist durable reservation off-lock on serial I/O worker.

        Returns `(proposal, scratch_dir, should_exit, wait_delay, wait_ev)`.
        """
        slot_id = slot_handle.slot_id
        async with self._coord_lock:
            if self._persistence_halted or self._cancel_requested:
                return None, None, True, None, None
            slot_rec = scheduler.slots[slot_id]
            if not slot_rec.healthy or slot_rec.archive_backpressure:
                return None, None, True, None, None
            if self._pending_block_commits > 0:
                return None, None, False, None, self._wakeup

            proposal = scheduler.propose_claim(slot_id)
            if proposal is None:
                if scheduler.is_quiescent() and not self._cleaning_slots:
                    return None, None, True, None, None
                return None, None, False, scheduler.next_ready_delay_s(), self._wakeup

        scratch_dir = scratch_root / f"{proposal.job_id}-{proposal.attempt_id}-{uuid4().hex[:6]}"
        async_store = self._require_async_store()

        def _prepare_and_reserve() -> CommittedEvent:
            scratch_root.mkdir(parents=True, exist_ok=True)
            scratch_dir.mkdir(parents=True, exist_ok=True)
            return self.store.reserve(
                owner,
                proposal,
                scratch_dir=scratch_dir,
                gpu=slot_handle.gpu,
                required_archive_outputs=config.required_archive_outputs,
            )

        try:
            res_ev = await async_store.call(_prepare_and_reserve)
        except (PersistenceFailureError, OSError) as exc:
            async with self._coord_lock:
                scheduler.abort_proposal(proposal, block_reason=f"persistence_failure:{exc}")
                self._persistence_halted = True
                self._persistence_error = str(exc)
                if self._pool_abort_event is not None:
                    self._pool_abort_event.set()
                self._notify_wakeup()
            return None, None, True, None, None

        async with self._coord_lock:
            scheduler.apply_committed(res_ev)
        await self._publish_views(owner, scheduler)
        return proposal, scratch_dir, False, None, None

    def _halt_on_persistence_failure(
        self,
        scheduler: WorklistScheduler,
        slot_id: str,
        proposal: ClaimProposal,
        job_rec: JobRecord | None,
        exc: PersistenceFailureError,
        *,
        clear_archiving: bool = False,
    ) -> None:
        self._persistence_halted = True
        self._persistence_error = str(exc)
        if self._pool_abort_event is not None:
            self._pool_abort_event.set()
        if job_rec is not None and job_rec.active_attempt_id == proposal.attempt_id:
            job_rec.active_attempt_id = None
            job_rec.state = "NEEDS_REVIEW"
            job_rec.review_reason = "persistence_failure"
        srec = scheduler.slots[slot_id]
        if srec.active_attempt_id == proposal.attempt_id:
            srec.active_job_id = None
            srec.active_attempt_id = None
        if clear_archiving and srec.archiving_attempt_id == proposal.attempt_id:
            srec.archiving_job_id = None
            srec.archiving_attempt_id = None
        scheduler.apply_committed(
            CommittedEvent(kind="run_control_updated", dispatch_blocked=True, block_reason=f"persistence_failure:{exc}")
        )
        self._notify_wakeup()

    async def _execute_and_evaluate_attempt(
        self,
        *,
        owner: RunOwner,
        scheduler: WorklistScheduler,
        slot_handle: SlotHandle,
        proposal: ClaimProposal,
        scratch_dir: Path,
        unit: dict[str, Any],
        job_rec: JobRecord,
        integration: str | None,
        base_env: dict[str, str],
        episode_timeout_s: float,
    ) -> tuple[OutcomeDecision, AttemptState, RawOutcome, RawAttemptObservation] | None:
        """Execute one reserved attempt outside the coordinator lock and apply OutcomePolicy."""
        slot_id = slot_handle.slot_id
        adir = self.store.attempt_dir(proposal.job_id, proposal.attempt_id)
        async_store = self._require_async_store()

        cmd_builder = None
        if self._command_builder is not None:
            def _make_cmd(port: int, _u=unit, _g=slot_handle.gpu, _s=scratch_dir) -> list[str]:
                assert self._command_builder is not None
                return self._command_builder(_u, _g, port, _s / "runs")
            cmd_builder = _make_cmd

        ctx = AttemptContext(
            run_id=owner.run_id,
            job_id=proposal.job_id,
            attempt_id=proposal.attempt_id,
            attempt_number=proposal.attempt_number,
            run_generation=owner.run_generation,
            slot_id=slot_id,
            gpu=slot_handle.gpu,
            unit_key=proposal.unit_key,
            raw_task_id=proposal.raw_task_id,
            suite=proposal.suite,
            seed=proposal.seed,
            repeat=proposal.repeat,
            max_steps=proposal.max_steps,
            integration=integration,
            allow_automatic_retry=job_rec.allow_automatic_retry,
            unit=unit,
            attempt_dir=adir,
            scratch_dir=scratch_dir,
            startup_timeout_s=self.runner_config.startup_timeout_s,
            episode_timeout_s=episode_timeout_s,
            shutdown_timeout_s=self.runner_config.shutdown_timeout_s,
            command_builder=cmd_builder,
            env=dict(base_env),
        )

        exec_spawn_attempted = False
        exec_pid_registered = False

        async def _on_exec_event(ev: ExecutionEvent) -> None:
            nonlocal exec_spawn_attempted, exec_pid_registered
            if ev.kind == "spawning":
                exec_spawn_attempted = True
                ce = await async_store.call(
                    self.store.mark_spawning,
                    owner,
                    proposal.job_id,
                    proposal.attempt_id,
                    port=ev.port,
                    command_args=ev.command_args,
                )
                async with self._coord_lock:
                    scheduler.apply_committed(ce)
            elif ev.kind == "started":
                assert ev.pid is not None
                ce = await async_store.call(
                    self.store.record_process,
                    owner,
                    proposal.job_id,
                    proposal.attempt_id,
                    pid=ev.pid,
                    pgid=ev.pgid,
                    proc_identity=ev.process_identity,
                    port=ev.port,
                )
                exec_pid_registered = True
                async with self._coord_lock:
                    scheduler.apply_committed(ce)
            elif ev.kind == "service_registered":
                await async_store.call(
                    self.store.record_owned_services,
                    owner,
                    proposal.job_id,
                    proposal.attempt_id,
                    service_pid=ev.service_pid,
                    service_pgid=ev.service_pgid,
                    service_identity=ev.service_identity,
                    service_container_name=ev.service_container_name,
                    owned_services=ev.owned_services,
                )
            elif ev.kind == "ready":
                await async_store.call(
                    self.store.update_attempt_heartbeat,
                    owner,
                    proposal.job_id,
                    proposal.attempt_id,
                    deployment_s=ev.deployment_s,
                )

        if self._cancel_requested:
            raw_outcome = RawOutcome(
                cancelled=True,
                spawn_succeeded=False,
                pid_registered=False,
                confirmed_not_started=True,
                cleanup_confirmed=True,
                elapsed_s=0.0,
            )
        else:
            try:
                raw_outcome = await self.executor.run_attempt(slot_handle, ctx, _on_exec_event)
            except PersistenceFailureError as exc:
                async with self._coord_lock:
                    self._halt_on_persistence_failure(scheduler, slot_id, proposal, job_rec, exc)
                return None
            except Exception as exc:
                raw_outcome = RawOutcome(
                    exit_code=1,
                    spawn_succeeded=exec_spawn_attempted,
                    pid_registered=exec_pid_registered,
                    confirmed_not_started=not exec_spawn_attempted,
                    pre_start_error=f"Executor raised {type(exc).__name__}: {exc}",
                    cleanup_confirmed=False,
                    elapsed_s=0.0,
                )

        loop = asyncio.get_running_loop()
        obs: RawAttemptObservation = await loop.run_in_executor(
            None,
            lambda: collect_raw_attempt_observation(
                scratch_dir,
                expected_task=proposal.raw_task_id,
                expected_unit_key=proposal.unit_key,
                expected_seed=proposal.seed,
                expected_integration=integration,
                allow_automatic_retry=job_rec.allow_automatic_retry,
                executor_verified=raw_outcome.executor_verified,
                exit_code=raw_outcome.exit_code,
                cancelled=raw_outcome.cancelled,
                timed_out=raw_outcome.timed_out,
                spawn_succeeded=raw_outcome.spawn_succeeded,
                pid_registered=raw_outcome.pid_registered,
                confirmed_not_started=raw_outcome.confirmed_not_started,
                pre_start_error=raw_outcome.pre_start_error,
                pre_start_failure_code=raw_outcome.pre_start_failure_code,
            ),
        )
        if not self.store.require_outcome_contract_v2:
            obs = RawAttemptObservation(**{**obs.__dict__, "require_outcome_contract_v2": False})
        decision = evaluate_attempt_outcome(obs)
        att_state: AttemptState = (
            "interrupted" if decision.is_interrupted else ("uncertain" if decision.is_needs_review else "finished")
        )
        return decision, att_state, raw_outcome, obs

    async def _commit_attempt_outcome(
        self,
        *,
        owner: RunOwner,
        scheduler: WorklistScheduler,
        slot_id: str,
        proposal: ClaimProposal,
        job_rec: JobRecord,
        decision: OutcomeDecision,
        att_state: AttemptState,
        raw_outcome: RawOutcome,
        obs: RawAttemptObservation,
    ) -> bool:
        """Persist immutable outcome.json on serial I/O worker without blocking coordinator heartbeat; returns True if committed."""
        async_store = self._require_async_store()
        try:
            async with self._outcome_commit_lock:
                block_pending = False
                async with self._coord_lock:
                    plan = scheduler.plan_outcome_transition(
                        proposal.job_id,
                        proposal.attempt_id,
                        decision,
                        slot_id=slot_id,
                        cleanup_confirmed=raw_outcome.cleanup_confirmed,
                        wall_time_utc=self._wall_clock(),
                    )
                    if plan.block_run:
                        self._pending_block_commits += 1
                        block_pending = True
                try:
                    out_ev = await async_store.call(
                        self.store.commit_outcome,
                        owner,
                        plan,
                        slot_id=slot_id,
                        attempt_state=att_state,
                        cleanup_confirmed=raw_outcome.cleanup_confirmed,
                        has_execution_activity=obs.has_execution_activity,
                        elapsed_s=raw_outcome.elapsed_s,
                        deployment_s=raw_outcome.deployment_s,
                        exit_code=raw_outcome.exit_code,
                        cancelled=raw_outcome.cancelled,
                        timed_out=raw_outcome.timed_out,
                    )
                    async with self._coord_lock:
                        scheduler.apply_committed(out_ev)
                        if scheduler.dispatch_blocked and self._pool_abort_event is not None:
                            self._pool_abort_event.set()
                        if block_pending:
                            self._pending_block_commits = max(0, self._pending_block_commits - 1)
                            block_pending = False
                        self._notify_wakeup()
                except PersistenceFailureError as exc:
                    async with self._coord_lock:
                        self._halt_on_persistence_failure(scheduler, slot_id, proposal, job_rec, exc)
                        if block_pending:
                            self._pending_block_commits = max(0, self._pending_block_commits - 1)
                            block_pending = False
                    return False
                finally:
                    if block_pending:
                        async with self._coord_lock:
                            self._pending_block_commits = max(0, self._pending_block_commits - 1)
                            self._notify_wakeup()
            await self._publish_views(owner, scheduler)
            return True
        except PersistenceFailureError as exc:
            async with self._coord_lock:
                self._halt_on_persistence_failure(scheduler, slot_id, proposal, job_rec, exc)
            return False

    async def _archive_and_clean_attempt(
        self,
        *,
        owner: RunOwner,
        scheduler: WorklistScheduler,
        slot_handle: SlotHandle,
        proposal: ClaimProposal,
        job_rec: JobRecord,
        scratch_dir: Path,
        decision: OutcomeDecision,
        config: WorklistConfig,
        scratch_root: Path,
    ) -> bool:
        """Archive committed attempt off-lock, persist archive_commit.json, and clean scratch. Returns False to break loop."""
        slot_id = slot_handle.slot_id
        adir = self.store.attempt_dir(proposal.job_id, proposal.attempt_id)
        async_store = self._require_async_store()
        fin_attempt = FinishedAttempt(
            run_id=owner.run_id,
            job_id=proposal.job_id,
            attempt_id=proposal.attempt_id,
            slot_id=slot_id,
            attempt_dir=adir,
            scratch_dir=scratch_dir,
            expected_result_sha256=decision.source_result_sha256,
        )
        archive_start = self._clock()
        receipt = await self._safe_archive(fin_attempt, config.required_archive_outputs)
        archive_s = self._clock() - archive_start
        all_req_committed = receipt.all_required_committed(config.required_archive_outputs)

        will_clean = all_req_committed and not self._persistence_halted
        if will_clean:
            async with self._coord_lock:
                self._cleaning_slots.add(slot_id)
        try:
            arch_ev = await async_store.call(
                self.store.commit_archive,
                owner,
                receipt,
                required_outputs=config.required_archive_outputs,
                archive_s=archive_s,
                scratch_cleaned=False,
            )
            async with self._coord_lock:
                scheduler.apply_committed(arch_ev)
                if not will_clean:
                    self._notify_wakeup()
            await self._publish_views(owner, scheduler)
        except PersistenceFailureError as exc:
            async with self._coord_lock:
                self._cleaning_slots.discard(slot_id)
                self._halt_on_persistence_failure(scheduler, slot_id, proposal, None, exc, clear_archiving=True)
            return False

        if will_clean:
            try:
                cleaned = await self.archiver.clean_scratch(fin_attempt, archive_commit_verified=True)
                if cleaned:
                    try:
                        await async_store.call(
                            self.store.mark_scratch_cleaned, owner, proposal.job_id, proposal.attempt_id
                        )
                        async with self._coord_lock:
                            job_rec.attempts[proposal.attempt_id].scratch_cleaned = True
                    except PersistenceFailureError as exc:
                        async with self._coord_lock:
                            self._mark_persistence_failure(scheduler, exc)
                if not self._persistence_halted and not self._cancel_requested:
                    await self._refresh_backpressure(scratch_root, scheduler, slot_handle)
            finally:
                async with self._coord_lock:
                    self._cleaning_slots.discard(slot_id)
                    self._notify_wakeup()
            return not self._persistence_halted

        async with self._coord_lock:
            self._notify_wakeup()
        return True

    async def _wait_for_wakeup(self, wait_ev: asyncio.Event | None, wait_delay: float | None) -> None:
        if wait_ev is None:
            return
        if wait_delay is None:
            await wait_ev.wait()
        elif wait_delay > 0:
            try:
                await asyncio.wait_for(wait_ev.wait(), timeout=wait_delay)
            except TimeoutError:
                pass

    async def _acquire_pool_permit(
        self,
        scheduler: WorklistScheduler,
        slot_id: str,
        mark_checked: Callable[[], None],
    ) -> tuple[Any | None, bool, float | None, asyncio.Event | None]:
        """Acquire a shared cross-recipe slot permit only when this runner has ready work."""
        assert self._slot_pool is not None
        async with self._coord_lock:
            if self._persistence_halted or self._cancel_requested:
                mark_checked()
                return None, True, None, None
            slot_rec = scheduler.slots[slot_id]
            if not slot_rec.healthy or slot_rec.archive_backpressure:
                mark_checked()
                return None, True, None, None
            if self._pending_block_commits > 0:
                mark_checked()
                return None, False, None, self._wakeup
            ready_jobs = scheduler.count_ready_jobs()
            if ready_jobs <= self._pool_waiters + self._pool_pending_claims:
                mark_checked()
                if scheduler.is_quiescent() and not self._cleaning_slots:
                    return None, True, None, None
                return None, False, scheduler.next_ready_delay_s(), self._wakeup
            self._pool_waiters += 1

        permit: Any | None = None
        try:
            permit = self._slot_pool.try_acquire_nowait(
                owner_key=self._slot_owner_key,
                priority=self._slot_priority,
            )
            if permit is None:
                mark_checked()
                permit = await self._slot_pool.acquire(
                    owner_key=self._slot_owner_key,
                    priority=self._slot_priority,
                    abort_event=self._pool_abort_event,
                )
        finally:
            async with self._coord_lock:
                self._pool_waiters = max(0, self._pool_waiters - 1)
                if permit is not None:
                    self._pool_pending_claims += 1

        if permit is None:
            mark_checked()
            async with self._coord_lock:
                if self._persistence_halted or self._cancel_requested:
                    return None, True, None, None
                if scheduler.is_quiescent() and not self._cleaning_slots:
                    return None, True, None, None
                return None, False, scheduler.next_ready_delay_s(), self._wakeup
        return permit, False, None, None

    async def _claim_and_execute_attempt(
        self,
        *,
        owner: RunOwner,
        scheduler: WorklistScheduler,
        slot_handle: SlotHandle,
        config: WorklistConfig,
        scratch_root: Path,
        units_by_key: dict[str, dict[str, Any]],
        integration: str | None,
        base_env: dict[str, str],
        episode_timeout_s: float,
        permit: Any | None,
        mark_checked: Callable[[], None],
    ) -> tuple[
        ClaimProposal | None,
        Path | None,
        OutcomeDecision | None,
        JobRecord | None,
        bool,
        float | None,
        asyncio.Event | None,
    ]:
        """Claim, execute, and commit one attempt while releasing any shared pool permit before archiving."""
        proposal: ClaimProposal | None = None
        scratch_dir: Path | None = None
        decision: OutcomeDecision | None = None
        job_rec: JobRecord | None = None
        should_exit = False
        wait_delay: float | None = None
        wait_ev: asyncio.Event | None = None

        try:
            try:
                proposal, scratch_dir, should_exit, wait_delay, wait_ev = await self._claim_next_attempt(
                    owner, scheduler, slot_handle, config, scratch_root
                )
            finally:
                if permit is not None:
                    async with self._coord_lock:
                        self._pool_pending_claims = max(0, self._pool_pending_claims - 1)
            if proposal is not None:
                mark_checked()
                assert scratch_dir is not None
                unit = units_by_key[proposal.unit_key]
                job_rec = scheduler.jobs[proposal.job_id]
                exec_result = await self._execute_and_evaluate_attempt(
                    owner=owner,
                    scheduler=scheduler,
                    slot_handle=slot_handle,
                    proposal=proposal,
                    scratch_dir=scratch_dir,
                    unit=unit,
                    job_rec=job_rec,
                    integration=integration,
                    base_env=base_env,
                    episode_timeout_s=episode_timeout_s,
                )
                if exec_result is None:
                    should_exit = True
                else:
                    decision, att_state, raw_outcome, obs = exec_result
                    committed = await self._commit_attempt_outcome(
                        owner=owner,
                        scheduler=scheduler,
                        slot_id=slot_handle.slot_id,
                        proposal=proposal,
                        job_rec=job_rec,
                        decision=decision,
                        att_state=att_state,
                        raw_outcome=raw_outcome,
                        obs=obs,
                    )
                    if not committed:
                        should_exit = True
        finally:
            if permit is not None and self._slot_pool is not None:
                self._slot_pool.release(permit)
            mark_checked()

        return proposal, scratch_dir, decision, job_rec, should_exit, wait_delay, wait_ev

    async def _run_slot_loop(
        self,
        *,
        owner: RunOwner,
        scheduler: WorklistScheduler,
        slot_handle: SlotHandle,
        manifest: dict[str, Any],
        config: WorklistConfig,
        scratch_root: Path,
        base_env: dict[str, str],
        units_by_key: dict[str, dict[str, Any]],
        episode_timeout_s: float,
    ) -> None:
        integration = str((manifest.get("benchmark") or {}).get("integration") or "") or None
        initial_checked = False

        def _mark_checked() -> None:
            nonlocal initial_checked
            if not initial_checked:
                initial_checked = True
                self._mark_initial_slot_checked()

        try:
            while True:
                if not self._persistence_halted and not self._cancel_requested:
                    await self._refresh_backpressure(scratch_root, scheduler, slot_handle)

                permit: Any | None = None
                if self._slot_pool is not None:
                    permit, p_exit, p_delay, p_ev = await self._acquire_pool_permit(
                        scheduler, slot_handle.slot_id, _mark_checked
                    )
                    if p_exit:
                        break
                    if permit is None:
                        await self._wait_for_wakeup(p_ev, p_delay)
                        continue

                proposal, scratch_dir, decision, job_rec, should_exit, wait_delay, wait_ev = (
                    await self._claim_and_execute_attempt(
                        owner=owner,
                        scheduler=scheduler,
                        slot_handle=slot_handle,
                        config=config,
                        scratch_root=scratch_root,
                        units_by_key=units_by_key,
                        integration=integration,
                        base_env=base_env,
                        episode_timeout_s=episode_timeout_s,
                        permit=permit,
                        mark_checked=_mark_checked,
                    )
                )
                if should_exit:
                    break
                if proposal is None:
                    await self._wait_for_wakeup(wait_ev, wait_delay)
                    continue

                assert scratch_dir is not None and decision is not None and job_rec is not None
                keep_going = await self._archive_and_clean_attempt(
                    owner=owner,
                    scheduler=scheduler,
                    slot_handle=slot_handle,
                    proposal=proposal,
                    job_rec=job_rec,
                    scratch_dir=scratch_dir,
                    decision=decision,
                    config=config,
                    scratch_root=scratch_root,
                )
                if not keep_going:
                    break
        finally:
            _mark_checked()

    # ---- Decomposed `run()` helpers ----

    def _load_verified_harness_bundle(self, manifest: dict[str, Any]) -> Any | None:
        """Verify and cache the frozen Harness v2 bundle once per runner lifecycle."""
        if self._verified_harness_bundle is not None:
            return self._verified_harness_bundle
        protocol_cfg = manifest.get("protocol") or {}
        if not (manifest.get("harness_bundle_path") or protocol_cfg.get("schema_version") == 2):
            return None
        try:
            from pi_rua.runtime.artifacts.assets import RESOLVED_HARNESS_FILENAME

            from ..harness import verify_experiment_harness

            bp = Path(manifest.get("harness_bundle_path") or (self.store.run_dir / RESOLVED_HARNESS_FILENAME))
            if not bp.is_file():
                bp = self.store.run_dir / RESOLVED_HARNESS_FILENAME
            self._verified_harness_bundle = verify_experiment_harness(bp)
            return self._verified_harness_bundle
        except Exception as exc:
            logger.debug("Unable to cache verified harness bundle (%s)", exc)
            return None

    def _resolve_episode_timeout(self, manifest: dict[str, Any]) -> float:
        protocol_cfg = manifest.get("protocol") or {}
        if manifest.get("harness_bundle_path") or protocol_cfg.get("schema_version") == 2:
            bundle = self._load_verified_harness_bundle(manifest)
            if bundle is not None:
                return float(bundle.resolved.execution.episode_timeout_s)
            return self.runner_config.default_episode_timeout_s
        return float(
            (protocol_cfg.get("execution") or {}).get(
                "episode_timeout_s",
                protocol_cfg.get("episode_timeout_s", self.runner_config.default_episode_timeout_s),
            )
        )

    async def _open_all_slots(self, slot_specs: list[dict[str, Any]], base_port: int) -> None:
        self._slot_handles.clear()
        for slot_meta in slot_specs:
            spec = SlotSpec(
                slot_id=slot_meta["slot_id"],
                slot_index=int(slot_meta["slot_index"]),
                gpu=int(slot_meta["gpu"]),
                base_port=base_port,
                log_path=self.store.run_dir / "slots" / f"{slot_meta['slot_id']}.log",
            )
            self._slot_handles[spec.slot_id] = await self.executor.open_slot(spec)

    async def _finalize_run_state(
        self,
        owner: RunOwner,
        scheduler: WorklistScheduler,
        *,
        cleanup_ok: bool,
    ) -> dict[str, Any]:
        async_store = self._require_async_store()
        was_draining = scheduler.draining
        is_done_now = scheduler.is_complete()
        final_interrupted = bool(not is_done_now and (scheduler.interrupted or self._cancel_requested or was_draining))
        scheduler.apply_committed(
            CommittedEvent(kind="run_control_updated", draining=False, interrupted=final_interrupted)
        )
        snap = scheduler.snapshot()
        exit_code = (
            0
            if snap["run_state"] == "completed" and not self._persistence_halted
            else (130 if (self._cancel_requested and not is_done_now) else 1)
        )
        exit_reason = (
            self._persistence_error
            or ("user_cancelled" if (self._cancel_requested and not is_done_now) else None)
            or snap["block_reason"]
            or ("drain_stopped" if (was_draining and not is_done_now) else None)
            or ("scratch_backpressure" if scheduler.scratch_backpressure else None)
        )
        try:
            await async_store.call(
                self.store.update_run_control,
                owner,
                control_state=snap["run_state"],
                dispatch_blocked=scheduler.dispatch_blocked,
                block_reason=scheduler.block_reason,
                block_at_commit_seq=max(0, scheduler._next_commit_seq - 1) if scheduler.dispatch_blocked else None,
                draining=False,
                interrupted=final_interrupted,
                cleanup_state="clean" if cleanup_ok else "unconfirmed",
            )
            await async_store.flush_views_now(owner, snap)
            await async_store.call(
                self.store.write_exit_record,
                owner,
                run_state=snap["run_state"],
                completed_with_invalid=snap["completed_with_invalid"],
                exit_code=exit_code,
                reason=exit_reason,
            )
        except PersistenceFailureError as exc:
            logger.debug("Final run_control/exit_record write skipped after persistence failure: %s", exc)
        return snap

    async def _teardown_run_resources(
        self,
        *,
        hb_stop: asyncio.Event,
        hb_task: asyncio.Task[Any] | None,
        installed_signals: list[int],
        loop: asyncio.AbstractEventLoop,
        recovered_ok: bool,
        owner: RunOwner,
    ) -> None:
        try:
            try:
                try:
                    hb_stop.set()
                    await _cancel_task_safely(hb_task, label="heartbeat")
                    await self._drain_tracked_tasks(timeout_s=30.0)

                    for handle in list(self._slot_handles.values()):
                        try:
                            await self.executor.close_slot(handle)
                        except Exception as exc:
                            logger.debug("Failed closing slot %s during teardown: %s", handle.slot_id, exc)
                    self._slot_handles.clear()
                finally:
                    for sig in installed_signals:
                        try:
                            loop.remove_signal_handler(sig)
                        except (NotImplementedError, RuntimeError):
                            pass

                wait_all_fn = getattr(self.archiver, "wait_for_all_idle", None)
                if callable(wait_all_fn):
                    await loop.run_in_executor(None, lambda: wait_all_fn(timeout_s=60.0))
            finally:
                if self._async_store is not None:
                    try:
                        await self._async_store.close()
                    finally:
                        self._async_store = None

            on_finish = self._on_finish
            if recovered_ok and on_finish is not None:
                try:
                    await loop.run_in_executor(None, lambda: on_finish(self.store.run_dir))
                except Exception as exc:
                    self._log("dynamic_runner", f"Finish hook failed (non-fatal): {type(exc).__name__}: {exc}")
        finally:
            try:
                if self._owns_archiver:
                    close_fn = getattr(self.archiver, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception as exc:
                            logger.debug("Archiver close failed during teardown: %s", exc)
            finally:
                try:
                    owner.release()
                finally:
                    self._owner = None

    def _install_stop_signals(self, loop: asyncio.AbstractEventLoop) -> list[int]:
        installed: list[int] = []
        if not self._install_signal_handlers:
            return installed
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, lambda s=sig: self.request_cancel(reason=f"signal:{s.name}"))
                installed.append(sig)
            except (NotImplementedError, RuntimeError):
                pass
        return installed

    async def run(
        self,
        *,
        resume_mode: bool = False,
        archive_only: bool = False,
        target_jobs: tuple[str, ...] | None = None,
        add_attempts: int = 0,
        retry_blocked: bool = False,
        reason: str = "",
        op_id: str | None = None,
        concurrency_override: int | None = None,
        gpus_override: tuple[int, ...] | None = None,
        base_port_override: int | None = None,
    ) -> dict[str, Any]:
        """Execute or resume a dynamic_worklist batch to quiescence/completion."""
        owner = self.store.acquire_owner(
            host_identity=self._host_identity,
            verify_frozen_assets=self._verify_frozen_assets,
        )
        self._owner = owner
        self._verified_harness_bundle = None
        async_store = AsyncAttemptStoreFacade(
            self.store,
            view_flush_interval_s=self.runner_config.view_flush_interval_s,
        )
        self._async_store = async_store

        loop = asyncio.get_running_loop()
        installed_signals: list[int] = []
        hb_stop = asyncio.Event()
        hb_task: asyncio.Task[Any] | None = None
        recovered_ok = False

        try:
            report = await async_store.call(
                self.store.recover,
                owner,
                now_mono=self._clock(),
                now_wall_utc=self._wall_clock(),
                verify_frozen_assets=self._verify_frozen_assets,
                host_identity=self._host_identity,
                random_source=self._random_source,
            )
            recovered_ok = True
            config = report.config
            manifest = report.manifest
            scheduler = WorklistScheduler(
                report.state,
                config,
                clock=self._clock,
                random_source=self._random_source,
            )
            self._scheduler = scheduler

            await self._compensate_pending_archives_and_cleanups(owner, scheduler, report)

            if archive_only:
                snap = scheduler.snapshot()
                arch_exit = 0 if snap["counts"]["archive_pending"] == 0 else 1
                await async_store.call(self.store.update_run_control, owner, control_state=snap["run_state"])
                await async_store.flush_views_now(owner, snap)
                await async_store.call(
                    self.store.write_exit_record,
                    owner,
                    run_state=snap["run_state"],
                    completed_with_invalid=snap["completed_with_invalid"],
                    exit_code=arch_exit,
                    reason="archive_only" if arch_exit == 0 else "archive_only_incomplete",
                )
                await loop.run_in_executor(None, self._safe_observer_refresh)
                return snap

            await self._apply_resume_operations(
                owner,
                scheduler,
                resume_mode=resume_mode,
                target_jobs=target_jobs,
                add_attempts=add_attempts,
                retry_blocked=retry_blocked,
                reason=reason,
                op_id=op_id,
            )
            eff_slots, base_port = await self._apply_topology_overrides(
                owner,
                scheduler,
                manifest,
                concurrency_override=concurrency_override,
                gpus_override=gpus_override,
                base_port_override=base_port_override,
                reason=reason,
            )

            if scheduler.draining and not self._cancel_requested:
                scheduler.apply_committed(CommittedEvent(kind="run_control_updated", draining=False))
                await async_store.call(self.store.update_run_control, owner, draining=False)

            await async_store.call(self.store.update_run_control, owner, control_state="running")
            await self._publish_views(owner, scheduler, immediate=True)
            installed_signals = self._install_stop_signals(loop)

            runtime_cfg = manifest.get("runtime") or {}
            scratch_root = Path(runtime_cfg.get("scratch_root", f"/tmp/robot-gpt-runs/{self.store.run_dir.name}"))
            try:
                scratch_root.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            base_env = self._env_builder() if self._env_builder is not None else clean_env()
            units_by_key = {u["unit_key"]: u for u in manifest["units"]}
            ep_timeout = self._resolve_episode_timeout(manifest)

            await self._open_all_slots(eff_slots, base_port)
            self._pool_waiters = 0
            self._pool_pending_claims = 0
            self._pool_abort_event = asyncio.Event()
            if self._cancel_requested or self._persistence_halted:
                self._pool_abort_event.set()
            init_ev = self.initial_dispatch_ready
            init_ev.clear()
            self._initial_check_remaining = len(self._slot_handles)
            if self._initial_check_remaining == 0:
                init_ev.set()

            run_started_mono = float(self._clock())
            hb_task = asyncio.create_task(
                self._heartbeat_loop(owner, scheduler, hb_stop, started_mono=run_started_mono)
            )
            slot_tasks = [
                asyncio.create_task(
                    self._run_slot_loop(
                        owner=owner,
                        scheduler=scheduler,
                        slot_handle=handle,
                        manifest=manifest,
                        config=config,
                        scratch_root=scratch_root,
                        base_env=base_env,
                        units_by_key=units_by_key,
                        episode_timeout_s=ep_timeout,
                    )
                )
                for handle in self._slot_handles.values()
            ]
            try:
                await asyncio.gather(*slot_tasks)
            except BaseException:
                for t in slot_tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*slot_tasks, return_exceptions=True)
                raise
            finally:
                hb_stop.set()
                await _cancel_task_safely(hb_task, label="heartbeat")

            cleanup_ok = True
            for handle in list(self._slot_handles.values()):
                cres = await self.executor.close_slot(handle)
                if not cres.confirmed:
                    cleanup_ok = False
            self._slot_handles.clear()

            snap = await self._finalize_run_state(owner, scheduler, cleanup_ok=cleanup_ok)
            await loop.run_in_executor(None, self._safe_observer_refresh)
            return snap
        finally:
            if self._initial_dispatch_event is not None:
                self._initial_dispatch_event.set()
            await self._teardown_run_resources(
                hb_stop=hb_stop,
                hb_task=hb_task,
                installed_signals=installed_signals,
                loop=loop,
                recovered_ok=recovered_ok,
                owner=owner,
            )


def _build_runtime_env(manifest: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    model_cfg = dict(manifest["model"])
    runtime_cfg = manifest.get("runtime") or {}
    url, api_key = resolve_model_credentials(model_cfg, offline=False)
    model_cfg = {**model_cfg, "provider_url": url}

    env = clean_env()
    for k, v in filter_clean_env_vars(load_env_file_vars(model_cfg.get("env_file"))).items():
        env.setdefault(k, v)
    for k, v in (model_cfg.get("provider_env") or {}).items():
        env.setdefault(str(k), str(v))
    if runtime_cfg.get("provider_proxy"):
        px = runtime_cfg["provider_proxy"]
        no_px = build_no_proxy(
            [v for v in (env.get("NO_PROXY"), env.get("no_proxy")) if v],
            runtime_cfg=runtime_cfg,
        )
        env.update(
            HTTP_PROXY=px,
            HTTPS_PROXY=px,
            http_proxy=px,
            https_proxy=px,
            NO_PROXY=no_px,
            no_proxy=no_px,
        )
    env["PI_RUA_API_KEY"] = api_key
    return model_cfg, env


def _runner_config_from_runtime(runtime_cfg: dict[str, Any]) -> DynamicRunnerConfig:
    raw_bp = runtime_cfg.get("scratch_backpressure")
    bp_cfg: dict[str, Any] = raw_bp if isinstance(raw_bp, dict) else {}
    return DynamicRunnerConfig(
        heartbeat_interval_s=float(runtime_cfg.get("heartbeat_interval_s", 20.0)),
        poll_interval_s=float(runtime_cfg.get("poll_interval_s", 0.25)),
        archive_workers=int(runtime_cfg.get("archive_workers", 4)),
        startup_timeout_s=float(runtime_cfg.get("startup_timeout_s", 600.0)),
        shutdown_timeout_s=float(runtime_cfg.get("shutdown_timeout_s", 30.0)),
        port_scan_span=int(runtime_cfg.get("port_scan_span", 256)),
        port_normal_cooldown_s=float(runtime_cfg.get("port_normal_cooldown_s", 15.0)),
        port_tainted_cooldown_s=float(runtime_cfg.get("port_tainted_cooldown_s", 120.0)),
        view_flush_interval_s=float(runtime_cfg.get("view_flush_interval_s", 0.15)),
        scratch_backpressure=ScratchBackpressureConfig(
            min_free_bytes=int(bp_cfg.get("min_free_bytes", 2 * 1024 * 1024 * 1024)),
            max_scratch_bytes=int(bp_cfg["max_scratch_bytes"]) if bp_cfg.get("max_scratch_bytes") is not None else None,
        ),
    )


def _resolve_harness_bundle_path(run_path: Path, manifest: dict[str, Any]) -> Path | None:
    if not manifest.get("harness_bundle_path"):
        return None
    bp = Path(manifest["harness_bundle_path"])
    if not bp.is_file():
        from pi_rua.runtime.artifacts.assets import RESOLVED_HARNESS_FILENAME

        relocated = run_path / RESOLVED_HARNESS_FILENAME
        if relocated.is_file():
            bp = relocated
    return bp


def _build_traj_store_archiver(
    ws: Path,
    run_path: Path,
    manifest: dict[str, Any],
    runtime_cfg: dict[str, Any],
    runner_cfg: DynamicRunnerConfig,
    log_fn: RunnerLogFn,
) -> tuple[AttemptArchiver | None, Callable[[Path], Any] | None]:
    traj_cfg = manifest.get("trajectory_store")
    if not (isinstance(traj_cfg, dict) and traj_cfg.get("enabled") and "atif" in (traj_cfg.get("outputs") or [])):
        return None, None
    traj_py = resolve_traj_tools_python(ws, runtime_cfg)
    atif_handler = TrajStoreAtifHandler(
        traj_tools_python=traj_py,
        store_root=run_path,
        manifest=manifest,
        traj_store_cfg=traj_cfg,
    )
    archiver = CompositeAttemptArchiver(
        extra_handlers={"atif": atif_handler},
        max_workers=runner_cfg.archive_workers,
    )
    on_finish_cb: Callable[[Path], Any] | None = None
    atif_container = str((traj_cfg.get("atif") or {}).get("container", "parquet"))
    if traj_cfg.get("compact_on_finish", True) and atif_container == "parquet":
        def _compact_on_finish(rdir: Path) -> None:
            ok_c, msg_c = run_traj_store_compact(
                traj_tools_python=traj_py,
                store_root=rdir,
                traj_store_cfg=traj_cfg,
            )
            if ok_c:
                log_fn("dynamic_runner", f"traj_store compact finished: {msg_c}")
            else:
                log_fn("dynamic_runner", f"traj_store compact failed (non-fatal): {msg_c}")

        on_finish_cb = _compact_on_finish
    return archiver, on_finish_cb


def build_dynamic_experiment_runner(
    run_dir: Path | str,
    *,
    root: Path | None = None,
    archive_only: bool = False,
    lock_dir: Path | str | None = None,
    concurrency_override: int | None = None,
    gpus_override: tuple[int, ...] | None = None,
    base_port_override: int | None = None,
    log_fn: RunnerLogFn | None = None,
    install_signal_handlers: bool = True,
    slot_pool: Any | None = None,
    slot_priority: int = 0,
    slot_owner_key: str | None = None,
    port_pool: PortLeasePool | None = None,
    min_port_scan_span: int | None = None,
) -> tuple[DynamicBatchRunner, Callable[[], None]]:
    """Build a configured DynamicBatchRunner and a resource cleanup callback."""
    run_path = Path(run_dir).resolve()
    ws = root or find_workspace_root(run_path)
    manifest = read_json_strict(run_path / "manifest.json")
    runtime_cfg = manifest.get("runtime") or {}
    runner_cfg = _runner_config_from_runtime(runtime_cfg)
    eff_log: RunnerLogFn = log_fn or _runner_log

    _validate_topology_overrides(
        concurrency_override=concurrency_override,
        gpus_override=gpus_override,
        base_port_override=base_port_override,
    )

    model_cfg_live: dict[str, Any] = manifest["model"]
    live_env: dict[str, str] = clean_env()
    if not archive_only:
        model_cfg_live, live_env = _build_runtime_env(manifest)

    harness_bundle_path = _resolve_harness_bundle_path(run_path, manifest)
    cached_bundle: Any = None

    def _cmd_builder(unit: dict[str, Any], gpu: int, port: int, runs_dir: Path) -> list[str]:
        nonlocal cached_bundle
        if cached_bundle is None and harness_bundle_path is not None:
            from ..harness import verify_experiment_harness

            cached_bundle = verify_experiment_harness(harness_bundle_path)
        return build_episode_command(
            root=ws,
            runtime_cfg=runtime_cfg,
            benchmark_cfg=manifest["benchmark"],
            protocol_cfg=manifest["protocol"],
            model_cfg=model_cfg_live,
            unit=unit,
            gpu=gpu,
            port=port,
            output_runs_dir=runs_dir,
            harness_bundle_path=harness_bundle_path,
            verified_bundle=cached_bundle,
        )

    from ..registry import render_run_report

    def _observer(rdir: Path) -> dict[str, Any]:
        return render_run_report(rdir, root=ws)

    owns_port_pool = port_pool is None
    eff_port_pool = port_pool
    if eff_port_pool is None:
        base_port = int(base_port_override if base_port_override is not None else runtime_cfg.get("base_port", 19500))
        scan_span = max(runner_cfg.port_scan_span, int(min_port_scan_span or 0))
        port_lease_dir = resolve_lock_dir(runtime_cfg, lock_dir=lock_dir) / "port_leases"
        eff_port_pool = PortLeasePool(
            base_port=base_port,
            scan_span=scan_span,
            normal_cooldown_s=runner_cfg.port_normal_cooldown_s,
            tainted_cooldown_s=runner_cfg.port_tainted_cooldown_s,
            lease_dir=port_lease_dir,
        )
    executor = ColdStartSubprocessExecutor(
        port_pool=eff_port_pool,
        poll_interval_s=runner_cfg.poll_interval_s,
        shutdown_timeout_s=runner_cfg.shutdown_timeout_s,
        escalated_shutdown_timeout_s=runner_cfg.escalated_shutdown_timeout_s,
        log_fn=eff_log,
    )
    store = AttemptStore(run_path, lock_dir=lock_dir)
    archiver, on_finish_cb = _build_traj_store_archiver(
        ws, run_path, manifest, runtime_cfg, runner_cfg, eff_log
    )

    runner = DynamicBatchRunner(
        store=store,
        executor=executor,
        archiver=archiver,
        runner_config=runner_cfg,
        command_builder=_cmd_builder,
        env_builder=lambda: dict(live_env),
        on_heartbeat=_observer,
        on_finish=on_finish_cb,
        install_signal_handlers=install_signal_handlers,
        log_fn=eff_log,
        slot_pool=slot_pool,
        slot_priority=slot_priority,
        slot_owner_key=slot_owner_key,
    )

    def _cleanup() -> None:
        if owns_port_pool:
            eff_port_pool.close()
        if archiver is not None:
            close_fn = getattr(archiver, "close", None)
            if callable(close_fn):
                close_fn()

    return runner, _cleanup


def run_dynamic_experiment(
    run_dir: Path | str,
    *,
    root: Path | None = None,
    resume_mode: bool = False,
    archive_only: bool = False,
    target_jobs: tuple[str, ...] | None = None,
    add_attempts: int = 0,
    retry_blocked: bool = False,
    reason: str = "",
    op_id: str | None = None,
    lock_dir: Path | str | None = None,
    concurrency_override: int | None = None,
    gpus_override: tuple[int, ...] | None = None,
    base_port_override: int | None = None,
    log_fn: RunnerLogFn | None = None,
) -> dict[str, Any]:
    """High-level synchronous entrypoint to launch or resume a dynamic_worklist run."""
    runner, cleanup = build_dynamic_experiment_runner(
        run_dir,
        root=root,
        archive_only=archive_only,
        lock_dir=lock_dir,
        concurrency_override=concurrency_override,
        gpus_override=gpus_override,
        base_port_override=base_port_override,
        log_fn=log_fn,
        install_signal_handlers=True,
    )
    try:
        return asyncio.run(
            runner.run(
                resume_mode=resume_mode,
                archive_only=archive_only,
                target_jobs=target_jobs,
                add_attempts=add_attempts,
                retry_blocked=retry_blocked,
                reason=reason,
                op_id=op_id,
                concurrency_override=concurrency_override,
                gpus_override=gpus_override,
                base_port_override=base_port_override,
            )
        )
    finally:
        cleanup()
