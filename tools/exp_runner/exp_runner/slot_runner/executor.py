"""Cold-start subprocess SlotExecutor managing port leases, process spawning, monitoring, and cleanup."""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from collections.abc import Awaitable, Callable
from typing import Any, BinaryIO

from ..port_pool import PortLease, PortLeasePool, PortPoolExhaustedError
from ..utils import process_identity, read_json_optional
from .cleanup import _discover_owned_service_from_deployment, _terminate_owned_process_group
from .contracts import (
    AttemptContext,
    CleanupResult,
    ExecutionEvent,
    RawOutcome,
    RunnerLogFn,
    SlotHandle,
    SlotSpec,
    _runner_log,
)


class ColdStartSubprocessExecutor:
    """M2a cold-start SlotExecutor owning PortLeasePool and per-attempt subprocess lifecycle (§5.2)."""

    def __init__(
        self,
        port_pool: PortLeasePool,
        *,
        poll_interval_s: float = 0.25,
        shutdown_timeout_s: float = 30.0,
        escalated_shutdown_timeout_s: float = 5.0,
        log_fn: RunnerLogFn | None = None,
        remove_docker_fn: Callable[..., tuple[bool, bool]] | None = None,
    ) -> None:
        self.port_pool = port_pool
        self.poll_interval_s = max(0.02, float(poll_interval_s))
        self.shutdown_timeout_s = max(1.0, float(shutdown_timeout_s))
        self.escalated_shutdown_timeout_s = max(0.5, float(escalated_shutdown_timeout_s))
        self._log: RunnerLogFn = log_fn or _runner_log
        self._remove_docker_fn = remove_docker_fn
        self._active_by_slot: dict[str, dict[str, Any]] = {}

    async def open_slot(self, spec: SlotSpec) -> SlotHandle:
        spec.log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = SlotHandle(
            slot_id=spec.slot_id,
            slot_index=spec.slot_index,
            gpu=spec.gpu,
            log_path=spec.log_path,
        )
        self._log(spec.slot_id, f"Opened cold-start slot (gpu={spec.gpu})", log_path=spec.log_path)
        return handle

    async def _acquire_port_lease(
        self,
        slot: SlotHandle,
        attempt: AttemptContext,
        cancel_event: asyncio.Event,
        started_mono: float,
    ) -> tuple[PortLease | None, RawOutcome | None]:
        """Acquire a port from PortLeasePool (bounded wait if only cooling down)."""
        acquire_deadline = time.monotonic() + min(attempt.startup_timeout_s, 30.0)
        while True:
            if cancel_event.is_set():
                return None, RawOutcome(
                    cancelled=True,
                    spawn_succeeded=False,
                    pid_registered=False,
                    confirmed_not_started=True,
                    cleanup_confirmed=True,
                    elapsed_s=time.monotonic() - started_mono,
                )
            try:
                return self.port_pool.acquire(slot_id=slot.slot_id, attempt_id=attempt.attempt_id), None
            except PortPoolExhaustedError as exc:
                if exc.retry_after_s is None or time.monotonic() >= acquire_deadline:
                    return None, RawOutcome(
                        exit_code=1,
                        spawn_succeeded=False,
                        pid_registered=False,
                        confirmed_not_started=True,
                        pre_start_error=str(exc),
                        pre_start_failure_code="pre_start_port_conflict",
                        cleanup_confirmed=True,
                        elapsed_s=time.monotonic() - started_mono,
                    )
                wait_s = min(max(0.05, exc.retry_after_s), max(0.05, acquire_deadline - time.monotonic()))
                try:
                    await asyncio.wait_for(cancel_event.wait(), timeout=wait_s)
                except TimeoutError:
                    continue

    def _spawn_attempt_process(
        self,
        slot: SlotHandle,
        attempt: AttemptContext,
        lease: PortLease,
        cmd_args: list[str],
        started_mono: float,
    ) -> tuple[subprocess.Popen | None, int | None, BinaryIO | None, RawOutcome | None]:
        """Spawn the episode subprocess in its own process session."""
        env = dict(attempt.env)
        env.update(
            ROBOT_EXP_RUN_ID=attempt.run_id,
            ROBOT_EXP_JOB_ID=attempt.job_id,
            ROBOT_EXP_ATTEMPT_ID=attempt.attempt_id,
            ROBOT_EXP_SLOT_ID=slot.slot_id,
            PI_RUA_RUN_ID=attempt.run_id,
            PI_RUA_JOB_ID=attempt.job_id,
            PI_RUA_ATTEMPT_ID=attempt.attempt_id,
            PI_RUA_SLOT_ID=slot.slot_id,
        )
        self._log(
            slot.slot_id,
            f"Starting {attempt.job_id}/{attempt.attempt_id} (gpu={slot.gpu}, port={lease.port})",
            log_path=slot.log_path,
        )
        launcher_log = attempt.scratch_dir / "launcher.log"
        log_fh = launcher_log.open("wb")
        try:
            proc = subprocess.Popen(
                cmd_args,
                cwd=attempt.scratch_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            return None, None, log_fh, RawOutcome(
                exit_code=1,
                spawn_succeeded=False,
                pid_registered=False,
                confirmed_not_started=True,
                pre_start_error=f"Popen failed: {type(exc).__name__}: {exc}",
                pre_start_failure_code="deployment_failed",
                cleanup_confirmed=True,
                elapsed_s=time.monotonic() - started_mono,
            )

        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = proc.pid
        return proc, pgid, log_fh, None

    async def _monitor_attempt_process(
        self,
        attempt: AttemptContext,
        proc: subprocess.Popen,
        lease: PortLease,
        cancel_event: asyncio.Event,
        slot_state: dict[str, Any],
        started_mono: float,
        on_event: Callable[[ExecutionEvent], Awaitable[None]],
    ) -> tuple[bool, bool, float | None]:
        """Poll subprocess until completion, cancellation, startup timeout, or episode timeout."""
        startup_deadline = started_mono + attempt.startup_timeout_s
        episode_deadline: float | None = None
        deployment_s: float | None = None
        timed_out = False
        cancelled = False

        while True:
            if proc.poll() is not None:
                break

            now_m = time.monotonic()

            if _discover_owned_service_from_deployment(attempt.scratch_dir, slot_state):
                await on_event(
                    ExecutionEvent(
                        kind="service_registered",
                        service_pid=slot_state["service_pid"],
                        service_pgid=slot_state["service_pgid"],
                        service_identity=slot_state["service_identity"],
                        service_container_name=slot_state["service_container_name"],
                        owned_services=tuple(slot_state.get("owned_services") or ()),
                        port=lease.port,
                    )
                )

            if deployment_s is None:
                ready_now = bool(
                    list(attempt.scratch_dir.glob("runs/*/trajectory.jsonl"))
                    or list(attempt.scratch_dir.glob("runs/*/result.json"))
                )
                if not ready_now:
                    for dep_path in sorted(attempt.scratch_dir.glob("runs/*/deployment.json")):
                        if read_json_optional(dep_path).get("state") == "ready":
                            ready_now = True
                            break
                if ready_now:
                    deployment_s = now_m - started_mono
                    episode_deadline = now_m + attempt.episode_timeout_s
                    await on_event(ExecutionEvent(kind="ready", deployment_s=deployment_s, port=lease.port))

            if cancel_event.is_set():
                cancelled = True
                break

            active_deadline = episode_deadline if episode_deadline is not None else startup_deadline
            if now_m >= active_deadline:
                timed_out = True
                break

            try:
                await asyncio.wait_for(
                    cancel_event.wait(),
                    timeout=min(self.poll_interval_s, max(0.01, active_deadline - now_m)),
                )
            except TimeoutError:
                continue

        return cancelled, timed_out, deployment_s

    async def _finalize_attempt_cleanup(
        self,
        slot: SlotHandle,
        attempt: AttemptContext,
        proc: subprocess.Popen,
        pgid: int | None,
        lease: PortLease,
        slot_state: dict[str, Any],
        *,
        cancelled: bool,
        timed_out: bool,
        deployment_s: float | None,
        started_mono: float,
    ) -> tuple[RawOutcome, bool, bool]:
        """Run bounded process-group/container cleanup, release port if safe, and return `(RawOutcome, cleanup_confirmed, lease_released)`."""
        _discover_owned_service_from_deployment(attempt.scratch_dir, slot_state)
        escalated = bool(slot_state.get("escalated"))
        grace = self.escalated_shutdown_timeout_s if escalated else min(self.shutdown_timeout_s, attempt.shutdown_timeout_s)
        cleanup = await _terminate_owned_process_group(
            proc=proc,
            pgid=pgid,
            service_pid=slot_state.get("service_pid"),
            service_pgid=slot_state.get("service_pgid"),
            service_identity=slot_state.get("service_identity"),
            service_container_name=slot_state.get("service_container_name"),
            owned_services=slot_state.get("owned_services"),
            grace_timeout_s=grace,
            escalate=escalated,
            remove_docker_fn=self._remove_docker_fn,
        )

        exit_code = proc.returncode
        port_tainted = bool(cleanup.forced or not cleanup.confirmed or timed_out)
        if not port_tainted:
            for dep_path in sorted(attempt.scratch_dir.glob("runs/*/deployment.json")):
                dep = read_json_optional(dep_path)
                err_s = str(dep.get("error") or "")
                if "Service port is unavailable" in err_s or "Service identity mismatch" in err_s:
                    port_tainted = True
                    break

        released_port = lease.port
        lease_released = False
        if cleanup.confirmed:
            self.port_pool.release(lease.port, tainted=port_tainted)
            lease_released = True

        elapsed_s = time.monotonic() - started_mono
        self._log(
            slot.slot_id,
            f"Finished {attempt.job_id}/{attempt.attempt_id} "
            f"(rc={exit_code}, cancelled={cancelled}, timed_out={timed_out}, "
            f"cleanup_ok={cleanup.confirmed}, elapsed={elapsed_s:.1f}s)",
            log_path=slot.log_path,
        )

        outcome = RawOutcome(
            exit_code=exit_code,
            cancelled=cancelled,
            timed_out=timed_out,
            spawn_succeeded=True,
            pid_registered=True,
            confirmed_not_started=False,
            port=released_port,
            port_tainted=port_tainted,
            cleanup_confirmed=cleanup.confirmed,
            cleanup_detail=cleanup.detail,
            elapsed_s=elapsed_s,
            deployment_s=deployment_s,
            executor_verified=True,
        )
        return outcome, cleanup.confirmed, lease_released

    async def run_attempt(
        self,
        slot: SlotHandle,
        attempt: AttemptContext,
        on_event: Callable[[ExecutionEvent], Awaitable[None]],
    ) -> RawOutcome:
        started_mono = time.monotonic()
        attempt.scratch_dir.mkdir(parents=True, exist_ok=True)

        cancel_event = asyncio.Event()
        slot_state: dict[str, Any] = {
            "attempt_id": attempt.attempt_id,
            "job_id": attempt.job_id,
            "scratch_dir": attempt.scratch_dir,
            "cancel_event": cancel_event,
            "cancel_reason": None,
            "escalated": False,
            "proc": None,
            "pgid": None,
            "service_pid": None,
            "service_pgid": None,
            "service_identity": None,
            "service_container_name": None,
            "owned_services": [],
        }
        self._active_by_slot[slot.slot_id] = slot_state

        lease: PortLease | None = None
        proc: subprocess.Popen | None = None
        pgid: int | None = None
        log_fh: BinaryIO | None = None
        cleanup_confirmed_on_exit = True
        try:
            lease, pre_err = await self._acquire_port_lease(slot, attempt, cancel_event, started_mono)
            if pre_err is not None or lease is None:
                assert pre_err is not None
                return pre_err

            cmd_args = attempt.command_builder(lease.port) if attempt.command_builder else list(attempt.command_args or [])
            if not cmd_args:
                self.port_pool.release(lease.port, tainted=False)
                lease = None
                return RawOutcome(
                    exit_code=1,
                    spawn_succeeded=False,
                    pid_registered=False,
                    confirmed_not_started=True,
                    pre_start_error="Empty episode command",
                    pre_start_failure_code="config_error",
                    cleanup_confirmed=True,
                    elapsed_s=time.monotonic() - started_mono,
                )

            await on_event(ExecutionEvent(kind="spawning", port=lease.port, command_args=cmd_args))

            proc, pgid, log_fh, spawn_err = self._spawn_attempt_process(slot, attempt, lease, cmd_args, started_mono)
            if spawn_err is not None or proc is None:
                self.port_pool.release(lease.port, tainted=False)
                lease = None
                assert spawn_err is not None
                return spawn_err

            cleanup_confirmed_on_exit = False
            proc_id = process_identity(proc.pid)
            slot_state["proc"] = proc
            slot_state["pgid"] = pgid

            await on_event(
                ExecutionEvent(kind="started", pid=proc.pid, pgid=pgid, process_identity=proc_id, port=lease.port)
            )

            cancelled, timed_out, deployment_s = await self._monitor_attempt_process(
                attempt, proc, lease, cancel_event, slot_state, started_mono, on_event
            )
            outcome, cleanup_confirmed_on_exit, lease_released = await self._finalize_attempt_cleanup(
                slot,
                attempt,
                proc,
                pgid,
                lease,
                slot_state,
                cancelled=cancelled,
                timed_out=timed_out,
                deployment_s=deployment_s,
                started_mono=started_mono,
            )
            if lease_released:
                lease = None
            return outcome
        except BaseException:
            if proc is not None:
                _discover_owned_service_from_deployment(attempt.scratch_dir, slot_state)
                cleanup = await _terminate_owned_process_group(
                    proc=proc,
                    pgid=pgid,
                    service_pid=slot_state.get("service_pid"),
                    service_pgid=slot_state.get("service_pgid"),
                    service_identity=slot_state.get("service_identity"),
                    service_container_name=slot_state.get("service_container_name"),
                    owned_services=slot_state.get("owned_services"),
                    grace_timeout_s=self.escalated_shutdown_timeout_s,
                    escalate=True,
                    remove_docker_fn=self._remove_docker_fn,
                )
                cleanup_confirmed_on_exit = cleanup.confirmed
                if lease is not None and cleanup.confirmed:
                    self.port_pool.release(lease.port, tainted=True)
                    lease = None
            elif lease is not None:
                self.port_pool.release(lease.port, tainted=False)
                lease = None
            raise
        finally:
            if log_fh is not None:
                try:
                    log_fh.close()
                except OSError:
                    pass
            if cleanup_confirmed_on_exit:
                self._active_by_slot.pop(slot.slot_id, None)

    async def cancel_attempt(self, slot: SlotHandle, *, reason: str, escalate: bool = False) -> CleanupResult:
        state = self._active_by_slot.get(slot.slot_id)
        if state is None:
            return CleanupResult(confirmed=True)
        state["cancel_reason"] = reason
        if escalate:
            state["escalated"] = True
        state["cancel_event"].set()
        if escalate and state.get("proc") is not None:
            if state.get("scratch_dir") is not None:
                _discover_owned_service_from_deployment(state["scratch_dir"], state)
            return await _terminate_owned_process_group(
                proc=state.get("proc"),
                pgid=state.get("pgid"),
                service_pid=state.get("service_pid"),
                service_pgid=state.get("service_pgid"),
                service_identity=state.get("service_identity"),
                service_container_name=state.get("service_container_name"),
                owned_services=state.get("owned_services"),
                grace_timeout_s=self.escalated_shutdown_timeout_s,
                escalate=True,
                remove_docker_fn=self._remove_docker_fn,
            )
        return CleanupResult(confirmed=True, detail=f"cancel signalled ({reason})")

    async def close_slot(self, slot: SlotHandle) -> CleanupResult:
        res = await self.cancel_attempt(slot, reason="close_slot", escalate=True)
        self._log(slot.slot_id, f"Closed slot (cleanup_confirmed={res.confirmed})", log_path=slot.log_path)
        return res
