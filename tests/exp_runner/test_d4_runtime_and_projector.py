"""Phase 4 (D4 §6.3) test suite: locking, projector 4-way consistency, cleanup safety, async store, ports, archive, worker."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from exp_runner.archive import (
    ArchiveReceipt,
    FinishedAttempt,
    LocalRawArchiver,
    OutputArchiveReceipt,
    PackEpisodeRequest,
    PackWorkerUnsupportedError,
    TrajStorePackWorker,
    inspect_and_verify_raw_tree,
)
from exp_runner.batch import BatchReader
from exp_runner.config import find_workspace_root, write_json_atomic
from exp_runner.fs_lock import (
    ByteFsAdvisoryLock,
    LockOptions,
    UnsupportedFilesystemLockError,
)
from exp_runner.orchestrator import sanitize_tmux_session_name, start_dashboard_for_run
from exp_runner.outcome import OutcomeDecision
from exp_runner.overlay.builder import atomic_replace_directory
from exp_runner.port_pool import PortLeasePool, probe_port_free
from exp_runner.run_store.ownership import HostIdentity
from exp_runner.run_store.projector import (
    SystemLivenessProbe,
    project_dynamic_run,
)
from exp_runner.run_store.recovery import recover_run_store
from exp_runner.run_store.store import AttemptStore
from exp_runner.slot_runner.async_store import AsyncAttemptStoreFacade
from exp_runner.slot_runner.cleanup import (
    _terminate_owned_process_group,
    discover_owned_services_from_deployments,
    send_pgid_signal_safe,
)
from exp_runner.slot_runner.contracts import DynamicRunnerConfig, RawOutcome
from exp_runner.slot_runner.runner import DynamicBatchRunner
from exp_runner.utils import allocate_free_ports, build_no_proxy
from exp_runner.worker import (
    _allocate_next_attempt_dir,
    _install_sigterm_handler,
    _terminate_child_pgid_safely,
    _WorkerSigtermInterrupt,
)
from exp_runner.worklist import WorklistConfig, WorklistScheduler


def _ipv6_loopback_available() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
            return True
    except OSError:
        return False


def _prepare_minimal_dynamic_run(
    run_dir: Path,
    *,
    num_units: int = 3,
    repeats: int = 1,
    concurrency: int = 2,
    gpus: list[int] | None = None,
    lock_dir: Path | None = None,
) -> tuple[AttemptStore, dict[str, Any]]:
    units = [
        {"unit_key": f"task_{i}", "id": f"task_{i}", "suite": "test_suite", "seed": 0, "max_steps": 50}
        for i in range(num_units)
    ]
    wcfg = WorklistConfig(
        scheduler="dynamic_worklist",
        concurrency=min(concurrency, num_units * repeats),
        max_retries_per_job=2,
        retry_backoff_s=(0.01, 0.02),
        max_consecutive_invalid=5,
        stop_on_invalid=False,
        max_slot_failures=3,
        required_archive_outputs=("raw",),
    )
    scratch_root = run_dir.parent / "scratch"
    eff_lock_dir = lock_dir or (run_dir.parent / "locks")
    eff_lock_dir.mkdir(parents=True, exist_ok=True)
    store, manifest, _ = AttemptStore.prepare_dynamic_run(
        run_dir=run_dir,
        exp_name="d4_test",
        description="d4 test run",
        tags=["test"],
        runtime_cfg={
            "planner_python": sys.executable,
            "scratch_root": str(scratch_root),
            "lock_dir": str(eff_lock_dir),
            "use_overlays": False,
        },
        benchmark_cfg={"name": "test_bench", "integration": "mock_sim", "native_python": sys.executable},
        taskset_cfg={"name": "test_ts", "mode": "seed_grid"},
        protocol_cfg={"name": "test_proto", "schema_version": 1},
        model_cfg={"model": "mock-model", "provider_profile": "passthrough.responses", "api_key_env": "MOCK_KEY"},
        units=units,
        repeats=repeats,
        gpus=gpus or [0, 1],
        base_port=19500,
        requested_concurrency=concurrency,
        worklist_config=wcfg,
        evidence={"mode": "inplace"},
        allow_automatic_retry_override=True,
        allow_unadapted_harness=True,
        lock_dir=eff_lock_dir,
    )
    return store, manifest


class TestByteFsAdvisoryLock(unittest.TestCase):
    def test_cross_process_exclusive_shared_and_probe_held(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "test.lock"
            lock_a = ByteFsAdvisoryLock(lock_path, options=LockOptions(mode="exclusive", timeout_s=0.0))
            lock_a.acquire()
            try:
                self.assertTrue(ByteFsAdvisoryLock.probe_held(lock_path))
                # Subprocess trying exclusive non-blocking lock must raise AdvisoryLockContentionError;
                # bounded timeout raises AdvisoryLockTimeoutError
                script = textwrap.dedent(
                    """
                    import sys
                    from pathlib import Path
                    from exp_runner.fs_lock import (
                        AdvisoryLockContentionError,
                        AdvisoryLockTimeoutError,
                        ByteFsAdvisoryLock,
                        LockOptions,
                    )
                    lk0 = ByteFsAdvisoryLock(Path(sys.argv[1]), options=LockOptions(mode='exclusive', timeout_s=0.0))
                    try:
                        lk0.acquire()
                        sys.exit(10)
                    except AdvisoryLockContentionError:
                        pass
                    lk1 = ByteFsAdvisoryLock(Path(sys.argv[1]), options=LockOptions(mode='exclusive', timeout_s=0.05))
                    try:
                        lk1.acquire()
                        sys.exit(11)
                    except AdvisoryLockTimeoutError:
                        sys.exit(42)
                    """
                )
                res = subprocess.run([sys.executable, "-c", script, str(lock_path)], check=False)
                self.assertEqual(res.returncode, 42)
            finally:
                lock_a.release()

            self.assertFalse(ByteFsAdvisoryLock.probe_held(lock_path))

            # Shared locks allow concurrent acquisition across processes
            shared_a = ByteFsAdvisoryLock(lock_path, options=LockOptions(mode="shared", timeout_s=0.0))
            shared_a.acquire()
            try:
                shared_script = textwrap.dedent(
                    """
                    import sys
                    from pathlib import Path
                    from exp_runner.fs_lock import ByteFsAdvisoryLock, LockOptions
                    with ByteFsAdvisoryLock(Path(sys.argv[1]), options=LockOptions(mode='shared', timeout_s=0.5)):
                        sys.exit(0)
                    """
                )
                res_sh = subprocess.run([sys.executable, "-c", shared_script, str(lock_path)], check=False)
                self.assertEqual(res_sh.returncode, 0)
            finally:
                shared_a.release()

    def test_enosys_raises_instead_of_falling_back_to_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "enosys.lock"
            with patch("exp_runner.fs_lock.fcntl.flock", side_effect=OSError(errno.ENOSYS, "Function not implemented")):
                with self.assertRaises(UnsupportedFilesystemLockError):
                    ByteFsAdvisoryLock(lock_path, options=LockOptions(mode="exclusive", timeout_s=0.0)).acquire()
                # probe_held is fail-closed on lock errors
                self.assertTrue(ByteFsAdvisoryLock.probe_held(lock_path))


class TestProjectorConsistencyMatrix(unittest.TestCase):
    def test_four_way_projection_consistency_across_complex_ledger_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            run_dir = tpath / "run_matrix"
            store, manifest = _prepare_minimal_dynamic_run(run_dir, num_units=4, repeats=1, concurrency=2)

            # Job 0: COMPLETED_VALID via normal attempt_001 with outcome.json + archived raw
            j0 = manifest["jobs"][0]["id"]
            a0 = run_dir / "episodes" / j0 / "attempt_001"
            (a0 / "artifacts" / "runs" / "sess_0").mkdir(parents=True, exist_ok=True)
            res0 = {"accepted": True, "task_success": True, "retryable": False, "outcome_contract_version": 2, "task": "task_0", "seed": 0}
            write_json_atomic(a0 / "artifacts" / "runs" / "sess_0" / "result.json", res0)
            write_json_atomic(
                a0 / "status.json",
                {
                    "schema_version": 1,
                    "job_id": j0,
                    "attempt_id": "attempt_001",
                    "attempt_number": 1,
                    "slot_id": "slot_00",
                    "state": "finished",
                    "cleanup_confirmed": True,
                    "has_execution_activity": True,
                    "archived": True,
                },
            )
            write_json_atomic(
                a0 / "archive_commit.json",
                {
                    "schema_version": 1,
                    "outputs": {"raw": {"output_type": "raw", "state": "committed", "artifact_dir": str(a0 / "artifacts")}},
                },
            )
            dec0 = OutcomeDecision(
                classification="success",
                retry_permission="deny",
                failure_code=None,
                failure_scope=None,
                native_result=res0,
            )
            write_json_atomic(
                a0 / "outcome.json",
                {
                    "schema_version": 2,
                    "policy_version": "outcome_v2",
                    "commit_seq": 1,
                    "attempt_state": "finished",
                    "cleanup_confirmed": True,
                    "has_execution_activity": True,
                    "decision": dec0.to_dict(),
                },
            )

            # Job 1: Crash without outcome.json, duplicate identical result.json in scratch AND artifacts + boot_id changed
            j1 = manifest["jobs"][1]["id"]
            a1 = run_dir / "episodes" / j1 / "attempt_001"
            scratch1 = tpath / "scratch_j1"
            res1 = {
                "accepted": True,
                "task_success": False,
                "retryable": False,
                "outcome_contract_version": 2,
                "integration": "mock_sim",
                "task": "task_1",
                "seed": 0,
            }
            for base in (a1 / "artifacts", scratch1):
                sdir = base / "runs" / "sess_dup"
                sdir.mkdir(parents=True, exist_ok=True)
                write_json_atomic(sdir / "result.json", res1)
            write_json_atomic(
                a1 / "status.json",
                {
                    "schema_version": 1,
                    "job_id": j1,
                    "attempt_id": "attempt_001",
                    "attempt_number": 1,
                    "slot_id": "slot_01",
                    "state": "running",
                    "scratch": str(scratch1),
                    "pid": 999999,
                    "pgid": 999999,
                    "pid_registered": True,
                    "boot_id": "old-boot-id",
                    "cleanup_confirmed": False,
                },
            )
            write_json_atomic(
                a1 / "archive_commit.json",
                {
                    "schema_version": 1,
                    "outputs": {"raw": {"output_type": "raw", "state": "committed", "artifact_dir": str(a1 / "artifacts")}},
                },
            )

            # Job 2: Pre-activity interrupted attempt + budget_added op_id deduplicated twice
            j2 = manifest["jobs"][2]["id"]
            a2 = run_dir / "episodes" / j2 / "attempt_001"
            a2.mkdir(parents=True, exist_ok=True)
            write_json_atomic(
                a2 / "status.json",
                {
                    "schema_version": 1,
                    "job_id": j2,
                    "attempt_id": "attempt_001",
                    "attempt_number": 1,
                    "slot_id": "slot_00",
                    "state": "interrupted",
                    "has_execution_activity": False,
                    "cleanup_confirmed": True,
                },
            )
            write_json_atomic(
                a2 / "archive_commit.json",
                {
                    "schema_version": 1,
                    "outputs": {"raw": {"output_type": "raw", "state": "committed", "artifact_dir": str(a2)}},
                },
            )
            dec2 = OutcomeDecision(
                classification="interrupted",
                retry_permission="allow",
                failure_code="user_interrupted",
                failure_scope="job",
            )
            write_json_atomic(
                a2 / "outcome.json",
                {
                    "schema_version": 2,
                    "policy_version": "outcome_v2",
                    "commit_seq": 2,
                    "attempt_state": "interrupted",
                    "cleanup_confirmed": True,
                    "has_execution_activity": False,
                    "decision": dec2.to_dict(),
                },
            )

            # Record duplicate op_id in run_control.json (must apply only once!)
            rc_path = run_dir / "run_control.json"
            rc = json.loads(rc_path.read_text())
            rc["operations"] = [
                {"op_id": "op-dup-1", "kind": "budget_added", "job_ids": [j2], "add_attempts": 2, "reason": "add"},
                {"op_id": "op-dup-1", "kind": "budget_added", "job_ids": [j2], "add_attempts": 2, "reason": "dup"},
            ]
            write_json_atomic(rc_path, rc)

            host_mid = str((manifest.get("host_identity") or {}).get("machine_id") or HostIdentity.current().machine_id)

            class _BootChangedProbe(SystemLivenessProbe):
                def current_host_id(self) -> str:
                    return host_mid

                def current_boot_id(self) -> str:
                    return "new-boot-id"

                def is_pgid_alive(self, pgid: int) -> bool:
                    return False

            # 1. Read-only Projector (canonical)
            snap = project_dynamic_run(
                run_dir,
                manifest=manifest,
                liveness="local_host",
                liveness_probe=_BootChangedProbe(),
                trust_consistent_views=False,
                require_outcome_contract_v2=False,
            )
            # Duplicate result.json in scratch + artifacts deduplicated -> Job 1 is COMPLETED_VALID (not NEEDS_REVIEW!)
            self.assertEqual(snap.jobs_by_id[j0].state, "COMPLETED_VALID")
            self.assertEqual(snap.jobs_by_id[j1].state, "COMPLETED_VALID")
            # Pre-activity interrupted + budget_added op applied exactly ONCE (extra_attempts == 2, not 4!)
            self.assertEqual(snap.jobs_by_id[j2].extra_attempts, 2)
            self.assertEqual(snap.jobs_by_id[j2].state, "PENDING")
            self.assertEqual(snap.jobs_by_id[manifest["jobs"][3]["id"]].state, "PENDING")

            # 2. BatchReader (viewer/CLI consumer) must agree with projector
            # Remove stale views so BatchReader projects from ledger
            (run_dir / "worklist_state.json").unlink(missing_ok=True)
            (run_dir / "live_index.json").unlink(missing_ok=True)
            br_view = BatchReader(run_dir).refresh()
            self.assertEqual(br_view["counts"]["valid_jobs"], snap.counts.valid_jobs)
            self.assertEqual(br_view["counts"]["pending_jobs"], snap.counts.pending_jobs)
            self.assertEqual(br_view["counts"]["needs_review_jobs"], 0)

            # 3. Recovery + 4. Online WorklistScheduler must agree 100% with Projector
            owner = store.acquire_owner(verify_frozen_assets=False)
            try:
                _report = recover_run_store(
                    store,
                    owner,
                    liveness_probe=_BootChangedProbe(),
                )
            finally:
                owner.release()
            sched = WorklistScheduler(_report.state, _report.config, clock=time.monotonic)
            self.assertEqual(sched.run_state(), snap.run_state)
            for jid, jsnap in snap.jobs_by_id.items():
                self.assertEqual(sched.jobs[jid].state, jsnap.state, f"State mismatch for {jid}")
                self.assertEqual(sched.jobs[jid].extra_attempts, jsnap.extra_attempts)
                self.assertEqual(sched.jobs[jid].selected_attempt_id, jsnap.selected_attempt_id)

            # Slot isolation + scratch_backpressure both transition run_state to "blocked" identically
            from exp_runner.worklist.models import CommittedEvent, derive_run_state

            sched.apply_committed(CommittedEvent(kind="run_control_updated", scratch_backpressure=True))
            self.assertEqual(sched.run_state(), "blocked")
            self.assertEqual(
                derive_run_state(
                    jobs=list(sched.jobs.values()),
                    slots=list(sched.slots.values()),
                    dispatch_blocked=sched.dispatch_blocked,
                    draining=sched.draining,
                    interrupted=sched.interrupted,
                    scratch_backpressure=True,
                ),
                "blocked",
            )
            sched.apply_committed(CommittedEvent(kind="run_control_updated", scratch_backpressure=False))
            for sid in list(sched.slots.keys()):
                sched.apply_committed(CommittedEvent(kind="slot_isolated", slot_id=sid, reason="gpu_fault"))
            self.assertEqual(sched.run_state(), "blocked")


class TestCleanupSafetyAndMultiService(unittest.TestCase):
    def test_send_pgid_signal_safe_refuses_protected_pgids(self) -> None:
        protected = [0, 1, -1, os.getpgrp(), os.getpid()]
        if os.getppid() > 1:
            protected.append(os.getppid())
        with patch("exp_runner.slot_runner.cleanup.os.killpg") as mock_killpg:
            for pg in protected:
                self.assertEqual(send_pgid_signal_safe(pg, signal.SIGTERM), "refused_protected")
            mock_killpg.assert_not_called()

    def test_cleanup_attempt_refuses_self_pgid_and_marks_unconfirmed(self) -> None:
        with patch("exp_runner.slot_runner.cleanup.os.killpg") as mock_killpg:
            res = asyncio.run(
                _terminate_owned_process_group(
                    proc=None,
                    pgid=os.getpgrp(),
                    grace_timeout_s=0.1,
                )
            )
            mock_killpg.assert_not_called()
        self.assertFalse(res.confirmed)
        self.assertIn("protected process group", res.detail or "")

    def test_multi_service_and_multi_container_discovery_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d1 = root / "runs" / "sess_a" / "deployment.json"
            d2 = root / "runs" / "sess_b" / "deployment.json"
            d1.parent.mkdir(parents=True)
            d2.parent.mkdir(parents=True)
            svc_proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                start_new_session=True,
            )
            try:
                write_json_atomic(
                    d1,
                    {
                        "owned": True,
                        "container_name": "sim_primary",
                        "services": [
                            {"role": "render_sidecar", "owned": True, "container_name": "sim_sidecar"},
                            {"role": "sim_worker", "owned": True, "pid": svc_proc.pid},
                        ],
                    },
                )
                write_json_atomic(d2, {"owned": True, "container_name": "sim_aux"})

                services = discover_owned_services_from_deployments(root)
                containers = {s.container_name for s in services if s.kind == "docker_container"}
                procs = {s.pid for s in services if s.kind == "process"}
                self.assertEqual(containers, {"sim_primary", "sim_sidecar", "sim_aux"})
                self.assertEqual(procs, {svc_proc.pid})

                removed: list[str] = []

                def fake_rm(name: str, *, timeout_s: float = 15.0) -> tuple[bool, bool]:
                    del timeout_s
                    removed.append(name)
                    return True, True

                res = asyncio.run(
                    _terminate_owned_process_group(
                        proc=None,
                        pgid=None,
                        owned_services=services,
                        grace_timeout_s=2.0,
                        remove_docker_fn=fake_rm,
                    )
                )
                self.assertTrue(res.confirmed, f"Expected cleanup confirmed, got detail={res.detail}")
                self.assertEqual(set(removed), {"sim_primary", "sim_sidecar", "sim_aux"})
                # Reap child and verify terminated
                svc_proc.wait(timeout=3.0)
                self.assertIsNotNone(svc_proc.poll())
            finally:
                if svc_proc.poll() is None:
                    svc_proc.kill()
                    svc_proc.wait(timeout=5)


class TestAsyncStoreLatencyAndTrackedTasks(unittest.TestCase):
    def test_event_loop_jitter_stays_low_during_200ms_slow_store_writes(self) -> None:
        class _SlowStore:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def slow_write(self, tag: str) -> str:
                time.sleep(0.20)
                self.calls.append(tag)
                return tag

            def publish_views(self, _owner: Any, _adapter: Any) -> int:
                time.sleep(0.20)
                self.calls.append("publish_views")
                return 1

        async def _run() -> float:
            slow = _SlowStore()
            facade = AsyncAttemptStoreFacade(slow, view_flush_interval_s=0.05)  # type: ignore[arg-type]
            max_jitter_s = 0.0
            stop = asyncio.Event()

            async def _heartbeat() -> None:
                nonlocal max_jitter_s
                target_dt = 0.005
                prev = time.monotonic()
                while not stop.is_set():
                    await asyncio.sleep(target_dt)
                    now = time.monotonic()
                    jitter = (now - prev) - target_dt
                    if jitter > max_jitter_s:
                        max_jitter_s = jitter
                    prev = now

            hb = asyncio.create_task(_heartbeat())
            try:
                await facade.call(slow.slow_write, "w1")
                await facade.call(slow.slow_write, "w2")
                self.assertEqual(slow.calls, ["w1", "w2"])
            finally:
                stop.set()
                await hb
                await facade.close()
            return max_jitter_s

        jitter = asyncio.run(_run())
        self.assertLess(jitter, 0.025, f"Event loop blocked by synchronous store I/O: jitter={jitter:.4f}s")

    def test_request_cancel_tracks_and_drains_tasks_without_dangling_handles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_cancel"
            store, manifest = _prepare_minimal_dynamic_run(run_dir, num_units=1, repeats=1, concurrency=1)
            cancel_called = asyncio.Event()
            release_cancel = asyncio.Event()
            attempt_started = asyncio.Event()

            class _CancellableExecutor:
                async def open_slot(self, spec: Any) -> Any:
                    from exp_runner.slot_runner.contracts import SlotHandle

                    return SlotHandle(
                        slot_id=spec.slot_id,
                        slot_index=spec.slot_index,
                        gpu=spec.gpu,
                        log_path=spec.log_path,
                    )

                async def close_slot(self, slot: Any) -> Any:
                    from exp_runner.slot_runner.contracts import CleanupResult

                    del slot
                    return CleanupResult(confirmed=True)

                async def run_attempt(self, slot: Any, attempt: Any, on_event: Any) -> RawOutcome:
                    del slot, attempt, on_event
                    attempt_started.set()
                    await release_cancel.wait()
                    return RawOutcome(
                        exit_code=130,
                        cancelled=True,
                        timed_out=False,
                        spawn_succeeded=True,
                        pid_registered=True,
                        confirmed_not_started=True,
                        cleanup_confirmed=True,
                    )

                async def cancel_attempt(self, slot: Any, *, reason: str = "", escalate: bool = False) -> Any:
                    from exp_runner.slot_runner.contracts import CleanupResult

                    del slot, reason, escalate
                    cancel_called.set()
                    await asyncio.sleep(0.05)
                    release_cancel.set()
                    return CleanupResult(confirmed=True)

            class _NoopArchiver:
                async def archive(self, attempt: Any, required_outputs: tuple[str, ...] = ("raw",)) -> ArchiveReceipt:
                    del required_outputs
                    return ArchiveReceipt(
                        job_id=attempt.job_id,
                        attempt_id=attempt.attempt_id,
                        slot_id=attempt.slot_id,
                        outputs={
                            "raw": OutputArchiveReceipt(
                                output_type="raw",
                                state="committed",
                                artifact_dir=str(attempt.attempt_dir),
                            )
                        },
                    )

                async def clean_scratch(self, attempt: Any, *, archive_commit_verified: bool) -> bool:
                    del attempt, archive_commit_verified
                    return True

                def wait_for_all_idle(self, *, timeout_s: float | None = None) -> bool:
                    del timeout_s
                    return True

                def close(self) -> None:
                    return None

            runner = DynamicBatchRunner(
                store=store,
                executor=_CancellableExecutor(),  # type: ignore[arg-type]
                archiver=_NoopArchiver(),  # type: ignore[arg-type]
                runner_config=DynamicRunnerConfig(heartbeat_interval_s=0.05, view_flush_interval_s=0.05),
                command_builder=lambda u, g, p, d: [sys.executable, "-c", "pass"],
                env_builder=lambda: {},
                install_signal_handlers=False,
            )

            async def _driver() -> dict[str, Any]:
                task = asyncio.create_task(runner.run())
                await asyncio.wait_for(attempt_started.wait(), timeout=5.0)
                runner.request_cancel(reason="test_sigterm")
                # Cancellation task should be tracked while in flight
                await asyncio.wait_for(cancel_called.wait(), timeout=5.0)
                snap = await asyncio.wait_for(task, timeout=10.0)
                self.assertEqual(len(runner._tracked_tasks), 0)
                return snap

            snap = asyncio.run(_driver())
            self.assertIn(snap["run_state"], ("interrupted", "completed"))


class TestPortLeasePoolCrossProcessAndDualStack(unittest.TestCase):
    def test_cross_process_lease_dir_prevents_collision_and_no_reuseaddr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lease_dir = Path(tmp) / "port_leases"
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as bound:
                bound.bind(("127.0.0.1", 0))
                busy = bound.getsockname()[1]
                self.assertFalse(probe_port_free("127.0.0.1", busy))

            # Pick a free base port and hold a lease in a child process
            base = allocate_free_ports(28000, 1)[0]
            ready_file = Path(tmp) / "ready"
            release_file = Path(tmp) / "release"
            holder_script = textwrap.dedent(
                """
                import sys, time
                from pathlib import Path
                from exp_runner.port_pool import PortLeasePool
                lease_dir, ready_f, release_f, base_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
                pool = PortLeasePool(base_port=base_p, scan_span=16, lease_dir=lease_dir)
                lease = pool.acquire(slot_id="other_proc")
                ready_f.write_text(str(lease.port))
                while not release_f.exists():
                    time.sleep(0.02)
                pool.release(lease)
                pool.close()
                """
            )
            proc = subprocess.Popen([sys.executable, "-c", holder_script, str(lease_dir), str(ready_file), str(release_file), str(base)])
            try:
                deadline = time.monotonic() + 5.0
                while not ready_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(ready_file.exists(), "Child port lease holder failed to start")
                child_port = int(ready_file.read_text().strip())

                pool_local = PortLeasePool(base_port=child_port, scan_span=16, lease_dir=lease_dir)
                try:
                    local_lease = pool_local.acquire(slot_id="local_slot")
                    self.assertNotEqual(local_lease.port, child_port)
                    pool_local.release(local_lease)
                finally:
                    pool_local.close()
            finally:
                release_file.write_text("go")
                proc.wait(timeout=5)

    @unittest.skipUnless(_ipv6_loopback_available(), "IPv6 loopback ::1 unavailable")
    def test_ipv6_loopback_probe_and_allocation(self) -> None:
        ports = allocate_free_ports(0, 2, host="::1")
        self.assertEqual(len(ports), 2)
        self.assertNotEqual(ports[0], ports[1])
        self.assertTrue(probe_port_free("::1", ports[0]))
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
            busy_v6 = s.getsockname()[1]
            self.assertFalse(probe_port_free("::1", busy_v6))


class TestArchiveIntegrityAndPackWorker(unittest.TestCase):
    def test_v2_same_size_one_byte_tamper_detection_and_v1_legacy_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "scratch"
            src.mkdir()
            (src / "data.bin").write_bytes(b"ABCDEFGH")
            attempt_dir = root / "attempt_001"
            attempt_dir.mkdir()

            archiver = LocalRawArchiver()
            try:
                fin = FinishedAttempt(
                    run_id="r1",
                    job_id="j1",
                    attempt_id="attempt_001",
                    slot_id="slot_00",
                    attempt_dir=attempt_dir,
                    scratch_dir=src,
                )
                receipt = archiver._archive_raw_sync(fin)
                self.assertEqual(receipt.state, "committed")
                self.assertEqual(receipt.verification_level, "sha256_v2")

                final_dir = attempt_dir / "artifacts"
                manifest_doc = json.loads((final_dir / "raw_manifest.json").read_text())
                self.assertEqual(manifest_doc["schema_version"], 2)

                # Same-size 1-byte flip MUST fail verification
                (final_dir / "data.bin").write_bytes(b"XBCDEFGH")
                v2_check = inspect_and_verify_raw_tree(final_dir)
                self.assertEqual(v2_check.state, "failed")
                self.assertIn("content integrity mismatch", (v2_check.error or "").lower())
                self.assertEqual(v2_check.verification_level, "sha256_v2")

                # Legacy v1 manifest (size-only) still passes with size_only_legacy marker
                legacy_dir = root / "legacy_artifacts"
                legacy_dir.mkdir()
                (legacy_dir / "foo.txt").write_text("hello")
                import hashlib

                v1_sha = hashlib.sha256(b"foo.txt:5\n").hexdigest()
                write_json_atomic(
                    legacy_dir / "raw_manifest.json",
                    {
                        "schema_version": 1,
                        "file_count": 1,
                        "total_bytes": 5,
                        "manifest_sha256": v1_sha,
                        "files": [{"path": "foo.txt", "size": 5}],
                    },
                )
                v1_check = inspect_and_verify_raw_tree(legacy_dir)
                self.assertEqual(v1_check.state, "committed", f"Legacy v1 failed: {v1_check.error}")
                self.assertEqual(v1_check.verification_level, "size_only_legacy")
            finally:
                archiver.close()

    def test_corrupt_final_dir_preserved_if_copy_fails_mid_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            attempt_dir = root / "attempt_001"
            final_dir = attempt_dir / "artifacts"
            final_dir.mkdir(parents=True)
            (final_dir / "evidence.txt").write_text("corrupt_but_precious")
            # Invalid manifest triggers corrupt-replace path
            write_json_atomic(final_dir / "raw_manifest.json", {"schema_version": 2, "files": [], "manifest_sha256": "bad"})

            src = root / "scratch"
            src.mkdir()
            (src / "new.txt").write_text("new_data")

            archiver = LocalRawArchiver()
            try:
                fin = FinishedAttempt(
                    run_id="r1",
                    job_id="j1",
                    attempt_id="attempt_001",
                    slot_id="slot_00",
                    attempt_dir=attempt_dir,
                    scratch_dir=src,
                )
                with patch("exp_runner.archive._safe_copy_tree", side_effect=OSError("disk full")):
                    receipt = archiver._archive_raw_sync(fin)
                self.assertEqual(receipt.state, "failed")
                # Original corrupt evidence MUST NOT have been deleted!
                self.assertTrue((final_dir / "evidence.txt").is_file())
                self.assertEqual((final_dir / "evidence.txt").read_text(), "corrupt_but_precious")
            finally:
                archiver.close()

    def test_persistent_pack_worker_reuses_pid_and_recovers_from_crash_and_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "traj_store"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("")
            (pkg_dir / "__main__.py").write_text(
                textwrap.dedent(
                    """
                    import json, os, sys, time
                    if len(sys.argv) < 2 or sys.argv[1] != "pack-worker":
                        sys.stderr.write("unrecognized arguments: pack-worker\\n")
                        sys.exit(2)
                    for line in sys.stdin:
                        msg = json.loads(line)
                        if msg.get("op") == "shutdown":
                            print(json.dumps({"ok": True, "op": "shutdown"}), flush=True)
                            sys.exit(0)
                        opts = msg.get("options") or {}
                        if opts.get("crash"):
                            sys.exit(17)
                        if opts.get("sleep_s"):
                            time.sleep(float(opts["sleep_s"]))
                        print(json.dumps({
                            "request_id": msg["request_id"],
                            "ok": True,
                            "episode_key": f"pid:{os.getpid()}",
                            "manifest_sha256": "abc123",
                        }), flush=True)
                    """
                )
            )
            worker = TrajStorePackWorker(traj_tools_python=sys.executable, extra_env={"PYTHONPATH": tmp})
            try:
                r1 = worker.pack(PackEpisodeRequest("req1", "/a", "/s", "run", "j1", "a1", {}), timeout_s=5.0)
                r2 = worker.pack(PackEpisodeRequest("req2", "/a", "/s", "run", "j2", "a1", {}), timeout_s=5.0)
                self.assertTrue(r1.ok and r2.ok)
                # Same persistent process PID across both requests
                self.assertEqual(r1.episode_key, r2.episode_key)

                # Crash triggers failure then clean auto-restart on next request with new PID
                r_crash = worker.pack(PackEpisodeRequest("req3", "/a", "/s", "run", "j3", "a1", {"crash": True}), timeout_s=5.0)
                self.assertFalse(r_crash.ok)
                r4 = worker.pack(PackEpisodeRequest("req4", "/a", "/s", "run", "j4", "a1", {}), timeout_s=5.0)
                self.assertTrue(r4.ok)
                self.assertNotEqual(r4.episode_key, r1.episode_key)

                # Per-request timeout triggers restart and subsequent call succeeds
                r_to = worker.pack(PackEpisodeRequest("req5", "/a", "/s", "run", "j5", "a1", {"sleep_s": 5.0}), timeout_s=0.2)
                self.assertFalse(r_to.ok)
                self.assertIn("timeout", (r_to.error or "").lower())
                r6 = worker.pack(PackEpisodeRequest("req6", "/a", "/s", "run", "j6", "a1", {}), timeout_s=5.0)
                self.assertTrue(r6.ok)
                self.assertNotEqual(r6.episode_key, r4.episode_key)
            finally:
                worker.close()

            # Unsupported worker raises PackWorkerUnsupportedError for clean one-shot fallback
            bad_dir = Path(tmp) / "bad_pkg"
            (bad_dir / "traj_store").mkdir(parents=True)
            (bad_dir / "traj_store" / "__init__.py").write_text("")
            (bad_dir / "traj_store" / "__main__.py").write_text(
                'import sys; sys.stderr.write("invalid choice: \'pack-worker\'\\n"); sys.exit(2)\n'
            )
            bad_worker = TrajStorePackWorker(
                traj_tools_python=sys.executable,
                extra_env={"PYTHONPATH": str(bad_dir)},
            )
            try:
                with self.assertRaises(PackWorkerUnsupportedError):
                    bad_worker.pack(PackEpisodeRequest("req_bad", "/a", "/s", "run", "j1", "a1", {}), timeout_s=5.0)
            finally:
                bad_worker.close()


class TestOrchestratorAndWorkerHardening(unittest.TestCase):
    def test_sanitize_tmux_session_name_strips_special_chars_and_bounds_length(self) -> None:
        self.assertEqual(sanitize_tmux_session_name("run:foo.bar / baz"), "run_foo_bar_baz")
        long_name = "a" * 120 + ":special"
        sanitized = sanitize_tmux_session_name(long_name, max_len=48)
        self.assertLessEqual(len(sanitized), 48)
        self.assertNotIn(":", sanitized)
        self.assertNotIn(".", sanitized)

    def test_non_tmux_dashboard_retry_terminates_failed_child_process(self) -> None:
        ws = find_workspace_root()
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_dash_retry"
            run_dir.mkdir()
            procs: list[MagicMock] = []

            def fake_popen(*args: Any, **kwargs: Any) -> MagicMock:
                m = MagicMock()
                m.pid = 50000 + len(procs)
                m.poll.return_value = None
                m.wait.return_value = 0
                procs.append(m)
                return m

            with (
                patch("exp_runner.orchestrator.subprocess.Popen", side_effect=fake_popen),
                patch("exp_runner.orchestrator.socket.create_connection", side_effect=OSError("refused")),
                patch("exp_runner.orchestrator.time.sleep", return_value=None),
                patch(
                    "exp_runner.orchestrator.allocate_free_ports",
                    side_effect=[[18765], [18766], [18767], [18768], [18769]],
                ),
            ):
                start_dashboard_for_run(run_dir, host="127.0.0.1", port=18765, use_tmux=False, root=ws)

            self.assertEqual(len(procs), 5)
            for p in procs:
                p.terminate.assert_called_once()

    def test_worker_monotonic_attempt_id_and_clean_no_proxy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task_root = Path(tmp) / "job_01"
            (task_root / "attempt_002").mkdir(parents=True)
            # Even with attempt_001 deleted, next attempt MUST be attempt_003 (never overwrite attempt_002!)
            nxt = _allocate_next_attempt_dir(task_root)
            self.assertEqual(nxt.name, "attempt_003")

        default_no_px = build_no_proxy(base_env={})
        self.assertIn("localhost", default_no_px)
        self.assertIn("127.0.0.1", default_no_px)
        self.assertIn("::1", default_no_px)
        self.assertNotIn("byted.org", default_no_px)
        self.assertNotIn("bytedance.net", default_no_px)

        custom_no_px = build_no_proxy(base_env={}, runtime_cfg={"extra_no_proxy": ["internal.example.test", "10.0.0.0/8"]})
        self.assertIn("internal.example.test", custom_no_px)
        self.assertIn("10.0.0.0/8", custom_no_px)

    def test_worker_sigterm_handler_and_safe_pgid_termination(self) -> None:
        with _install_sigterm_handler():
            with self.assertRaises(_WorkerSigtermInterrupt):
                os.kill(os.getpid(), signal.SIGTERM)

        # Protected pgid is refused without invoking os.killpg
        fake_self_proc = MagicMock()
        fake_self_proc.pid = os.getpgrp()
        fake_self_proc.poll.return_value = None
        with patch("exp_runner.slot_runner.cleanup.os.killpg") as mock_killpg:
            _terminate_child_pgid_safely(fake_self_proc, grace_s=0.05)
            mock_killpg.assert_not_called()

        # Real child process group is cleanly terminated
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            start_new_session=True,
        )
        try:
            _terminate_child_pgid_safely(child, grace_s=2.0)
            self.assertIsNotNone(child.poll())
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)

    def test_atomic_replace_directory_replaces_non_empty_and_rolls_back_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "overlay_target"
            target.mkdir()
            (target / "old.txt").write_text("old_content")

            src = root / "overlay_stage"
            src.mkdir()
            (src / "new.txt").write_text("new_content")

            atomic_replace_directory(src, target)
            self.assertFalse(src.exists())
            self.assertTrue((target / "new.txt").is_file())
            self.assertFalse((target / "old.txt").exists())

            # Rollback when second os.replace raises OSError
            src2 = root / "overlay_stage_2"
            src2.mkdir()
            (src2 / "broken.txt").write_text("broken")

            real_replace = os.replace
            calls = {"n": 0}

            def flaky_replace(a: Any, b: Any) -> None:
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("simulated swap failure")
                real_replace(a, b)

            with patch("exp_runner.overlay.builder.os.replace", side_effect=flaky_replace):
                with self.assertRaises(OSError):
                    atomic_replace_directory(src2, target)

            # Original target restored intact!
            self.assertTrue((target / "new.txt").is_file())
            self.assertEqual((target / "new.txt").read_text(), "new_content")


if __name__ == "__main__":
    unittest.main()
