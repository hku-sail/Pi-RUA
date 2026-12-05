"""Phase B tests: RunOwner, AttemptStore, PortLeasePool, LocalRawArchiver, ColdStartSubprocessExecutor, DynamicBatchRunner."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from exp_runner.archive import ArchiveReceipt, FinishedAttempt, LocalRawArchiver, OutputArchiveReceipt
from exp_runner.port_pool import PortLeasePool, PortPoolExhaustedError
from exp_runner.run_store import (
    AttemptStore,
    HostIdentity,
    HostMismatchError,
    PersistenceFailureError,
    RunOwnershipError,
)
from exp_runner.slot_runner import (
    AttemptContext,
    ColdStartSubprocessExecutor,
    DynamicBatchRunner,
    DynamicRunnerConfig,
    ExecutionEvent,
    RawOutcome,
    SlotHandle,
    SlotSpec,
)
from exp_runner.utils import pid_alive, read_json_strict
from exp_runner.worklist import WorklistConfig


class FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _prepare_test_run(
    tmp: Path,
    *,
    units: list[dict] | None = None,
    repeats: int = 4,
    concurrency: int = 4,
    max_retries_per_job: int = 0,
    gpus: list[int] | None = None,
    host_identity: HostIdentity | None = None,
    allow_automatic_retry: bool | None = True,
) -> tuple[AttemptStore, Path, Path]:
    run_dir = tmp / "run_dyn"
    lock_dir = tmp / "locks"
    scratch_root = tmp / "scratch"
    if units is None:
        units = [{"unit_key": "libero-goal-7", "id": "libero-goal-7", "suite": "libero_goal", "seed": 0, "max_steps": 300}]
    wc = WorklistConfig(
        scheduler="dynamic_worklist",
        concurrency=concurrency,
        max_retries_per_job=max_retries_per_job,
        retry_backoff_s=(1.0, 2.0),
    )
    store, _manifest, _exp = AttemptStore.prepare_dynamic_run(
        run_dir=run_dir,
        exp_name="phase_b_test",
        description="phase b unit test",
        tags=["pilot"],
        runtime_cfg={
            "scratch_root": str(scratch_root),
            "lock_dir": str(lock_dir),
            "planner_python": sys.executable,
        },
        benchmark_cfg={"name": "libero", "integration": "robouse", "native_python": sys.executable},
        taskset_cfg={"name": "demo_goal7", "mode": "pinned_task_dirs"},
        protocol_cfg={"name": "direct_rgb_nohint"},
        model_cfg={"model": "deepseek-chat", "provider_profile": "passthrough.responses", "api_key_env": "TEST_KEY"},
        units=units,
        repeats=repeats,
        gpus=gpus or [0],
        base_port=19800,
        requested_concurrency=concurrency,
        worklist_config=wc,
        evidence={"harness_version": "test"},
        host_identity=host_identity,
        allow_automatic_retry_override=allow_automatic_retry,
        lock_dir=lock_dir,
    )
    return store, run_dir, lock_dir


def _write_valid_result(scratch_dir: Path, *, task: str, seed: int = 0, success: bool = True, integration: str = "robouse") -> Path:
    sess = scratch_dir / "runs" / f"{integration}_test_sess"
    sess.mkdir(parents=True, exist_ok=True)
    (sess / "trajectory.jsonl").write_text('{"type": "SessionOpened"}\n', encoding="utf-8")
    (sess / ".codex").mkdir(exist_ok=True)
    (sess / ".codex" / "state.sqlite").write_bytes(b"sqlite-test-payload")
    rec = {
        "outcome_contract_version": 2,
        "accepted": True,
        "task_success": success,
        "retryable": False,
        "failure_category": None if success else "agent_stopped_early",
        "stop_reason": "completion_claimed" if success else "agent_stopped_early",
        "task": task,
        "seed": seed,
        "integration": integration,
    }
    res_path = sess / "result.json"
    res_path.write_text(json.dumps(rec), encoding="utf-8")
    return res_path


class BarrierFakeExecutor:
    """Deterministic fake SlotExecutor using asyncio.Event barriers (no sleep guessing)."""

    def __init__(self, *, barrier_count: int = 4) -> None:
        self.barrier_count = barrier_count
        self.in_flight = 0
        self.max_in_flight = 0
        self.started_jobs: list[tuple[str, str, str]] = []
        self._all_entered = asyncio.Event()

    async def open_slot(self, spec: SlotSpec) -> SlotHandle:
        return SlotHandle(slot_id=spec.slot_id, slot_index=spec.slot_index, gpu=spec.gpu, log_path=spec.log_path)

    async def run_attempt(self, slot: SlotHandle, attempt: AttemptContext, on_event) -> RawOutcome:
        await on_event(ExecutionEvent(kind="spawning", port=19800 + slot.slot_index))
        await on_event(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self.started_jobs.append((slot.slot_id, attempt.job_id, attempt.attempt_id))
        if self.in_flight >= self.barrier_count:
            self._all_entered.set()
        await asyncio.wait_for(self._all_entered.wait(), timeout=5.0)
        _write_valid_result(attempt.scratch_dir, task=attempt.raw_task_id, seed=attempt.seed, success=(attempt.repeat % 2 == 0))
        self.in_flight -= 1
        return RawOutcome(exit_code=0, cleanup_confirmed=True, elapsed_s=0.1)

    async def cancel_attempt(self, slot: SlotHandle, *, reason: str, escalate: bool = False):
        from exp_runner.slot_runner import CleanupResult
        return CleanupResult(confirmed=True)

    async def close_slot(self, slot: SlotHandle):
        from exp_runner.slot_runner import CleanupResult
        return CleanupResult(confirmed=True)


class FailingArchiver:
    """Archiver that fails 'raw' output without deleting scratch."""

    async def archive(self, attempt: FinishedAttempt, required_outputs: tuple[str, ...] = ("raw",)) -> ArchiveReceipt:
        return ArchiveReceipt(
            job_id=attempt.job_id,
            attempt_id=attempt.attempt_id,
            slot_id=attempt.slot_id,
            outputs={
                out: OutputArchiveReceipt(output_type=out, state="failed", error="Injected ENOSPC")
                for out in required_outputs
            },
        )

    async def clean_scratch(self, attempt: FinishedAttempt, *, archive_commit_verified: bool) -> bool:
        raise AssertionError("clean_scratch MUST NOT be called when archive failed")


class PhaseBTests(unittest.TestCase):
    def test_1x4_true_concurrency_and_codex_raw_archive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            store, run_dir, _ = _prepare_test_run(tmp, repeats=4, concurrency=4, max_retries_per_job=0)
            executor = BarrierFakeExecutor(barrier_count=4)
            runner = DynamicBatchRunner(
                store=store,
                executor=executor,
                runner_config=DynamicRunnerConfig(heartbeat_interval_s=0.1),
            )
            snap = asyncio.run(runner.run())

            # All 4 repeats ran genuinely in parallel!
            self.assertEqual(executor.max_in_flight, 4)
            self.assertEqual(snap["run_state"], "completed")
            self.assertEqual(snap["counts"]["planned_jobs"], 4)
            self.assertEqual(snap["counts"]["valid_jobs"], 4)
            self.assertEqual(snap["counts"]["success_jobs"], 2)
            self.assertEqual(snap["counts"]["task_failure_jobs"], 2)
            self.assertEqual(snap["counts"]["archive_pending"], 0)

            # Verify immutable outcome.json, archive_commit.json, `.codex/` preservation, and scratch cleanup
            for r in range(4):
                adir = run_dir / "episodes" / f"libero-goal-7_repeat{r:02d}" / "attempt_001"
                self.assertTrue((adir / "status.json").is_file())
                self.assertTrue((adir / "outcome.json").is_file())
                self.assertTrue((adir / "archive_commit.json").is_file())
                codex_file = adir / "artifacts" / "runs" / "robouse_test_sess" / ".codex" / "state.sqlite"
                self.assertTrue(codex_file.is_file())
                self.assertEqual(codex_file.read_bytes(), b"sqlite-test-payload")
                status = read_json_strict(adir / "status.json")
                self.assertTrue(status["scratch_cleaned"])
                self.assertFalse(Path(status["scratch"]).exists())

            # Synchronized generation & revision across worklist_state.json and live_index.json
            ws_view = read_json_strict(run_dir / "worklist_state.json")
            li_view = read_json_strict(run_dir / "live_index.json")
            self.assertEqual(ws_view["run_generation"], li_view["run_generation"])
            self.assertEqual(ws_view["revision"], li_view["revision"])
            self.assertEqual(ws_view["run_id"], li_view["run_id"])

    def test_run_owner_lock_symlink_alias_cross_host_and_boot_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            host_a = HostIdentity(machine_id="mach-aaa", boot_id="boot-1", uid=os.getuid(), user="u", hostname="h1")
            store, run_dir, lock_dir = _prepare_test_run(tmp, repeats=1, concurrency=1, host_identity=host_a)

            # Symlink alias pointing to the same run_dir MUST map to the exact same run_id lock
            alias_dir = tmp / "run_alias"
            alias_dir.symlink_to(run_dir)
            alias_store = AttemptStore(alias_dir, lock_dir=lock_dir)

            # 1. Cross-host rejected BEFORE taking lock or mutating run_control.json
            host_other = HostIdentity(machine_id="mach-bbb", boot_id="boot-1", uid=os.getuid(), user="u", hostname="h1")
            with self.assertRaises(HostMismatchError):
                store.acquire_owner(host_identity=host_other)
            self.assertEqual(read_json_strict(run_dir / "run_control.json")["run_generation"], 0)

            # 2. Cross-user rejected
            host_other_user = HostIdentity(machine_id="mach-aaa", boot_id="boot-1", uid=os.getuid() + 1, user="other", hostname="h1")
            with self.assertRaises(HostMismatchError):
                store.acquire_owner(host_identity=host_other_user)

            # 3. Same host, acquire lock -> second acquire via symlink alias fails (RunOwnershipError)
            with store.acquire_owner(host_identity=host_a) as owner1:
                self.assertEqual(owner1.run_generation, 1)
                with self.assertRaises(RunOwnershipError):
                    alias_store.acquire_owner(host_identity=host_a)

                # Real cross-process lock contention check via subprocess
                probe_code = (
                    "import sys\n"
                    "from exp_runner.run_store import AttemptStore, HostIdentity, RunOwnershipError\n"
                    f"st = AttemptStore({str(alias_dir)!r}, lock_dir={str(lock_dir)!r})\n"
                    f"h = HostIdentity('mach-aaa', 'boot-1', {os.getuid()}, 'u', 'h1')\n"
                    "try:\n"
                    "    st.acquire_owner(host_identity=h)\n"
                    "    sys.exit(2)\n"
                    "except RunOwnershipError:\n"
                    "    sys.exit(0)\n"
                )
                repo_root = Path(__file__).resolve().parents[2]
                env = {
                    **os.environ,
                    "PYTHONPATH": ":".join(
                        [
                            str(repo_root / "src"),
                            str(repo_root / "tools" / "exp_runner"),
                            str(repo_root / "tools" / "viewer"),
                        ]
                    ),
                }
                res = subprocess.run([sys.executable, "-c", probe_code], env=env, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, f"Subprocess failed lock contention check: {res.stderr}")

            # 4. After release + simulated host reboot (new boot_id, same machine_id & uid) -> succeeds & increments generation!
            host_rebooted = HostIdentity(machine_id="mach-aaa", boot_id="boot-2-after-reboot", uid=os.getuid(), user="u", hostname="h1")
            with alias_store.acquire_owner(host_identity=host_rebooted) as owner2:
                self.assertEqual(owner2.run_generation, 2)
                rep = alias_store.recover(owner2, host_identity=host_rebooted)
                self.assertTrue(rep.boot_id_changed)

    def test_valid_outcome_preserved_on_archive_failure_and_never_reruns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            store, run_dir, _ = _prepare_test_run(tmp, repeats=1, concurrency=1, max_retries_per_job=2)
            executor = BarrierFakeExecutor(barrier_count=1)
            runner = DynamicBatchRunner(store=store, executor=executor, archiver=FailingArchiver())
            snap = asyncio.run(runner.run())

            # Outcome is COMPLETED_VALID (not invalid!), archive failed -> run blocked with archive_pending=1, scratch retained!
            self.assertEqual(snap["counts"]["valid_jobs"], 1)
            self.assertEqual(snap["counts"]["success_jobs"], 1)
            self.assertEqual(snap["counts"]["terminal_invalid_jobs"], 0)
            self.assertEqual(snap["counts"]["invalid_attempts"], 0)
            self.assertEqual(snap["counts"]["archive_pending"], 1)
            self.assertEqual(snap["run_state"], "blocked")
            self.assertEqual(len(executor.started_jobs), 1)

            adir = run_dir / "episodes" / "libero-goal-7_repeat00" / "attempt_001"
            status = read_json_strict(adir / "status.json")
            self.assertFalse(status["scratch_cleaned"])
            self.assertTrue(Path(status["scratch"]).is_dir())

            # Now resume with real LocalRawArchiver -> MUST compensate archive without re-executing!
            executor2 = BarrierFakeExecutor(barrier_count=1)
            runner2 = DynamicBatchRunner(store=store, executor=executor2)
            snap2 = asyncio.run(runner2.run(resume_mode=True))
            self.assertEqual(len(executor2.started_jobs), 0, "Valid job must NEVER re-execute when compensating archive!")
            self.assertEqual(snap2["run_state"], "completed")
            self.assertEqual(snap2["counts"]["archive_pending"], 0)
            self.assertFalse(Path(status["scratch"]).exists())

    def test_port_lease_pool_external_busy_cooldowns_exhaustion_and_ephemeral(self) -> None:
        clock = FakeClock(initial=100.0)
        external_busy = {20001}
        pool = PortLeasePool(
            20000,
            max_port=20002,
            normal_cooldown_s=15.0,
            tainted_cooldown_s=120.0,
            clock=clock,
            probe_fn=lambda p, _h: p not in external_busy,
        )
        l0 = pool.acquire(slot_id="slot_00", attempt_id="attempt_001")
        self.assertEqual(l0.port, 20000)
        # 20001 is externally occupied -> skipped to 20002
        l1 = pool.acquire(slot_id="slot_01", attempt_id="attempt_001")
        self.assertEqual(l1.port, 20002)

        # Pool exhausted
        with self.assertRaises(PortPoolExhaustedError) as ctx:
            pool.acquire(slot_id="slot_02")
        self.assertIsNone(ctx.exception.retry_after_s)

        # Release 20000 normally (15s cooldown) and 20002 tainted (120s cooldown)
        pool.release(20000, tainted=False)
        pool.release(20002, tainted=True)
        with self.assertRaises(PortPoolExhaustedError) as ctx2:
            pool.acquire(slot_id="slot_00")
        self.assertAlmostEqual(ctx2.exception.retry_after_s or 0.0, 15.0)

        # Ephemeral port outside pool range must not distort pool next_available_delay_s
        eph = pool.register_ephemeral_candidate(35000, slot_id="slot_09")
        self.assertEqual(eph.port, 35000)
        self.assertAlmostEqual(pool.next_available_delay_s() or 0.0, 15.0)
        pool.release(35000, tainted=False)

        # Advance 15s -> 20000 becomes available again, 20002 still tainted
        clock.advance(15.0)
        l2 = pool.acquire(slot_id="slot_00")
        self.assertEqual(l2.port, 20000)
        self.assertTrue(pool.is_port_in_cooldown(20002))

        # Advance 105s more (total 120s) -> 20002 clears tainted cooldown
        clock.advance(105.0)
        self.assertFalse(pool.is_port_in_cooldown(20002))

    def test_real_subprocess_executor_concurrent_1x4_and_nested_pgid_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            store, run_dir, _ = _prepare_test_run(tmp, repeats=4, concurrency=4, max_retries_per_job=0)

            # Tiny real python episode script writing valid v2 result.json
            ep_script = tmp / "fake_ep.py"
            ep_script.write_text(
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "runs_dir = Path(sys.argv[1])\n"
                "task = sys.argv[2]\n"
                "seed = int(sys.argv[3])\n"
                "sdir = runs_dir / 'robouse_subproc'\n"
                "sdir.mkdir(parents=True, exist_ok=True)\n"
                "(sdir / 'trajectory.jsonl').write_text('{\"type\":\"SessionOpened\"}\\n')\n"
                "rec = {'outcome_contract_version': 2, 'accepted': True, 'task_success': True, 'retryable': False, "
                "'failure_category': None, 'task': task, 'seed': seed, 'integration': 'robouse'}\n"
                "(sdir / 'result.json').write_text(json.dumps(rec))\n",
                encoding="utf-8",
            )

            # Bind an external listener on 19950 to verify PortLeasePool skips it AND never kills it
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as ext_sock:
                ext_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                ext_sock.bind(("127.0.0.1", 0))
                ext_sock.listen(1)
                ext_port = ext_sock.getsockname()[1]

                pool = PortLeasePool(ext_port, scan_span=64, normal_cooldown_s=0.1, tainted_cooldown_s=0.5)
                executor = ColdStartSubprocessExecutor(pool, poll_interval_s=0.05)
                runner = DynamicBatchRunner(
                    store=store,
                    executor=executor,
                    command_builder=lambda u, _g, _p, runs_dir: [
                        sys.executable,
                        str(ep_script),
                        str(runs_dir),
                        u["id"],
                        str(u["seed"]),
                    ],
                    runner_config=DynamicRunnerConfig(heartbeat_interval_s=0.5),
                )
                snap = asyncio.run(runner.run())
                self.assertEqual(snap["run_state"], "completed")
                self.assertEqual(snap["counts"]["success_jobs"], 4)
                # External listener still alive and bound!
                self.assertEqual(ext_sock.getsockname()[1], ext_port)

            # Nested process group + owned service cleanup test
            nested_script = tmp / "nested_sleeper.py"
            nested_script.write_text(
                "import json, os, subprocess, sys, time\n"
                "from pathlib import Path\n"
                "runs_dir = Path(sys.argv[1])\n"
                "sdir = runs_dir / 'robouse_nested'\n"
                "sdir.mkdir(parents=True, exist_ok=True)\n"
                "grandchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                "svc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)\n"
                "(sdir / 'deployment.json').write_text(json.dumps({'owned': True, 'state': 'ready', 'pid': svc.pid}))\n"
                "(sdir / 'pids.json').write_text(json.dumps({'grandchild': grandchild.pid, 'svc': svc.pid}))\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            store2, run_dir2, _ = _prepare_test_run(tmp / "sub2", repeats=1, concurrency=1, max_retries_per_job=0)
            pool2 = PortLeasePool(21000, scan_span=32, normal_cooldown_s=0.1, tainted_cooldown_s=0.5)
            exec2 = ColdStartSubprocessExecutor(pool2, poll_interval_s=0.05, shutdown_timeout_s=2.0)

            async def _run_and_cancel() -> tuple[dict, int, int]:
                runner2 = DynamicBatchRunner(
                    store=store2,
                    executor=exec2,
                    command_builder=lambda _u, _g, _p, runs_dir: [sys.executable, str(nested_script), str(runs_dir)],
                    runner_config=DynamicRunnerConfig(heartbeat_interval_s=1.0),
                )
                task = asyncio.create_task(runner2.run())
                pids_file = None
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    found = list((tmp / "sub2" / "scratch").rglob("pids.json"))
                    if found:
                        pids_file = found[0]
                        break
                    await asyncio.sleep(0.05)
                assert pids_file is not None, "Nested script did not start in time"
                # Wait briefly so service_registered event is picked up
                await asyncio.sleep(0.2)
                pids = json.loads(pids_file.read_text())
                runner2.request_cancel(reason="test_cancel")
                res_snap = await task
                return res_snap, pids["grandchild"], pids["svc"]

            res_snap, gc_pid, svc_pid = asyncio.run(_run_and_cancel())
            self.assertEqual(res_snap["run_state"], "interrupted")
            self.assertEqual(res_snap["counts"]["interrupted_jobs"], 1)
            # Both grandchild (same pgid) AND owned service (independent session) MUST be dead!
            self.assertFalse(pid_alive(gc_pid), f"Grandchild pid {gc_pid} survived cleanup!")
            self.assertFalse(pid_alive(svc_pid), f"Owned service pid {svc_pid} survived cleanup!")

    def test_persistence_failure_halts_dispatch_and_observer_failure_is_nonfatal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Observer exception must NOT crash runner
            store1, _, _ = _prepare_test_run(tmp / "obs", repeats=2, concurrency=2, max_retries_per_job=0)
            obs_calls = 0

            def _bad_observer(_run_dir: Path) -> None:
                nonlocal obs_calls
                obs_calls += 1
                raise RuntimeError("Dashboard disk parse hiccup")

            runner1 = DynamicBatchRunner(
                store=store1,
                executor=BarrierFakeExecutor(barrier_count=2),
                on_heartbeat=_bad_observer,
                runner_config=DynamicRunnerConfig(heartbeat_interval_s=0.05),
            )
            snap1 = asyncio.run(runner1.run())
            self.assertEqual(snap1["run_state"], "completed")
            self.assertGreaterEqual(obs_calls, 1)

            # 2. PersistenceFailureError on reserve halts dispatch cleanly
            store2, _, _ = _prepare_test_run(tmp / "persist", repeats=2, concurrency=1, max_retries_per_job=0)
            orig_reserve = store2.reserve

            def _failing_reserve(*args, **kwargs):
                raise PersistenceFailureError("Simulated disk ENOSPC on status.json")

            store2.reserve = _failing_reserve  # type: ignore[method-assign]
            runner2 = DynamicBatchRunner(store=store2, executor=BarrierFakeExecutor(barrier_count=1))
            snap2 = asyncio.run(runner2.run())
            self.assertTrue(snap2["dispatch_blocked"])
            self.assertIn("persistence_failure", snap2["block_reason"] or "")
            self.assertEqual(snap2["counts"]["pending_jobs"], 2)
            store2.reserve = orig_reserve  # type: ignore[method-assign]

            # 3. PersistenceFailureError on publish_views after commit_outcome MUST still archive committed outcome!
            store3, run_dir3, _ = _prepare_test_run(tmp / "pubfail", repeats=1, concurrency=1, max_retries_per_job=0)
            orig_pub = store3.publish_views
            pub_calls = 0

            def _fail_third_publish(*args, **kwargs):
                nonlocal pub_calls
                pub_calls += 1
                if pub_calls == 3:
                    raise PersistenceFailureError("Simulated derived-view write failure")
                return orig_pub(*args, **kwargs)

            store3.publish_views = _fail_third_publish  # type: ignore[method-assign]
            runner3 = DynamicBatchRunner(
                store=store3,
                executor=BarrierFakeExecutor(barrier_count=1),
                runner_config=DynamicRunnerConfig(view_flush_interval_s=0.0),
            )
            snap3 = asyncio.run(runner3.run())
            adir3 = run_dir3 / "episodes" / "libero-goal-7_repeat00" / "attempt_001"
            self.assertTrue((adir3 / "outcome.json").is_file())
            self.assertTrue((adir3 / "archive_commit.json").is_file(), "Committed outcome MUST still be archived even if publish_views failed")
            self.assertEqual(snap3["counts"]["archive_pending"], 0)
            self.assertTrue(snap3["dispatch_blocked"])

            # 4. PersistenceFailureError on spawning/started cleans up subprocess & port lease with zero leaks!
            store4, _, _ = _prepare_test_run(tmp / "spawnfail", repeats=1, concurrency=1, max_retries_per_job=0)
            pool4 = PortLeasePool(22000, scan_span=16, normal_cooldown_s=0.1, tainted_cooldown_s=0.5)
            exec4 = ColdStartSubprocessExecutor(pool4, poll_interval_s=0.05)

            def _fail_record_process(*args, **kwargs):
                raise PersistenceFailureError("Failed recording PID")

            store4.record_process = _fail_record_process  # type: ignore[method-assign]
            runner4 = DynamicBatchRunner(
                store=store4,
                executor=exec4,
                command_builder=lambda _u, _g, _p, _r: [sys.executable, "-c", "import time; time.sleep(30)"],
            )
            snap4 = asyncio.run(runner4.run())
            self.assertNotEqual(snap4["run_state"], "running")
            self.assertEqual(len(pool4.active_leases), 0, "Port lease must not leak after PersistenceFailureError")

    def test_archiver_symlink_escape_empty_dir_and_commit_outcome_immutability(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. LocalRawArchiver skips escaping symlinks & does not accept empty artifacts/ over non-empty scratch
            archiver = LocalRawArchiver(max_workers=2)
            try:
                secret = tmp / "outside_secret.txt"
                secret.write_text("TOP_SECRET")
                scratch = tmp / "scratch_a"
                (scratch / "runs" / "s1").mkdir(parents=True)
                (scratch / "runs" / "s1" / "launcher.log").write_text("evidence")
                (scratch / "runs" / "s1" / "escape_link").symlink_to(secret)
                adir = tmp / "attempt_001"
                # Pre-create an empty artifacts/ dir (e.g. crashed/corrupt empty dir)
                (adir / "artifacts").mkdir(parents=True)

                fin = FinishedAttempt(
                    run_id="r1",
                    job_id="j1",
                    attempt_id="attempt_001",
                    slot_id="slot_00",
                    attempt_dir=adir,
                    scratch_dir=scratch,
                    expected_result_sha256=None,
                )
                receipt = asyncio.run(archiver.archive(fin, ("raw",)))
                self.assertEqual(receipt.outputs["raw"].state, "committed")
                self.assertGreaterEqual(receipt.outputs["raw"].file_count, 1)
                self.assertTrue((adir / "artifacts" / "runs" / "s1" / "launcher.log").is_file())
                self.assertFalse((adir / "artifacts" / "runs" / "s1" / "escape_link").exists())
            finally:
                archiver.close()

            # 2. commit_outcome rejects same-classification conflicting failure_code / retry_permission
            store, run_dir, _ = _prepare_test_run(tmp / "imm", repeats=1, concurrency=1, max_retries_per_job=1)
            from exp_runner.outcome import OutcomeDecision
            from exp_runner.worklist import ClaimProposal, OutcomeTransitionPlan

            with store.acquire_owner() as owner:
                prop = ClaimProposal(
                    slot_id="slot_00", job_id="libero-goal-7_repeat00", attempt_id="attempt_001",
                    attempt_number=1, unit_key="libero-goal-7", raw_task_id="libero-goal-7",
                    suite="libero_goal", seed=0, repeat=0, max_steps=300,
                    run_generation=owner.run_generation, reserved_attempts_after=1, attempt_limit=2,
                )
                store.reserve(owner, prop, scratch_dir=tmp / "sc_imm", gpu=0)
                plan_a = OutcomeTransitionPlan(
                    job_id=prop.job_id,
                    attempt_id=prop.attempt_id,
                    commit_seq=1,
                    decision=OutcomeDecision(classification="invalid", retry_permission="allow", failure_code="provider_transport"),
                    target_job_state="RETRY_WAIT",
                )
                store.commit_outcome(owner, plan_a, slot_id="slot_00", attempt_state="finished", cleanup_confirmed=True, has_execution_activity=True)
                # Same classification ("invalid") but conflicting retry_permission & failure_code -> MUST raise!
                plan_b = OutcomeTransitionPlan(
                    job_id=prop.job_id,
                    attempt_id=prop.attempt_id,
                    commit_seq=1,
                    decision=OutcomeDecision(classification="invalid", retry_permission="deny", failure_code="auth_error"),
                    target_job_state="BLOCKED",
                )
                with self.assertRaises(PersistenceFailureError):
                    store.commit_outcome(owner, plan_b, slot_id="slot_00", attempt_state="finished", cleanup_confirmed=True, has_execution_activity=True)

    def test_scratch_backpressure_recovers_without_permanent_slot_exit_and_startup_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Scratch backpressure clears after clean_scratch so all jobs finish!
            store, _, _ = _prepare_test_run(tmp / "bp", repeats=3, concurrency=2, max_retries_per_job=0)
            disk_full = {"flag": False}

            class _OneShotBpExecutor(BarrierFakeExecutor):
                async def run_attempt(self, slot: SlotHandle, attempt: AttemptContext, on_event) -> RawOutcome:
                    if attempt.repeat == 0:
                        disk_full["flag"] = True  # Trigger backpressure while slot_00 runs repeat00
                    return await super().run_attempt(slot, attempt, on_event)

            class _ClearingArchiver(LocalRawArchiver):
                async def clean_scratch(self, attempt: FinishedAttempt, *, archive_commit_verified: bool) -> bool:
                    ok = await super().clean_scratch(attempt, archive_commit_verified=archive_commit_verified)
                    disk_full["flag"] = False  # Free disk on scratch cleanup!
                    return ok

            arch = _ClearingArchiver(max_workers=2)
            try:
                runner = DynamicBatchRunner(
                    store=store,
                    executor=_OneShotBpExecutor(barrier_count=1),
                    archiver=arch,
                    disk_free_fn=lambda _p: 100 if disk_full["flag"] else 10 * 1024**3,
                )
                snap = asyncio.run(runner.run())
                self.assertEqual(snap["run_state"], "completed")
                self.assertEqual(snap["counts"]["valid_jobs"], 3)
            finally:
                arch.close()

            # 2. Separate startup_timeout_s enforced before episode_timeout_s
            store_to, _, _ = _prepare_test_run(tmp / "sto", repeats=1, concurrency=1, max_retries_per_job=0)
            pool_to = PortLeasePool(22100, scan_span=8, normal_cooldown_s=0.1, tainted_cooldown_s=0.5)
            exec_to = ColdStartSubprocessExecutor(pool_to, poll_interval_s=0.05, shutdown_timeout_s=1.0)
            t0 = time.monotonic()
            runner_to = DynamicBatchRunner(
                store=store_to,
                executor=exec_to,
                command_builder=lambda _u, _g, _p, _r: [sys.executable, "-c", "import time; time.sleep(30)"],
                runner_config=DynamicRunnerConfig(startup_timeout_s=0.4, default_episode_timeout_s=60.0),
            )
            snap_to = asyncio.run(runner_to.run())
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 5.0, "startup_timeout_s must fire well before 60s episode_timeout_s")
            self.assertEqual(snap_to["counts"]["needs_review_jobs"], 1)

    def test_heartbeat_emits_console_progress_summary_line(self) -> None:

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            store, _, _ = _prepare_test_run(tmp, repeats=1, concurrency=1, max_retries_per_job=0)
            logged: list[tuple[str, str]] = []

            class _SlowValidExec(BarrierFakeExecutor):
                async def run_attempt(self, slot: SlotHandle, attempt: AttemptContext, on_event) -> RawOutcome:
                    await on_event(ExecutionEvent(kind="spawning", port=19800))
                    await on_event(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                    await asyncio.sleep(0.12)
                    _write_valid_result(attempt.scratch_dir, task=attempt.raw_task_id, seed=attempt.seed, success=True)
                    return RawOutcome(exit_code=0, cleanup_confirmed=True, elapsed_s=0.12)

            def _fake_obs(_rdir: Path) -> dict:
                return {
                    "usage": {
                        "model_rounds": 12,
                        "http_attempts": 13,
                        "total_tokens": 250000,
                        "cached_tokens": 200000,
                        "output_tokens": 15000,
                    }
                }

            runner = DynamicBatchRunner(
                store=store,
                executor=_SlowValidExec(barrier_count=1),
                on_heartbeat=_fake_obs,
                runner_config=DynamicRunnerConfig(heartbeat_interval_s=0.05),
                log_fn=lambda tag, msg, **kw: logged.append((tag, msg)),
            )
            snap = asyncio.run(runner.run())
            self.assertEqual(snap["run_state"], "completed")
            hb_lines = [msg for tag, msg in logged if tag == "dynamic_runner" and "Batch heartbeat |" in msg]
            self.assertGreaterEqual(len(hb_lines), 1, f"Expected heartbeat summary line, got: {logged}")
            self.assertIn("slots=1/1", hb_lines[0])
            self.assertIn("rounds=12 (http=13)", hb_lines[0])
            self.assertIn("tokens=250.0K (cached=200.0K, out=15.0K)", hb_lines[0])


if __name__ == "__main__":
    unittest.main()
