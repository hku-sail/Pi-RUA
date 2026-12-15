"""Tests for cross-recipe episode-level dynamic slot pooling (`SharedSlotPool`, `pool_runner`, `./exp pool`)."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from exp_runner.archive import LocalRawArchiver
from exp_runner.cli.main import main as cli_main
from exp_runner.pool_runner import (
    POOL_MANIFEST_FILENAME,
    POOL_STATE_FILENAME,
    expand_pool_target_specs,
    prepare_pool,
    resolve_pool_plan,
    run_prepared_pool,
)
from exp_runner.registry import _discover_run_dirs
from exp_runner.run_store import AttemptStore
from exp_runner.slot_pool import SharedSlotPool
from exp_runner.slot_runner import (
    AttemptContext,
    CleanupResult,
    DynamicBatchRunner,
    DynamicRunnerConfig,
    ExecutionEvent,
    RawOutcome,
    SlotHandle,
    SlotSpec,
)
from exp_runner.worklist import WorklistConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_valid_result(
    scratch_dir: Path,
    *,
    task: str,
    seed: int = 0,
    success: bool = True,
    integration: str = "robouse",
) -> Path:
    sess = scratch_dir / "runs" / f"{integration}_pool_test"
    sess.mkdir(parents=True, exist_ok=True)
    (sess / "trajectory.jsonl").write_text('{"type": "SessionOpened"}\n', encoding="utf-8")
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


def _prepare_dynamic_run(
    run_dir: Path,
    *,
    name: str,
    benchmark: str,
    lock_dir: Path,
    scratch_root: Path,
    num_tasks: int,
    concurrency: int,
    max_consecutive_invalid: int = 5,
) -> AttemptStore:
    units = [
        {
            "unit_key": f"{benchmark}-task-{idx}",
            "id": f"{benchmark}-task-{idx}",
            "suite": f"{benchmark}_suite",
            "seed": idx,
            "max_steps": 100,
        }
        for idx in range(num_tasks)
    ]
    wc = WorklistConfig(
        scheduler="dynamic_worklist",
        concurrency=concurrency,
        max_retries_per_job=0,
        retry_backoff_s=(0.05,),
        max_consecutive_invalid=max_consecutive_invalid,
    )
    store, _, _ = AttemptStore.prepare_dynamic_run(
        run_dir=run_dir,
        exp_name=name,
        description=f"pool test {name}",
        tags=["pilot"],
        runtime_cfg={
            "scratch_root": str(scratch_root / name),
            "lock_dir": str(lock_dir),
            "planner_python": sys.executable,
        },
        benchmark_cfg={"name": benchmark, "integration": "robouse", "native_python": sys.executable},
        taskset_cfg={"name": f"{benchmark}_set", "mode": "pinned_task_dirs"},
        protocol_cfg={"name": "direct_rgb_compact_v2"},
        model_cfg={"model": "mock-model", "provider_profile": "passthrough.responses", "api_key_env": "TEST_KEY"},
        units=units,
        repeats=1,
        gpus=[0],
        base_port=19800,
        requested_concurrency=concurrency,
        worklist_config=wc,
        evidence={"harness_version": "test"},
        allow_automatic_retry_override=False,
        lock_dir=lock_dir,
    )
    return store


class _TrackingFakeExecutor:
    """Async SlotExecutor that records exact overlap windows and supports per-job delays/faults."""

    def __init__(
        self,
        *,
        label: str,
        tracker: dict[str, Any],
        delay_by_job: dict[str, float] | None = None,
        invalid_jobs: set[str] | None = None,
    ) -> None:
        self.label = label
        self.tracker = tracker
        self.delay_by_job = delay_by_job or {}
        self.invalid_jobs = invalid_jobs or set()

    async def open_slot(self, spec: SlotSpec) -> SlotHandle:
        return SlotHandle(slot_id=spec.slot_id, slot_index=spec.slot_index, gpu=spec.gpu, log_path=spec.log_path)

    async def run_attempt(self, slot: SlotHandle, attempt: AttemptContext, on_event: Any) -> RawOutcome:
        key = f"{self.label}:{attempt.job_id}"
        self.tracker["active"].add(key)
        self.tracker["active_by_label"][self.label] = self.tracker["active_by_label"].get(self.label, 0) + 1
        cur_total = len(self.tracker["active"])
        self.tracker["peak_total"] = max(self.tracker["peak_total"], cur_total)
        self.tracker["events"].append(("start", self.label, attempt.job_id, set(self.tracker["active"])))

        try:
            await on_event(ExecutionEvent(kind="spawning", port=19900, command_args=["fake"]))
            await on_event(ExecutionEvent(kind="started", pid=12345, pgid=12345, port=19900))
            delay = self.delay_by_job.get(attempt.job_id, 0.02)
            if delay > 0:
                await asyncio.sleep(delay)
            if attempt.job_id in self.invalid_jobs:
                return RawOutcome(
                    exit_code=1,
                    spawn_succeeded=False,
                    pid_registered=False,
                    confirmed_not_started=True,
                    pre_start_error="fatal auth failure",
                    pre_start_failure_code="auth_error",
                    cleanup_confirmed=True,
                    elapsed_s=delay,
                )
            _write_valid_result(
                attempt.scratch_dir,
                task=attempt.raw_task_id,
                seed=attempt.seed,
                success=True,
            )
            return RawOutcome(exit_code=0, cleanup_confirmed=True, elapsed_s=delay)
        finally:
            self.tracker["active"].discard(key)
            self.tracker["active_by_label"][self.label] -= 1
            self.tracker["events"].append(("end", self.label, attempt.job_id, set(self.tracker["active"])))

    async def cancel_attempt(self, slot: SlotHandle, *, reason: str, escalate: bool = False) -> CleanupResult:
        return CleanupResult(confirmed=True, forced=escalate)

    async def close_slot(self, slot: SlotHandle) -> CleanupResult:
        return CleanupResult(confirmed=True)


class SharedSlotPoolTests(unittest.TestCase):
    def test_priority_order_and_capacity(self) -> None:
        async def _run() -> None:
            pool = SharedSlotPool(max_slots=2, policy="priority")
            p1 = pool.try_acquire_nowait(owner_key="a", priority=0)
            p2 = pool.try_acquire_nowait(owner_key="a", priority=0)
            self.assertIsNotNone(p1)
            self.assertIsNotNone(p2)
            assert p1 is not None and p2 is not None
            self.assertEqual(pool.active_count, 2)
            self.assertIsNone(pool.try_acquire_nowait(owner_key="b", priority=1))

            acquired_order: list[str] = []

            async def _wait(owner: str, prio: int) -> None:
                perm = await pool.acquire(owner_key=owner, priority=prio)
                assert perm is not None
                acquired_order.append(owner)
                await asyncio.sleep(0.01)
                pool.release(perm)

            t_low = asyncio.create_task(_wait("low", 2))
            t_high = asyncio.create_task(_wait("high", 0))
            t_mid = asyncio.create_task(_wait("mid", 1))
            await asyncio.sleep(0.01)
            self.assertEqual(pool.waiting_count, 3)

            pool.release(p1)
            pool.release(p2)
            await asyncio.gather(t_low, t_high, t_mid)
            self.assertEqual(acquired_order, ["high", "mid", "low"])
            self.assertEqual(pool.active_count, 0)
            pool.release(p1)
            self.assertEqual(pool.active_count, 0)

        asyncio.run(_run())

    def test_fair_policy_and_paused_startup(self) -> None:
        async def _run() -> None:
            pool = SharedSlotPool(max_slots=4, policy="fair")
            pool.pause()
            grants: list[tuple[str, Any]] = []

            async def _grab(owner: str, prio: int) -> None:
                perm = await pool.acquire(owner_key=owner, priority=prio)
                assert perm is not None
                grants.append((owner, perm))

            tasks = [
                asyncio.create_task(_grab("A", 0)),
                asyncio.create_task(_grab("A", 0)),
                asyncio.create_task(_grab("A", 0)),
                asyncio.create_task(_grab("B", 1)),
                asyncio.create_task(_grab("B", 1)),
                asyncio.create_task(_grab("B", 1)),
            ]
            await asyncio.sleep(0.01)
            self.assertEqual(pool.active_count, 0)
            self.assertEqual(pool.waiting_count, 6)

            pool.resume()
            await asyncio.sleep(0.02)
            self.assertEqual(pool.active_count, 4)
            self.assertEqual(pool.active_by_owner(), {"A": 2, "B": 2})
            self.assertEqual([o for o, _ in grants], ["A", "B", "A", "B"])

            a_perm = next(p for o, p in grants if o == "A")
            pool.release(a_perm)
            await asyncio.sleep(0.01)
            self.assertEqual(pool.active_by_owner(), {"A": 2, "B": 2})

            for _, perm in list(grants):
                pool.release(perm)
            await asyncio.gather(*tasks)
            for _, perm in list(grants):
                pool.release(perm)
            self.assertEqual(pool.active_count, 0)

        asyncio.run(_run())

    def test_abort_and_cancel_never_leak_permits(self) -> None:
        async def _run() -> None:
            pool = SharedSlotPool(max_slots=1, policy="priority")
            p0 = pool.try_acquire_nowait(owner_key="A", priority=0)
            assert p0 is not None

            abort_ev = asyncio.Event()
            t_aborted = asyncio.create_task(pool.acquire(owner_key="B", priority=1, abort_event=abort_ev))
            t_cancelled = asyncio.create_task(pool.acquire(owner_key="C", priority=2))
            await asyncio.sleep(0.01)
            self.assertEqual(pool.waiting_count, 2)

            # Race 1: release permit AND abort B in the same tick -> B returns None and C gets permit
            abort_ev.set()
            pool.release(p0)
            res_b = await t_aborted
            self.assertIsNone(res_b)

            perm_c = await t_cancelled
            assert perm_c is not None
            self.assertEqual(perm_c.owner_key, "C")

            # Race 2: release permit AND cancel waiter D in the same tick -> zero leak
            t_cancel_race = asyncio.create_task(pool.acquire(owner_key="D", priority=0))
            await asyncio.sleep(0.01)
            pool.release(perm_c)
            t_cancel_race.cancel()
            try:
                res_d = await t_cancel_race
            except asyncio.CancelledError:
                res_d = None
            if res_d is not None:
                pool.release(res_d)

            self.assertEqual(pool.active_count, 0)
            p_check = pool.try_acquire_nowait(owner_key="E", priority=0)
            self.assertIsNotNone(p_check)
            assert p_check is not None
            pool.release(p_check)
            self.assertEqual(pool.active_count, 0)

        asyncio.run(_run())


class CrossRecipePoolRunnerTests(unittest.TestCase):
    def test_episode_level_backfill_while_tail_still_running(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool_backfill_") as td:
            tmp_path = Path(td)
            ws = tmp_path / "ws"
            (ws / "configs").mkdir(parents=True)
            (ws / "configs" / "runtime.local.yaml").write_text(
                f"work_dirs: {tmp_path / 'work_dirs'}\nlock_dir: {tmp_path / 'locks'}\nplanner_python: {sys.executable}\n",
                encoding="utf-8",
            )
            lock_dir = tmp_path / "locks"
            scratch_root = tmp_path / "scratch"

            run_a = tmp_path / "work_dirs" / "libero" / "run_a"
            run_b = tmp_path / "work_dirs" / "robocasa" / "run_b"
            _prepare_dynamic_run(run_a, name="libero_a", benchmark="libero", lock_dir=lock_dir, scratch_root=scratch_root, num_tasks=2, concurrency=2)
            _prepare_dynamic_run(run_b, name="robocasa_b", benchmark="robocasa", lock_dir=lock_dir, scratch_root=scratch_root, num_tasks=2, concurrency=2)

            pool_dir = tmp_path / "work_dirs" / "_pools" / "test_backfill"
            pool_dir.mkdir(parents=True)
            (pool_dir / POOL_MANIFEST_FILENAME).write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "pool_name": "test_backfill",
                        "workspace_root": str(ws),
                        "max_slots": 2,
                        "policy": "priority",
                        "base_port": 24000,
                        "port_scan_span": 64,
                        "members": [
                            {
                                "index": 0,
                                "priority": 0,
                                "label": "libero_a",
                                "owner_key": "00:libero_a",
                                "kind": "run_dir",
                                "source": str(run_a),
                                "benchmark": "libero",
                                "run_dir": str(run_a),
                                "concurrency_cap": 2,
                                "planned_jobs": 2,
                                "resume_mode": False,
                                "gpus_override": None,
                            },
                            {
                                "index": 1,
                                "priority": 1,
                                "label": "robocasa_b",
                                "owner_key": "01:robocasa_b",
                                "kind": "run_dir",
                                "source": str(run_b),
                                "benchmark": "robocasa",
                                "run_dir": str(run_b),
                                "concurrency_cap": 2,
                                "planned_jobs": 2,
                                "resume_mode": False,
                                "gpus_override": None,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            tracker: dict[str, Any] = {"active": set(), "active_by_label": {}, "peak_total": 0, "events": []}
            seen_port_pools: list[int] = []
            delays_a = {"libero-task-0_repeat00": 0.25, "libero-task-1_repeat00": 0.02}
            delays_b = {"robocasa-task-0_repeat00": 0.03, "robocasa-task-1_repeat00": 0.03}

            def _factory(
                rdir: Path,
                *,
                slot_pool: Any,
                slot_priority: int,
                slot_owner_key: str,
                port_pool: Any,
                **kwargs: Any,
            ) -> tuple[DynamicBatchRunner, Any]:
                seen_port_pools.append(id(port_pool))
                is_a = rdir.resolve() == run_a.resolve()
                store = AttemptStore(rdir, lock_dir=lock_dir, require_outcome_contract_v2=True)
                executor = _TrackingFakeExecutor(
                    label="A" if is_a else "B",
                    tracker=tracker,
                    delay_by_job=delays_a if is_a else delays_b,
                )
                runner = DynamicBatchRunner(
                    store=store,
                    executor=executor,
                    archiver=LocalRawArchiver(),
                    runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0, view_flush_interval_s=0.05),
                    verify_frozen_assets=False,
                    install_signal_handlers=False,
                    slot_pool=slot_pool,
                    slot_priority=slot_priority,
                    slot_owner_key=slot_owner_key,
                )
                return runner, (lambda: None)

            summary = run_prepared_pool(
                pool_dir,
                root=ws,
                lock_dir=lock_dir,
                heartbeat_interval_s=60.0,
                runner_factory=_factory,
            )

            self.assertTrue(summary["all_completed"])
            self.assertEqual(summary["state"], "completed")
            self.assertEqual(len(set(seen_port_pools)), 1)
            self.assertLessEqual(tracker["peak_total"], 2)

            b_started_with_a_tail = any(
                kind == "start" and lbl == "B" and "A:libero-task-0_repeat00" in active_set
                for kind, lbl, _jid, active_set in tracker["events"]
            )
            self.assertTrue(
                b_started_with_a_tail,
                f"Expected B to backfill while A's tail was active; events={tracker['events']}",
            )

            discovered = [p.resolve() for p in _discover_run_dirs(tmp_path / "work_dirs")]
            self.assertNotIn(pool_dir.resolve(), discovered)
            self.assertIn(run_a.resolve(), discovered)
            self.assertIn(run_b.resolve(), discovered)

            state_doc = json.loads((pool_dir / POOL_STATE_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(state_doc["state"], "completed")
            self.assertTrue(all(m["valid"] == 2 and m["success"] == 2 for m in state_doc["members"]))

    def test_fair_policy_and_dispatch_block_no_deadlock(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool_fair_block_") as td:
            tmp_path = Path(td)
            ws = tmp_path / "ws"
            (ws / "configs").mkdir(parents=True)
            (ws / "configs" / "runtime.local.yaml").write_text(
                f"work_dirs: {tmp_path / 'work_dirs'}\nlock_dir: {tmp_path / 'locks'}\nplanner_python: {sys.executable}\n",
                encoding="utf-8",
            )
            lock_dir = tmp_path / "locks"
            scratch_root = tmp_path / "scratch"

            run_a = tmp_path / "work_dirs" / "libero" / "run_fair_a"
            run_b = tmp_path / "work_dirs" / "robocasa" / "run_fair_b"
            _prepare_dynamic_run(
                run_a,
                name="broken_a",
                benchmark="libero",
                lock_dir=lock_dir,
                scratch_root=scratch_root,
                num_tasks=4,
                concurrency=4,
                max_consecutive_invalid=1,
            )
            _prepare_dynamic_run(
                run_b,
                name="healthy_b",
                benchmark="robocasa",
                lock_dir=lock_dir,
                scratch_root=scratch_root,
                num_tasks=4,
                concurrency=4,
            )

            pool_dir = tmp_path / "work_dirs" / "_pools" / "test_fair_block"
            pool_dir.mkdir(parents=True)
            (pool_dir / POOL_MANIFEST_FILENAME).write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "pool_name": "test_fair_block",
                        "workspace_root": str(ws),
                        "max_slots": 4,
                        "policy": "fair",
                        "base_port": 24100,
                        "port_scan_span": 64,
                        "members": [
                            {
                                "index": 0,
                                "priority": 0,
                                "label": "broken_a",
                                "owner_key": "00:broken_a",
                                "kind": "run_dir",
                                "source": str(run_a),
                                "benchmark": "libero",
                                "run_dir": str(run_a),
                                "concurrency_cap": 4,
                                "planned_jobs": 4,
                                "resume_mode": False,
                                "gpus_override": None,
                            },
                            {
                                "index": 1,
                                "priority": 1,
                                "label": "healthy_b",
                                "owner_key": "01:healthy_b",
                                "kind": "run_dir",
                                "source": str(run_b),
                                "benchmark": "robocasa",
                                "run_dir": str(run_b),
                                "concurrency_cap": 4,
                                "planned_jobs": 4,
                                "resume_mode": False,
                                "gpus_override": None,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            tracker: dict[str, Any] = {"active": set(), "active_by_label": {}, "peak_total": 0, "events": []}

            def _factory(
                rdir: Path,
                *,
                slot_pool: Any,
                slot_priority: int,
                slot_owner_key: str,
                **kwargs: Any,
            ) -> tuple[DynamicBatchRunner, Any]:
                is_a = rdir.resolve() == run_a.resolve()
                store = AttemptStore(rdir, lock_dir=lock_dir, require_outcome_contract_v2=True)
                executor = _TrackingFakeExecutor(
                    label="A" if is_a else "B",
                    tracker=tracker,
                    delay_by_job={f"libero-task-{i}_repeat00": 0.01 for i in range(4)}
                    if is_a
                    else {f"robocasa-task-{i}_repeat00": 0.02 for i in range(4)},
                    invalid_jobs={"libero-task-0_repeat00"} if is_a else set(),
                )
                runner = DynamicBatchRunner(
                    store=store,
                    executor=executor,
                    archiver=LocalRawArchiver(),
                    runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0, view_flush_interval_s=0.05),
                    verify_frozen_assets=False,
                    install_signal_handlers=False,
                    slot_pool=slot_pool,
                    slot_priority=slot_priority,
                    slot_owner_key=slot_owner_key,
                )
                return runner, (lambda: None)

            summary = run_prepared_pool(
                pool_dir,
                root=ws,
                lock_dir=lock_dir,
                heartbeat_interval_s=60.0,
                runner_factory=_factory,
            )

            self.assertLessEqual(tracker["peak_total"], 4)
            first_four = [lbl for kind, lbl, _, _ in tracker["events"] if kind == "start"][:4]
            self.assertEqual(first_four.count("A"), 2)
            self.assertEqual(first_four.count("B"), 2)
            by_label = {r["label"]: r for r in summary["runs"]}
            self.assertEqual(by_label["healthy_b"]["state"], "completed")
            self.assertEqual(by_label["healthy_b"]["valid"], 4)
            self.assertEqual(by_label["broken_a"]["state"], "blocked")
            self.assertFalse(summary["all_completed"])


class PoolCliTests(unittest.TestCase):
    def test_expand_pool_target_specs_supports_at_file(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool_specs_") as td:
            tmp_path = Path(td)
            qfile = tmp_path / "queue.txt"
            qfile.write_text("# comment\nrecipe_a.yaml\n\n  recipe_b.yaml  \n", encoding="utf-8")
            specs = expand_pool_target_specs([f"@{qfile}", "recipe_c.yaml"], root=tmp_path)
            self.assertEqual(specs, ["recipe_a.yaml", "recipe_b.yaml", "recipe_c.yaml"])

    def test_cli_pool_plan_dry_run_and_validation(self) -> None:
        libero_recipe = "configs/experiments/libero/deepseek_libero_managed_demo.yaml"
        robocasa_recipe = "configs/experiments/robocasa/deepseek_robocasa_atomic24_identity.yaml"
        if not (REPO_ROOT / robocasa_recipe).is_file():
            robocasa_recipe = libero_recipe

        with tempfile.TemporaryDirectory(prefix="pool_cli_plan_") as td:
            qfile = Path(td) / "targets.txt"
            qfile.write_text(f"{libero_recipe}\n{robocasa_recipe}\n", encoding="utf-8")

            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = cli_main(["pool", f"@{qfile}", "--max-slots", "12", "--policy", "fair", "--plan"])
            self.assertEqual(rc, 0)
            out = json.loads(out_buf.getvalue())
            self.assertEqual(out["max_slots"], 12)
            self.assertEqual(out["policy"], "fair")
            self.assertEqual(out["total_targets"], 2)
            self.assertEqual(len(out["targets"]), 2)
            self.assertEqual(out["targets"][0]["priority"], 0)
            self.assertEqual(out["targets"][1]["priority"], 1)

            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc_bad = cli_main(["pool", libero_recipe, "--plan", "--bg"])
            self.assertEqual(rc_bad, 2)
            self.assertIn("cannot be combined", err_buf.getvalue())

    def test_cli_pool_and_run_pool_dispatch_with_existing_runs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool_cli_run_") as td:
            tmp_path = Path(td)
            lock_dir = tmp_path / "locks"
            scratch_root = tmp_path / "scratch"
            run_a = tmp_path / "run_a"
            run_b = tmp_path / "run_b"
            _prepare_dynamic_run(run_a, name="run_a", benchmark="libero", lock_dir=lock_dir, scratch_root=scratch_root, num_tasks=2, concurrency=2)
            _prepare_dynamic_run(run_b, name="run_b", benchmark="robocasa", lock_dir=lock_dir, scratch_root=scratch_root, num_tasks=2, concurrency=2)

            captured: dict[str, Any] = {}

            def _fake_run_pool(pool_dir: Path, **kwargs: Any) -> dict[str, Any]:
                captured["pool_dir"] = Path(pool_dir)
                captured["kwargs"] = kwargs
                return {"pool_dir": str(pool_dir), "all_completed": True, "state": "completed", "runs": []}

            pool_dir = tmp_path / "my_pool"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = cli_main(
                    [
                        "pool",
                        str(run_a),
                        str(run_b),
                        "--max-slots",
                        "3",
                        "--policy",
                        "priority",
                        "--gpus",
                        "0",
                        "--pool-dir",
                        str(pool_dir),
                    ],
                    run_pool_fn=_fake_run_pool,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(captured["pool_dir"], pool_dir.resolve())
            manifest = json.loads((pool_dir / POOL_MANIFEST_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(manifest["max_slots"], 3)
            self.assertEqual([m["run_dir"] for m in manifest["members"]], [str(run_a.resolve()), str(run_b.resolve())])
            self.assertTrue(all(m["resume_mode"] is True for m in manifest["members"]))

            with contextlib.redirect_stdout(io.StringIO()):
                rc2 = cli_main(
                    ["run-pool", "--pool-dir", str(pool_dir), "--resume", "--max-slots", "6", "--policy", "fair"],
                    run_pool_fn=_fake_run_pool,
                )
            self.assertEqual(rc2, 0)
            self.assertTrue(captured["kwargs"]["resume_all"])
            self.assertEqual(captured["kwargs"]["max_slots_override"], 6)
            self.assertEqual(captured["kwargs"]["policy_override"], "fair")

            tmux_calls: list[dict[str, Any]] = []

            def _fake_tmux(pdir: Path, *, root: Path | None = None, extra_args: Any = None) -> dict[str, Any]:
                tmux_calls.append({"pdir": pdir, "extra_args": list(extra_args or [])})
                return {"tmux_session": "fake_sess", "pool_dir": str(pdir)}

            with (
                patch("exp_runner.cli.pool_cmds.launch_pool_in_tmux", side_effect=_fake_tmux),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc3 = cli_main(["run-pool", "--pool-dir", str(pool_dir), "--resume", "--bg"])
            self.assertEqual(rc3, 0)
            self.assertEqual(tmux_calls, [{"pdir": pool_dir.resolve(), "extra_args": ["--resume"]}])

    def test_resolve_pool_plan_rejects_non_dynamic_run_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool_legacy_") as td:
            legacy_dir = Path(td) / "legacy_run"
            legacy_dir.mkdir()
            (legacy_dir / "experiment.json").write_text(json.dumps({"schema_version": 2, "workers": []}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not a dynamic_worklist"):
                resolve_pool_plan(REPO_ROOT, [str(legacy_dir)], offline=True)

    def test_prepare_pool_rejects_recipe_only_overrides_on_run_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool_prep_") as td:
            tmp_path = Path(td)
            lock_dir = tmp_path / "locks"
            scratch_root = tmp_path / "scratch"
            run_a = tmp_path / "run_a"
            _prepare_dynamic_run(run_a, name="run_a", benchmark="libero", lock_dir=lock_dir, scratch_root=scratch_root, num_tasks=1, concurrency=1)
            with self.assertRaisesRegex(ValueError, "Cannot apply --model/--repeats/--tag"):
                resolve_pool_plan(REPO_ROOT, [str(run_a)], model_override="deepseek_official", offline=True)

            plan = resolve_pool_plan(REPO_ROOT, [str(run_a)], pool_dir=tmp_path / "pdir", offline=False)
            pdir = prepare_pool(plan)
            self.assertTrue((pdir / POOL_MANIFEST_FILENAME).is_file())
            self.assertTrue((pdir / POOL_STATE_FILENAME).is_file())


if __name__ == "__main__":
    unittest.main()
