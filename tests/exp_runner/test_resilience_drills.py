"""Phase E verification drills (E-1..E-7) and WS-4 observability regression tests."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from exp_runner.archive import (
    CompositeAttemptArchiver,
    TrajStoreAtifHandler,
    run_traj_store_compact,
)
from exp_runner.batch import BatchReader
from exp_runner.config import default_trajectory_store_config
from exp_runner.port_pool import PortLeasePool
from exp_runner.registry import render_run_report
from exp_runner.run_store import (
    ActiveOrphanProcessError,
    AttemptStore,
    HostIdentity,
    RunOwnershipError,
    write_json_durable,
)
from exp_runner.slot_runner import (
    ColdStartSubprocessExecutor,
    DynamicBatchRunner,
    DynamicRunnerConfig,
)
from exp_runner.worklist import WorklistConfig

from pi_rua.runtime.artifacts.atomic import write_text_atomic

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAJ_TOOLS_PY = REPO_ROOT / ".venvs" / "traj-tools" / "bin" / "python"


# Real child-process episode simulator used across E-1..E-7 drills (zero external API cost, real OS procs/ports/files).
_CHILD_EPISODE_SCRIPT = r"""
import gzip, json, os, sys, time
from pathlib import Path

mode = sys.argv[1]
runs_dir = Path(sys.argv[2])
task_id = sys.argv[3]
sleep_s = float(sys.argv[4])
fail_once_marker = Path(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None

if mode == "prestart_fail_once":
    if fail_once_marker is not None and not fail_once_marker.exists():
        fail_once_marker.parent.mkdir(parents=True, exist_ok=True)
        fail_once_marker.write_text("failed_once\n", encoding="utf-8")
        sess = runs_dir / f"robouse_prestart_{os.getpid()}"
        sess.mkdir(parents=True, exist_ok=True)
        (sess / "result.json").write_text(
            json.dumps({
                "outcome_contract_version": 2,
                "task": task_id,
                "seed": 0,
                "integration": "robouse",
                "accepted": False,
                "task_success": None,
                "failure_category": "service_transient",
                "retryable": True,
                "execution_uncertain": False,
                "error": "simulated transient pre-start error",
            }),
            encoding="utf-8",
        )
        sys.exit(75)

if mode == "hold_orphan":
    # Spawn a detached background sleeper in the same session to test SIGKILL orphan detection
    runs_dir.mkdir(parents=True, exist_ok=True)
    sess = runs_dir / f"robouse_e6_{os.getpid()}"
    sess.mkdir(parents=True, exist_ok=True)
    (sess / "trajectory.jsonl").write_text('{"event":"session_start"}\n', encoding="utf-8")
    time.sleep(sleep_s)
    sys.exit(0)

time.sleep(sleep_s)
sess = runs_dir / f"robouse_drill_{task_id}_{os.getpid()}"
wire = sess / "codex_responses" / "exchange_0000"
wire.mkdir(parents=True, exist_ok=True)
tools = [{"type": "function", "name": "move", "parameters": {"type": "object", "properties": {}}}]
req_in = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": f"Task {task_id}"}]}]
resp_out = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]}]
sse = (
    "event: response.completed\n"
    + "data: "
    + json.dumps({
        "type": "response.completed",
        "response": {
            "id": f"resp_{os.getpid()}",
            "status": "completed",
            "output": resp_out,
            "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        },
    })
    + "\n\n"
).encode("utf-8")
with gzip.open(wire / "request.training.json.gz", "wb") as f:
    f.write(json.dumps({"model": "deepseek-flash", "instructions": "Sys", "tools": tools, "input": req_in}).encode("utf-8"))
with gzip.open(wire / "response.training.body.gz", "wb") as f:
    f.write(sse)
(wire / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}), encoding="utf-8")
(sess / "model_metrics.jsonl").write_text(
    json.dumps({
        "exchange": "exchange_0000", "attempt": 1, "status": 200,
        "input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
        "cached_tokens": 80, "reasoning_tokens": 10,
    }) + "\n",
    encoding="utf-8",
)
(sess / "result.json").write_text(
    json.dumps({
        "outcome_contract_version": 2,
        "task": task_id,
        "seed": 0,
        "integration": "robouse",
        "accepted": True,
        "task_success": True,
        "reward": 1.0,
        "failure_category": None,
        "stop_reason": "finished",
        "native_steps": 15,
        "retryable": False,
        "execution_uncertain": False,
    }),
    encoding="utf-8",
)
(sess / "effective_harness.json").write_text(
    json.dumps({"schema_version": 2, "resolved_harness_sha256": "phase_e_sha256"}),
    encoding="utf-8",
)
sys.exit(0)
"""


def _prepare_drill_run(
    tmp_root: Path,
    *,
    name: str,
    units: list[dict],
    repeats: int,
    concurrency: int,
    base_port: int,
    max_retries_per_job: int = 2,
    retry_backoff_s: tuple[float, ...] = (0.05,),
    enable_traj_store: bool = False,
    required_outputs: tuple[str, ...] = ("raw",),
) -> tuple[AttemptStore, dict, dict | None]:
    run_dir = tmp_root / name
    scratch_root = tmp_root / f"scratch_{name}"
    lock_dir = tmp_root / f"locks_{name}"
    scratch_root.mkdir(parents=True, exist_ok=True)
    lock_dir.mkdir(parents=True, exist_ok=True)

    traj_cfg = None
    if enable_traj_store:
        traj_cfg = default_trajectory_store_config()
        traj_cfg.update(
            {
                "enabled": True,
                "outputs": ["raw", "atif"],
                "required_outputs": list(required_outputs),
                "video": False,
                "compact_on_finish": True,
                "lock_timeout_s": 10.0,
            }
        )
    wl_cfg = WorklistConfig(
        scheduler="dynamic_worklist",
        concurrency=concurrency,
        max_retries_per_job=max_retries_per_job,
        retry_backoff_s=retry_backoff_s,
        required_archive_outputs=required_outputs,
    )
    store, manifest, _ = AttemptStore.prepare_dynamic_run(
        run_dir=run_dir,
        exp_name=name,
        description=f"Phase E drill: {name}",
        tags=["phase_e_drill"],
        runtime_cfg={"scratch_root": str(scratch_root), "lock_dir": str(lock_dir), "base_port": base_port},
        benchmark_cfg={"name": "libero", "integration": "robouse"},
        taskset_cfg={"name": "phase_e", "mode": "fixed"},
        protocol_cfg={"name": "direct_rgb_compact_v2", "schema_version": 2},
        model_cfg={"model": "deepseek-flash", "provider_profile": "passthrough.responses"},
        units=units,
        repeats=repeats,
        gpus=[0],
        base_port=base_port,
        requested_concurrency=concurrency,
        worklist_config=wl_cfg,
        evidence={},
        harness_sha256="phase_e_sha256",
        host_identity=HostIdentity.current(),
        allow_automatic_retry_override=True,
        allow_unadapted_harness=True,
        lock_dir=lock_dir,
        trajectory_store=traj_cfg,
    )
    return store, manifest, traj_cfg


class TestWs4ObservabilityFixes(unittest.TestCase):
    def test_registry_atomic_text_writes_survive_concurrent_threads(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ws4_atomic_") as td:
            target = Path(td) / "EXPERIMENTS.md"
            errors: list[Exception] = []

            def _writer(idx: int) -> None:
                try:
                    for i in range(40):
                        write_text_atomic(target, f"writer={idx} iter={i}\n", fsync=True)
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_writer, args=(t,)) for t in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            self.assertTrue(target.is_file())
            self.assertEqual(list(Path(td).glob("*.tmp.*")), [])

    def test_batch_reader_computes_live_wall_s_while_running(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ws4_walls_") as td:
            tmp_root = Path(td)
            units = [{"id": "libero-goal-7", "unit_key": "libero-goal-7", "task": "libero-goal-7", "suite": "libero_goal", "seed": 0, "max_steps": 300}]
            store, _, _ = _prepare_drill_run(tmp_root, name="live_wall", units=units, repeats=1, concurrency=1, base_port=24100)
            from exp_runner.slot_runner.cleanup import process_identity

            att_dir = store.run_dir / "episodes" / "libero-goal-7_repeat00" / "attempt_001"
            att_dir.mkdir(parents=True, exist_ok=True)
            started_ts = time.time() - 12.5
            write_json_durable(
                att_dir / "status.json",
                {
                    "state": "running",
                    "started_at": started_ts,
                    "heartbeat": time.time(),
                },
            )
            rc_path = store.run_dir / "run_control.json"
            rc_doc = json.loads(rc_path.read_text())
            rc_doc["run_generation"] = 1
            write_json_durable(rc_path, rc_doc)
            write_json_durable(
                store.run_dir / "orchestrator.json",
                {
                    "run_id": rc_doc["run_id"],
                    "run_generation": 1,
                    "pid": os.getpid(),
                    "process_identity": process_identity(os.getpid()),
                },
            )
            li_path = store.run_dir / "live_index.json"
            li_doc = json.loads(li_path.read_text())
            li_doc["run_generation"] = 1
            write_json_durable(li_path, li_doc)
            ws_path = store.run_dir / "worklist_state.json"
            ws_doc = json.loads(ws_path.read_text())
            ws_doc["run_generation"] = 1
            ws_doc["run_state"] = "running"
            write_json_durable(ws_path, ws_doc)

            live = BatchReader(store.run_dir).refresh()
            self.assertEqual(live["state"], "running")
            self.assertIsNotNone(live["timing"]["wall_s"])
            self.assertGreaterEqual(live["timing"]["wall_s"], 10.0)


class TestPhaseEDrillsE1ToE7(unittest.TestCase):
    def _unit(self, task_id: str, suite: str = "libero_goal", max_steps: int = 300) -> dict:
        return {"id": task_id, "unit_key": task_id, "task": task_id, "suite": suite, "seed": 0, "max_steps": max_steps}

    def test_e1_1x4_true_concurrency_speedup_and_e2_mixed_short_long_claiming(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase_e_e1_e2_") as td:
            tmp_root = Path(td)
            # E-1: 1 task x 4 repeats with concurrency=4 (each ~0.6s -> dynamic ~0.8s vs legacy serial ~2.4s)
            store_e1, _, _ = _prepare_drill_run(
                tmp_root,
                name="drill_e1_1x4",
                units=[self._unit("libero-goal-7")],
                repeats=4,
                concurrency=4,
                base_port=24200,
            )
            exec_e1 = ColdStartSubprocessExecutor(
                port_pool=PortLeasePool(base_port=24200, scan_span=64),
                poll_interval_s=0.05,
            )
            runner_e1 = DynamicBatchRunner(
                store=store_e1,
                executor=exec_e1,
                runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0),
                command_builder=lambda u, gpu, port, runs_dir: [
                    sys.executable, "-c", _CHILD_EPISODE_SCRIPT, "normal", str(runs_dir), u["id"], "0.6"
                ],
                verify_frozen_assets=False,
            )
            t0 = time.monotonic()
            snap_e1 = asyncio.run(runner_e1.run())
            wall_e1 = time.monotonic() - t0
            self.assertEqual(snap_e1["run_state"], "completed")
            self.assertEqual(snap_e1["counts"]["success_jobs"], 4)
            # Serial 4 x 0.6s = 2.4s; 4-way parallel must finish well under 2.0s
            self.assertLess(wall_e1, 2.0)

            # E-2: Asymmetric mix — 1 long (1.0s) + 3 short (0.15s) tasks with concurrency=2.
            # Slow slot runs the single long task while the fast slot dynamically claims all 3 short tasks (3:1 split).
            durations = {"libero-10-3": "1.0", "libero-goal-7": "0.15", "libero-object-2": "0.15", "libero-goal-0": "0.15"}
            store_e2, _, _ = _prepare_drill_run(
                tmp_root,
                name="drill_e2_mixed",
                units=[
                    self._unit("libero-10-3", "libero_10", 520),
                    self._unit("libero-goal-7", "libero_goal", 300),
                    self._unit("libero-object-2", "libero_object", 280),
                    self._unit("libero-goal-0", "libero_goal", 260),
                ],
                repeats=1,
                concurrency=2,
                base_port=24300,
            )
            exec_e2 = ColdStartSubprocessExecutor(
                port_pool=PortLeasePool(base_port=24300, scan_span=64),
                poll_interval_s=0.05,
            )
            runner_e2 = DynamicBatchRunner(
                store=store_e2,
                executor=exec_e2,
                runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0),
                command_builder=lambda u, gpu, port, runs_dir: [
                    sys.executable, "-c", _CHILD_EPISODE_SCRIPT, "normal", str(runs_dir), u["id"], durations[u["id"]]
                ],
                verify_frozen_assets=False,
            )
            t0_e2 = time.monotonic()
            snap_e2 = asyncio.run(runner_e2.run())
            wall_e2 = time.monotonic() - t0_e2
            self.assertEqual(snap_e2["run_state"], "completed")
            self.assertEqual(snap_e2["counts"]["success_jobs"], 4)
            self.assertLess(wall_e2, 1.8)
            slot_counts: dict[str, int] = {}
            for job_doc in snap_e2["jobs"].values():
                attempts_obj = job_doc.get("attempts") or []
                att_iter = attempts_obj.values() if isinstance(attempts_obj, dict) else attempts_obj
                for att_doc in att_iter:
                    sid = att_doc.get("slot_id") if isinstance(att_doc, dict) else None
                    if sid:
                        slot_counts[sid] = slot_counts.get(sid, 0) + 1
            self.assertEqual(sorted(slot_counts.values()), [1, 3], msg=f"Expected 3:1 dynamic claiming, got {slot_counts}")

    def test_e3_prestart_retry_e4_archive_compensation_and_e5_dual_resume_lock(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase_e_e3_e5_") as td:
            tmp_root = Path(td)
            # E-3: Verifiable pre-start exit 75 auto-retries once and succeeds
            marker = tmp_root / "fail_once.marker"
            store_e3, _, _ = _prepare_drill_run(
                tmp_root,
                name="drill_e3_retry",
                units=[self._unit("libero-goal-7")],
                repeats=1,
                concurrency=1,
                base_port=24400,
                max_retries_per_job=1,
                retry_backoff_s=(0.05,),
            )
            exec_e3 = ColdStartSubprocessExecutor(
                port_pool=PortLeasePool(base_port=24400, scan_span=64),
                poll_interval_s=0.05,
            )
            runner_e3 = DynamicBatchRunner(
                store=store_e3,
                executor=exec_e3,
                runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0),
                command_builder=lambda u, gpu, port, runs_dir: [
                    sys.executable, "-c", _CHILD_EPISODE_SCRIPT, "prestart_fail_once", str(runs_dir), u["id"], "0.1", str(marker)
                ],
                verify_frozen_assets=False,
            )
            snap_e3 = asyncio.run(runner_e3.run())
            self.assertEqual(snap_e3["run_state"], "completed")
            self.assertEqual(snap_e3["counts"]["success_jobs"], 1)
            self.assertEqual(snap_e3["counts"]["invalid_attempts"], 1)
            self.assertEqual(snap_e3["jobs"]["libero-goal-7_repeat00"]["selected_attempt_id"], "attempt_002")

            # E-4: Valid outcome followed by archive failure preserves outcome & scratch,
            # then archive_only resume compensates with zero re-execution!
            from exp_runner.archive import ArchiveReceipt, LocalRawArchiver, OutputArchiveReceipt

            class _FailOnceArchiver(LocalRawArchiver):
                def __init__(self) -> None:
                    super().__init__(max_workers=2)
                    self.fail_next = True

                async def archive(self, attempt, required_outputs=("raw",)):
                    if self.fail_next:
                        self.fail_next = False
                        return ArchiveReceipt(
                            job_id=attempt.job_id,
                            attempt_id=attempt.attempt_id,
                            slot_id=attempt.slot_id,
                            outputs={
                                "raw": OutputArchiveReceipt(
                                    output_type="raw",
                                    state="failed",
                                    error="simulated_edquot_archive_failure",
                                )
                            },
                        )
                    return await super().archive(attempt, required_outputs)

            store_e4, _, _ = _prepare_drill_run(
                tmp_root,
                name="drill_e4_archive_comp",
                units=[self._unit("libero-goal-7")],
                repeats=1,
                concurrency=1,
                base_port=24450,
            )
            exec_e4 = ColdStartSubprocessExecutor(
                port_pool=PortLeasePool(base_port=24450, scan_span=32),
                poll_interval_s=0.05,
            )
            arch_e4 = _FailOnceArchiver()
            cmd_calls: list[int] = []

            def _e4_cmd(u, gpu, port, runs_dir):
                cmd_calls.append(1)
                return [sys.executable, "-c", _CHILD_EPISODE_SCRIPT, "normal", str(runs_dir), u["id"], "0.1"]

            try:
                runner_e4_1 = DynamicBatchRunner(
                    store=store_e4,
                    executor=exec_e4,
                    archiver=arch_e4,
                    runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0),
                    command_builder=_e4_cmd,
                    verify_frozen_assets=False,
                )
                snap_e4_1 = asyncio.run(runner_e4_1.run())
                self.assertEqual(len(cmd_calls), 1)
                self.assertEqual(snap_e4_1["counts"]["success_jobs"], 1)
                self.assertEqual(snap_e4_1["counts"]["archive_pending"], 1)

                runner_e4_2 = DynamicBatchRunner(
                    store=store_e4,
                    executor=exec_e4,
                    archiver=arch_e4,
                    runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0),
                    command_builder=_e4_cmd,
                    verify_frozen_assets=False,
                )
                snap_e4_2 = asyncio.run(runner_e4_2.run(resume_mode=True, archive_only=True))
                self.assertEqual(len(cmd_calls), 1)  # Zero re-execution!
                self.assertEqual(snap_e4_2["counts"]["success_jobs"], 1)
                self.assertEqual(snap_e4_2["counts"]["archive_pending"], 0)
            finally:
                arch_e4.close()

            # E-5: Dual owner lock rejects second concurrent resume while owner is held
            owner1 = store_e3.acquire_owner(verify_frozen_assets=False)
            try:
                with self.assertRaises(RunOwnershipError):
                    store_e3.acquire_owner(verify_frozen_assets=False)
            finally:
                owner1.release()

    def test_e6_sigkill_orphan_detection_and_needs_review_recovery(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase_e_e6_") as td:
            tmp_root = Path(td)
            store_e6, _, _ = _prepare_drill_run(
                tmp_root,
                name="drill_e6_sigkill",
                units=[self._unit("libero-goal-7")],
                repeats=1,
                concurrency=1,
                base_port=24500,
            )
            # Launch coordinator in a real child process and SIGKILL it mid-episode
            coord_code = (
                "import asyncio, sys\n"
                "from pathlib import Path\n"
                "from exp_runner.port_pool import PortLeasePool\n"
                "from exp_runner.run_store import AttemptStore\n"
                "from exp_runner.slot_runner import ColdStartSubprocessExecutor, DynamicBatchRunner, DynamicRunnerConfig\n"
                f"script = {repr(_CHILD_EPISODE_SCRIPT)}\n"
                "store = AttemptStore(Path(sys.argv[1]), lock_dir=Path(sys.argv[2]))\n"
                "ex = ColdStartSubprocessExecutor(port_pool=PortLeasePool(base_port=24500, scan_span=32), poll_interval_s=0.05)\n"
                "r = DynamicBatchRunner(store=store, executor=ex, runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0), "
                "command_builder=lambda u,g,p,rd: [sys.executable, '-c', script, 'hold_orphan', str(rd), u['id'], '30.0'], "
                "verify_frozen_assets=False)\n"
                "asyncio.run(r.run())\n"
            )
            coord_proc = subprocess.Popen(
                [sys.executable, "-c", coord_code, str(store_e6.run_dir), str(tmp_root / "locks_drill_e6_sigkill")],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            status_path = store_e6.run_dir / "episodes" / "libero-goal-7_repeat00" / "attempt_001" / "status.json"
            orphan_pid: int | None = None
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if status_path.is_file():
                    try:
                        st = json.loads(status_path.read_text())
                        if st.get("pid") and st.get("state") == "running":
                            orphan_pid = int(st["pid"])
                            break
                    except ValueError:
                        pass
                time.sleep(0.1)
            self.assertIsNotNone(orphan_pid, "Child attempt never registered running PID")

            # SIGKILL coordinator -> leaves live orphan episode child!
            os.kill(coord_proc.pid, signal.SIGKILL)
            coord_proc.wait(timeout=5)
            if coord_proc.stdout is not None:
                coord_proc.stdout.close()
            if coord_proc.stderr is not None:
                coord_proc.stderr.close()
            try:
                # Resume MUST refuse with ActiveOrphanProcessError while orphan is alive
                owner = store_e6.acquire_owner(verify_frozen_assets=False)
                try:
                    with self.assertRaises(ActiveOrphanProcessError):
                        store_e6.recover(owner, now_mono=time.monotonic(), now_wall_utc=time.time(), verify_frozen_assets=False)
                finally:
                    owner.release()
            finally:
                if orphan_pid is not None:
                    try:
                        os.kill(orphan_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                # Wait briefly for orphan exit
                for _ in range(20):
                    try:
                        os.kill(orphan_pid, 0)
                        time.sleep(0.05)
                    except ProcessLookupError:
                        break

            # After orphan is gone, resume enters NEEDS_REVIEW (never silently replays uncertain execution)
            exec_res = ColdStartSubprocessExecutor(
                port_pool=PortLeasePool(base_port=24540, scan_span=32),
                poll_interval_s=0.05,
            )
            runner_res = DynamicBatchRunner(
                store=store_e6,
                executor=exec_res,
                runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0),
                command_builder=lambda *a: ["true"],
                verify_frozen_assets=False,
            )
            snap_res = asyncio.run(runner_res.run(resume_mode=True))
            self.assertEqual(snap_res["counts"]["needs_review_jobs"], 1)
            self.assertEqual(snap_res["jobs"]["libero-goal-7_repeat00"]["state"], "NEEDS_REVIEW")

    @unittest.skipUnless(TRAJ_TOOLS_PY.is_file(), "traj-tools venv not installed")
    def test_e7_m1b_m2a_online_joint_smoke_with_verify_report_and_trace_viewer(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phase_e_e7_") as td:
            tmp_root = Path(td)
            store_e7, manifest_e7, traj_cfg = _prepare_drill_run(
                tmp_root,
                name="drill_e7_m1b_m2a",
                units=[self._unit("libero-goal-7")],
                repeats=2,
                concurrency=2,
                base_port=24600,
                enable_traj_store=True,
                required_outputs=("raw", "atif"),
            )
            assert traj_cfg is not None
            atif_handler = TrajStoreAtifHandler(
                traj_tools_python=TRAJ_TOOLS_PY,
                store_root=store_e7.run_dir,
                manifest=manifest_e7,
                traj_store_cfg=traj_cfg,
            )
            archiver = CompositeAttemptArchiver(extra_handlers={"atif": atif_handler}, max_workers=2)
            exec_e7 = ColdStartSubprocessExecutor(
                port_pool=PortLeasePool(base_port=24600, scan_span=64),
                poll_interval_s=0.05,
            )
            compact_log: list[tuple[bool, str]] = []
            runner_e7 = DynamicBatchRunner(
                store=store_e7,
                executor=exec_e7,
                archiver=archiver,
                runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0),
                command_builder=lambda u, gpu, port, runs_dir: [
                    sys.executable, "-c", _CHILD_EPISODE_SCRIPT, "normal", str(runs_dir), u["id"], "0.2"
                ],
                on_finish=lambda rdir: compact_log.append(
                    run_traj_store_compact(traj_tools_python=TRAJ_TOOLS_PY, store_root=rdir, traj_store_cfg=traj_cfg)
                ),
                verify_frozen_assets=False,
            )
            try:
                snap = asyncio.run(runner_e7.run())
            finally:
                archiver.close()

            self.assertEqual(snap["run_state"], "completed")
            self.assertEqual(snap["counts"]["success_jobs"], 2)
            self.assertTrue(compact_log and compact_log[0][0], msg=str(compact_log))

            # Render summary.json & RESULTS.md so --source-run ledger reconciliation runs against summary.json too
            summary = render_run_report(store_e7.run_dir, root=REPO_ROOT)
            self.assertEqual(summary["success"], 2)
            self.assertEqual(summary["valid"], 2)

            # 1. Verify via `./exp traj verify <run_dir> --source-run <run_dir>`
            ver = subprocess.run(
                [str(REPO_ROOT / "exp"), "traj", "verify", str(store_e7.run_dir), "--source-run", str(store_e7.run_dir)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(ver.returncode, 0, msg=ver.stdout + ver.stderr)
            self.assertTrue(json.loads(ver.stdout)["ok"])

            # 2. Verify Python Trace Viewer reads the dual-archived dynamic_worklist run cleanly
            for extra_path in (str(REPO_ROOT / "tools" / "viewer"), str(REPO_ROOT / "tools" / "traj_store")):
                if extra_path not in sys.path:
                    sys.path.insert(0, extra_path)
            from viewer.trace_data import build_workdir_study, is_work_dir

            self.assertTrue(is_work_dir(store_e7.run_dir))
            study, _ = build_workdir_study(store_e7.run_dir, "e7")
            self.assertTrue(study["complete"])
            self.assertEqual(len(study["episodes"]), 2)


if __name__ == "__main__":
    unittest.main()
