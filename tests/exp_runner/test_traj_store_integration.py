"""Integration tests for M1b (traj_store) x M2a (dynamic_worklist) in exp_runner (P0 WS-3)."""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from exp_runner.archive import (
    CompositeAttemptArchiver,
    FinishedAttempt,
    TrajStoreAtifHandler,
    run_traj_store_compact,
)
from exp_runner.config import (
    default_trajectory_store_config,
    parse_trajectory_store_config,
    resolve_traj_tools_python,
)
from exp_runner.run_store import AttemptStore, HostIdentity, ManifestIntegrityError, write_json_durable
from exp_runner.slot_runner import (
    AttemptContext,
    CleanupResult,
    DynamicBatchRunner,
    DynamicRunnerConfig,
    RawOutcome,
    SlotHandle,
    SlotSpec,
)
from exp_runner.worklist import WorklistConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAJ_TOOLS_PY = REPO_ROOT / ".venvs" / "traj-tools" / "bin" / "python"


def _write_gz(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as fh:
        fh.write(data)


def _create_minimal_codex_session(session_dir: Path) -> Path:
    """Create a valid minimal Codex Responses v2 session for end-to-end traj_store packing."""
    wire = session_dir / "codex_responses" / "exchange_0000"
    tools = [{"type": "function", "name": "move", "parameters": {"type": "object", "properties": {}}}]
    req_in = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Move to target"}]}]
    resp_out = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]}]
    sse = (
        "event: response.completed\n"
        + "data: "
        + json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_ws3_0",
                    "status": "completed",
                    "output": resp_out,
                    "usage": {"input_tokens": 120, "output_tokens": 25, "total_tokens": 145},
                },
            }
        )
        + "\n\n"
    ).encode("utf-8")
    _write_gz(
        wire / "request.training.json.gz",
        json.dumps({"model": "deepseek-flash", "instructions": "Sys", "tools": tools, "input": req_in}).encode("utf-8"),
    )
    _write_gz(wire / "response.training.body.gz", sse)
    (wire / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}), encoding="utf-8")

    (session_dir / "model_metrics.jsonl").write_text(
        json.dumps(
            {
                "exchange": "exchange_0000",
                "attempt": 1,
                "status": 200,
                "input_tokens": 120,
                "output_tokens": 25,
                "total_tokens": 145,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (session_dir / "result.json").write_text(
        json.dumps(
            {
                "outcome_contract_version": 2,
                "task": "libero-goal-7",
                "seed": 0,
                "integration": "robouse",
                "accepted": True,
                "task_success": True,
                "reward": 1.0,
                "failure_category": None,
                "stop_reason": "finished",
                "native_steps": 12,
                "retryable": False,
                "execution_uncertain": False,
            }
        ),
        encoding="utf-8",
    )
    (session_dir / "effective_harness.json").write_text(
        json.dumps({"schema_version": 2, "resolved_harness_sha256": "deadbeef1234"}),
        encoding="utf-8",
    )
    return session_dir


class _FakeSuccessExecutor:
    """Fake SlotExecutor that writes a real minimal Codex session into attempt.scratch_dir."""

    def __init__(self) -> None:
        self.run_count = 0

    async def open_slot(self, spec: SlotSpec) -> SlotHandle:
        return SlotHandle(
            slot_id=spec.slot_id,
            slot_index=spec.slot_index,
            gpu=spec.gpu,
            log_path=spec.log_path,
        )

    async def run_attempt(self, slot: SlotHandle, attempt: AttemptContext, on_event=None) -> RawOutcome:
        self.run_count += 1
        sess_dir = attempt.scratch_dir / "runs" / f"robouse_ws3_{attempt.job_id}_{attempt.attempt_id}"
        _create_minimal_codex_session(sess_dir)
        return RawOutcome(
            exit_code=0,
            elapsed_s=1.25,
            spawn_succeeded=True,
            pid_registered=True,
            cleanup_confirmed=True,
            executor_verified=True,
        )

    async def cancel_attempt(self, slot: SlotHandle, *, reason: str, escalate: bool = False) -> CleanupResult:
        return CleanupResult(confirmed=True, detail="noop")

    async def close_slot(self, slot: SlotHandle) -> CleanupResult:
        return CleanupResult(confirmed=True, detail="noop")


class TestTrajStoreConfigValidation(unittest.TestCase):
    def test_defaults_and_valid_custom_config(self) -> None:
        cfg = parse_trajectory_store_config(None)
        self.assertFalse(cfg["enabled"])
        self.assertEqual(cfg["outputs"], ["raw", "atif"])
        self.assertEqual(cfg["required_outputs"], ["raw"])
        self.assertEqual(cfg["atif"]["parquet"]["row_group_rows"], 1)

        custom = parse_trajectory_store_config(
            {
                "enabled": True,
                "outputs": ["raw", "atif"],
                "required_outputs": ["raw", "atif"],
                "atif": {"container": "parquet", "parquet": {"shard_size": 50, "row_group_rows": 1, "max_row_group_mb": 32}},
                "video": False,
                "compact_on_finish": True,
                "pack_timeout_s": 120,
                "lock_timeout_s": 15,
            }
        )
        self.assertTrue(custom["enabled"])
        self.assertEqual(custom["required_outputs"], ["raw", "atif"])
        self.assertEqual(custom["atif"]["parquet"]["shard_size"], 50)
        self.assertFalse(custom["video"])

    def test_rejects_unknown_keys_invalid_subset_and_allows_online_atif_only(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            parse_trajectory_store_config({"enabled": True, "bogus": 1})

        with self.assertRaisesRegex(ValueError, "subset"):
            parse_trajectory_store_config({"enabled": True, "outputs": ["raw"], "required_outputs": ["raw", "atif"]})

        # T7 unlocked online ATIF-only once traj_store.reader + Python Trace Viewer were in place
        atif_only = parse_trajectory_store_config({"enabled": True, "outputs": ["atif"]})
        self.assertEqual(atif_only["outputs"], ["atif"])
        self.assertEqual(atif_only["required_outputs"], ["atif"])

        atif_req = parse_trajectory_store_config(
            {"enabled": True, "outputs": ["raw", "atif"], "required_outputs": ["atif"]}
        )
        self.assertEqual(atif_req["outputs"], ["raw", "atif"])
        self.assertEqual(atif_req["required_outputs"], ["atif"])

        with self.assertRaisesRegex(ValueError, "duplicates"):
            parse_trajectory_store_config({"enabled": True, "outputs": ["raw", "raw"]})

    def test_resolve_traj_tools_python(self) -> None:
        p_default = resolve_traj_tools_python(REPO_ROOT, {})
        self.assertEqual(p_default, REPO_ROOT / ".venvs/traj-tools/bin/python")
        p_abs = resolve_traj_tools_python(REPO_ROOT, {"traj_tools_python": "/opt/custom/bin/python"})
        self.assertEqual(p_abs, Path("/opt/custom/bin/python"))


class TestExpTrajCliWrapper(unittest.TestCase):
    def test_exp_traj_help_dispatches_to_traj_store(self) -> None:
        if not TRAJ_TOOLS_PY.is_file():
            self.skipTest("traj-tools venv not installed")
        res = subprocess.run(
            [str(REPO_ROOT / "exp"), "traj", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("pack-episode", res.stdout)
        self.assertIn("pack-run", res.stdout)
        self.assertIn("compact", res.stdout)
        self.assertIn("verify", res.stdout)


@unittest.skipUnless(TRAJ_TOOLS_PY.is_file(), "traj-tools venv not installed")
class TestM1bM2aOnlineIntegration(unittest.TestCase):
    def _prepare_dynamic_run(
        self,
        tmp_root: Path,
        *,
        required_outputs: tuple[str, ...] = ("raw", "atif"),
        lock_timeout_s: float = 10.0,
    ) -> tuple[AttemptStore, dict, dict]:
        run_dir = tmp_root / "run_ws3"
        scratch_root = tmp_root / "scratch"
        lock_dir = tmp_root / "locks"
        scratch_root.mkdir(parents=True)
        lock_dir.mkdir(parents=True)

        traj_cfg = default_trajectory_store_config()
        traj_cfg.update(
            {
                "enabled": True,
                "outputs": ["raw", "atif"],
                "required_outputs": list(required_outputs),
                "video": False,
                "compact_on_finish": True,
                "lock_timeout_s": lock_timeout_s,
            }
        )
        worklist_cfg = WorklistConfig(
            scheduler="dynamic_worklist",
            concurrency=1,
            required_archive_outputs=required_outputs,
        )
        store, manifest, _ = AttemptStore.prepare_dynamic_run(
            run_dir=run_dir,
            exp_name="ws3_smoke",
            description="WS-3 integration test",
            tags=["smoke"],
            runtime_cfg={"scratch_root": str(scratch_root), "lock_dir": str(lock_dir)},
            benchmark_cfg={"name": "libero", "integration": "robouse"},
            taskset_cfg={"name": "demo_goal7", "mode": "fixed"},
            protocol_cfg={"name": "direct_rgb_compact_v2", "schema_version": 2},
            model_cfg={"model": "deepseek-flash", "provider_profile": "passthrough.responses"},
            units=[
                {
                    "id": "libero-goal-7",
                    "unit_key": "libero-goal-7",
                    "raw_task_id": "libero-goal-7",
                    "task": "libero-goal-7",
                    "suite": "libero_goal",
                    "seed": 0,
                    "max_steps": 300,
                    "task_sha256": "abc123",
                }
            ],
            repeats=1,
            gpus=[0],
            base_port=19850,
            requested_concurrency=1,
            worklist_config=worklist_cfg,
            evidence={},
            harness_sha256="deadbeef1234",
            host_identity=HostIdentity.current(),
            allow_automatic_retry_override=True,
            allow_unadapted_harness=True,
            lock_dir=lock_dir,
            trajectory_store=traj_cfg,
        )
        return store, manifest, traj_cfg

    def test_online_dual_archive_compact_and_verify(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ws3_e2e_") as td:
            tmp_root = Path(td)
            store, manifest, traj_cfg = self._prepare_dynamic_run(tmp_root, required_outputs=("raw", "atif"))
            executor = _FakeSuccessExecutor()
            atif_handler = TrajStoreAtifHandler(
                traj_tools_python=TRAJ_TOOLS_PY,
                store_root=store.run_dir,
                manifest=manifest,
                traj_store_cfg=traj_cfg,
            )
            archiver = CompositeAttemptArchiver(
                extra_handlers={"atif": atif_handler},
                max_workers=2,
            )
            self.assertTrue(archiver._owns_raw)
            compact_results: list[tuple[bool, str]] = []

            def _on_finish(rdir: Path) -> None:
                compact_results.append(
                    run_traj_store_compact(
                        traj_tools_python=TRAJ_TOOLS_PY,
                        store_root=rdir,
                        traj_store_cfg=traj_cfg,
                    )
                )

            runner = DynamicBatchRunner(
                store=store,
                executor=executor,
                archiver=archiver,
                runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0),
                command_builder=lambda *a: ["true"],
                on_finish=_on_finish,
                verify_frozen_assets=False,
            )
            try:
                snap = asyncio.run(runner.run())
            finally:
                archiver.close()

            self.assertEqual(snap["run_state"], "completed")
            self.assertEqual(executor.run_count, 1)
            self.assertEqual(len(compact_results), 1)
            self.assertTrue(compact_results[0][0], msg=compact_results[0][1])

            # archive_commit.json must record both raw and atif committed
            commit_doc = json.loads(
                (store.run_dir / "episodes" / "libero-goal-7_repeat00" / "attempt_001" / "archive_commit.json").read_text()
            )
            self.assertTrue(commit_doc["all_required_committed"])
            self.assertEqual(commit_doc["outputs"]["raw"]["state"], "committed")
            self.assertEqual(commit_doc["outputs"]["atif"]["state"], "committed")

            # Compacted shard + offline & source-reconciled verify via traj_store CLI
            self.assertTrue(list((store.run_dir / "data" / "shards").glob("shard_*.parquet")))
            ver = subprocess.run(
                [str(TRAJ_TOOLS_PY), "-m", "traj_store", "verify", str(store.run_dir), "--source-run", str(store.run_dir)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(ver.returncode, 0, msg=ver.stdout + ver.stderr)
            ver_json = json.loads(ver.stdout)
            self.assertTrue(ver_json["ok"])

            # Verify rich scalar columns propagated via --meta-json
            q = subprocess.run(
                [
                    str(TRAJ_TOOLS_PY),
                    "-m",
                    "traj_store",
                    "query",
                    str(store.run_dir),
                    "SELECT run_id, episode_id, suite, task, seed, repeat, model, protocol, resolved_harness_sha256 FROM episodes",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(q.returncode, 0, msg=q.stderr)
            rows = json.loads(q.stdout)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["run_id"], manifest["run_id"])
            self.assertEqual(rows[0]["suite"], "libero_goal")
            self.assertEqual(rows[0]["resolved_harness_sha256"], "deadbeef1234")

    def test_lock_conflict_preserves_raw_and_compensates_via_archive_only(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ws3_lock_") as td:
            tmp_root = Path(td)
            store, manifest, traj_cfg = self._prepare_dynamic_run(
                tmp_root,
                required_outputs=("raw", "atif"),
                lock_timeout_s=0.05,
            )
            executor = _FakeSuccessExecutor()
            atif_handler = TrajStoreAtifHandler(
                traj_tools_python=TRAJ_TOOLS_PY,
                store_root=store.run_dir,
                manifest=manifest,
                traj_store_cfg=traj_cfg,
            )
            archiver = CompositeAttemptArchiver(
                extra_handlers={"atif": atif_handler},
                max_workers=2,
            )
            self.assertTrue(archiver._owns_raw)

            # Hold data/.store.lock externally in a child process to force real store_lock_conflict (exit 75)
            store_lock = store.run_dir / "data" / ".store.lock"
            store_lock.parent.mkdir(parents=True, exist_ok=True)
            holder = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import fcntl, sys, time\n"
                    "f = open(sys.argv[1], 'a+b')\n"
                    "fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                    "print('LOCKED', flush=True)\n"
                    "time.sleep(60)\n",
                    str(store_lock),
                ],
                stdout=subprocess.PIPE,
                text=True,
            )
            try:
                assert holder.stdout is not None and holder.stdout.readline().strip() == "LOCKED"
                runner = DynamicBatchRunner(
                    store=store,
                    executor=executor,
                    archiver=archiver,
                    runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0),
                    command_builder=lambda *a: ["true"],
                    verify_frozen_assets=False,
                )
                snap1 = asyncio.run(runner.run())
                self.assertEqual(executor.run_count, 1)
                commit_doc1 = json.loads(
                    (store.run_dir / "episodes" / "libero-goal-7_repeat00" / "attempt_001" / "archive_commit.json").read_text()
                )
                # Raw succeeded independently; ATIF failed with store_lock_conflict; scratch preserved
                self.assertEqual(commit_doc1["outputs"]["raw"]["state"], "committed")
                self.assertEqual(commit_doc1["outputs"]["atif"]["state"], "failed")
                self.assertIn("store_lock_conflict", commit_doc1["outputs"]["atif"]["error"] or "")
                self.assertFalse(commit_doc1["all_required_committed"])
                self.assertEqual(snap1["counts"]["archive_pending"], 1)
            finally:
                holder.terminate()
                holder.wait(timeout=5)

            # Release lock -> resume --archive-only compensates ATIF WITHOUT re-running the episode!
            runner2 = DynamicBatchRunner(
                store=store,
                executor=executor,
                archiver=archiver,
                runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0),
                command_builder=lambda *a: ["true"],
                on_finish=lambda rdir: run_traj_store_compact(
                    traj_tools_python=TRAJ_TOOLS_PY,
                    store_root=rdir,
                    traj_store_cfg=traj_cfg,
                ),
                verify_frozen_assets=False,
            )
            try:
                snap2 = asyncio.run(runner2.run(resume_mode=True, archive_only=True))
            finally:
                archiver.close()

            self.assertEqual(executor.run_count, 1)  # NEVER re-executed!
            self.assertEqual(snap2["counts"]["archive_pending"], 0)
            commit_doc2 = json.loads(
                (store.run_dir / "episodes" / "libero-goal-7_repeat00" / "attempt_001" / "archive_commit.json").read_text()
            )
            self.assertTrue(commit_doc2["all_required_committed"])
            self.assertEqual(commit_doc2["outputs"]["raw"]["state"], "committed")
            self.assertEqual(commit_doc2["outputs"]["atif"]["state"], "committed")
            self.assertTrue(list((store.run_dir / "data" / "shards").glob("shard_*.parquet")))

    def test_ws3_p1_p2_regressions_prestart_noop_v1_schema_ambient_env_and_recover_abort(self) -> None:
        from exp_runner.archive import _build_traj_store_run_meta

        # P1-3: omitted protocol.schema_version must NOT hardcode harness_schema_version=2
        v1_manifest = {
            "run_id": "v1_run",
            "benchmark": {"name": "libero"},
            "protocol": {"name": "direct_rgb_nohint"},
            "model": {"model": "deepseek-flash", "provider_profile": "passthrough.responses"},
            "jobs": [{"id": "libero-goal-7_repeat00", "task": "libero-goal-7", "suite": "libero_goal", "seed": 0, "repeat": 0}],
            "tasks": [{"id": "libero-goal-7", "suite": "libero_goal", "seed": 0, "max_steps": 300}],
        }
        with tempfile.TemporaryDirectory(prefix="ws3_reg_") as td:
            tmp_root = Path(td)
            att_dir = tmp_root / "att_v1"
            att_dir.mkdir(parents=True)
            fin_v1 = FinishedAttempt(
                run_id="v1_run",
                job_id="libero-goal-7_repeat00",
                attempt_id="attempt_001",
                slot_id="slot_00",
                attempt_dir=att_dir,
                scratch_dir=None,
            )
            meta_v1 = _build_traj_store_run_meta(v1_manifest, fin_v1)
            self.assertNotIn("harness_schema_version", meta_v1)

            # P1-2: pre-start failed attempt (no session dir, expected_result_sha256=None) commits ATIF no-op
            # so slot is NOT bricked by archive_backpressure and can retry cleanly!
            class _PreStartFailThenSucceedExecutor:
                def __init__(self) -> None:
                    self.calls = 0

                async def open_slot(self, spec: SlotSpec) -> SlotHandle:
                    return SlotHandle(slot_id=spec.slot_id, slot_index=spec.slot_index, gpu=spec.gpu, log_path=spec.log_path)

                async def run_attempt(self, slot: SlotHandle, attempt: AttemptContext, on_event=None) -> RawOutcome:
                    self.calls += 1
                    if self.calls == 1:
                        return RawOutcome(
                            exit_code=75,
                            elapsed_s=0.1,
                            spawn_succeeded=False,
                            pid_registered=False,
                            confirmed_not_started=True,
                            pre_start_error="port_busy",
                            pre_start_failure_code="port_bind_failed",
                            cleanup_confirmed=True,
                            executor_verified=True,
                        )
                    sess_dir = attempt.scratch_dir / "runs" / f"robouse_retry_{attempt.attempt_id}"
                    _create_minimal_codex_session(sess_dir)
                    return RawOutcome(
                        exit_code=0,
                        elapsed_s=1.0,
                        spawn_succeeded=True,
                        pid_registered=True,
                        cleanup_confirmed=True,
                        executor_verified=True,
                    )

                async def cancel_attempt(self, slot: SlotHandle, *, reason: str, escalate: bool = False) -> CleanupResult:
                    return CleanupResult(confirmed=True, detail="noop")

                async def close_slot(self, slot: SlotHandle) -> CleanupResult:
                    return CleanupResult(confirmed=True, detail="noop")

            store, manifest, traj_cfg = self._prepare_dynamic_run(
                tmp_root / "prestart_case",
                required_outputs=("raw", "atif"),
                lock_timeout_s=0.05,
            )
            # Set ambient TRAJ_STORE_LOCK_TIMEOUT_S="" to verify P2-1 overrides it cleanly
            prev_env = os.environ.get("TRAJ_STORE_LOCK_TIMEOUT_S")
            os.environ["TRAJ_STORE_LOCK_TIMEOUT_S"] = ""
            try:
                atif_handler = TrajStoreAtifHandler(
                    traj_tools_python=TRAJ_TOOLS_PY,
                    store_root=store.run_dir,
                    manifest=manifest,
                    traj_store_cfg=traj_cfg,
                )
                archiver = CompositeAttemptArchiver(extra_handlers={"atif": atif_handler}, max_workers=2)
                exec_retry = _PreStartFailThenSucceedExecutor()
                runner = DynamicBatchRunner(
                    store=store,
                    executor=exec_retry,
                    archiver=archiver,
                    runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0),
                    command_builder=lambda *a: ["true"],
                    verify_frozen_assets=False,
                )
                # Speed up backoff in manifest for fast test
                man_path = store.run_dir / "manifest.json"
                man_doc = json.loads(man_path.read_text())
                man_doc["worklist_config"]["retry_backoff_s"] = [0.01]
                from exp_runner.config import digest
                man_doc["fingerprint"] = digest({k: v for k, v in man_doc.items() if k != "fingerprint"})
                write_json_durable(man_path, man_doc)
                try:
                    snap = asyncio.run(runner.run())
                finally:
                    archiver.close()
                self.assertEqual(exec_retry.calls, 2)
                self.assertEqual(snap["run_state"], "completed")
                self.assertEqual(snap["counts"]["success_jobs"], 1)
                self.assertEqual(snap["counts"]["archive_pending"], 0)
            finally:
                if prev_env is None:
                    os.environ.pop("TRAJ_STORE_LOCK_TIMEOUT_S", None)
                else:
                    os.environ["TRAJ_STORE_LOCK_TIMEOUT_S"] = prev_env

            # P1-5: on_finish MUST NOT run if store.recover() raises (e.g. manifest tamper / HostMismatch)
            store_bad, _, _ = self._prepare_dynamic_run(tmp_root / "recover_abort_case")
            (store_bad.run_dir / "manifest.json").write_text('{"corrupt": true}')
            finish_called: list[Path] = []
            bad_runner = DynamicBatchRunner(
                store=store_bad,
                executor=_FakeSuccessExecutor(),
                runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0),
                command_builder=lambda *a: ["true"],
                on_finish=lambda p: finish_called.append(p),
                verify_frozen_assets=False,
            )
            with self.assertRaises(ManifestIntegrityError):
                asyncio.run(bad_runner.run())
            self.assertEqual(finish_called, [])

    @unittest.skipUnless(TRAJ_TOOLS_PY.is_file(), "Requires isolated .venvs/traj-tools venv")
    def test_online_atif_only_parquet_and_batch_reader_projection(self) -> None:
        """Online ATIF-only mode commits Parquet, deletes scratch, and BatchReader reads metrics from Parquet."""
        from exp_runner.batch import BatchReader

        with tempfile.TemporaryDirectory() as tmp:
            store, manifest, traj_cfg = self._prepare_dynamic_run(
                Path(tmp),
                required_outputs=("atif",),
            )
            traj_cfg["outputs"] = ["atif"]
            traj_cfg["required_outputs"] = ["atif"]

            atif_handler = TrajStoreAtifHandler(
                traj_tools_python=TRAJ_TOOLS_PY,
                store_root=store.run_dir,
                manifest=manifest,
                traj_store_cfg=traj_cfg,
            )
            archiver = CompositeAttemptArchiver(extra_handlers={"atif": atif_handler}, max_workers=1)
            runner = DynamicBatchRunner(
                store=store,
                executor=_FakeSuccessExecutor(),
                archiver=archiver,
                runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0),
                command_builder=lambda *a: ["true"],
                verify_frozen_assets=False,
            )
            try:
                snap = asyncio.run(runner.run())
            finally:
                archiver.close()

            self.assertEqual(snap["run_state"], "completed")
            self.assertEqual(snap["counts"]["archive_pending"], 0)
            att_dir = store.run_dir / "episodes" / "libero-goal-7_repeat00" / "attempt_001"
            commit_doc = json.loads((att_dir / "archive_commit.json").read_text(encoding="utf-8"))
            self.assertNotIn("raw", commit_doc["outputs"])
            self.assertEqual(commit_doc["outputs"]["atif"]["state"], "committed")
            self.assertTrue(commit_doc["outputs"]["atif"].get("episode_key"))
            self.assertFalse((att_dir / "artifacts").exists())

            # BatchReader must read metrics & requests transparently from the Parquet store
            reader = BatchReader(store.run_dir)
            view = reader.refresh()
            self.assertEqual(view["state"], "completed")
            self.assertEqual(len(view["runs"]), 1)
            run_row = view["runs"][0]
            self.assertTrue(run_row["success"])
            self.assertEqual(run_row["steps"], 12)
            self.assertEqual(len(run_row["requests"]), 1)
            self.assertEqual(run_row["metrics"]["input_tokens"], 120)
            self.assertEqual(run_row["metrics"]["output_tokens"], 25)
            self.assertEqual(view["metrics"]["total_tokens"], 145)

    def test_atif_projection_metrics_and_locator_edge_cases(self) -> None:
        """ATIF projection maps cached/reasoning tokens, first_content_s, non-ok statuses; locator fails closed."""
        from exp_runner.archive import locate_attempt_atif_source
        from exp_runner.batch import _load_atif_attempt_projection, attempt_requests, summarize_attempts

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Fail closed when Parquet store has no resolvable episode_key
            (root / "data").mkdir(parents=True)
            (root / "data" / "CURRENT").write_text("rev1\n", encoding="utf-8")
            att_dir = root / "episodes" / "job1" / "attempt_001"
            att_dir.mkdir(parents=True)
            self.assertIsNone(
                locate_attempt_atif_source(
                    root,
                    att_dir,
                    {"outputs": {"atif": {"state": "committed", "path": "data/part.parquet"}}},
                )
            )
            # 2. Relocated absolute ATIF dir resolves under run_root/atif/<name>
            relocated = root / "atif" / "ep_reloc"
            relocated.mkdir(parents=True)
            (relocated / "trajectory.json").write_text("{}", encoding="utf-8")
            loc = locate_attempt_atif_source(
                root,
                att_dir,
                {"outputs": {"atif": {"state": "committed", "path": "/old/host/run/atif/ep_reloc"}}},
            )
            self.assertEqual(loc, (relocated, None))

            # 3. Projection maps cached_tokens, reasoning_tokens, first_content_s, and failed exchange status
            atif_dir = root / "atif" / "ep_metrics"
            atif_dir.mkdir(parents=True)
            (atif_dir / "trajectory.json").write_text(
                json.dumps(
                    {
                        "schema_version": "ATIF-v1.8",
                        "session_id": "ep_metrics",
                        "agent": {"name": "codex", "version": "1", "model_name": "gpt-5.4"},
                        "steps": [],
                        "extra": {
                            "outcome": {"task_success": False, "native_steps": 3},
                            "exchanges": [
                                {
                                    "exchange_index": 0,
                                    "exchange_id": "exchange_0001",
                                    "status": "completed",
                                    "ttft_ms": 250.0,
                                    "latency_s": 1.2,
                                    "usage": {
                                        "input_tokens": 1000,
                                        "cached_tokens": 600,
                                        "output_tokens": 200,
                                        "reasoning_tokens": 80,
                                        "total_tokens": 1200,
                                    },
                                },
                                {
                                    "exchange_index": 1,
                                    "exchange_id": "exchange_0002",
                                    "status": "failed",
                                    "partial": True,
                                    "usage": {"input_tokens": 100, "output_tokens": 0},
                                },
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )
            proj = _load_atif_attempt_projection(atif_dir, None, key_prefix="job1/attempt_001/atif", run_id="r1")
            self.assertIsNotNone(proj)
            assert proj is not None
            reqs, _ = attempt_requests(proj["events"])
            self.assertAlmostEqual(reqs[0]["timing"]["first_content_s"], 0.25, places=3)
            metrics = summarize_attempts(proj["events"])
            self.assertEqual(metrics["cached_tokens"], 600)
            self.assertEqual(metrics["reasoning_tokens"], 80)
            self.assertEqual(metrics["completed_requests"], 1)
            self.assertEqual(metrics["failed_exchanges"], 1)


if __name__ == "__main__":
    unittest.main()
