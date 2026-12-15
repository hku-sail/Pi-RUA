"""Regression tests for Phase 4 audit findings (Findings 1-10)."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from exp_runner.archive import (
    RAW_MANIFEST_FILENAME,
    RAW_MANIFEST_SCHEMA_VERSION,
    PackEpisodeRequest,
    PackEpisodeResponse,
    PackWorkerUnsupportedError,
    TrajStorePackWorker,
    _verify_existing_raw_manifest,
)
from exp_runner.config import parse_trajectory_store_config
from exp_runner.config.inheritance import ConfigInheritanceError, _normalize_tags
from exp_runner.model_check import _probe_ping_one
from exp_runner.outcome import OutcomeDecision
from exp_runner.registry import set_run_metadata
from exp_runner.run_store import (
    AttemptStore,
    LivenessProbe,
    OrphanSignal,
    project_dynamic_run,
    write_json_durable,
)
from exp_runner.run_store.projector import _infer_cleanup_confirmed
from exp_runner.slot_runner import (
    CleanupResult,
    DynamicBatchRunner,
    DynamicRunnerConfig,
    ExecutionEvent,
    RawOutcome,
    SlotHandle,
)
from exp_runner.slot_runner.async_store import AsyncAttemptStoreFacade
from exp_runner.slot_runner.cleanup import (
    discover_owned_services_from_deployments,
    process_identity,
)
from exp_runner.worker import _allocate_next_attempt_dir, _list_attempt_dirs_ordered
from exp_runner.worklist import (
    CommittedEvent,
    JobRecord,
    RecoveredState,
    SlotRecord,
    WorklistConfig,
    WorklistScheduler,
)
from PIL import Image
from pydantic import ValidationError

WORKTREE_ROOT = Path(__file__).resolve().parents[2]


def _make_minimal_codex_session(sess_dir: Path, *, color: tuple[int, int, int] = (10, 20, 30)) -> Path:
    (sess_dir / "images").mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=color).save(buf, format="PNG")
    (sess_dir / "images" / "obs0.png").write_bytes(buf.getvalue())

    (sess_dir / "effective_harness.json").write_text(
        json.dumps(
            {
                "resolved_harness_sha256": "h_sha",
                "effective_tools_sha256": "tools_sha_a",
                "effective_prompt_sha256": "p_sha",
                "effective_skills": [],
                "allowed_native_tools": [],
                "oracle_assisted": False,
                "provenance": {"uni_robot_agent_version": "0.1.2+test"},
            }
        ),
        encoding="utf-8",
    )
    (sess_dir / "native_outcome.json").write_text(
        json.dumps({"task_success": True, "native_steps": 1}),
        encoding="utf-8",
    )
    (sess_dir / "trajectory.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "AgentActivity", "kind": "tool_completed", "item_id": "c1", "transport_call_id": "mcp_1"}),
                json.dumps(
                    {
                        "type": "ToolResult",
                        "call_id": "mcp_1",
                        "tool_name": "capture_scene",
                        "arguments": {"cameras": ["agentview"]},
                        "success": True,
                        "output": {"snapshot_id": "a" * 64, "state": {"native_steps": 0}},
                        "images": [{"name": "agentview", "path": "images/obs0.png"}],
                    }
                ),
                json.dumps({"type": "SessionClosed", "task_success": True, "accepted": True}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tools = [{"type": "function", "name": "capture_scene", "parameters": {"type": "object"}}]
    wire = sess_dir / "codex_responses" / "exchange_0000"
    wire.mkdir(parents=True, exist_ok=True)
    req0 = {
        "model": "test-model",
        "instructions": "Control the robot.",
        "tools": tools,
        "input": [{"type": "message", "role": "user", "content": "Pick cup"}],
    }
    out0 = [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done."}]},
    ]
    sse = "\n".join(
        [
            "event: response.created",
            f"data: {json.dumps({'type': 'response.created', 'response': {'id': 'r0'}})}",
            "",
            "event: response.completed",
            f"data: {json.dumps({'type': 'response.completed', 'response': {'id': 'r0', 'status': 'completed', 'output': out0, 'usage': {'input_tokens': 10, 'output_tokens': 5, 'total_tokens': 15}}})}",
            "",
        ]
    ).encode("utf-8")
    (wire / "request.training.json.gz").write_bytes(gzip.compress(json.dumps(req0).encode("utf-8")))
    (wire / "response.training.body.gz").write_bytes(gzip.compress(sse))
    (wire / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}), encoding="utf-8")
    return sess_dir


def _init_dyn_store(
    tmp: Path,
    *,
    num_units: int = 1,
    concurrency: int = 1,
    max_retries_per_job: int = 1,
    stop_on_invalid: bool = False,
) -> tuple[AttemptStore, Path, dict[str, Any]]:
    run_dir = tmp / "run_001"
    lock_dir = tmp / "locks"
    units = [
        {
            "unit_key": f"task_{i}",
            "id": f"task_{i}",
            "task": f"task_{i}",
            "suite": "libero_goal",
            "seed": i,
            "max_steps": 100,
        }
        for i in range(num_units)
    ]
    cfg = WorklistConfig(
        concurrency=concurrency,
        max_retries_per_job=max_retries_per_job,
        retry_backoff_s=(10.0, 20.0),
        stop_on_invalid=stop_on_invalid,
        required_archive_outputs=("raw",),
    )
    store, manifest, _ = AttemptStore.prepare_dynamic_run(
        run_dir=run_dir,
        exp_name="audit_exp",
        description="audit test",
        tags=[],
        runtime_cfg={"base_port": 26000, "gpus": list(range(concurrency))},
        benchmark_cfg={"name": "libero", "integration": "libero_goal"},
        taskset_cfg={"name": "audit"},
        protocol_cfg={"name": "default"},
        model_cfg={"name": "test-model"},
        units=units,
        repeats=1,
        gpus=list(range(concurrency)),
        base_port=26000,
        requested_concurrency=concurrency,
        worklist_config=cfg,
        evidence={},
        allow_automatic_retry_override=True,
        lock_dir=lock_dir,
    )
    return store, run_dir, manifest


class _FakeLivenessProbe(LivenessProbe):
    def __init__(
        self,
        *,
        host_id: str = "host-local",
        boot_id: str | None = "boot-1",
        alive_pids: set[int] | None = None,
        alive_pgids: set[int] | None = None,
        alive_containers: set[str] | None = None,
    ) -> None:
        self._host_id = host_id
        self._boot_id = boot_id
        self._alive_pids = set(alive_pids or ())
        self._alive_pgids = set(alive_pgids or ())
        self._alive_containers = set(alive_containers or ())

    def current_host_id(self) -> str:
        return self._host_id

    def current_boot_id(self) -> str | None:
        return self._boot_id

    def is_pid_alive(self, pid: int, *, expected_start_ticks: int | str | None = None) -> bool:
        return pid in self._alive_pids

    def is_pgid_alive(self, pgid: int) -> bool:
        return pgid in self._alive_pgids

    def is_docker_container_running(self, container_name: str) -> bool:
        return container_name in self._alive_containers


class TestFinding1PackWorkerProtocol(unittest.TestCase):
    def test_real_pack_worker_e2e_ready_banner_persistence_and_total_bytes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_real_pack_worker_") as td:
            tmp = Path(td)
            sess1 = _make_minimal_codex_session(tmp / "sess1", color=(10, 20, 30))
            sess2 = _make_minimal_codex_session(tmp / "sess2", color=(40, 50, 60))
            store_root = tmp / "traj_store_out"

            py_paths = [
                str(WORKTREE_ROOT / "src"),
                str(WORKTREE_ROOT / "tools" / "traj_store"),
                str(WORKTREE_ROOT / "tools" / "exp_runner"),
            ]
            if os.environ.get("PYTHONPATH"):
                py_paths.append(os.environ["PYTHONPATH"])

            worker = TrajStorePackWorker(
                traj_tools_python=sys.executable,
                extra_env={"PYTHONPATH": os.pathsep.join(py_paths)},
            )
            try:
                req1 = PackEpisodeRequest(
                    request_id="req-e2e-1",
                    raw_source_dir=str(sess1),
                    store_root=str(store_root),
                    run_id="run-e2e",
                    job_id="task_0_repeat00",
                    attempt_id="attempt_001",
                    options={"outputs": ["atif"], "container": "directory", "video": False},
                )
                req2 = PackEpisodeRequest(
                    request_id="req-e2e-2",
                    raw_source_dir=str(sess2),
                    store_root=str(store_root),
                    run_id="run-e2e",
                    job_id="task_1_repeat00",
                    attempt_id="attempt_001",
                    options={"outputs": ["atif"], "container": "directory", "video": False},
                )
                resp1 = worker.pack(req1, timeout_s=60.0)
                resp2 = worker.pack(req2, timeout_s=60.0)
            finally:
                worker.close()

            self.assertTrue(resp1.ok, resp1.error)
            self.assertTrue(resp2.ok, resp2.error)
            self.assertEqual(resp1.request_id, "req-e2e-1")
            self.assertEqual(resp2.request_id, "req-e2e-2")
            self.assertGreater(resp1.total_bytes, 0)
            self.assertGreater(resp2.total_bytes, 0)
            self.assertIsNotNone(resp1.atif_dir)
            self.assertIsNotNone(resp2.atif_dir)
            self.assertTrue((store_root / str(resp1.atif_dir)).is_dir())
            self.assertTrue((store_root / str(resp2.atif_dir)).is_dir())
            self.assertEqual(worker.spawn_count, 1)
            self.assertEqual(worker.restart_count, 0)

    def test_buffered_ready_and_response_in_single_chunk_and_outputs_fallback(self) -> None:
        script = (
            "import json, os, sys\n"
            "first = True\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    if req.get('op') == 'shutdown':\n"
            "        break\n"
            "    resp = {'request_id': req['request_id'], 'ok': True, 'outputs': {'atif': {'size_bytes': 4321}}}\n"
            "    if first:\n"
            "        first = False\n"
            "        blob = (json.dumps({'op': 'ready', 'version': 1}) + '\\n' + json.dumps(resp) + '\\n').encode()\n"
            "        os.write(1, blob)\n"
            "    else:\n"
            "        os.write(1, (json.dumps(resp) + '\\n').encode())\n"
        )
        worker = TrajStorePackWorker(traj_tools_python=sys.executable, worker_cmd=[sys.executable, "-c", script])
        try:
            r1 = worker.pack(PackEpisodeRequest("r-1", "/a", "/b", "run", "j1", "a1"), timeout_s=10.0)
            r2 = worker.pack(PackEpisodeRequest("r-2", "/a", "/b", "run", "j2", "a1"), timeout_s=10.0)
        finally:
            worker.close()

        self.assertTrue(r1.ok, r1.error)
        self.assertEqual(r1.request_id, "r-1")
        self.assertEqual(r1.total_bytes, 4321)
        self.assertTrue(r2.ok, r2.error)
        self.assertEqual(r2.request_id, "r-2")
        self.assertEqual(worker.spawn_count, 1)

    def test_request_id_mismatch_kills_worker_and_restarts_cleanly(self) -> None:
        script = (
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    if req.get('op') == 'shutdown':\n"
            "        break\n"
            "    rid = 'wrong-id' if req['request_id'] == 'bad-req' else req['request_id']\n"
            "    sys.stdout.write(json.dumps({'request_id': rid, 'ok': True, 'total_bytes': 10}) + '\\n')\n"
            "    sys.stdout.flush()\n"
        )
        worker = TrajStorePackWorker(traj_tools_python=sys.executable, worker_cmd=[sys.executable, "-c", script])
        try:
            bad = worker.pack(PackEpisodeRequest("bad-req", "/a", "/b", "run", "j1", "a1"), timeout_s=10.0)
            good = worker.pack(PackEpisodeRequest("good-req", "/a", "/b", "run", "j2", "a1"), timeout_s=10.0)
        finally:
            worker.close()

        self.assertFalse(bad.ok)
        self.assertIn("desync", bad.error or "")
        self.assertTrue(good.ok, good.error)
        self.assertEqual(worker.spawn_count, 2)

    def test_eof_while_child_stays_alive_catches_wait_timeout(self) -> None:
        script = (
            "import os, sys, time\n"
            "sys.stdin.readline()\n"
            "os.close(1)\n"
            "time.sleep(30)\n"
        )
        worker = TrajStorePackWorker(traj_tools_python=sys.executable, worker_cmd=[sys.executable, "-c", script])
        t0 = time.monotonic()
        try:
            resp = worker.pack(PackEpisodeRequest("eof-hang", "/a", "/b", "run", "j1", "a1"), timeout_s=10.0)
        finally:
            worker.close()
        elapsed = time.monotonic() - t0

        self.assertFalse(resp.ok)
        self.assertIn("exited unexpectedly", resp.error or "")
        self.assertLess(elapsed, 6.0)

    def test_broken_pipe_on_legacy_traj_store_raises_unsupported(self) -> None:
        script = (
            "import sys\n"
            "sys.stderr.write(\"usage: traj_store\\ntraj_store: error: argument command: invalid choice: 'pack-worker'\\n\")\n"
            "sys.stderr.flush()\n"
            "sys.exit(2)\n"
        )
        worker = TrajStorePackWorker(traj_tools_python=sys.executable, worker_cmd=[sys.executable, "-c", script])
        try:
            # Force BrokenPipeError on stdin write by writing a large options payload after child exits.
            req = PackEpisodeRequest(
                "legacy-1",
                "/a",
                "/b",
                "run",
                "j1",
                "a1",
                options={"pad": "x" * 200_000},
            )
            with self.assertRaises(PackWorkerUnsupportedError):
                worker.pack(req, timeout_s=10.0)
            self.assertTrue(worker.is_unsupported)
        finally:
            worker.close()

    def test_trajectory_store_config_use_pack_worker_validation(self) -> None:
        default_cfg = parse_trajectory_store_config(None)
        self.assertTrue(default_cfg["use_pack_worker"])
        disabled_cfg = parse_trajectory_store_config({"enabled": True, "use_pack_worker": False})
        self.assertFalse(disabled_cfg["use_pack_worker"])
        with self.assertRaises((ValidationError, ValueError)):
            parse_trajectory_store_config({"enabled": True, "use_pack_worker": "false"})

    def test_pack_episode_response_from_dict_outputs_size_fallback(self) -> None:
        resp = PackEpisodeResponse.from_dict(
            {"request_id": "r1", "ok": True, "outputs": {"atif": {"size_bytes": 9876}}}
        )
        self.assertEqual(resp.total_bytes, 9876)


class TestFinding2StaleConsistentViews(unittest.TestCase):
    def test_rejects_active_cached_view_when_coordinator_dead(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_stale_dead_") as td:
            tmp = Path(td)
            _, run_dir, manifest = _init_dyn_store(tmp, num_units=1)
            rc = json.loads((run_dir / "run_control.json").read_text())
            rc["run_generation"] = 1
            write_json_durable(run_dir / "run_control.json", rc)
            write_json_durable(
                run_dir / "orchestrator.json",
                {"run_id": manifest["run_id"], "run_generation": 1, "pid": 99999999, "process_identity": "dead"},
            )
            li = json.loads((run_dir / "live_index.json").read_text())
            li["run_generation"] = 1
            write_json_durable(run_dir / "live_index.json", li)
            ws = json.loads((run_dir / "worklist_state.json").read_text())
            ws["run_generation"] = 1
            ws["run_state"] = "running"
            ws["jobs"]["task_0_repeat00"]["state"] = "RUNNING"
            write_json_durable(run_dir / "worklist_state.json", ws)

            man_host = manifest.get("host_identity") or {}
            probe = _FakeLivenessProbe(
                host_id=str(man_host.get("machine_id") or "host-local"),
                boot_id=man_host.get("boot_id"),
                alive_pids=set(),
            )
            snap = project_dynamic_run(run_dir, liveness="local_host", liveness_probe=probe, trust_consistent_views=True)
            self.assertEqual(snap.source, "projected_from_ledger")
            self.assertEqual(snap.coordinator_alive, False)
            self.assertEqual(snap.jobs_by_id["task_0_repeat00"].state, "PENDING")

    def test_rejects_cached_view_on_ledger_or_run_control_mtime_skew(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_stale_mtime_") as td:
            tmp = Path(td)
            _, run_dir, manifest = _init_dyn_store(tmp, num_units=1)
            ws_path = run_dir / "worklist_state.json"
            ws_mtime_ns = ws_path.stat().st_mtime_ns

            # (a) Attempt outcome.json newer than worklist_state.json -> reject cached view
            att_dir = run_dir / "episodes" / "task_0_repeat00" / "attempt_001"
            att_dir.mkdir(parents=True, exist_ok=True)
            write_json_durable(att_dir / "status.json", {"state": "finished", "slot_id": "slot_00", "run_generation": 1})
            out_path = att_dir / "outcome.json"
            write_json_durable(
                out_path,
                {
                    "commit_seq": 1,
                    "attempt_state": "finished",
                    "cleanup_confirmed": True,
                    "decision": {"classification": "success", "retry_permission": "deny"},
                },
            )
            newer_ns = ws_mtime_ns + 5_000_000_000
            os.utime(out_path, ns=(newer_ns, newer_ns))

            snap = project_dynamic_run(run_dir, liveness="none", trust_consistent_views=True)
            self.assertEqual(snap.source, "projected_from_ledger")
            self.assertEqual(snap.jobs_by_id["task_0_repeat00"].state, "COMPLETED_VALID")

            # Sync ws_path newer than out_path, then make run_control.json newer -> reject cached view
            newest_ns = newer_ns + 5_000_000_000
            os.utime(ws_path, ns=(newest_ns, newest_ns))
            rc_path = run_dir / "run_control.json"
            rc_newer_ns = newest_ns + 5_000_000_000
            os.utime(rc_path, ns=(rc_newer_ns, rc_newer_ns))

            snap2 = project_dynamic_run(run_dir, liveness="none", trust_consistent_views=True)
            self.assertEqual(snap2.source, "projected_from_ledger")


class TestFinding3ReadOnlyUnsealedAttempts(unittest.TestCase):
    def test_liveness_none_and_cross_host_preserve_unsealed_running_attempt(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_readonly_running_") as td:
            tmp = Path(td)
            _, run_dir, manifest = _init_dyn_store(tmp, num_units=1)
            att_dir = run_dir / "episodes" / "task_0_repeat00" / "attempt_001"
            att_dir.mkdir(parents=True, exist_ok=True)
            write_json_durable(
                att_dir / "status.json",
                {"state": "running", "slot_id": "slot_00", "run_generation": 1, "spawn_attempted": True},
            )
            write_json_durable(
                run_dir / "orchestrator.json",
                {
                    "run_id": manifest["run_id"],
                    "run_generation": 1,
                    "pid": 12345,
                    "host_identity": {"machine_id": "remote-machine-xyz"},
                },
            )

            # (a) liveness="none" -> RUNNING (not NEEDS_REVIEW)
            snap_none = project_dynamic_run(run_dir, liveness="none", trust_consistent_views=False)
            self.assertIsNone(snap_none.coordinator_alive)
            self.assertEqual(snap_none.jobs_by_id["task_0_repeat00"].state, "RUNNING")
            self.assertEqual(snap_none.jobs_by_id["task_0_repeat00"].active_attempt_id, "attempt_001")
            self.assertEqual(snap_none.run_state, "running")

            # (b) cross-host liveness="local_host" -> coord_alive is None -> RUNNING
            local_probe = _FakeLivenessProbe(host_id="different-local-host")
            snap_cross = project_dynamic_run(
                run_dir, liveness="local_host", liveness_probe=local_probe, trust_consistent_views=False
            )
            self.assertIsNone(snap_cross.coordinator_alive)
            self.assertEqual(snap_cross.jobs_by_id["task_0_repeat00"].state, "RUNNING")

            # (c) same-host dead coordinator -> coord_alive is False -> synthesizes NEEDS_REVIEW
            same_host_dead = _FakeLivenessProbe(host_id="remote-machine-xyz", alive_pids=set())
            snap_dead = project_dynamic_run(
                run_dir, liveness="local_host", liveness_probe=same_host_dead, trust_consistent_views=False
            )
            self.assertEqual(snap_dead.coordinator_alive, False)
            self.assertEqual(snap_dead.jobs_by_id["task_0_repeat00"].state, "NEEDS_REVIEW")

            # (d) strict_host_and_docker -> synthesizes NEEDS_REVIEW
            snap_strict = project_dynamic_run(
                run_dir, liveness="strict_host_and_docker", liveness_probe=same_host_dead, trust_consistent_views=False
            )
            self.assertEqual(snap_strict.jobs_by_id["task_0_repeat00"].state, "NEEDS_REVIEW")


class TestFinding4BudgetAddedReplayParity(unittest.TestCase):
    def _write_invalid_attempt(self, run_dir: Path, jid: str, aid: str, commit_seq: int) -> None:
        att_dir = run_dir / "episodes" / jid / aid
        att_dir.mkdir(parents=True, exist_ok=True)
        write_json_durable(att_dir / "status.json", {"state": "finished", "slot_id": "slot_00", "run_generation": 1})
        write_json_durable(
            att_dir / "outcome.json",
            {
                "commit_seq": commit_seq,
                "attempt_state": "finished",
                "cleanup_confirmed": True,
                "sampled_backoff_s": 10.0,
                "retry_until_utc": time.time() + 60.0,
                "decision": {
                    "classification": "invalid",
                    "retry_permission": "allow",
                    "failure_code": "provider_transport",
                    "failure_scope": "job",
                },
            },
        )

    def test_post_attempt_budget_added_transitions_exhausted_invalid_to_pending(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_budget_post_") as td:
            tmp = Path(td)
            _, run_dir, _ = _init_dyn_store(tmp, num_units=1, max_retries_per_job=0)
            jid = "task_0_repeat00"
            self._write_invalid_attempt(run_dir, jid, "attempt_001", commit_seq=1)

            rc = json.loads((run_dir / "run_control.json").read_text())
            rc["operations"] = [
                {
                    "op_id": "op-add-1",
                    "kind": "budget_added",
                    "job_ids": [jid],
                    "job_reserved_at_op": {jid: 1},
                    "at_commit_seq": 1,
                    "add_attempts": 1,
                    "reason": "more budget",
                }
            ]
            write_json_durable(run_dir / "run_control.json", rc)

            snap = project_dynamic_run(run_dir, liveness="none", trust_consistent_views=False)
            job = snap.jobs_by_id[jid]
            self.assertEqual(job.state, "PENDING")
            self.assertEqual(job.extra_attempts, 1)
            self.assertEqual(job.remaining_attempts, 1)
            self.assertIsNone(job.retry_until_utc)

            # Verify exact parity with WorklistScheduler
            cfg = snap.worklist_config
            sched = WorklistScheduler(
                RecoveredState(
                    run_id="r",
                    run_generation=1,
                    jobs=[JobRecord(job_id=jid, manifest_index=0, unit_key="task_0", raw_task_id="task_0", suite="s", seed=0, repeat=0)],
                    slots=[SlotRecord(slot_id="slot_00", slot_index=0, gpu=0)],
                ),
                cfg,
                clock=time.monotonic,
            )
            p = sched.propose_claim("slot_00")
            assert p is not None
            sched.apply_committed(CommittedEvent(kind="attempt_reserved", job_id=p.job_id, attempt_id=p.attempt_id, attempt_number=1, slot_id="slot_00", run_generation=1))
            dec = OutcomeDecision(classification="invalid", retry_permission="allow", failure_code="provider_transport", failure_scope="job")
            plan = sched.plan_outcome_transition(jid, p.attempt_id, dec, slot_id="slot_00", cleanup_confirmed=True, wall_time_utc=100.0)
            sched.apply_committed(
                CommittedEvent(
                    kind="outcome_committed",
                    job_id=jid,
                    attempt_id=p.attempt_id,
                    slot_id="slot_00",
                    decision=plan.decision,
                    commit_seq=plan.commit_seq,
                    cleanup_confirmed=True,
                )
            )
            self.assertEqual(sched.jobs[jid].state, "EXHAUSTED_INVALID")
            sched.apply_committed(CommittedEvent(kind="budget_added", op_id="op-add-1", job_ids=(jid,), add_attempts=1))
            self.assertEqual(sched.jobs[jid].state, job.state)

    def test_earlier_consumed_budget_and_second_post_attempt_budget(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_budget_chain_") as td:
            tmp = Path(td)
            _, run_dir, _ = _init_dyn_store(tmp, num_units=1, max_retries_per_job=0)
            jid = "task_0_repeat00"
            self._write_invalid_attempt(run_dir, jid, "attempt_001", commit_seq=1)
            self._write_invalid_attempt(run_dir, jid, "attempt_002", commit_seq=2)

            # Case 1: op1 added +2 before attempt_002 -> attempt_002 fails with 1 remaining -> RETRY_WAIT
            rc = json.loads((run_dir / "run_control.json").read_text())
            rc["operations"] = [
                {
                    "op_id": "op-1",
                    "kind": "budget_added",
                    "job_ids": [jid],
                    "job_reserved_at_op": {jid: 1},
                    "at_commit_seq": 1,
                    "add_attempts": 2,
                    "reason": "first add",
                }
            ]
            write_json_durable(run_dir / "run_control.json", rc)
            snap1 = project_dynamic_run(run_dir, liveness="none", trust_consistent_views=False)
            self.assertEqual(snap1.jobs_by_id[jid].state, "RETRY_WAIT")
            self.assertEqual(snap1.jobs_by_id[jid].extra_attempts, 2)
            self.assertEqual(snap1.jobs_by_id[jid].remaining_attempts, 1)

            # Case 2: op1 added +1 (exhausted by attempt_002), op2 added +1 after attempt_002 -> PENDING
            rc["operations"] = [
                {
                    "op_id": "op-1",
                    "kind": "budget_added",
                    "job_ids": [jid],
                    "job_reserved_at_op": {jid: 1},
                    "at_commit_seq": 1,
                    "add_attempts": 1,
                    "reason": "first add",
                },
                {
                    "op_id": "op-2",
                    "kind": "budget_added",
                    "job_ids": [jid],
                    "job_reserved_at_op": {jid: 2},
                    "at_commit_seq": 2,
                    "add_attempts": 1,
                    "reason": "second add",
                },
            ]
            write_json_durable(run_dir / "run_control.json", rc)
            snap2 = project_dynamic_run(run_dir, liveness="none", trust_consistent_views=False)
            self.assertEqual(snap2.jobs_by_id[jid].state, "PENDING")
            self.assertEqual(snap2.jobs_by_id[jid].extra_attempts, 2)
            self.assertEqual(snap2.jobs_by_id[jid].remaining_attempts, 1)


class TestFinding5TopologyOverridesAndProjectorReplay(unittest.TestCase):
    def test_apply_topology_overrides_preserves_existing_slot_state(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_topo_preserve_") as td:
            tmp = Path(td)
            store, _, manifest = _init_dyn_store(tmp, num_units=3, concurrency=1)
            owner = store.acquire_owner()
            try:
                cfg = WorklistConfig(concurrency=1)
                sched = WorklistScheduler(
                    RecoveredState(
                        run_id=manifest["run_id"],
                        run_generation=owner.run_generation,
                        jobs=[
                            JobRecord(job_id=f"task_{i}_repeat00", manifest_index=i, unit_key=f"task_{i}", raw_task_id=f"task_{i}", suite="s", seed=i, repeat=0)
                            for i in range(3)
                        ],
                        slots=[
                            SlotRecord(
                                slot_id="slot_00",
                                slot_index=0,
                                gpu=0,
                                healthy=False,
                                isolated_reason="slot_fault_isolated",
                                consecutive_failures=3,
                                archive_backpressure=True,
                            )
                        ],
                    ),
                    cfg,
                    clock=time.monotonic,
                )
                runner = DynamicBatchRunner(store=store, executor=MagicMock())
                async_store = AsyncAttemptStoreFacade(store)
                runner._async_store = async_store
                try:
                    eff_slots, eff_port = asyncio.run(
                        runner._apply_topology_overrides(
                            owner,
                            sched,
                            manifest,
                            concurrency_override=3,
                            gpus_override=(2, 3, 4),
                            base_port_override=28000,
                            reason="scale_up",
                        )
                    )
                finally:
                    asyncio.run(async_store.close())
                    runner._async_store = None

                self.assertEqual(len(eff_slots), 3)
                self.assertEqual(eff_port, 28000)
                s0 = sched.slots["slot_00"]
                self.assertFalse(s0.healthy)
                self.assertEqual(s0.isolated_reason, "slot_fault_isolated")
                self.assertEqual(s0.consecutive_failures, 3)
                self.assertTrue(s0.archive_backpressure)
                self.assertEqual(s0.gpu, 2)
                self.assertTrue(sched.slots["slot_01"].healthy)
                self.assertEqual(sched.slots["slot_01"].gpu, 3)
                self.assertEqual(sched.slots["slot_02"].gpu, 4)
            finally:
                owner.release()

    def test_projector_replays_topology_updated_slots(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_topo_proj_") as td:
            tmp = Path(td)
            _, run_dir, _ = _init_dyn_store(tmp, num_units=2, concurrency=1)
            rc = json.loads((run_dir / "run_control.json").read_text())
            rc["operations"] = [
                {
                    "op_id": "topology_2_abcd1234",
                    "kind": "topology_updated",
                    "job_ids": [],
                    "job_reserved_at_op": {},
                    "extra": {"concurrency": 3, "gpus": [0, 1, 2], "base_port": 26000},
                }
            ]
            write_json_durable(run_dir / "run_control.json", rc)

            att_dir = run_dir / "episodes" / "task_0_repeat00" / "attempt_001"
            att_dir.mkdir(parents=True, exist_ok=True)
            scratch = tmp / "scratch_alive"
            scratch.mkdir()
            write_json_durable(
                att_dir / "status.json",
                {"state": "finished", "slot_id": "slot_02", "run_generation": 2, "scratch": str(scratch), "scratch_cleaned": False},
            )
            write_json_durable(
                att_dir / "outcome.json",
                {
                    "commit_seq": 1,
                    "slot_id": "slot_02",
                    "attempt_state": "finished",
                    "cleanup_confirmed": True,
                    "decision": {"classification": "invalid", "retry_permission": "allow", "failure_code": "slot_crash", "failure_scope": "slot"},
                },
            )
            write_json_durable(
                att_dir / "archive_commit.json",
                {"outputs": {"raw": {"state": "failed"}}},
            )

            snap = project_dynamic_run(run_dir, liveness="none", trust_consistent_views=False)
            slots_by_id = {s.slot_id: s for s in snap.slots}
            self.assertEqual(set(slots_by_id.keys()), {"slot_00", "slot_01", "slot_02"})
            self.assertEqual(slots_by_id["slot_02"].gpu, 2)
            self.assertEqual(slots_by_id["slot_02"].consecutive_failures, 1)
            self.assertTrue(slots_by_id["slot_02"].archive_backpressure)


class TestFinding6RegistryLockFilename(unittest.TestCase):
    def test_set_run_metadata_uses_registry_tags_json_lock(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_reg_lock_") as td:
            ws = Path(td)
            (ws / "work_dirs").mkdir(parents=True)
            with patch("exp_runner.registry.render_experiments_markdown", return_value=None):
                set_run_metadata("run_xyz", tag="baseline", note="check lock", root=ws)

            self.assertTrue((ws / "work_dirs" / "registry_tags.json").is_file())
            self.assertTrue((ws / "work_dirs" / "registry_tags.json.lock").exists())
            self.assertFalse((ws / "work_dirs" / "registry_tags.lock").exists())


class TestFinding7SchemaCorruptJsonGuards(unittest.TestCase):
    def test_projector_handles_schema_corrupt_outcome_json_without_crash(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_corrupt_outcome_") as td:
            tmp = Path(td)
            _, run_dir, _ = _init_dyn_store(tmp, num_units=3, concurrency=1)
            corrupt_payloads = [
                ("task_0_repeat00", {"foo": "missing_decision"}),
                ("task_1_repeat00", {"decision": "not-a-dict"}),
                ("task_2_repeat00", {"decision": {"classification": "success"}, "commit_seq": "bad_int"}),
            ]
            for jid, payload in corrupt_payloads:
                att_dir = run_dir / "episodes" / jid / "attempt_001"
                att_dir.mkdir(parents=True, exist_ok=True)
                write_json_durable(att_dir / "status.json", {"state": "finished", "slot_id": "slot_00", "run_generation": 1})
                write_json_durable(att_dir / "outcome.json", payload)

            snap = project_dynamic_run(run_dir, liveness="none", trust_consistent_views=False)
            for jid, _ in corrupt_payloads:
                job = snap.jobs_by_id[jid]
                self.assertEqual(job.state, "NEEDS_REVIEW")
                self.assertEqual(job.review_reason, "corrupt_outcome_json")
                self.assertEqual(job.attempts[0].decision.failure_code if job.attempts[0].decision else None, "corrupt_outcome_json")

    def test_verify_existing_raw_manifest_handles_corrupt_size_values(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_corrupt_manifest_") as td:
            mpath = Path(td) / RAW_MANIFEST_FILENAME
            actual = [{"path": "a.txt", "size": 5, "sha256": "abc"}]
            for ver, bad_size in (
                (1, "not-an-int"),
                (1, True),
                (RAW_MANIFEST_SCHEMA_VERSION, "not-an-int"),
                (RAW_MANIFEST_SCHEMA_VERSION, None),
                (RAW_MANIFEST_SCHEMA_VERSION, False),
            ):
                entry: dict[str, Any] = {"path": "a.txt", "size": bad_size}
                if ver == RAW_MANIFEST_SCHEMA_VERSION:
                    entry["sha256"] = "abc"
                mpath.write_text(json.dumps({"schema_version": ver, "files": [entry]}), encoding="utf-8")
                ok, _, err = _verify_existing_raw_manifest(mpath, actual, "digest")
                self.assertFalse(ok)
                self.assertIsNotNone(err)


class TestFinding8TeardownAndBlockRace(unittest.TestCase):
    def test_async_store_close_shuts_down_executor_on_flush_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_async_close_") as td:
            store, _, _ = _init_dyn_store(Path(td), num_units=1)
            for exc_cls in (RuntimeError, asyncio.CancelledError):
                facade = AsyncAttemptStoreFacade(store)
                shutdown_calls: list[bool] = []
                orig_shutdown = facade._executor.shutdown

                def _spy_shutdown(*, wait: bool = True, _orig: Any = orig_shutdown, _calls: list[bool] = shutdown_calls) -> None:
                    _calls.append(wait)
                    _orig(wait=wait)

                facade._executor.shutdown = _spy_shutdown  # type: ignore[method-assign]

                async def _boom(*_args: Any, _exc: type[BaseException] = exc_cls, **_kwargs: Any) -> None:
                    raise _exc("flush failure")

                facade.flush_views_now = _boom  # type: ignore[method-assign]
                with self.assertRaises(exc_cls):
                    asyncio.run(facade.close())
                self.assertTrue(facade._closed)
                self.assertEqual(shutdown_calls, [True])

    def test_runner_teardown_releases_owner_and_closes_resources_on_early_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_teardown_") as td:
            store, _, _ = _init_dyn_store(Path(td), num_units=1)
            events: list[str] = []

            class _BoomArchiver:
                def wait_for_all_idle(self, timeout_s: float = 60.0) -> None:
                    events.append("wait_for_all_idle")
                    raise RuntimeError("archiver wait failed")

                def close(self) -> None:
                    events.append("archiver_close")

            class _SpyOwner:
                def release(self) -> None:
                    events.append("owner_release")

            class _SpyAsyncStore:
                async def close(self) -> None:
                    events.append("async_store_close")

            class _SpyLoop:
                def remove_signal_handler(self, sig: int) -> bool:
                    events.append(f"remove_sig_{sig}")
                    return True

                async def run_in_executor(self, _ex: Any, fn: Any) -> Any:
                    return fn()

            runner = DynamicBatchRunner(store=store, executor=MagicMock(), archiver=_BoomArchiver())  # type: ignore[arg-type]
            runner._owns_archiver = True
            runner._async_store = _SpyAsyncStore()  # type: ignore[assignment]
            runner._owner = _SpyOwner()  # type: ignore[assignment]

            with self.assertRaisesRegex(RuntimeError, "archiver wait failed"):
                asyncio.run(
                    runner._teardown_run_resources(
                        hb_stop=asyncio.Event(),
                        hb_task=None,
                        installed_signals=[2],
                        loop=_SpyLoop(),  # type: ignore[arg-type]
                        recovered_ok=True,
                        owner=runner._owner,  # type: ignore[arg-type]
                    )
                )

            self.assertIn("remove_sig_2", events)
            self.assertIn("async_store_close", events)
            self.assertIn("archiver_close", events)
            self.assertIn("owner_release", events)
            self.assertIsNone(runner._async_store)
            self.assertIsNone(runner._owner)

    def test_pending_block_commits_blocks_concurrent_claim_while_commit_inflight(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_block_race_") as td:
            tmp = Path(td)
            store, _, _ = _init_dyn_store(tmp, num_units=3, concurrency=2, max_retries_per_job=1, stop_on_invalid=True)

            commit_entered = threading.Event()
            slot1_entered_claim = threading.Event()
            release_commit = threading.Event()
            claimed_jobs: list[str] = []
            orig_commit_outcome = store.commit_outcome

            def _slow_block_commit(owner: Any, plan: Any, **kwargs: Any) -> CommittedEvent:
                if plan.block_run:
                    commit_entered.set()
                    # Wait until slot_01 has actually entered _claim_next_attempt while block commit is in flight
                    slot1_entered_claim.wait(timeout=5.0)
                    release_commit.wait(timeout=5.0)
                return orig_commit_outcome(owner, plan, **kwargs)

            store.commit_outcome = _slow_block_commit  # type: ignore[method-assign]

            class _RaceExec:
                async def open_slot(self, spec: Any) -> SlotHandle:
                    return SlotHandle(
                        slot_id=spec.slot_id,
                        slot_index=spec.slot_index,
                        gpu=spec.gpu,
                        log_path=spec.log_path,
                    )

                async def close_slot(self, handle: SlotHandle) -> CleanupResult:
                    return CleanupResult(confirmed=True)

                async def run_attempt(self, slot: SlotHandle, att: Any, on_ev: Any) -> RawOutcome:
                    claimed_jobs.append(att.job_id)
                    await on_ev(ExecutionEvent(kind="spawning", port=26000))
                    await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                    (att.scratch_dir / "runs" / "s1").mkdir(parents=True, exist_ok=True)
                    (att.scratch_dir / "runs" / "s1" / "result.json").write_text(
                        json.dumps(
                            {
                                "schema_version": 2,
                                "task": att.unit_key,
                                "seed": att.seed,
                                "accepted": False,
                                "task_success": None,
                                "retryable": True,
                                "failure_category": "provider_transport",
                            }
                        )
                    )
                    return RawOutcome(exit_code=75, cleanup_confirmed=True, elapsed_s=0.05)

            runner = DynamicBatchRunner(
                store=store,
                executor=_RaceExec(),  # type: ignore[arg-type]
                runner_config=DynamicRunnerConfig(heartbeat_interval_s=60.0),
                random_source=lambda: 0.5,
            )
            orig_claim = runner._claim_next_attempt
            slot1_gated = False

            async def _gated_claim(owner: Any, scheduler: Any, slot_handle: Any, config: Any, scratch_root: Any) -> Any:
                nonlocal slot1_gated
                if slot_handle.slot_id == "slot_01" and not slot1_gated:
                    slot1_gated = True
                    loop = asyncio.get_running_loop()
                    # Hold slot_01 until slot_00's run-blocking commit_outcome is actively in-flight on I/O thread
                    await loop.run_in_executor(None, lambda: commit_entered.wait(timeout=5.0))
                    # At this exact point, scheduler.dispatch_blocked is still False, _pending_block_commits == 1
                    slot1_entered_claim.set()
                    threading.Timer(0.1, release_commit.set).start()
                return await orig_claim(owner, scheduler, slot_handle, config, scratch_root)

            runner._claim_next_attempt = _gated_claim  # type: ignore[method-assign]
            snap = asyncio.run(runner.run())
            self.assertEqual(snap["run_state"], "blocked")
            # Crucial invariant: slot_01 entered _claim_next_attempt while dispatch_blocked was still False,
            # yet _pending_block_commits prevented claiming a 2nd job!
            self.assertEqual(len(claimed_jobs), 1)


class TestFinding9PingProviderEnvIsolation(unittest.TestCase):
    def test_probe_ping_one_applies_provider_env_without_mutating_parent_environ(self) -> None:
        sse_body = (
            "event: response.completed\n"
            + "data: "
            + json.dumps(
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_ping_1",
                        "status": "completed",
                        "output": [{"type": "message", "content": [{"type": "output_text", "text": "OK"}]}],
                        "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
                    },
                }
            )
            + "\n\n"
        ).encode("utf-8")

        class _PingHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(sse_body)

            def log_message(self, format: str, *args: Any) -> None:
                return None

        server = HTTPServer(("127.0.0.1", 0), _PingHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            env_key = "EXP_RUNNER_AUDIT_PING_ISOLATED_ENV"
            self.assertNotIn(env_key, os.environ)
            model_cfg = {
                "model": "gpt-test",
                "provider_profile": "passthrough.responses",
                "provider_url": f"http://127.0.0.1:{port}/v1",
                "api_key_env": env_key,
                "provider_env": {env_key: "isolated-secret-key-xyz", "EXTRA_PING_FLAG": "enabled_in_child"},
            }
            captured_envs: list[dict[str, str]] = []
            orig_subproc_run = subprocess.run

            def _spy_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
                if isinstance(kwargs.get("env"), dict):
                    captured_envs.append(dict(kwargs["env"]))
                return orig_subproc_run(*args, **kwargs)

            with patch("exp_runner.model_check.subprocess.run", side_effect=_spy_run):
                res = _probe_ping_one("test_ping", model_cfg, {}, timeout_s=15.0)

            self.assertEqual(res["status"], "ok", res)
            self.assertEqual(res["http_status"], 200)
            self.assertEqual(res["tokens"], 7)
            self.assertEqual(len(captured_envs), 1)
            self.assertEqual(captured_envs[0].get(env_key), "isolated-secret-key-xyz")
            self.assertEqual(captured_envs[0].get("EXTRA_PING_FLAG"), "enabled_in_child")
            self.assertNotIn(env_key, os.environ)
            self.assertNotIn("EXTRA_PING_FLAG", os.environ)
        finally:
            server.shutdown()
            server.server_close()


class TestFinding10HardeningFixes(unittest.TestCase):
    def test_worker_list_attempt_dirs_ignores_non_numeric_siblings(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_worker_att_") as td:
            root = Path(td)
            (root / "attempt_001").mkdir()
            (root / "attempt_002").mkdir()
            (root / "attempt_backup").mkdir()
            (root / "attempt_tmp_old").mkdir()

            ordered = _list_attempt_dirs_ordered(root)
            self.assertEqual([p.name for p in ordered], ["attempt_001", "attempt_002"])
            next_dir = _allocate_next_attempt_dir(root)
            self.assertEqual(next_dir.name, "attempt_003")

    def test_cleanup_discover_skips_recycled_pid_with_mismatched_identity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p4_cleanup_pid_") as td:
            scratch = Path(td)
            dep_dir = scratch / "runs" / "sess_1"
            dep_dir.mkdir(parents=True)
            my_pid = os.getpid()
            my_id = process_identity(my_pid)
            self.assertIsNotNone(my_id)

            # Mismatched process_identity -> MUST skip (recycled PID protection)
            (dep_dir / "deployment.json").write_text(
                json.dumps({"owned": True, "pid": my_pid, "process_identity": "999999999999999", "role": "sim"}),
                encoding="utf-8",
            )
            self.assertEqual(discover_owned_services_from_deployments(scratch), [])

            # Matching identity -> discovered
            (dep_dir / "deployment.json").write_text(
                json.dumps({"owned": True, "pid": my_pid, "identity": my_id, "role": "sim"}),
                encoding="utf-8",
            )
            found = discover_owned_services_from_deployments(scratch)
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0].pid, my_pid)
            self.assertEqual(found[0].identity, my_id)

    def test_inheritance_normalize_tags_rejects_scalar_parent_tags(self) -> None:
        with self.assertRaises(ConfigInheritanceError):
            _normalize_tags({"tags": "scalar_tag"}, {"tags_append": ["extra"]})
        with self.assertRaises(ConfigInheritanceError):
            _normalize_tags({"tags": 42}, {"tags_append": ["extra"]})

    def test_projector_infer_cleanup_confirmed_false_when_orphans_present(self) -> None:
        orphan = OrphanSignal(
            job_id="task_0_repeat00",
            attempt_id="attempt_001",
            container_name="sim-orphan-1",
            role="sim",
        )
        probe = _FakeLivenessProbe(host_id="host-1", alive_containers={"sim-orphan-1"})
        self.assertFalse(
            _infer_cleanup_confirmed(
                {"cleanup_confirmed": True},
                attempt_predates_reboot=False,
                host_matches=True,
                liveness="strict_host_and_docker",
                probe=probe,
                att_orphans=[orphan],
            )
        )

        # Full end-to-end projection with a live docker orphan on an unsealed attempt
        with tempfile.TemporaryDirectory(prefix="p4_docker_orphan_") as td:
            tmp = Path(td)
            _, run_dir, manifest = _init_dyn_store(tmp, num_units=1)
            manifest["host_identity"] = {"machine_id": "host-1", "boot_id": "boot-1"}
            write_json_durable(run_dir / "manifest.json", manifest)
            att_dir = run_dir / "episodes" / "task_0_repeat00" / "attempt_001"
            att_dir.mkdir(parents=True, exist_ok=True)
            write_json_durable(
                att_dir / "status.json",
                {
                    "state": "running",
                    "slot_id": "slot_00",
                    "run_generation": 1,
                    "cleanup_confirmed": True,
                    "owned_services": [{"kind": "docker_container", "container_name": "sim-orphan-1", "role": "sim"}],
                },
            )

            snap = project_dynamic_run(
                run_dir,
                liveness="strict_host_and_docker",
                liveness_probe=probe,
                trust_consistent_views=False,
            )
            self.assertEqual(len(snap.orphans), 1)
            att = snap.jobs_by_id["task_0_repeat00"].attempts[0]
            self.assertFalse(att.cleanup_confirmed)
            self.assertEqual(snap.jobs_by_id["task_0_repeat00"].state, "NEEDS_REVIEW")


if __name__ == "__main__":
    unittest.main()
