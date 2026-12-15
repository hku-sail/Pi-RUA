"""Phase C tests: Full crash-injection recovery matrix, retry/backoff/circuit-breaker/isolation, resume ops, orphan/SIGKILL/PID-reuse, and I/O backpressure (§9.2)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from exp_runner.archive import ArchiveReceipt, FinishedAttempt, LocalRawArchiver, OutputArchiveReceipt
from exp_runner.outcome import OUTCOME_POLICY_VERSION, OutcomeDecision
from exp_runner.run_store import (
    ActiveOrphanProcessError,
    AttemptStore,
    HostIdentity,
    RunOwnershipError,
    write_json_durable,
)
from exp_runner.slot_runner import (
    AttemptContext,
    CleanupResult,
    DynamicBatchRunner,
    ExecutionEvent,
    RawOutcome,
    SlotHandle,
    SlotSpec,
)
from exp_runner.utils import pid_alive, read_json_strict
from exp_runner.worklist import ClaimProposal, OutcomeTransitionPlan, WorklistConfig


class FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _prepare_run(
    tmp: Path,
    *,
    units: list[dict] | None = None,
    repeats: int = 1,
    concurrency: int = 1,
    max_retries_per_job: int = 2,
    retry_backoff_s: tuple[float, ...] = (0.01, 0.02),
    max_consecutive_invalid: int = 6,
    stop_on_invalid: bool = False,
    max_slot_failures: int = 2,
    allow_automatic_retry: bool | None = True,
    host_identity: HostIdentity | None = None,
) -> tuple[AttemptStore, Path, Path]:
    run_dir = tmp / "run_c"
    lock_dir = tmp / "locks"
    scratch_root = tmp / "scratch"
    if units is None:
        units = [{"unit_key": "t0", "id": "t0", "suite": "s0", "seed": 0, "max_steps": 100}]
    wc = WorklistConfig(
        scheduler="dynamic_worklist",
        concurrency=concurrency,
        max_retries_per_job=max_retries_per_job,
        retry_backoff_s=retry_backoff_s,
        max_consecutive_invalid=max_consecutive_invalid,
        stop_on_invalid=stop_on_invalid,
        max_slot_failures=max_slot_failures,
    )
    store, _, _ = AttemptStore.prepare_dynamic_run(
        run_dir=run_dir,
        exp_name="phase_c",
        description="phase c recovery test",
        tags=["pilot"],
        runtime_cfg={"scratch_root": str(scratch_root), "lock_dir": str(lock_dir), "planner_python": sys.executable},
        benchmark_cfg={"name": "libero", "integration": "robouse", "native_python": sys.executable},
        taskset_cfg={"name": "ts", "mode": "pinned_task_dirs"},
        protocol_cfg={"name": "direct_rgb_nohint"},
        model_cfg={"model": "deepseek-chat", "provider_profile": "passthrough.responses", "api_key_env": "TEST_KEY"},
        units=units,
        repeats=repeats,
        gpus=[0],
        base_port=23000,
        requested_concurrency=concurrency,
        worklist_config=wc,
        evidence={"harness_version": "test"},
        host_identity=host_identity,
        allow_automatic_retry_override=allow_automatic_retry,
        lock_dir=lock_dir,
    )
    return store, run_dir, scratch_root / run_dir.name


def _write_result_json(
    root_dir: Path,
    *,
    sess_name: str = "robouse_sess",
    task: str = "t0",
    seed: int = 0,
    integration: str = "robouse",
    accepted: bool = True,
    task_success: bool | None = True,
    retryable: bool = False,
    failure_category: str | None = None,
    contract_version: int = 2,
) -> tuple[Path, str]:
    sdir = root_dir / "runs" / sess_name
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "trajectory.jsonl").write_text('{"type":"SessionOpened"}\n', encoding="utf-8")
    rec = {
        "outcome_contract_version": contract_version,
        "accepted": accepted,
        "task_success": task_success,
        "retryable": retryable,
        "failure_category": failure_category,
        "task": task,
        "seed": seed,
        "integration": integration,
    }
    raw = json.dumps(rec, indent=2).encode("utf-8")
    rpath = sdir / "result.json"
    rpath.write_bytes(raw)
    return rpath, hashlib.sha256(raw).hexdigest()


class ScriptedExecutor:
    """Deterministic controllable SlotExecutor driven by per-(job_id, attempt_number) handler."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[tuple[str, str, str]] = []

    async def open_slot(self, spec: SlotSpec) -> SlotHandle:
        return SlotHandle(slot_id=spec.slot_id, slot_index=spec.slot_index, gpu=spec.gpu, log_path=spec.log_path)

    async def run_attempt(self, slot: SlotHandle, attempt: AttemptContext, on_event) -> RawOutcome:
        self.calls.append((slot.slot_id, attempt.job_id, attempt.attempt_id))
        return await self._handler(slot, attempt, on_event)

    async def cancel_attempt(self, slot: SlotHandle, *, reason: str, escalate: bool = False) -> CleanupResult:
        return CleanupResult(confirmed=True)

    async def close_slot(self, slot: SlotHandle) -> CleanupResult:
        return CleanupResult(confirmed=True)


class PhaseCRecoveryAndFaultTests(unittest.TestCase):
    def test_crash_commit_points_all_eight_points(self) -> None:
        # (a) Crash right after reservation BEFORE mark_spawning()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            store, run_dir, scratch_base = _prepare_run(tmp / "a", max_retries_per_job=1)
            sc = scratch_base / "t0_repeat00-attempt_001"
            sc.mkdir(parents=True)
            with store.acquire_owner() as owner:
                prop = ClaimProposal(
                    slot_id="slot_00", job_id="t0_repeat00", attempt_id="attempt_001", attempt_number=1,
                    unit_key="t0", raw_task_id="t0", suite="s0", seed=0, repeat=0, max_steps=100,
                    run_generation=owner.run_generation, reserved_attempts_after=1, attempt_limit=2,
                )
                store.reserve(owner, prop, scratch_dir=sc, gpu=0)
            # Simulated crash right here! Resume without flags -> BLOCKED (pre_start_coordinator_crash_before_spawn), budget counted (1 of 2 used)
            exec_no = ScriptedExecutor(lambda s, a, e: None)
            snap1 = asyncio.run(DynamicBatchRunner(store=store, executor=exec_no).run(resume_mode=True))
            self.assertEqual(len(exec_no.calls), 0)
            self.assertEqual(snap1["jobs"]["t0_repeat00"]["state"], "BLOCKED")
            self.assertEqual(snap1["jobs"]["t0_repeat00"]["reserved_attempts"], 1)
            self.assertEqual(snap1["jobs"]["t0_repeat00"]["remaining_attempts"], 1)

            # Explicit --retry-blocked unblocks pre-start crash before spawn and succeeds on attempt_002!
            async def _ok_handler(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=23000))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                _write_result_json(att.scratch_dir, task=att.raw_task_id, seed=att.seed, accepted=True, task_success=True)
                return RawOutcome(exit_code=0, cleanup_confirmed=True)

            exec_ok = ScriptedExecutor(_ok_handler)
            snap2 = asyncio.run(
                DynamicBatchRunner(store=store, executor=exec_ok).run(
                    resume_mode=True, target_jobs=("t0_repeat00",), retry_blocked=True, reason="confirmed pre-start crash"
                )
            )
            self.assertEqual(snap2["run_state"], "completed")
            self.assertEqual(snap2["jobs"]["t0_repeat00"]["selected_attempt_id"], "attempt_002")

        # (b) Crash BETWEEN mark_spawning() and record_process() -> NEEDS_REVIEW (never auto-replayed!)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            store, run_dir, scratch_base = _prepare_run(tmp / "b", max_retries_per_job=2)
            sc = scratch_base / "t0_repeat00-attempt_001"
            sc.mkdir(parents=True)
            with store.acquire_owner() as owner:
                prop = ClaimProposal(
                    slot_id="slot_00", job_id="t0_repeat00", attempt_id="attempt_001", attempt_number=1,
                    unit_key="t0", raw_task_id="t0", suite="s0", seed=0, repeat=0, max_steps=100,
                    run_generation=owner.run_generation, reserved_attempts_after=1, attempt_limit=3,
                )
                store.reserve(owner, prop, scratch_dir=sc, gpu=0)
                store.mark_spawning(owner, prop.job_id, prop.attempt_id, port=23000)
            exec_no = ScriptedExecutor(lambda s, a, e: None)
            snap = asyncio.run(DynamicBatchRunner(store=store, executor=exec_no).run(resume_mode=True))
            self.assertEqual(len(exec_no.calls), 0)
            self.assertEqual(snap["run_state"], "needs_review")
            self.assertEqual(snap["jobs"]["t0_repeat00"]["state"], "NEEDS_REVIEW")
            self.assertEqual(snap["jobs"]["t0_repeat00"]["review_reason"], "spawn_registration_window_uncertain")

        # (c) Crash AFTER valid result.json in scratch, BEFORE outcome.json (even when status says interrupted!)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            store, run_dir, scratch_base = _prepare_run(tmp / "c", max_retries_per_job=2)
            sc = scratch_base / "t0_repeat00-attempt_001"
            _write_result_json(sc, task="t0", seed=0, accepted=True, task_success=True)
            with store.acquire_owner() as owner:
                prop = ClaimProposal(
                    slot_id="slot_00", job_id="t0_repeat00", attempt_id="attempt_001", attempt_number=1,
                    unit_key="t0", raw_task_id="t0", suite="s0", seed=0, repeat=0, max_steps=100,
                    run_generation=owner.run_generation, reserved_attempts_after=1, attempt_limit=3,
                )
                store.reserve(owner, prop, scratch_dir=sc, gpu=0)
                st_path = store.attempt_dir(prop.job_id, prop.attempt_id) / "status.json"
                st = read_json_strict(st_path)
                st.update(state="interrupted", cancelled=True, spawn_attempted=True, pid_registered=True, pgid=9999999)
                write_json_durable(st_path, st)
            exec_no = ScriptedExecutor(lambda s, a, e: None)
            snap = asyncio.run(DynamicBatchRunner(store=store, executor=exec_no).run(resume_mode=True))
            self.assertEqual(len(exec_no.calls), 0, "Valid result in scratch must seal COMPLETED_VALID and NEVER re-run")
            self.assertEqual(snap["run_state"], "completed")
            self.assertEqual(snap["jobs"]["t0_repeat00"]["selected_attempt_id"], "attempt_001")
            self.assertTrue((store.attempt_dir("t0_repeat00", "attempt_001") / "outcome.json").is_file())
            self.assertTrue((store.attempt_dir("t0_repeat00", "attempt_001") / "archive_commit.json").is_file())
            self.assertFalse(sc.exists())

        # (d) Crash AFTER outcome.json written, BEFORE status.json updated (`status.json` still "running")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            store, run_dir, scratch_base = _prepare_run(tmp / "d", max_retries_per_job=1)
            sc = scratch_base / "t0_repeat00-attempt_001"
            _, digest = _write_result_json(sc, task="t0", seed=0, accepted=True, task_success=False, failure_category="agent_stopped_early")
            with store.acquire_owner() as owner:
                prop = ClaimProposal(
                    slot_id="slot_00", job_id="t0_repeat00", attempt_id="attempt_001", attempt_number=1,
                    unit_key="t0", raw_task_id="t0", suite="s0", seed=0, repeat=0, max_steps=100,
                    run_generation=owner.run_generation, reserved_attempts_after=1, attempt_limit=2,
                )
                store.reserve(owner, prop, scratch_dir=sc, gpu=0)
                adir = store.attempt_dir(prop.job_id, prop.attempt_id)
                st = read_json_strict(adir / "status.json")
                st.update(state="running", spawn_attempted=True, pid_registered=True, pgid=9999999)
                write_json_durable(adir / "status.json", st)
                # Write outcome.json directly without updating status.json
                dec = OutcomeDecision(classification="task_failure", retry_permission="deny", source_result_sha256=digest)
                write_json_durable(
                    adir / "outcome.json",
                    {
                        "schema_version": 2, "policy_version": OUTCOME_POLICY_VERSION, "run_id": owner.run_id,
                        "job_id": prop.job_id, "attempt_id": prop.attempt_id, "attempt_number": 1,
                        "slot_id": "slot_00", "run_generation": 1, "commit_seq": 1, "attempt_state": "finished",
                        "cleanup_confirmed": True, "has_execution_activity": True, "decision": dec.to_dict(),
                    },
                )
            exec_no = ScriptedExecutor(lambda s, a, e: None)
            snap = asyncio.run(DynamicBatchRunner(store=store, executor=exec_no).run(resume_mode=True))
            self.assertEqual(len(exec_no.calls), 0, "Valid task_failure must NEVER re-run")
            self.assertEqual(snap["run_state"], "completed")
            self.assertEqual(snap["counts"]["task_failure_jobs"], 1)
            self.assertEqual(read_json_strict(store.attempt_dir("t0_repeat00", "attempt_001") / "status.json")["state"], "finished")

        # (e) Partial archive copy artifacts.partial.* left behind -> cleaned & re-copied
        # (f) artifacts/ already published without archive_commit.json -> verified & compensated without re-running
        # (g) archive_commit.json written without deleting scratch -> scratch cleaned
        # (h) Valid outcome.json + missing artifacts/ + missing scratch -> stays COMPLETED_VALID, marked source_lost, NEVER re-runs!
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            units = [{"unit_key": f"u{i}", "id": f"u{i}", "suite": "s", "seed": 0, "max_steps": 100} for i in range(4)]
            store, run_dir, scratch_base = _prepare_run(tmp / "efgh", units=units, repeats=1, concurrency=2)
            with store.acquire_owner() as owner:
                for i in range(4):
                    jid = f"u{i}_repeat00"
                    sc = scratch_base / f"{jid}-attempt_001"
                    _, dig = _write_result_json(sc, task=f"u{i}", seed=0, accepted=True, task_success=True)
                    prop = ClaimProposal(
                        slot_id="slot_00", job_id=jid, attempt_id="attempt_001", attempt_number=1,
                        unit_key=f"u{i}", raw_task_id=f"u{i}", suite="s", seed=0, repeat=0, max_steps=100,
                        run_generation=owner.run_generation, reserved_attempts_after=1, attempt_limit=3,
                    )
                    store.reserve(owner, prop, scratch_dir=sc, gpu=0)
                    plan = OutcomeTransitionPlan(
                        job_id=jid, attempt_id="attempt_001", commit_seq=i + 1,
                        decision=OutcomeDecision(classification="success", retry_permission="deny", source_result_sha256=dig),
                        target_job_state="COMPLETED_VALID",
                    )
                    store.commit_outcome(owner, plan, slot_id="slot_00", attempt_state="finished", cleanup_confirmed=True, has_execution_activity=True)
                    adir = store.attempt_dir(jid, "attempt_001")
                    if i == 0:
                        # (e) Partial copy dir left behind
                        (adir / "artifacts.partial.deadbeef").mkdir(parents=True)
                        (adir / "artifacts.partial.deadbeef" / "junk.txt").write_text("partial")
                    elif i == 1:
                        # (f) artifacts/ published, archive_commit.json missing
                        shutil.copytree(sc, adir / "artifacts")
                    elif i == 2:
                        # (g) archive_commit.json written, scratch still lingering!
                        shutil.copytree(sc, adir / "artifacts")
                        rec = ArchiveReceipt(
                            job_id=jid, attempt_id="attempt_001", slot_id="slot_00",
                            outputs={"raw": OutputArchiveReceipt(output_type="raw", state="committed", artifact_dir=str(adir / "artifacts"), file_count=2, result_sha256=dig)},
                        )
                        store.commit_archive(owner, rec, required_outputs=("raw",), scratch_cleaned=False)
                    elif i == 3:
                        # (h) Valid outcome + BOTH scratch and artifacts lost!
                        shutil.rmtree(sc)

            exec_no = ScriptedExecutor(lambda s, a, e: None)
            snap = asyncio.run(DynamicBatchRunner(store=store, executor=exec_no).run(resume_mode=True))
            self.assertEqual(len(exec_no.calls), 0, "None of the 4 valid jobs may ever re-run!")
            self.assertEqual(snap["counts"]["valid_jobs"], 4)
            self.assertEqual(snap["counts"]["success_jobs"], 4)
            # u0, u1, u2 committed & scratch cleaned; u3 marked source_lost & job kept COMPLETED_VALID!
            for i in range(3):
                adir = store.attempt_dir(f"u{i}_repeat00", "attempt_001")
                self.assertEqual(read_json_strict(adir / "archive_commit.json")["outputs"]["raw"]["state"], "committed")
                self.assertFalse((scratch_base / f"u{i}_repeat00-attempt_001").exists())
                self.assertFalse(list(adir.glob("artifacts.partial.*")))
            u3_commit = read_json_strict(store.attempt_dir("u3_repeat00", "attempt_001") / "archive_commit.json")
            self.assertEqual(u3_commit["outputs"]["raw"]["state"], "source_lost")
            self.assertEqual(snap["jobs"]["u3_repeat00"]["state"], "COMPLETED_VALID")
            self.assertEqual(snap["jobs"]["u3_repeat00"]["selected_attempt_id"], "attempt_001")
            self.assertEqual(snap["run_state"], "blocked")  # Required archive missing -> not clean completed

    def test_conflicting_valid_outcomes_never_pick_successful_one(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            store, _, scratch_base = _prepare_run(tmp, max_retries_per_job=2)
            with store.acquire_owner() as owner:
                for num, succ in ((1, False), (2, True)):
                    aid = f"attempt_{num:03d}"
                    sc = scratch_base / f"t0_repeat00-{aid}"
                    _, dig = _write_result_json(sc, task="t0", seed=0, accepted=True, task_success=succ, failure_category=None if succ else "agent_stopped_early")
                    prop = ClaimProposal(
                        slot_id="slot_00", job_id="t0_repeat00", attempt_id=aid, attempt_number=num,
                        unit_key="t0", raw_task_id="t0", suite="s0", seed=0, repeat=0, max_steps=100,
                        run_generation=owner.run_generation, reserved_attempts_after=num, attempt_limit=3,
                    )
                    store.reserve(owner, prop, scratch_dir=sc, gpu=0)
                    plan = OutcomeTransitionPlan(
                        job_id="t0_repeat00", attempt_id=aid, commit_seq=num,
                        decision=OutcomeDecision(classification="success" if succ else "task_failure", retry_permission="deny", source_result_sha256=dig),
                        target_job_state="COMPLETED_VALID",
                    )
                    store.commit_outcome(owner, plan, slot_id="slot_00", attempt_state="finished", cleanup_confirmed=True, has_execution_activity=True)

            exec_no = ScriptedExecutor(lambda s, a, e: None)
            snap = asyncio.run(DynamicBatchRunner(store=store, executor=exec_no).run(resume_mode=True))
            self.assertEqual(len(exec_no.calls), 0)
            self.assertEqual(snap["run_state"], "needs_review")
            self.assertEqual(snap["jobs"]["t0_repeat00"]["state"], "NEEDS_REVIEW")
            self.assertIsNone(snap["jobs"]["t0_repeat00"]["selected_attempt_id"])
            self.assertEqual(snap["jobs"]["t0_repeat00"]["review_reason"], "conflicting_valid_outcomes")

    def test_retry_backoff_recovery_clamping_add_attempts_idempotency_and_retry_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. End-to-end auto retry until EXHAUSTED_INVALID, then idempotent --add-attempts 1 -> succeeds!
            store, _, _ = _prepare_run(tmp / "r1", max_retries_per_job=2, retry_backoff_s=(0.01, 0.02))

            async def _fail_3_then_succeed(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=23000))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                if att.attempt_number <= 3:
                    _write_result_json(
                        att.scratch_dir, task=att.raw_task_id, seed=att.seed,
                        accepted=False, task_success=None, retryable=True, failure_category="provider_transport",
                    )
                    return RawOutcome(exit_code=75, cleanup_confirmed=True)
                _write_result_json(att.scratch_dir, task=att.raw_task_id, seed=att.seed, accepted=True, task_success=True)
                return RawOutcome(exit_code=0, cleanup_confirmed=True)

            ex1 = ScriptedExecutor(_fail_3_then_succeed)
            snap1 = asyncio.run(DynamicBatchRunner(store=store, executor=ex1, random_source=lambda: 0.5).run())
            self.assertEqual(len(ex1.calls), 3)
            self.assertEqual(snap1["run_state"], "completed")
            self.assertTrue(snap1["completed_with_invalid"])
            self.assertEqual(snap1["jobs"]["t0_repeat00"]["state"], "EXHAUSTED_INVALID")
            self.assertEqual(snap1["counts"]["invalid_attempts"], 3)

            # Plain resume does NOT refresh budget!
            ex_plain = ScriptedExecutor(_fail_3_then_succeed)
            snap_plain = asyncio.run(DynamicBatchRunner(store=store, executor=ex_plain).run(resume_mode=True))
            self.assertEqual(len(ex_plain.calls), 0)
            self.assertEqual(snap_plain["jobs"]["t0_repeat00"]["state"], "EXHAUSTED_INVALID")

            # Explicit --add-attempts 1 with fixed op_id -> runs attempt_004 and succeeds!
            ex2 = ScriptedExecutor(_fail_3_then_succeed)
            snap2 = asyncio.run(
                DynamicBatchRunner(store=store, executor=ex2).run(
                    resume_mode=True, target_jobs=("t0_repeat00",), add_attempts=1, reason="provider recovered", op_id="op_add_1"
                )
            )
            self.assertEqual(len(ex2.calls), 1)
            self.assertEqual(ex2.calls[0][2], "attempt_004")
            self.assertEqual(snap2["run_state"], "completed")
            self.assertFalse(snap2["completed_with_invalid"])
            self.assertEqual(snap2["jobs"]["t0_repeat00"]["selected_attempt_id"], "attempt_004")

            # Re-applying exact same op_id on recovery is idempotent (extra_attempts stays 1, not 2!)
            with store.acquire_owner() as ow:
                rep = store.recover(ow)
                self.assertEqual(rep.state.jobs[0].extra_attempts, 1)

            # 2. Recovery mid-RETRY_WAIT clamps backoff to [0, sampled_backoff_s] on backward wall-clock jump
            store_bw, _, sc_bw = _prepare_run(tmp / "bw", max_retries_per_job=2, retry_backoff_s=(20.0, 40.0))
            with store_bw.acquire_owner() as ow:
                sc = sc_bw / "t0_repeat00-attempt_001"
                _, dig = _write_result_json(
                    sc, task="t0", seed=0, accepted=False, task_success=None, retryable=True, failure_category="provider_transport"
                )
                prop = ClaimProposal(
                    slot_id="slot_00", job_id="t0_repeat00", attempt_id="attempt_001", attempt_number=1,
                    unit_key="t0", raw_task_id="t0", suite="s0", seed=0, repeat=0, max_steps=100,
                    run_generation=ow.run_generation, reserved_attempts_after=1, attempt_limit=3,
                )
                store_bw.reserve(ow, prop, scratch_dir=sc, gpu=0)
                plan = OutcomeTransitionPlan(
                    job_id="t0_repeat00", attempt_id="attempt_001", commit_seq=1,
                    decision=OutcomeDecision(classification="invalid", retry_permission="allow", failure_code="provider_transport", source_result_sha256=dig),
                    target_job_state="RETRY_WAIT",
                    sampled_backoff_s=20.0,
                    retry_until_utc=5000.0,  # Far in future (simulated wall-clock jump backward!)
                )
                store_bw.commit_outcome(ow, plan, slot_id="slot_00", attempt_state="finished", cleanup_confirmed=True, has_execution_activity=True)
            with store_bw.acquire_owner() as ow2:
                rep_bw = store_bw.recover(ow2, now_mono=1000.0, now_wall_utc=4000.0)
                j = rep_bw.state.jobs[0]
                self.assertEqual(j.state, "RETRY_WAIT")
                # Clamped to sampled_backoff_s (20.0), NOT 1000.0!
                self.assertAlmostEqual((j.retry_deadline_mono or 0.0) - 1000.0, 20.0)

            # 3. --add-attempts MUST NOT bypass retry_permission="deny" (integration allow_automatic_retry=False)
            store_robolab, _, _ = _prepare_run(tmp / "rl", max_retries_per_job=1, allow_automatic_retry=False)

            async def _retryable_err(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=23000))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                _write_result_json(
                    att.scratch_dir, task=att.raw_task_id, seed=att.seed,
                    accepted=False, task_success=None, retryable=True, failure_category="provider_transport",
                )
                return RawOutcome(exit_code=75, cleanup_confirmed=True)

            ex_rl1 = ScriptedExecutor(_retryable_err)
            snap_rl1 = asyncio.run(DynamicBatchRunner(store=store_robolab, executor=ex_rl1).run())
            self.assertEqual(len(ex_rl1.calls), 1)
            self.assertEqual(snap_rl1["jobs"]["t0_repeat00"]["state"], "BLOCKED")

            ex_rl2 = ScriptedExecutor(_retryable_err)
            snap_rl2 = asyncio.run(
                DynamicBatchRunner(store=store_robolab, executor=ex_rl2).run(
                    resume_mode=True, target_jobs=("t0_repeat00",), add_attempts=2, retry_blocked=True, reason="try bypass"
                )
            )
            self.assertEqual(len(ex_rl2.calls), 0, "Integration allow_automatic_retry=False MUST NOT be bypassed!")
            self.assertEqual(snap_rl2["jobs"]["t0_repeat00"]["state"], "BLOCKED")

    def test_archive_only_mode_compensates_without_executing_pending_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            units = [
                {"unit_key": "u0", "id": "u0", "suite": "s", "seed": 0, "max_steps": 100},
                {"unit_key": "u1", "id": "u1", "suite": "s", "seed": 0, "max_steps": 100},
            ]
            store, run_dir, scratch_base = _prepare_run(tmp, units=units, repeats=1, concurrency=1)
            sc = scratch_base / "u0_repeat00-attempt_001"
            _, dig = _write_result_json(sc, task="u0", seed=0, accepted=True, task_success=True)
            with store.acquire_owner() as ow:
                prop = ClaimProposal(
                    slot_id="slot_00", job_id="u0_repeat00", attempt_id="attempt_001", attempt_number=1,
                    unit_key="u0", raw_task_id="u0", suite="s", seed=0, repeat=0, max_steps=100,
                    run_generation=ow.run_generation, reserved_attempts_after=1, attempt_limit=3,
                )
                store.reserve(ow, prop, scratch_dir=sc, gpu=0)
                plan = OutcomeTransitionPlan(
                    job_id="u0_repeat00", attempt_id="attempt_001", commit_seq=1,
                    decision=OutcomeDecision(classification="success", retry_permission="deny", source_result_sha256=dig),
                    target_job_state="COMPLETED_VALID",
                )
                store.commit_outcome(ow, plan, slot_id="slot_00", attempt_state="finished", cleanup_confirmed=True, has_execution_activity=True)

            exec_no = ScriptedExecutor(lambda s, a, e: None)
            snap = asyncio.run(DynamicBatchRunner(store=store, executor=exec_no).run(archive_only=True))
            self.assertEqual(len(exec_no.calls), 0, "archive_only MUST NEVER execute pending jobs")
            self.assertEqual(snap["counts"]["archive_pending"], 0)
            self.assertEqual(snap["counts"]["valid_jobs"], 1)
            self.assertEqual(snap["counts"]["pending_jobs"], 1)
            self.assertFalse(sc.exists())
            exit_doc = read_json_strict(run_dir / "exit_codes.json")
            self.assertEqual(exit_doc["latest_exit_code"], 0)

    def test_failure_scopes_slot_isolation_job_config_provider_block_and_stop_on_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Bad slot isolated after max_slot_failures=2 even while slot_01 succeeds; slot_01 finishes all jobs!
            units = [{"unit_key": f"u{i}", "id": f"u{i}", "suite": "s", "seed": 0, "max_steps": 100} for i in range(4)]
            store_iso, _, _ = _prepare_run(
                tmp / "iso", units=units, repeats=1, concurrency=2,
                max_retries_per_job=2, retry_backoff_s=(0.01,), max_slot_failures=2, max_consecutive_invalid=10,
            )

            async def _bad_slot00(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=23000 + slot.slot_index))
                if slot.slot_id == "slot_00":
                    return RawOutcome(
                        exit_code=1, spawn_succeeded=False, pid_registered=False, confirmed_not_started=True,
                        pre_start_failure_code="pre_start_port_conflict", cleanup_confirmed=True,
                    )
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                _write_result_json(att.scratch_dir, task=att.raw_task_id, seed=att.seed, accepted=True, task_success=True)
                return RawOutcome(exit_code=0, cleanup_confirmed=True)

            snap_iso = asyncio.run(DynamicBatchRunner(store=store_iso, executor=ScriptedExecutor(_bad_slot00)).run())
            self.assertEqual(snap_iso["run_state"], "completed")
            self.assertEqual(snap_iso["counts"]["success_jobs"], 4)
            self.assertFalse(snap_iso["slots"]["slot_00"]["healthy"])
            self.assertTrue(snap_iso["slots"]["slot_01"]["healthy"])

            # 2. Job-scoped task_config_error blocks ONLY u0; u1 still succeeds!
            units2 = [{"unit_key": f"u{i}", "id": f"u{i}", "suite": "s", "seed": 0, "max_steps": 100} for i in range(2)]
            store_jc, _, _ = _prepare_run(tmp / "jc", units=units2, repeats=1, concurrency=1, max_retries_per_job=2)

            async def _job_cfg_err(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=23000))
                if att.unit_key == "u0":
                    return RawOutcome(
                        exit_code=1, spawn_succeeded=False, pid_registered=False, confirmed_not_started=True,
                        pre_start_failure_code="task_config_error", cleanup_confirmed=True,
                    )
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                _write_result_json(att.scratch_dir, task=att.raw_task_id, seed=att.seed, accepted=True, task_success=True)
                return RawOutcome(exit_code=0, cleanup_confirmed=True)

            snap_jc = asyncio.run(DynamicBatchRunner(store=store_jc, executor=ScriptedExecutor(_job_cfg_err)).run())
            self.assertEqual(snap_jc["jobs"]["u0_repeat00"]["state"], "BLOCKED")
            self.assertEqual(snap_jc["jobs"]["u0_repeat00"]["block_scope"], "job")
            self.assertEqual(snap_jc["jobs"]["u1_repeat00"]["state"], "COMPLETED_VALID")
            self.assertFalse(snap_jc["dispatch_blocked"])

            # 3. stop_on_invalid=True stops NEW dispatch while letting in-flight sibling job finish validly!
            units3 = [{"unit_key": f"u{i}", "id": f"u{i}", "suite": "s", "seed": 0, "max_steps": 100} for i in range(3)]
            store_soi, _, _ = _prepare_run(tmp / "soi", units=units3, repeats=1, concurrency=2, stop_on_invalid=True)
            both_started = asyncio.Event()
            u0_done = asyncio.Event()
            started_cnt = 0

            async def _soi_handler(slot, att, on_ev):
                nonlocal started_cnt
                await on_ev(ExecutionEvent(kind="spawning", port=23000 + slot.slot_index))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                started_cnt += 1
                if started_cnt >= 2:
                    both_started.set()
                await asyncio.wait_for(both_started.wait(), timeout=5.0)
                if att.unit_key == "u0":
                    _write_result_json(
                        att.scratch_dir, task="u0", seed=0, accepted=False, task_success=None,
                        retryable=True, failure_category="provider_transport",
                    )
                    u0_done.set()
                    return RawOutcome(exit_code=75, cleanup_confirmed=True)
                await asyncio.wait_for(u0_done.wait(), timeout=5.0)
                await asyncio.sleep(0.05)
                _write_result_json(att.scratch_dir, task=att.raw_task_id, seed=0, accepted=True, task_success=True)
                return RawOutcome(exit_code=0, cleanup_confirmed=True)

            snap_soi = asyncio.run(DynamicBatchRunner(store=store_soi, executor=ScriptedExecutor(_soi_handler)).run())
            self.assertTrue(snap_soi["dispatch_blocked"])
            self.assertEqual(snap_soi["block_reason"], "stop_on_invalid")
            self.assertEqual(snap_soi["jobs"]["u1_repeat00"]["state"], "COMPLETED_VALID")
            self.assertEqual(snap_soi["jobs"]["u2_repeat00"]["state"], "PENDING")

    def test_dual_coordinator_rejected_during_backoff_and_slow_archive_nonblocking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            units = [{"unit_key": f"u{i}", "id": f"u{i}", "suite": "s", "seed": 0, "max_steps": 100} for i in range(2)]
            store, _, _ = _prepare_run(tmp, units=units, repeats=1, concurrency=2, max_retries_per_job=1, retry_backoff_s=(0.25,))

            archive_started = threading.Event()
            allow_archive_finish = threading.Event()
            u1_finished_while_u0_archiving = {"ok": False}
            lock_rejected_during_archive = {"ok": False}
            lock_rejected_during_backoff = {"ok": False}

            class _SlowSlot0Archiver(LocalRawArchiver):
                def _archive_raw_sync(self, attempt: FinishedAttempt, *, already_reserved_key: bool = False):
                    if attempt.job_id == "u0_repeat00" and attempt.attempt_id == "attempt_001":
                        archive_started.set()
                        allow_archive_finish.wait(timeout=5.0)
                    return super()._archive_raw_sync(attempt, already_reserved_key=already_reserved_key)

            async def _handler(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=23000 + slot.slot_index))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                if att.job_id == "u0_repeat00" and att.attempt_number == 1:
                    # Retryable failure -> enters slow archive THEN 0.25s backoff!
                    _write_result_json(
                        att.scratch_dir, task="u0", seed=0, accepted=False, task_success=None,
                        retryable=True, failure_category="provider_transport",
                    )
                    return RawOutcome(exit_code=75, cleanup_confirmed=True)
                if att.job_id == "u1_repeat00":
                    # Wait until u0 is inside slow archive, then prove u1 runs and finishes concurrently!
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(None, lambda: archive_started.wait(timeout=5.0))
                    # Second coordinator attempt during archiving MUST be rejected!
                    try:
                        store.acquire_owner()
                    except RunOwnershipError:
                        lock_rejected_during_archive["ok"] = True
                    _write_result_json(att.scratch_dir, task="u1", seed=0, accepted=True, task_success=True)
                    u1_finished_while_u0_archiving["ok"] = not allow_archive_finish.is_set()
                    allow_archive_finish.set()
                    return RawOutcome(exit_code=0, cleanup_confirmed=True)
                # u0 attempt_002 after backoff
                _write_result_json(att.scratch_dir, task="u0", seed=0, accepted=True, task_success=True)
                return RawOutcome(exit_code=0, cleanup_confirmed=True)

            arch = _SlowSlot0Archiver(max_workers=2)
            try:
                async def _run_with_backoff_probe():
                    runner = DynamicBatchRunner(
                        store=store,
                        executor=ScriptedExecutor(_handler),
                        archiver=arch,
                        random_source=lambda: 0.5,
                    )
                    task = asyncio.create_task(runner.run())
                    # Wait for u0 to finish archiving and enter RETRY_WAIT backoff
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and not task.done():
                        if runner._scheduler and runner._scheduler.jobs["u0_repeat00"].state == "RETRY_WAIT":
                            try:
                                store.acquire_owner()
                            except RunOwnershipError:
                                lock_rejected_during_backoff["ok"] = True
                            break
                        await asyncio.sleep(0.02)
                    return await task

                snap = asyncio.run(_run_with_backoff_probe())
                self.assertEqual(snap["run_state"], "completed")
                self.assertTrue(u1_finished_while_u0_archiving["ok"], "Slow archive on slot_00 blocked slot_01!")
                self.assertTrue(lock_rejected_during_archive["ok"], "Second owner must be rejected during archive!")
                self.assertTrue(lock_rejected_during_backoff["ok"], "Second owner must be rejected during backoff!")
            finally:
                arch.close()

    def test_real_subprocess_sigkill_orphan_detection_pid_reuse_and_valid_result_on_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Real coordinator killed with SIGKILL leaving orphan sleeper -> recover() raises ActiveOrphanProcessError!
            store, run_dir, scratch_base = _prepare_run(tmp / "orphan", max_retries_per_job=1)
            sleeper_pid_file = tmp / "orphan_pid.txt"
            child_script = tmp / "orphan_child.py"
            child_script.write_text(
                f"import os, time\n"
                f"from pathlib import Path\n"
                f"Path({str(sleeper_pid_file)!r}).write_text(str(os.getpid()))\n"
                f"time.sleep(60)\n",
                encoding="utf-8",
            )
            coord_script = tmp / "coord_driver.py"
            coord_script.write_text(
                "import asyncio, sys\n"
                "from exp_runner.port_pool import PortLeasePool\n"
                "from exp_runner.run_store import AttemptStore\n"
                "from exp_runner.slot_runner import ColdStartSubprocessExecutor, DynamicBatchRunner\n"
                f"store = AttemptStore({str(run_dir)!r})\n"
                "pool = PortLeasePool(23500, scan_span=16)\n"
                "ex = ColdStartSubprocessExecutor(pool, poll_interval_s=0.05)\n"
                f"runner = DynamicBatchRunner(store=store, executor=ex, command_builder=lambda u,g,p,r: [sys.executable, {str(child_script)!r}])\n"
                "asyncio.run(runner.run())\n",
                encoding="utf-8",
            )
            repo_root = Path(__file__).resolve().parents[2]
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join(
                    [
                        str(repo_root / "src"),
                        str(repo_root / "tools" / "exp_runner"),
                    ]
                ),
            }
            coord_proc = subprocess.Popen([sys.executable, str(coord_script)], env=env)
            orphan_pid = None
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if sleeper_pid_file.is_file() and (store.attempt_dir("t0_repeat00", "attempt_001") / "status.json").is_file():
                        st = read_json_strict(store.attempt_dir("t0_repeat00", "attempt_001") / "status.json")
                        if st.get("pid_registered"):
                            orphan_pid = int(sleeper_pid_file.read_text().strip())
                            break
                    time.sleep(0.05)
                self.assertIsNotNone(orphan_pid, "Child did not register PID in time")
                # Hard-kill coordinator with SIGKILL (no cleanup runs!)
                coord_proc.kill()
                coord_proc.wait(timeout=5)
                self.assertTrue(pid_alive(orphan_pid), "Orphan child should still be alive after SIGKILL coordinator")

                # Resume MUST detect the live orphan and refuse duplicate dispatch!
                with store.acquire_owner() as ow:
                    with self.assertRaises(ActiveOrphanProcessError) as err_ctx:
                        store.recover(ow)
                    self.assertEqual(err_ctx.exception.orphans[0]["pid"], orphan_pid)
            finally:
                if coord_proc.poll() is None:
                    coord_proc.kill()
                    coord_proc.wait(timeout=5)
                if orphan_pid and pid_alive(orphan_pid):
                    try:
                        os.killpg(os.getpgid(orphan_pid), signal.SIGKILL)
                    except OSError:
                        pass
                    time.sleep(0.1)

            # Once orphan is cleaned up, resume recovers cleanly as NEEDS_REVIEW (never silently replays missing result!)
            exec_no = ScriptedExecutor(lambda s, a, e: None)
            snap_after = asyncio.run(DynamicBatchRunner(store=store, executor=exec_no).run(resume_mode=True))
            self.assertEqual(len(exec_no.calls), 0)
            self.assertEqual(snap_after["jobs"]["t0_repeat00"]["state"], "NEEDS_REVIEW")

            # 2. PID reuse: live PID (os.getpid()) with mismatched process_identity does NOT trigger ActiveOrphanProcessError!
            store_reuse, _, sc_reuse = _prepare_run(tmp / "reuse", max_retries_per_job=1)
            sc = sc_reuse / "t0_repeat00-attempt_001"
            sc.mkdir(parents=True)
            with store_reuse.acquire_owner() as ow:
                prop = ClaimProposal(
                    slot_id="slot_00", job_id="t0_repeat00", attempt_id="attempt_001", attempt_number=1,
                    unit_key="t0", raw_task_id="t0", suite="s0", seed=0, repeat=0, max_steps=100,
                    run_generation=ow.run_generation, reserved_attempts_after=1, attempt_limit=2,
                )
                store_reuse.reserve(ow, prop, scratch_dir=sc, gpu=0)
                store_reuse.mark_spawning(ow, "t0_repeat00", "attempt_001", port=23600)
                # Record our own live PID with a bogus mismatched process_identity & dead pgid!
                store_reuse.record_process(ow, "t0_repeat00", "attempt_001", pid=os.getpid(), pgid=9999999, proc_identity="BOGUS_OLD_STARTTIME")
            with store_reuse.acquire_owner() as ow2:
                rep_reuse = store_reuse.recover(ow2)
                self.assertEqual(rep_reuse.state.jobs[0].state, "NEEDS_REVIEW")

            # 3. Late cancellation after valid result.json was written MUST preserve COMPLETED_VALID!
            store_late, _, _ = _prepare_run(tmp / "late", max_retries_per_job=0)
            wrote_valid = asyncio.Event()
            allow_exit = asyncio.Event()

            async def _late_cancel_handler(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=23700))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                _write_result_json(att.scratch_dir, task="t0", seed=0, accepted=True, task_success=True)
                wrote_valid.set()
                await asyncio.wait_for(allow_exit.wait(), timeout=5.0)
                return RawOutcome(exit_code=130, cancelled=True, cleanup_confirmed=True)

            class _LateExec(ScriptedExecutor):
                async def cancel_attempt(self, slot: SlotHandle, *, reason: str, escalate: bool = False) -> CleanupResult:
                    allow_exit.set()
                    return CleanupResult(confirmed=True)

            async def _run_late():
                runner = DynamicBatchRunner(store=store_late, executor=_LateExec(_late_cancel_handler))
                task = asyncio.create_task(runner.run())
                await asyncio.wait_for(wrote_valid.wait(), timeout=5.0)
                runner.request_cancel(reason="late_sigint")
                return await task

            snap_late = asyncio.run(_run_late())
            self.assertEqual(snap_late["jobs"]["t0_repeat00"]["state"], "COMPLETED_VALID")
            self.assertEqual(snap_late["jobs"]["t0_repeat00"]["selected_attempt_id"], "attempt_001")

    def test_provider_auth_block_circuit_breaker_persistence_and_archive_cancel_scratch_safety(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Shared provider auth error blocks run; plain resume keeps block; --retry-blocked clears & completes!
            units = [{"unit_key": f"u{i}", "id": f"u{i}", "suite": "s", "seed": 0, "max_steps": 100} for i in range(2)]
            store_auth, _, _ = _prepare_run(tmp / "auth", units=units, repeats=1, concurrency=1, max_retries_per_job=1)

            async def _auth_fail(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=23800))
                return RawOutcome(
                    exit_code=1, spawn_succeeded=False, pid_registered=False, confirmed_not_started=True,
                    pre_start_failure_code="authentication_error", cleanup_confirmed=True,
                )

            snap_a1 = asyncio.run(DynamicBatchRunner(store=store_auth, executor=ScriptedExecutor(_auth_fail)).run())
            self.assertTrue(snap_a1["dispatch_blocked"])
            self.assertEqual(snap_a1["block_reason"], "provider_blocked:authentication_error")
            self.assertEqual(snap_a1["jobs"]["u0_repeat00"]["state"], "BLOCKED")
            self.assertEqual(snap_a1["jobs"]["u1_repeat00"]["state"], "PENDING")

            # Plain resume MUST NOT automatically wipe dispatch_blocked (§4.3)
            ex_noop = ScriptedExecutor(_auth_fail)
            snap_a2 = asyncio.run(DynamicBatchRunner(store=store_auth, executor=ex_noop).run(resume_mode=True))
            self.assertEqual(len(ex_noop.calls), 0)
            self.assertTrue(snap_a2["dispatch_blocked"])

            # Explicit --retry-blocked after fixing key unblocks u0 AND clears provider block so u0 & u1 complete!
            async def _all_ok(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=23800))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                _write_result_json(att.scratch_dir, task=att.raw_task_id, seed=att.seed, accepted=True, task_success=True)
                return RawOutcome(exit_code=0, cleanup_confirmed=True)

            snap_a3 = asyncio.run(
                DynamicBatchRunner(store=store_auth, executor=ScriptedExecutor(_all_ok)).run(
                    resume_mode=True, target_jobs=("u0_repeat00",), retry_blocked=True, reason="refreshed API key"
                )
            )
            self.assertEqual(snap_a3["run_state"], "completed")
            self.assertEqual(snap_a3["counts"]["success_jobs"], 2)

            # 2. Global max_consecutive_invalid=2 circuit breaker persists across plain resume, cleared by --retry-blocked
            units_cb = [{"unit_key": f"u{i}", "id": f"u{i}", "suite": "s", "seed": 0, "max_steps": 100} for i in range(3)]
            store_cb, _, _ = _prepare_run(
                tmp / "cb", units=units_cb, repeats=1, concurrency=1,
                max_retries_per_job=1, retry_backoff_s=(0.5,), max_consecutive_invalid=2,
            )

            async def _always_transport_err(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=23810))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                _write_result_json(
                    att.scratch_dir, task=att.raw_task_id, seed=att.seed,
                    accepted=False, task_success=None, retryable=True, failure_category="provider_transport",
                )
                return RawOutcome(exit_code=75, cleanup_confirmed=True)

            snap_cb1 = asyncio.run(DynamicBatchRunner(store=store_cb, executor=ScriptedExecutor(_always_transport_err)).run())
            self.assertTrue(snap_cb1["dispatch_blocked"])
            self.assertIn("max_consecutive_invalid:2", snap_cb1["block_reason"] or "")
            # u0 failed (consec=1 -> RETRY_WAIT), slot immediately claimed u1 (consec=2 -> tripped!), u2 never ran (PENDING)!
            self.assertEqual(snap_cb1["jobs"]["u2_repeat00"]["state"], "PENDING")

            # Plain resume preserves circuit-breaker block
            ex_cb_plain = ScriptedExecutor(_all_ok)
            snap_cb2 = asyncio.run(DynamicBatchRunner(store=store_cb, executor=ex_cb_plain).run(resume_mode=True))
            self.assertEqual(len(ex_cb_plain.calls), 0)
            self.assertTrue(snap_cb2["dispatch_blocked"])

            # Explicit --retry-blocked clears circuit breaker and lets all 3 jobs finish!
            snap_cb3 = asyncio.run(
                DynamicBatchRunner(store=store_cb, executor=ScriptedExecutor(_all_ok)).run(
                    resume_mode=True, target_jobs=("u0_repeat00", "u1_repeat00", "u2_repeat00"), retry_blocked=True, reason="endpoint stable"
                )
            )
            self.assertFalse(snap_cb3["dispatch_blocked"])
            self.assertEqual(snap_cb3["run_state"], "completed")
            self.assertEqual(snap_cb3["counts"]["success_jobs"], 3)

            # 3. Cancelled archive coroutine MUST wait for underlying copy thread and MUST NOT prematurely clean scratch (§6.2)
            copy_entered = threading.Event()
            release_copy = threading.Event()
            copy_exited = threading.Event()

            class _SlowCancelArchiver(LocalRawArchiver):
                def _archive_raw_sync(self, attempt: FinishedAttempt, *, already_reserved_key: bool = False):
                    copy_entered.set()
                    release_copy.wait(timeout=5.0)
                    try:
                        return super()._archive_raw_sync(attempt, already_reserved_key=already_reserved_key)
                    finally:
                        copy_exited.set()

            sc_dir = tmp / "cancel_sc"
            _write_result_json(sc_dir, task="t0", seed=0, accepted=True, task_success=True)
            a_dir = tmp / "cancel_att"
            fin = FinishedAttempt(run_id="r", job_id="j", attempt_id="attempt_001", slot_id="slot_00", attempt_dir=a_dir, scratch_dir=sc_dir)
            arch = _SlowCancelArchiver(max_workers=1)
            try:
                async def _test_cancel():
                    t = asyncio.create_task(arch.archive(fin, ("raw",)))
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(None, lambda: copy_entered.wait(timeout=5.0))
                    # Cancel coroutine while copy thread is blocked
                    t.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await t
                    # Underlying thread is STILL running -> clean_scratch MUST return False and NOT delete scratch!
                    self.assertTrue(arch.is_copy_in_flight("j", "attempt_001"))
                    self.assertFalse(await arch.clean_scratch(fin, archive_commit_verified=True))
                    self.assertTrue(sc_dir.is_dir())
                    # Release thread and wait_for_copy_idle
                    release_copy.set()
                    self.assertTrue(arch.wait_for_copy_idle("j", "attempt_001", timeout_s=5.0))
                    self.assertTrue(copy_exited.is_set())

                asyncio.run(_test_cancel())
            finally:
                arch.close()

            # 4. Real SIGTERM delivered to coordinator subprocess triggers graceful shutdown & leaves zero orphans
            store_sig, run_dir_sig, _ = _prepare_run(tmp / "sigterm", max_retries_per_job=1)
            sig_child_pid_file = tmp / "sig_child_pid.txt"
            sig_child = tmp / "sig_child.py"
            sig_child.write_text(
                f"import os, time\nfrom pathlib import Path\n"
                f"Path({str(sig_child_pid_file)!r}).write_text(str(os.getpid()))\n"
                f"time.sleep(60)\n",
                encoding="utf-8",
            )
            sig_coord = tmp / "sig_coord.py"
            sig_coord.write_text(
                "import asyncio, sys\n"
                "from exp_runner.port_pool import PortLeasePool\n"
                "from exp_runner.run_store import AttemptStore\n"
                "from exp_runner.slot_runner import ColdStartSubprocessExecutor, DynamicBatchRunner\n"
                f"store = AttemptStore({str(run_dir_sig)!r})\n"
                "pool = PortLeasePool(23900, scan_span=16)\n"
                "ex = ColdStartSubprocessExecutor(pool, poll_interval_s=0.05, shutdown_timeout_s=2.0)\n"
                f"runner = DynamicBatchRunner(store=store, executor=ex, install_signal_handlers=True, "
                f"command_builder=lambda u,g,p,r: [sys.executable, {str(sig_child)!r}])\n"
                "asyncio.run(runner.run())\n",
                encoding="utf-8",
            )
            repo_root = Path(__file__).resolve().parents[2]
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join(
                    [
                        str(repo_root / "src"),
                        str(repo_root / "tools" / "exp_runner"),
                    ]
                ),
            }
            p_coord = subprocess.Popen([sys.executable, str(sig_coord)], env=env)
            c_pid = None
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if sig_child_pid_file.is_file():
                        c_pid = int(sig_child_pid_file.read_text().strip())
                        break
                    time.sleep(0.05)
                self.assertIsNotNone(c_pid)
                time.sleep(0.15)
                p_coord.send_signal(signal.SIGTERM)
                p_coord.wait(timeout=10)
            finally:
                if p_coord.poll() is None:
                    p_coord.kill()
                    p_coord.wait(timeout=5)
            self.assertFalse(pid_alive(c_pid), "Child must be cleanly terminated on SIGTERM to coordinator")
            ws_sig = read_json_strict(run_dir_sig / "worklist_state.json")
            self.assertEqual(ws_sig["run_state"], "interrupted")
            self.assertEqual(ws_sig["counts"]["interrupted_jobs"], 1)

    def test_phase_c_review_regressions_interleaved_replay_slot_isolation_backoff_and_mkdir_enospc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            # P0-1: Gen 1 interrupt -> Gen 2 resume -> Gen 2 interrupt again -> Gen 3 archive_only MUST keep INTERRUPTED!
            store_p01, _, _ = _prepare_run(tmp / "p01", max_retries_per_job=3)

            async def _int_handler(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=24000))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                return RawOutcome(exit_code=130, cancelled=True, cleanup_confirmed=True)

            s1 = asyncio.run(DynamicBatchRunner(store=store_p01, executor=ScriptedExecutor(_int_handler)).run())
            self.assertEqual(s1["jobs"]["t0_repeat00"]["state"], "INTERRUPTED")
            # Gen 2 resume -> runs attempt_002, gets interrupted again!
            s2 = asyncio.run(DynamicBatchRunner(store=store_p01, executor=ScriptedExecutor(_int_handler)).run(resume_mode=True))
            self.assertEqual(s2["jobs"]["t0_repeat00"]["state"], "INTERRUPTED")
            # Gen 3 archive_only -> stale Gen 2 interrupted_resumed MUST NOT flip t0_repeat00 back to PENDING!
            s3 = asyncio.run(DynamicBatchRunner(store=store_p01, executor=ScriptedExecutor(_int_handler)).run(archive_only=True))
            self.assertEqual(s3["jobs"]["t0_repeat00"]["state"], "INTERRUPTED")
            self.assertEqual(s3["run_state"], "interrupted")

            # P0-2 (1 & 2): Interleaved blocked_retried replay:
            # Trip breaker -> --retry-blocked -> re-trip breaker -> plain resume MUST stay blocked!
            units3 = [{"unit_key": f"u{i}", "id": f"u{i}", "suite": "s", "seed": 0, "max_steps": 100} for i in range(3)]
            store_p02, _, _ = _prepare_run(
                tmp / "p02", units=units3, repeats=1, concurrency=1,
                max_retries_per_job=4, retry_backoff_s=(0.01,), max_consecutive_invalid=2,
            )

            async def _always_inv(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=24010))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                _write_result_json(
                    att.scratch_dir, task=att.raw_task_id, seed=att.seed,
                    accepted=False, task_success=None, retryable=True, failure_category="provider_transport",
                )
                return RawOutcome(exit_code=75, cleanup_confirmed=True)

            asyncio.run(DynamicBatchRunner(store=store_p02, executor=ScriptedExecutor(_always_inv)).run())
            # Clear via --retry-blocked on all 3 (u2 stays at reserved=0), then trip breaker AGAIN!
            asyncio.run(
                DynamicBatchRunner(store=store_p02, executor=ScriptedExecutor(_always_inv)).run(
                    resume_mode=True, target_jobs=("u0_repeat00", "u1_repeat00", "u2_repeat00"), retry_blocked=True, reason="try1"
                )
            )
            # Plain resume MUST NOT replay old blocked_retried to bypass the new breaker!
            ex_plain_p02 = ScriptedExecutor(_always_inv)
            sp02 = asyncio.run(DynamicBatchRunner(store=store_p02, executor=ex_plain_p02).run(resume_mode=True))
            self.assertEqual(len(ex_plain_p02.calls), 0, "Stale blocked_retried must NOT bypass a newer circuit breaker!")
            self.assertTrue(sp02["dispatch_blocked"])

            # P0-2 (3): Peak stop_on_invalid preserved even when sibling valid outcome commits afterwards & run_control wasn't updated!
            store_peak, run_peak, sc_peak = _prepare_run(tmp / "peak", units=units3[:2], repeats=1, concurrency=2, stop_on_invalid=True)
            with store_peak.acquire_owner() as ow:
                # u0 commit_seq=1 invalid, u1 commit_seq=2 valid; reset run_control.dispatch_blocked=False to simulate crash
                for seq, jid, uk, ok_flag in ((1, "u0_repeat00", "u0", False), (2, "u1_repeat00", "u1", True)):
                    sc = sc_peak / f"{jid}-attempt_001"
                    _, dig = _write_result_json(
                        sc, task=uk, seed=0, accepted=ok_flag, task_success=True if ok_flag else None,
                        retryable=not ok_flag, failure_category=None if ok_flag else "provider_transport",
                    )
                    prop = ClaimProposal(
                        slot_id="slot_00", job_id=jid, attempt_id="attempt_001", attempt_number=1,
                        unit_key=uk, raw_task_id=uk, suite="s", seed=0, repeat=0, max_steps=100,
                        run_generation=ow.run_generation, reserved_attempts_after=1, attempt_limit=3,
                    )
                    store_peak.reserve(ow, prop, scratch_dir=sc, gpu=0)
                    dec = OutcomeDecision(
                        classification="success" if ok_flag else "invalid",
                        retry_permission="deny" if ok_flag else "allow",
                        failure_code=None if ok_flag else "provider_transport",
                        source_result_sha256=dig,
                    )
                    plan = OutcomeTransitionPlan(job_id=jid, attempt_id="attempt_001", commit_seq=seq, decision=dec, target_job_state="COMPLETED_VALID" if ok_flag else "RETRY_WAIT")
                    store_peak.commit_outcome(ow, plan, slot_id="slot_00", attempt_state="finished", cleanup_confirmed=True, has_execution_activity=True)
                store_peak.update_run_control(ow, dispatch_blocked=False, block_reason=None)
            with store_peak.acquire_owner() as ow2:
                rep_peak = store_peak.recover(ow2)
                self.assertTrue(rep_peak.state.dispatch_blocked, "Peak stop_on_invalid must survive later sibling valid outcome")
                self.assertEqual(rep_peak.state.block_reason, "stop_on_invalid")

            # P0-3: OSError on scratch_dir.mkdir() aborts proposal cleanly without crashing runner or leaking inflight proposal!
            store_mk, _, sc_mk = _prepare_run(tmp / "mkdir_fail", max_retries_per_job=0)
            # Make scratch_root a regular file so mkdir(parents=True) raises OSError (FileExistsError / ENOTDIR)!
            sc_mk.parent.mkdir(parents=True, exist_ok=True)
            sc_mk.write_text("blocking-file")
            runner_mk = DynamicBatchRunner(
                store=store_mk,
                executor=ScriptedExecutor(_always_inv),
                disk_free_fn=lambda _p: 10 * 1024**3,
            )
            snap_mk = asyncio.run(runner_mk.run())
            self.assertTrue(snap_mk["dispatch_blocked"])
            self.assertIn("persistence_failure", snap_mk["block_reason"] or "")
            assert runner_mk._scheduler is not None
            self.assertEqual(len(runner_mk._scheduler._inflight_job_proposals), 0)
            self.assertEqual(len(runner_mk._scheduler._inflight_slot_proposals), 0)

            # P1-1: Slot isolation persists across restarts!
            store_slot, _, _ = _prepare_run(
                tmp / "slot_persist", units=units3, repeats=1, concurrency=2,
                max_retries_per_job=2, retry_backoff_s=(0.01,), max_slot_failures=2, max_consecutive_invalid=10,
            )

            async def _slot00_port_fail(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=24020 + slot.slot_index))
                if slot.slot_id == "slot_00":
                    return RawOutcome(
                        exit_code=1, spawn_succeeded=False, pid_registered=False, confirmed_not_started=True,
                        pre_start_failure_code="pre_start_port_conflict", cleanup_confirmed=True,
                    )
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                _write_result_json(att.scratch_dir, task=att.raw_task_id, seed=att.seed, accepted=True, task_success=True)
                return RawOutcome(exit_code=0, cleanup_confirmed=True)

            asyncio.run(DynamicBatchRunner(store=store_slot, executor=ScriptedExecutor(_slot00_port_fail)).run())
            with store_slot.acquire_owner() as ow_s:
                rep_s = store_slot.recover(ow_s)
                s0 = next(s for s in rep_s.state.slots if s.slot_id == "slot_00")
                self.assertFalse(s0.healthy, "Slot 00 isolation MUST persist across restarts!")
                self.assertGreaterEqual(s0.consecutive_failures, 2)

            # P1-2: Recovering retryable invalid from scratch without outcome.json samples & persists non-zero backoff!
            store_bo, _, sc_bo = _prepare_run(tmp / "rec_bo", max_retries_per_job=2, retry_backoff_s=(25.0, 50.0))
            sc1 = sc_bo / "t0_repeat00-attempt_001"
            _write_result_json(
                sc1, task="t0", seed=0, accepted=False, task_success=None, retryable=True, failure_category="provider_transport"
            )
            with store_bo.acquire_owner() as ow_bo:
                prop = ClaimProposal(
                    slot_id="slot_00", job_id="t0_repeat00", attempt_id="attempt_001", attempt_number=1,
                    unit_key="t0", raw_task_id="t0", suite="s0", seed=0, repeat=0, max_steps=100,
                    run_generation=ow_bo.run_generation, reserved_attempts_after=1, attempt_limit=3,
                )
                store_bo.reserve(ow_bo, prop, scratch_dir=sc1, gpu=0)
                st_p = store_bo.attempt_dir("t0_repeat00", "attempt_001") / "status.json"
                st_d = read_json_strict(st_p)
                st_d.update(state="running", spawn_attempted=True, pid_registered=True, pgid=9999999)
                write_json_durable(st_p, st_d)
            with store_bo.acquire_owner() as ow_bo2:
                rep_bo = store_bo.recover(ow_bo2, now_mono=1000.0, now_wall_utc=2000.0, random_source=lambda: 0.5)
                j_bo = rep_bo.state.jobs[0]
                self.assertEqual(j_bo.state, "RETRY_WAIT")
                self.assertAlmostEqual(j_bo.last_backoff_s or 0.0, 25.0)
                self.assertAlmostEqual((j_bo.retry_deadline_mono or 0.0) - 1000.0, 25.0)
                out_doc = read_json_strict(store_bo.attempt_dir("t0_repeat00", "attempt_001") / "outcome.json")
                self.assertAlmostEqual(out_doc["sampled_backoff_s"], 25.0)

            # P1-3: Unrelated permanent job-scoped BLOCKED job MUST NOT wedge run-level breaker clearing!
            store_p13, _, _ = _prepare_run(
                tmp / "p13", units=units3, repeats=1, concurrency=1,
                max_retries_per_job=1, retry_backoff_s=(0.01,), max_consecutive_invalid=2,
            )

            async def _u0_agent_err_u1_transport(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=24030))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                if att.unit_key == "u0":
                    _write_result_json(
                        att.scratch_dir, task="u0", seed=0, accepted=False, task_success=None,
                        retryable=False, failure_category="agent_error",
                    )
                    return RawOutcome(exit_code=1, cleanup_confirmed=True)
                _write_result_json(
                    att.scratch_dir, task=att.raw_task_id, seed=0, accepted=False, task_success=None,
                    retryable=True, failure_category="provider_transport",
                )
                return RawOutcome(exit_code=75, cleanup_confirmed=True)

            s_p13_1 = asyncio.run(DynamicBatchRunner(store=store_p13, executor=ScriptedExecutor(_u0_agent_err_u1_transport)).run())
            self.assertEqual(s_p13_1["jobs"]["u0_repeat00"]["state"], "BLOCKED")
            self.assertEqual(s_p13_1["jobs"]["u0_repeat00"]["block_scope"], "job")
            self.assertTrue(s_p13_1["dispatch_blocked"])

            async def _succeed_all(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=24030))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                _write_result_json(att.scratch_dir, task=att.raw_task_id, seed=0, accepted=True, task_success=True)
                return RawOutcome(exit_code=0, cleanup_confirmed=True)

            s_p13_2 = asyncio.run(
                DynamicBatchRunner(store=store_p13, executor=ScriptedExecutor(_succeed_all)).run(
                    resume_mode=True, target_jobs=("u1_repeat00", "u2_repeat00"), retry_blocked=True, reason="clear breaker"
                )
            )
            self.assertFalse(s_p13_2["dispatch_blocked"])
            self.assertEqual(s_p13_2["jobs"]["u0_repeat00"]["state"], "BLOCKED")
            self.assertEqual(s_p13_2["jobs"]["u1_repeat00"]["state"], "COMPLETED_VALID")
            self.assertEqual(s_p13_2["jobs"]["u2_repeat00"]["state"], "COMPLETED_VALID")

            # P1-4: Sibling attempt committing archive on same slot MUST NOT clear archive_backpressure while another attempt failed!
            from exp_runner.worklist import (
                AttemptRecord,
                CommittedEvent,
                JobRecord,
                RecoveredState,
                SlotRecord,
                WorklistScheduler,
            )
            j_a = JobRecord(job_id="ja", manifest_index=0, unit_key="ja", raw_task_id="ja", suite="s", seed=0, repeat=0)
            j_b = JobRecord(job_id="jb", manifest_index=1, unit_key="jb", raw_task_id="jb", suite="s", seed=0, repeat=0)
            j_a.attempts["attempt_001"] = AttemptRecord(attempt_id="attempt_001", attempt_number=1, slot_id="slot_00", run_generation=1, state="finished", archive_states={"raw": "pending"})
            j_b.attempts["attempt_001"] = AttemptRecord(attempt_id="attempt_001", attempt_number=1, slot_id="slot_00", run_generation=1, state="finished", archive_states={"raw": "pending"})
            sched_bp = WorklistScheduler(
                RecoveredState(run_id="rbp", run_generation=1, jobs=[j_a, j_b], slots=[SlotRecord(slot_id="slot_00", slot_index=0, gpu=0)]),
                WorklistConfig(concurrency=1),
                clock=lambda: 0.0,
            )
            sched_bp.apply_committed(CommittedEvent(kind="archive_committed", slot_id="slot_00", job_id="ja", attempt_id="attempt_001", output_states={"raw": "failed"}))
            self.assertTrue(sched_bp.slots["slot_00"].archive_backpressure)
            sched_bp.apply_committed(CommittedEvent(kind="archive_committed", slot_id="slot_00", job_id="jb", attempt_id="attempt_001", output_states={"raw": "committed"}, scratch_cleaned=True))
            self.assertTrue(sched_bp.slots["slot_00"].archive_backpressure, "Sibling commit must NOT clear ja's archive_backpressure!")

            # Same-gen P0: Gen 1 provider_blocked -> Gen 2 --retry-blocked hits PersistenceFailureError on reserve -> Gen 3 plain resume MUST stay blocked!
            store_sg1, _, _ = _prepare_run(tmp / "sg1", units=units3[:2], repeats=1, concurrency=1, max_retries_per_job=1)

            async def _auth_once(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=24050))
                return RawOutcome(
                    exit_code=1, spawn_succeeded=False, pid_registered=False, confirmed_not_started=True,
                    pre_start_failure_code="authentication_error", cleanup_confirmed=True,
                )

            asyncio.run(DynamicBatchRunner(store=store_sg1, executor=ScriptedExecutor(_auth_once)).run())
            orig_res_sg1 = store_sg1.reserve
            from exp_runner.run_store import PersistenceFailureError
            store_sg1.reserve = lambda *a, **kw: (_ for _ in ()).throw(PersistenceFailureError("disk readonly"))  # type: ignore[method-assign]
            s_sg2 = asyncio.run(
                DynamicBatchRunner(store=store_sg1, executor=ScriptedExecutor(_succeed_all)).run(
                    resume_mode=True, target_jobs=("u0_repeat00",), retry_blocked=True, reason="fixed key"
                )
            )
            self.assertTrue(s_sg2["dispatch_blocked"])
            store_sg1.reserve = orig_res_sg1  # type: ignore[method-assign]
            ex_sg3 = ScriptedExecutor(_succeed_all)
            s_sg3 = asyncio.run(DynamicBatchRunner(store=store_sg1, executor=ex_sg3).run(resume_mode=True))
            self.assertEqual(len(ex_sg3.calls), 0, "Gen 2 --retry-blocked must NOT wipe a later Gen 2 persistence_failure!")
            self.assertTrue(s_sg3["dispatch_blocked"])

            # Same-gen P1: Gen 1 interrupt -> Gen 2 resume finishes u0 then cancels before u1 -> Gen 3 archive_only MUST keep interrupted!
            store_sg_int, _, _ = _prepare_run(tmp / "sg_int", units=units3[:2], repeats=1, concurrency=1, max_retries_per_job=2)
            asyncio.run(DynamicBatchRunner(store=store_sg_int, executor=ScriptedExecutor(_int_handler)).run())
            runner_holder: dict[str, DynamicBatchRunner] = {}

            async def _ok_then_cancel(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=24060))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                _write_result_json(att.scratch_dir, task=att.raw_task_id, seed=0, accepted=True, task_success=True)
                runner_holder["r"].request_cancel(reason="between_jobs_sigterm")
                return RawOutcome(exit_code=0, cleanup_confirmed=True)

            r_sg2 = DynamicBatchRunner(store=store_sg_int, executor=ScriptedExecutor(_ok_then_cancel))
            runner_holder["r"] = r_sg2
            s_int2 = asyncio.run(r_sg2.run(resume_mode=True))
            self.assertEqual(s_int2["run_state"], "interrupted")
            self.assertTrue(s_int2["interrupted"])
            s_int3 = asyncio.run(DynamicBatchRunner(store=store_sg_int, executor=ScriptedExecutor(_succeed_all)).run(archive_only=True))
            self.assertTrue(s_int3["interrupted"], "Gen 2 startup interrupted_resumed must NOT clear Gen 2's later interruption!")
            self.assertEqual(s_int3["run_state"], "interrupted")


if __name__ == "__main__":
    unittest.main()
