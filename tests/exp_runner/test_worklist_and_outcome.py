"""Phase A unit tests: OutcomePolicy contract, Job/Attempt/Archive state machine, WorklistScheduler, and Config validation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml
from exp_runner.config import resolve_experiment, validate_unit_key
from exp_runner.outcome import (
    OUTCOME_POLICY_VERSION,
    OutcomeDecision,
    RawAttemptObservation,
    ResultFileEntry,
    collect_raw_attempt_observation,
    evaluate_attempt_outcome,
    legacy_classify_result,
)
from exp_runner.worklist import (
    CommittedEvent,
    JobRecord,
    RecoveredState,
    SlotRecord,
    WorklistConfig,
    WorklistScheduler,
    compute_remaining_backoff_on_recovery,
    next_attempt_id,
    sort_attempt_ids,
)


class FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_jobs(
    specs: list[tuple[str, int, int, int | None]],
    *,
    allow_automatic_retry: bool | None = True,
) -> list[JobRecord]:
    """Build JobRecords from `(unit_key, repeat, seed, max_steps)` tuples."""
    jobs: list[JobRecord] = []
    for idx, (uk, rep, seed, max_steps) in enumerate(specs):
        jobs.append(
            JobRecord(
                job_id=f"{uk}_repeat{rep:02d}",
                manifest_index=idx,
                unit_key=uk,
                raw_task_id=uk,
                suite="libero_goal",
                seed=seed,
                repeat=rep,
                max_steps=max_steps,
                allow_automatic_retry=allow_automatic_retry,
            )
        )
    return jobs


def _make_slots(count: int) -> list[SlotRecord]:
    return [SlotRecord(slot_id=f"slot_{i:02d}", slot_index=i, gpu=0) for i in range(count)]


class OutcomePolicyTests(unittest.TestCase):
    def test_valid_success_and_task_failure_never_retry(self) -> None:
        for task_success, expected_cls in ((True, "success"), (False, "task_failure")):
            rec = {
                "accepted": True,
                "task_success": task_success,
                "retryable": False,
                "failure_category": None if task_success else "agent_stopped_early",
                "stop_reason": "completion_claimed" if task_success else "agent_stopped_early",
                # Non-fatal error string (e.g. train_error) must NOT turn a valid outcome into retryable/invalid
                "error": None if task_success else "Model record finalization note",
                "task": "libero-goal-7",
                "seed": 0,
                "integration": "robouse",
            }
            obs = RawAttemptObservation(
                expected_task="libero-goal-7",
                expected_seed=0,
                expected_integration="robouse",
                allow_automatic_retry=True,
                exit_code=0 if task_success else 1,
                cancelled=True,  # Even if cancel signal arrived late, valid result wins!
                result_files=(ResultFileEntry.from_dict(rec),),
            )
            dec = evaluate_attempt_outcome(obs)
            self.assertEqual(dec.policy_version, OUTCOME_POLICY_VERSION)
            self.assertEqual(dec.classification, expected_cls)
            self.assertTrue(dec.is_valid)
            self.assertEqual(dec.retry_permission, "deny")
            self.assertFalse(dec.allows_automatic_retry)
            self.assertIsNotNone(dec.source_result_sha256)

    def test_accepted_and_agent_error_conflict_versus_legacy_reader(self) -> None:
        # Historical PreparedEpisodeSession record where accepted=True and failure_category='agent_error'
        rec = {
            "accepted": True,
            "task_success": False,
            "retryable": False,
            "failure_category": "agent_error",
            "error": "Agent crashed: RuntimeError: boom",
            "task": "libero-goal-7",
            "seed": 0,
            "integration": "robouse",
        }
        # Legacy reader keeps old classification ("invalid")
        self.assertEqual(legacy_classify_result(rec), "invalid")

        # Unified OutcomePolicy flags the conflict as needs_review and denies retry
        obs = RawAttemptObservation(
            expected_task="libero-goal-7",
            expected_seed=0,
            expected_integration="robouse",
            allow_automatic_retry=True,
            exit_code=1,
            result_files=(ResultFileEntry.from_dict(rec),),
        )
        dec = evaluate_attempt_outcome(obs)
        self.assertEqual(dec.classification, "needs_review")
        self.assertEqual(dec.retry_permission, "deny")
        self.assertEqual(dec.failure_code, "accepted_agent_error_conflict")
        self.assertFalse(dec.allows_automatic_retry)

        # Unified Harness v2 contract: user_interrupted with accepted=False classifies as interrupted
        rec_int = {
            "outcome_contract_version": 2,
            "accepted": False,
            "task_success": None,
            "retryable": False,
            "failure_category": "user_interrupted",
            "task": "libero-goal-7",
            "seed": 0,
            "integration": "robouse",
        }
        dec_int = evaluate_attempt_outcome(
            RawAttemptObservation(
                expected_task="libero-goal-7",
                expected_seed=0,
                expected_integration="robouse",
                allow_automatic_retry=True,
                exit_code=130,
                cancelled=True,
                result_files=(ResultFileEntry.from_dict(rec_int),),
            )
        )
        self.assertEqual(dec_int.classification, "interrupted")
        self.assertEqual(dec_int.retry_permission, "allow")
        self.assertEqual(dec_int.failure_code, "user_interrupted")

    def test_conflicting_accepted_and_retryable_enters_needs_review(self) -> None:
        rec = {
            "accepted": True,
            "task_success": True,
            "retryable": True,
            "failure_category": None,
        }
        dec = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                result_files=(ResultFileEntry.from_dict(rec),),
            )
        )
        self.assertEqual(dec.classification, "needs_review")
        self.assertEqual(dec.retry_permission, "deny")
        self.assertEqual(dec.failure_code, "conflicting_accepted_and_retryable")

    def test_multiple_result_files_or_corrupt_json_or_identity_mismatch_enters_needs_review(self) -> None:
        r1 = ResultFileEntry.from_dict({"accepted": True, "task_success": True, "retryable": False}, path="r1/result.json")
        r2 = ResultFileEntry.from_dict({"accepted": True, "task_success": False, "retryable": False}, path="r2/result.json")
        dec_multi = evaluate_attempt_outcome(
            RawAttemptObservation(allow_automatic_retry=True, result_files=(r1, r2))
        )
        self.assertEqual(dec_multi.classification, "needs_review")
        self.assertEqual(dec_multi.failure_code, "multiple_result_files")

        with tempfile.TemporaryDirectory() as tmp:
            bad_file = Path(tmp) / "result.json"
            bad_file.write_text('{"accepted": true, "task_success": ')
            dec_corrupt = evaluate_attempt_outcome(
                RawAttemptObservation(
                    allow_automatic_retry=True,
                    result_files=(ResultFileEntry.from_path(bad_file),),
                )
            )
            self.assertEqual(dec_corrupt.classification, "needs_review")
            self.assertEqual(dec_corrupt.failure_code, "corrupt_result_json")

        dec_id = evaluate_attempt_outcome(
            RawAttemptObservation(
                expected_task="libero-goal-7",
                expected_seed=0,
                expected_integration="robouse",
                allow_automatic_retry=True,
                result_files=(
                    ResultFileEntry.from_dict(
                        {
                            "accepted": True,
                            "task_success": True,
                            "retryable": False,
                            "task": "libero-goal-0",
                            "seed": 0,
                            "integration": "robouse",
                        }
                    ),
                ),
            )
        )
        self.assertEqual(dec_id.classification, "needs_review")
        self.assertEqual(dec_id.failure_code, "result_identity_mismatch")

        # Missing identity fields on accepted=True when expected identity is provided -> needs_review
        dec_missing_id = evaluate_attempt_outcome(
            RawAttemptObservation(
                expected_task="libero-goal-7",
                expected_seed=0,
                expected_integration="robouse",
                allow_automatic_retry=True,
                result_files=(
                    ResultFileEntry.from_dict(
                        {
                            "accepted": True,
                            "task_success": True,
                            "retryable": False,
                        }
                    ),
                ),
            )
        )
        self.assertEqual(dec_missing_id.classification, "needs_review")
        self.assertEqual(dec_missing_id.failure_code, "result_identity_mismatch")

        # accepted=True, task_success=True with non-None failure_category -> needs_review
        dec_conflict_cat = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                result_files=(
                    ResultFileEntry.from_dict(
                        {
                            "accepted": True,
                            "task_success": True,
                            "retryable": False,
                            "failure_category": "agent_stopped_early",
                        }
                    ),
                ),
            )
        )
        self.assertEqual(dec_conflict_cat.classification, "needs_review")
        self.assertEqual(dec_conflict_cat.failure_code, "conflicting_success_and_failure_category")

    def test_execution_uncertain_and_unclosed_deployment_enter_needs_review(self) -> None:
        # Invariant 7: execution_uncertain must enter NEEDS_REVIEW and never auto-retry
        dec_uncertain = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                result_files=(
                    ResultFileEntry.from_dict(
                        {
                            "accepted": False,
                            "task_success": None,
                            "retryable": False,
                            "failure_category": "execution_uncertain",
                            "error": "Service died mid-step",
                        }
                    ),
                ),
            )
        )
        self.assertEqual(dec_uncertain.classification, "needs_review")
        self.assertEqual(dec_uncertain.retry_permission, "deny")
        self.assertEqual(dec_uncertain.failure_code, "execution_uncertain")

        # Missing result.json with deployment.json stuck in 'starting' -> needs_review
        dec_unclosed_dep = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                has_execution_activity=False,
                deployment_record={"state": "starting"},
            )
        )
        self.assertEqual(dec_unclosed_dep.classification, "needs_review")
        self.assertEqual(dec_unclosed_dep.failure_code, "execution_completion_uncertain")

        # Corrupt supervisor.json or deployment.json -> needs_review
        dec_corrupt_meta = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                has_execution_activity=False,
                corrupt_metadata_error="supervisor.json: Expecting value: line 1 column 1",
            )
        )
        self.assertEqual(dec_corrupt_meta.classification, "needs_review")
        self.assertEqual(dec_corrupt_meta.failure_code, "corrupt_metadata_json")

    def test_integration_forbids_retry_and_explicit_retryable_false_are_hard_constraints(self) -> None:
        # Even if result.retryable=True and exit_code=75, allow_automatic_retry=False forbids retry
        rec_retryable = {
            "accepted": False,
            "task_success": None,
            "retryable": True,
            "failure_category": "provider_transport",
        }
        dec_forbidden = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=False,
                exit_code=75,
                result_files=(ResultFileEntry.from_dict(rec_retryable),),
            )
        )
        self.assertEqual(dec_forbidden.classification, "invalid")
        self.assertEqual(dec_forbidden.retry_permission, "deny")
        self.assertEqual(dec_forbidden.failure_code, "integration_retry_forbidden")
        self.assertFalse(dec_forbidden.allows_automatic_retry)

        # Missing integration permission (None) defaults to unknown/no-auto-retry
        dec_unknown = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=None,
                exit_code=75,
                result_files=(ResultFileEntry.from_dict(rec_retryable),),
            )
        )
        self.assertEqual(dec_unknown.classification, "invalid")
        self.assertEqual(dec_unknown.retry_permission, "unknown")
        self.assertFalse(dec_unknown.allows_automatic_retry)

        # Explicit retryable=False in result.json cannot be overridden by provider_transport or exit 75
        rec_non_retryable = {
            "accepted": False,
            "task_success": None,
            "retryable": False,
            "failure_category": "provider_transport",
        }
        dec_explicit_false = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                exit_code=75,
                result_files=(ResultFileEntry.from_dict(rec_non_retryable),),
            )
        )
        self.assertEqual(dec_explicit_false.classification, "invalid")
        self.assertEqual(dec_explicit_false.retry_permission, "deny")
        self.assertFalse(dec_explicit_false.allows_automatic_retry)

    def test_trusted_retryable_result_and_pre_start_transient_faults(self) -> None:
        # Trusted provider_transport with retryable=True, outcome_contract_version=2, and allow_automatic_retry=True
        rec = {
            "outcome_contract_version": 2,
            "accepted": False,
            "task_success": None,
            "retryable": True,
            "failure_category": "provider_transport",
        }
        dec = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                exit_code=75,
                result_files=(ResultFileEntry.from_dict(rec),),
            )
        )
        self.assertEqual(dec.classification, "invalid")
        self.assertEqual(dec.retry_permission, "allow")
        self.assertTrue(dec.allows_automatic_retry)

        # Unadapted Harness producer (missing outcome_contract_version >= 2) MUST NOT enable auto-retry (§4.1)
        rec_v1 = {
            "accepted": False,
            "task_success": None,
            "retryable": True,
            "failure_category": "provider_transport",
        }
        dec_v1 = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                exit_code=75,
                result_files=(ResultFileEntry.from_dict(rec_v1),),
            )
        )
        self.assertEqual(dec_v1.classification, "invalid")
        self.assertEqual(dec_v1.retry_permission, "deny")
        self.assertEqual(dec_v1.failure_code, "unadapted_outcome_contract")

        # Timeout + user_interrupted in result.json (manager SIGINT on timeout) MUST NOT classify as resumable interrupted
        dec_timeout_int = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                exit_code=124,
                timed_out=True,
                cancelled=False,
                supervisor_record={"state": "episode_timeout"},
                result_files=(
                    ResultFileEntry.from_dict(
                        {
                            "outcome_contract_version": 2,
                            "accepted": False,
                            "task_success": None,
                            "retryable": False,
                            "failure_category": "user_interrupted",
                        }
                    ),
                ),
            )
        )
        self.assertEqual(dec_timeout_int.classification, "needs_review")
        self.assertEqual(dec_timeout_int.failure_code, "timeout_interrupted_conflict")

        # Contradictory accepted=False, task_success=True -> needs_review
        dec_unacc_true = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                result_files=(
                    ResultFileEntry.from_dict(
                        {
                            "outcome_contract_version": 2,
                            "accepted": False,
                            "task_success": True,
                            "retryable": True,
                            "failure_category": "provider_transport",
                        }
                    ),
                ),
            )
        )
        self.assertEqual(dec_unacc_true.classification, "needs_review")
        self.assertEqual(dec_unacc_true.failure_code, "conflicting_unaccepted_task_success")

        # Top-level execution_uncertain=True beats accepted=True / user_interrupted
        dec_unc_top = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                result_files=(
                    ResultFileEntry.from_dict(
                        {
                            "outcome_contract_version": 2,
                            "accepted": False,
                            "task_success": None,
                            "retryable": False,
                            "failure_category": "user_interrupted",
                            "execution_uncertain": True,
                        }
                    ),
                ),
            )
        )
        self.assertEqual(dec_unc_top.classification, "needs_review")
        self.assertEqual(dec_unc_top.failure_code, "execution_uncertain")

        # Missing result.json + cancelled AFTER native_outcome.json was sealed -> needs_review (do not re-run)
        dec_cancel_native = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                cancelled=True,
                has_execution_activity=True,
                has_native_outcome=True,
            )
        )
        self.assertEqual(dec_cancel_native.classification, "needs_review")
        self.assertEqual(dec_cancel_native.failure_code, "cancelled_missing_result_after_native_outcome")

        # Pre-start port bind failure before execution activity -> retry allowed on slot scope
        dec_port = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                exit_code=1,
                has_execution_activity=False,
                supervisor_record={"state": "deployment_failed", "error": "Service port is unavailable: http://127.0.0.1:19690"},
                deployment_record={"state": "failed", "error": "Service port is unavailable: http://127.0.0.1:19690"},
            )
        )
        self.assertEqual(dec_port.classification, "invalid")
        self.assertEqual(dec_port.retry_permission, "allow")
        self.assertEqual(dec_port.failure_code, "pre_start_port_conflict")
        self.assertEqual(dec_port.failure_scope, "slot")

        # Generic deployment_failed without port/identity evidence -> NOT auto-retryable
        dec_generic_dep = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                exit_code=1,
                has_execution_activity=False,
                supervisor_record={"state": "deployment_failed", "error": "Runtime wheel hash mismatch"},
            )
        )
        self.assertEqual(dec_generic_dep.classification, "invalid")
        self.assertEqual(dec_generic_dep.retry_permission, "deny")
        self.assertEqual(dec_generic_dep.failure_code, "deployment_failed")

    def test_exit_75_without_result_and_missing_result_after_activity(self) -> None:
        # Exit 75 without result.json and unverified executor -> NEEDS_REVIEW
        dec_unverified = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                executor_verified=False,
                exit_code=75,
                pre_start_failure_code="provider_transport",
            )
        )
        self.assertEqual(dec_unverified.classification, "needs_review")
        self.assertEqual(dec_unverified.failure_code, "exit_75_missing_result_unverified")

        # Exit 75 with verified executor, integration permission, and explicit evidence -> allow
        dec_verified = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                executor_verified=True,
                exit_code=75,
                pre_start_failure_code="provider_transport",
            )
        )
        self.assertEqual(dec_verified.classification, "invalid")
        self.assertEqual(dec_verified.retry_permission, "allow")

        # Missing result.json after execution activity started -> NEEDS_REVIEW
        dec_missing_after_start = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                exit_code=124,
                timed_out=True,
                has_execution_activity=True,
            )
        )
        self.assertEqual(dec_missing_after_start.classification, "needs_review")
        self.assertEqual(dec_missing_after_start.failure_code, "missing_result_after_execution_started")

        # Crash in spawn -> PID registration window -> NEEDS_REVIEW
        dec_spawn_window = evaluate_attempt_outcome(
            RawAttemptObservation(
                allow_automatic_retry=True,
                pid_registered=False,
                confirmed_not_started=False,
            )
        )
        self.assertEqual(dec_spawn_window.classification, "needs_review")
        self.assertEqual(dec_spawn_window.failure_code, "spawn_registration_window_uncertain")

    def test_collect_raw_attempt_observation_from_scratch_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            sdir = scratch / "runs" / "robouse_123"
            sdir.mkdir(parents=True)
            (sdir / "trajectory.jsonl").write_text('{"type": "SessionOpened"}\n')
            (sdir / "supervisor.json").write_text(json.dumps({"state": "finished", "episode_exit_code": 0}))
            (sdir / "result.json").write_text(
                json.dumps(
                    {
                        "accepted": True,
                        "task_success": True,
                        "retryable": False,
                        "task": "libero-goal-7",
                        "seed": 0,
                        "integration": "robouse",
                    }
                )
            )
            obs = collect_raw_attempt_observation(
                scratch,
                expected_task="libero-goal-7",
                expected_seed=0,
                expected_integration="robouse",
                allow_automatic_retry=True,
                exit_code=0,
            )
            self.assertTrue(obs.has_execution_activity)
            self.assertEqual(len(obs.result_files), 1)
            dec = evaluate_attempt_outcome(obs)
            self.assertEqual(dec.classification, "success")

    def test_collect_and_evaluate_reads_episode_outcome_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            sdir = scratch / "runs" / "robouse_eo_1"
            sdir.mkdir(parents=True)
            (sdir / "episode_outcome.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "status": "error",
                        "trace_format": "codex_responses",
                        "stop_reason": "provider_error",
                        "provider_error": "HTTP 429 rate_limit_exceeded",
                        "http_status": 429,
                        "agent_error": "HTTP 429 rate_limit_exceeded",
                        "usage_summary": {"exchange_count": 2, "total_tokens": 500},
                    }
                ),
                encoding="utf-8",
            )
            obs = collect_raw_attempt_observation(
                scratch,
                expected_task="libero-goal-7",
                expected_seed=0,
                expected_integration="robouse",
                allow_automatic_retry=True,
                exit_code=1,
            )
            self.assertTrue(obs.has_execution_activity)
            self.assertIsNotNone(obs.episode_outcome_record)
            assert obs.episode_outcome_record is not None
            self.assertEqual(obs.episode_outcome_record["http_status"], 429)
            dec = evaluate_attempt_outcome(obs)
            self.assertEqual(dec.classification, "needs_review")
            self.assertEqual(dec.evidence["episode_outcome"]["http_status"], 429)
            self.assertEqual(dec.evidence["episode_outcome"]["usage_summary"]["total_tokens"], 500)


class WorklistSchedulerTests(unittest.TestCase):
    def test_numeric_attempt_numbering_never_reuses_gaps_or_lexicographic_sort(self) -> None:
        existing = ["attempt_001", "attempt_003", "attempt_010", "attempt_002"]
        self.assertEqual(sort_attempt_ids(existing), ["attempt_001", "attempt_002", "attempt_003", "attempt_010"])
        self.assertEqual(next_attempt_id(existing), "attempt_011")
        # 3+ digit numeric ordering: attempt_100 > attempt_099
        self.assertEqual(next_attempt_id(["attempt_099", "attempt_100"]), "attempt_101")

    def test_1_unit_4_repeats_true_concurrency_and_schedule_orders(self) -> None:
        clock = FakeClock()
        # 1 unit x 4 repeats with 4 slots
        jobs = _make_jobs([("libero-goal-7", r, 0, 300) for r in range(4)])
        slots = _make_slots(4)
        cfg = WorklistConfig(concurrency=4, schedule_order="repeat_longest_first", max_retries_per_job=0)
        sched = WorklistScheduler(
            RecoveredState(run_id="run_1x4", run_generation=1, jobs=jobs, slots=slots),
            cfg,
            clock=clock,
        )
        self.assertEqual(sched.run_state(), "prepared")

        claimed_jobs: list[str] = []
        for idx in range(4):
            prop = sched.propose_claim(f"slot_{idx:02d}")
            self.assertIsNotNone(prop)
            assert prop is not None
            claimed_jobs.append(prop.job_id)
            sched.apply_committed(
                CommittedEvent(
                    kind="attempt_reserved",
                    slot_id=prop.slot_id,
                    job_id=prop.job_id,
                    attempt_id=prop.attempt_id,
                    attempt_number=prop.attempt_number,
                    run_generation=1,
                )
            )
        # All 4 repeats of the single task are running simultaneously across the 4 slots!
        self.assertEqual(
            claimed_jobs,
            [
                "libero-goal-7_repeat00",
                "libero-goal-7_repeat01",
                "libero-goal-7_repeat02",
                "libero-goal-7_repeat03",
            ],
        )
        snap = sched.snapshot()
        self.assertEqual(snap["counts"]["running_jobs"], 4)
        self.assertEqual(snap["counts"]["pending_jobs"], 0)

    def test_schedule_order_variants_and_fast_slot_continuous_claiming(self) -> None:
        clock = FakeClock()
        specs = [
            ("short_task", 0, 0, 100),
            ("long_task", 0, 0, 500),
            ("short_task", 1, 0, 100),
            ("long_task", 1, 0, 500),
        ]

        # 1. repeat_longest_first: repeat 0 (long then short), then repeat 1 (long then short)
        sched_rlf = WorklistScheduler(
            RecoveredState(run_id="r1", run_generation=1, jobs=_make_jobs(specs), slots=_make_slots(2)),
            WorklistConfig(concurrency=2, schedule_order="repeat_longest_first"),
            clock=clock,
        )
        p0 = sched_rlf.propose_claim("slot_00")
        p1 = sched_rlf.propose_claim("slot_01")
        assert p0 is not None and p1 is not None
        self.assertEqual([p0.job_id, p1.job_id], ["long_task_repeat00", "short_task_repeat00"])

        # Slot 00 is still busy on long_task_repeat00; Slot 01 finishes and immediately claims repeat 1 (no barrier!)
        for p in (p0, p1):
            sched_rlf.apply_committed(
                CommittedEvent(
                    kind="attempt_reserved",
                    slot_id=p.slot_id,
                    job_id=p.job_id,
                    attempt_id=p.attempt_id,
                    attempt_number=p.attempt_number,
                )
            )
        valid_dec = OutcomeDecision(classification="success", retry_permission="deny")
        sched_rlf.apply_committed(
            CommittedEvent(
                kind="outcome_committed",
                slot_id="slot_01",
                job_id=p1.job_id,
                attempt_id=p1.attempt_id,
                decision=valid_dec,
                commit_seq=1,
                cleanup_confirmed=True,
            )
        )
        # While archiving is still pending on slot_01, slot_01 cannot claim next job yet (backpressure)
        self.assertIsNone(sched_rlf.propose_claim("slot_01"))
        self.assertEqual(sched_rlf.archive_pending_count(), 1)
        # Once archive commits on slot_01, slot_01 claims long_task_repeat01 while slot_00 is still running repeat00
        sched_rlf.apply_committed(
            CommittedEvent(
                kind="archive_committed",
                slot_id="slot_01",
                job_id=p1.job_id,
                attempt_id=p1.attempt_id,
                output_states={"raw": "committed"},
                scratch_cleaned=True,
            )
        )
        p2 = sched_rlf.propose_claim("slot_01")
        assert p2 is not None
        self.assertEqual(p2.job_id, "long_task_repeat01")

        # 2. longest_first: both long_task repeats (0 then 1) come before short_task repeats
        sched_lf = WorklistScheduler(
            RecoveredState(run_id="r2", run_generation=1, jobs=_make_jobs(specs), slots=_make_slots(2)),
            WorklistConfig(concurrency=2, schedule_order="longest_first"),
            clock=clock,
        )
        lf0 = sched_lf.propose_claim("slot_00")
        lf1 = sched_lf.propose_claim("slot_01")
        assert lf0 is not None and lf1 is not None
        self.assertEqual([lf0.job_id, lf1.job_id], ["long_task_repeat00", "long_task_repeat01"])

        # 3. fifo: exact manifest order
        sched_fifo = WorklistScheduler(
            RecoveredState(run_id="r3", run_generation=1, jobs=_make_jobs(specs), slots=_make_slots(2)),
            WorklistConfig(concurrency=2, schedule_order="fifo"),
            clock=clock,
        )
        f0 = sched_fifo.propose_claim("slot_00")
        f1 = sched_fifo.propose_claim("slot_01")
        assert f0 is not None and f1 is not None
        self.assertEqual([f0.job_id, f1.job_id], ["short_task_repeat00", "long_task_repeat00"])

    def test_retry_budget_backoff_jitter_and_no_busy_loop_when_waiting(self) -> None:
        clock = FakeClock(initial=500.0)
        # Deterministic random_source returning 0.5 -> jitter = 0.8 + 0.4 * 0.5 = 1.0 (exact base backoff)
        jobs = _make_jobs([("task_a", 0, 0, 200)])
        slots = _make_slots(1)
        cfg = WorklistConfig(
            concurrency=1,
            max_retries_per_job=2,  # attempt_limit = 3
            retry_backoff_s=(10.0, 30.0),
        )
        sched = WorklistScheduler(
            RecoveredState(run_id="r_retry", run_generation=1, jobs=jobs, slots=slots),
            cfg,
            clock=clock,
            random_source=lambda: 0.5,
        )

        # Attempt 1 fails with retryable invalid
        p1 = sched.propose_claim("slot_00")
        assert p1 is not None
        self.assertEqual(p1.attempt_id, "attempt_001")
        sched.apply_committed(
            CommittedEvent(
                kind="attempt_reserved",
                slot_id="slot_00",
                job_id=p1.job_id,
                attempt_id=p1.attempt_id,
                attempt_number=p1.attempt_number,
            )
        )
        retry_dec = OutcomeDecision(
            classification="invalid",
            retry_permission="allow",
            failure_code="provider_transport",
            failure_scope="job",
        )
        plan1 = sched.plan_outcome_transition(p1.job_id, p1.attempt_id, retry_dec, wall_time_utc=2000.0)
        self.assertEqual(plan1.target_job_state, "RETRY_WAIT")
        self.assertEqual(plan1.sampled_backoff_s, 10.0)
        self.assertEqual(plan1.retry_until_utc, 2010.0)

        sched.apply_committed(
            CommittedEvent(
                kind="outcome_committed",
                slot_id="slot_00",
                job_id=p1.job_id,
                attempt_id=p1.attempt_id,
                decision=retry_dec,
                commit_seq=plan1.commit_seq,
                cleanup_confirmed=True,
                sampled_backoff_s=plan1.sampled_backoff_s,
                retry_until_utc=plan1.retry_until_utc,
            )
        )
        sched.apply_committed(
            CommittedEvent(
                kind="archive_committed",
                slot_id="slot_00",
                job_id=p1.job_id,
                attempt_id=p1.attempt_id,
                output_states={"raw": "committed"},
            )
        )

        # Job is in RETRY_WAIT: propose_claim returns None, next_ready_delay_s returns 10.0 (no busy loop)
        self.assertEqual(sched.jobs[p1.job_id].state, "RETRY_WAIT")
        self.assertIsNone(sched.propose_claim("slot_00"))
        self.assertAlmostEqual(sched.next_ready_delay_s() or 0.0, 10.0)
        self.assertFalse(sched.is_quiescent())

        # Advance clock by 4s -> still waiting (6s remaining)
        clock.advance(4.0)
        self.assertIsNone(sched.propose_claim("slot_00"))
        self.assertAlmostEqual(sched.next_ready_delay_s() or 0.0, 6.0)

        # Advance clock by 6s -> now ready! Claim attempt_002
        clock.advance(6.0)
        self.assertAlmostEqual(sched.next_ready_delay_s() or 0.0, 0.0)
        p2 = sched.propose_claim("slot_00")
        assert p2 is not None
        self.assertEqual(p2.attempt_id, "attempt_002")
        sched.apply_committed(
            CommittedEvent(
                kind="attempt_reserved",
                slot_id="slot_00",
                job_id=p2.job_id,
                attempt_id=p2.attempt_id,
                attempt_number=p2.attempt_number,
            )
        )

        # Attempt 2 also fails -> uses 2nd backoff entry (30.0s)
        plan2 = sched.plan_outcome_transition(p2.job_id, p2.attempt_id, retry_dec, wall_time_utc=2050.0)
        self.assertEqual(plan2.target_job_state, "RETRY_WAIT")
        self.assertEqual(plan2.sampled_backoff_s, 30.0)
        sched.apply_committed(
            CommittedEvent(
                kind="outcome_committed",
                slot_id="slot_00",
                job_id=p2.job_id,
                attempt_id=p2.attempt_id,
                decision=retry_dec,
                commit_seq=plan2.commit_seq,
                cleanup_confirmed=True,
                sampled_backoff_s=plan2.sampled_backoff_s,
                retry_until_utc=plan2.retry_until_utc,
            )
        )
        sched.apply_committed(
            CommittedEvent(
                kind="archive_committed",
                slot_id="slot_00",
                job_id=p2.job_id,
                attempt_id=p2.attempt_id,
                output_states={"raw": "committed"},
            )
        )

        # Advance clock 30s -> Claim attempt_003 (final budget)
        clock.advance(30.0)
        p3 = sched.propose_claim("slot_00")
        assert p3 is not None
        self.assertEqual(p3.attempt_id, "attempt_003")
        sched.apply_committed(
            CommittedEvent(
                kind="attempt_reserved",
                slot_id="slot_00",
                job_id=p3.job_id,
                attempt_id=p3.attempt_id,
                attempt_number=p3.attempt_number,
            )
        )
        plan3 = sched.plan_outcome_transition(p3.job_id, p3.attempt_id, retry_dec, wall_time_utc=2100.0)
        self.assertEqual(plan3.target_job_state, "EXHAUSTED_INVALID")
        sched.apply_committed(
            CommittedEvent(
                kind="outcome_committed",
                slot_id="slot_00",
                job_id=p3.job_id,
                attempt_id=p3.attempt_id,
                decision=retry_dec,
                commit_seq=plan3.commit_seq,
                cleanup_confirmed=True,
            )
        )
        sched.apply_committed(
            CommittedEvent(
                kind="archive_committed",
                slot_id="slot_00",
                job_id=p3.job_id,
                attempt_id=p3.attempt_id,
                output_states={"raw": "committed"},
            )
        )

        self.assertEqual(sched.jobs[p3.job_id].state, "EXHAUSTED_INVALID")
        self.assertTrue(sched.is_quiescent())
        self.assertTrue(sched.is_complete())
        snap = sched.snapshot()
        self.assertEqual(snap["run_state"], "completed")
        self.assertTrue(snap["completed_with_invalid"])
        self.assertEqual(snap["counts"]["terminal_invalid_jobs"], 1)
        self.assertEqual(snap["counts"]["invalid_attempts"], 3)

        # Idempotent --add-attempts 1 with op_id="op_1"
        sched.apply_committed(
            CommittedEvent(
                kind="budget_added",
                op_id="op_1",
                job_ids=(p3.job_id,),
                add_attempts=1,
                reason="add 1 retry",
            )
        )
        self.assertEqual(sched.jobs[p3.job_id].state, "PENDING")
        self.assertEqual(sched.jobs[p3.job_id].remaining_attempts(cfg), 1)
        # Re-applying same op_id="op_1" is a no-op
        sched.apply_committed(
            CommittedEvent(
                kind="budget_added",
                op_id="op_1",
                job_ids=(p3.job_id,),
                add_attempts=1,
                reason="duplicate replay",
            )
        )
        self.assertEqual(sched.jobs[p3.job_id].remaining_attempts(cfg), 1)

    def test_slot_isolation_not_reset_by_other_slot_and_circuit_breaker(self) -> None:
        clock = FakeClock()
        jobs = _make_jobs([("t", r, 0, 100) for r in range(6)])
        slots = _make_slots(2)
        cfg = WorklistConfig(
            concurrency=2,
            max_retries_per_job=2,
            max_slot_failures=2,
            max_consecutive_invalid=10,
        )
        sched = WorklistScheduler(
            RecoveredState(run_id="r_iso", run_generation=1, jobs=jobs, slots=slots),
            cfg,
            clock=clock,
        )

        # Slot 00 has 1 slot-scoped failure
        p0 = sched.propose_claim("slot_00")
        p1 = sched.propose_claim("slot_01")
        assert p0 is not None and p1 is not None
        for p in (p0, p1):
            sched.apply_committed(
                CommittedEvent(
                    kind="attempt_reserved",
                    slot_id=p.slot_id,
                    job_id=p.job_id,
                    attempt_id=p.attempt_id,
                    attempt_number=p.attempt_number,
                )
            )

        slot_fail_dec = OutcomeDecision(
            classification="invalid",
            retry_permission="allow",
            failure_code="pre_start_port_conflict",
            failure_scope="slot",
        )
        sched.apply_committed(
            CommittedEvent(
                kind="outcome_committed",
                slot_id="slot_00",
                job_id=p0.job_id,
                attempt_id=p0.attempt_id,
                decision=slot_fail_dec,
                commit_seq=1,
                cleanup_confirmed=True,
                sampled_backoff_s=0.0,
            )
        )
        sched.apply_committed(
            CommittedEvent(
                kind="archive_committed",
                slot_id="slot_00",
                job_id=p0.job_id,
                attempt_id=p0.attempt_id,
                output_states={"raw": "committed"},
            )
        )
        self.assertEqual(sched.slots["slot_00"].consecutive_failures, 1)
        self.assertTrue(sched.slots["slot_00"].healthy)

        # Slot 01 succeeds! This resets global consecutive_invalid, but MUST NOT reset slot_00's failure counter!
        sched.apply_committed(
            CommittedEvent(
                kind="outcome_committed",
                slot_id="slot_01",
                job_id=p1.job_id,
                attempt_id=p1.attempt_id,
                decision=OutcomeDecision(classification="success", retry_permission="deny"),
                commit_seq=2,
                cleanup_confirmed=True,
            )
        )
        sched.apply_committed(
            CommittedEvent(
                kind="archive_committed",
                slot_id="slot_01",
                job_id=p1.job_id,
                attempt_id=p1.attempt_id,
                output_states={"raw": "committed"},
            )
        )
        self.assertEqual(sched.consecutive_invalid, 0)
        self.assertEqual(sched.slots["slot_00"].consecutive_failures, 1)

        # Slot 00 fails a 2nd time -> reaches max_slot_failures=2 and becomes isolated!
        p2 = sched.propose_claim("slot_00")
        assert p2 is not None
        sched.apply_committed(
            CommittedEvent(
                kind="attempt_reserved",
                slot_id="slot_00",
                job_id=p2.job_id,
                attempt_id=p2.attempt_id,
                attempt_number=p2.attempt_number,
            )
        )
        sched.apply_committed(
            CommittedEvent(
                kind="outcome_committed",
                slot_id="slot_00",
                job_id=p2.job_id,
                attempt_id=p2.attempt_id,
                decision=slot_fail_dec,
                commit_seq=3,
                cleanup_confirmed=True,
                sampled_backoff_s=0.0,
            )
        )
        sched.apply_committed(
            CommittedEvent(
                kind="archive_committed",
                slot_id="slot_00",
                job_id=p2.job_id,
                attempt_id=p2.attempt_id,
                output_states={"raw": "committed"},
            )
        )
        self.assertFalse(sched.slots["slot_00"].healthy)
        self.assertIsNone(sched.propose_claim("slot_00"))
        # Slot 01 remains healthy and can still claim!
        self.assertIsNotNone(sched.propose_claim("slot_01"))

    def test_recovery_backoff_clamping(self) -> None:
        # Clamped to [0, sampled_backoff_s] even if wall clock jumped backwards
        self.assertEqual(
            compute_remaining_backoff_on_recovery(sampled_backoff_s=12.0, retry_until_utc=1100.0, now_wall_utc=1000.0),
            12.0,
        )
        self.assertEqual(
            compute_remaining_backoff_on_recovery(sampled_backoff_s=12.0, retry_until_utc=1005.0, now_wall_utc=1000.0),
            5.0,
        )
        self.assertEqual(
            compute_remaining_backoff_on_recovery(sampled_backoff_s=12.0, retry_until_utc=990.0, now_wall_utc=1000.0),
            0.0,
        )

    def test_zero_retries_and_backoff_list_clamping_with_jitter_bounds(self) -> None:
        clock = FakeClock(initial=100.0)
        # 1. max_retries_per_job = 0 -> initial_attempt_limit = 1; first retryable failure goes straight to EXHAUSTED_INVALID
        cfg_zero = WorklistConfig(concurrency=1, max_retries_per_job=0, retry_backoff_s=(5.0,))
        sched_zero = WorklistScheduler(
            RecoveredState(run_id="r_zero", run_generation=1, jobs=_make_jobs([("t0", 0, 0, 50)]), slots=_make_slots(1)),
            cfg_zero,
            clock=clock,
        )
        p = sched_zero.propose_claim("slot_00")
        assert p is not None
        sched_zero.apply_committed(
            CommittedEvent(kind="attempt_reserved", slot_id="slot_00", job_id=p.job_id, attempt_id=p.attempt_id, attempt_number=1)
        )
        # Reservation immediately deducts remaining_attempts to 0
        self.assertEqual(sched_zero.jobs[p.job_id].remaining_attempts(cfg_zero), 0)
        retry_dec = OutcomeDecision(classification="invalid", retry_permission="allow", failure_code="provider_transport")
        plan = sched_zero.plan_outcome_transition(p.job_id, p.attempt_id, retry_dec)
        self.assertEqual(plan.target_job_state, "EXHAUSTED_INVALID")

        # 2. Backoff list clamping when retry index exceeds len(retry_backoff_s) and jitter bounds [0.8, 1.2]
        cfg_clamp = WorklistConfig(concurrency=1, max_retries_per_job=4, retry_backoff_s=(10.0, 20.0))
        rng_vals = [0.0, 1.0, 0.5]
        sched_clamp = WorklistScheduler(
            RecoveredState(run_id="r_clamp", run_generation=1, jobs=_make_jobs([("tc", 0, 0, 50)]), slots=_make_slots(1)),
            cfg_clamp,
            clock=clock,
            random_source=lambda: rng_vals.pop(0),
        )
        # Retry 1 (rng=0.0 -> 0.8 * 10.0 = 8.0)
        self.assertAlmostEqual(sched_clamp.sample_backoff_s(1), 8.0)
        # Retry 2 (rng=1.0 -> 1.2 * 20.0 = 24.0)
        self.assertAlmostEqual(sched_clamp.sample_backoff_s(2), 24.0)
        # Retry 3 exceeds len=2 -> clamps to last element 20.0 (rng=0.5 -> 1.0 * 20.0 = 20.0)
        self.assertAlmostEqual(sched_clamp.sample_backoff_s(5), 20.0)

    def test_provider_run_block_and_stop_on_invalid_and_blocked_retried_guardrails(self) -> None:
        clock = FakeClock(initial=1000.0)
        jobs = _make_jobs([("j", r, 0, 100) for r in range(3)])
        slots = _make_slots(2)
        cfg = WorklistConfig(concurrency=2, max_retries_per_job=1, max_consecutive_invalid=5, stop_on_invalid=False)
        sched = WorklistScheduler(
            RecoveredState(run_id="r_blk", run_generation=1, jobs=jobs, slots=slots),
            cfg,
            clock=clock,
        )

        # Claim j_repeat00 on slot_00 and j_repeat01 on slot_01
        p0 = sched.propose_claim("slot_00")
        p1 = sched.propose_claim("slot_01")
        assert p0 is not None and p1 is not None
        for p in (p0, p1):
            sched.apply_committed(
                CommittedEvent(kind="attempt_reserved", slot_id=p.slot_id, job_id=p.job_id, attempt_id=p.attempt_id, attempt_number=p.attempt_number)
            )

        # j_repeat00 fails with provider-scoped auth failure before execution activity
        prov_dec = OutcomeDecision(
            classification="invalid",
            retry_permission="deny",
            failure_code="provider_auth_or_config",
            failure_scope="provider",
        )
        plan0 = sched.plan_outcome_transition(p0.job_id, p0.attempt_id, prov_dec)
        self.assertEqual(plan0.target_job_state, "BLOCKED")
        self.assertTrue(plan0.block_run)
        self.assertEqual(plan0.block_run_reason, "provider_blocked:provider_auth_or_config")

        sched.apply_committed(
            CommittedEvent(
                kind="outcome_committed",
                slot_id="slot_00",
                job_id=p0.job_id,
                attempt_id=p0.attempt_id,
                decision=prov_dec,
                commit_seq=plan0.commit_seq,
                cleanup_confirmed=True,
                has_execution_activity=False,
            )
        )
        sched.apply_committed(
            CommittedEvent(kind="archive_committed", slot_id="slot_00", job_id=p0.job_id, attempt_id=p0.attempt_id, output_states={"raw": "committed"})
        )

        # Dispatch is now blocked globally: slot_00 cannot claim j_repeat02, while slot_01 finishes in-flight p1 normally
        self.assertTrue(sched.dispatch_blocked)
        self.assertIsNone(sched.propose_claim("slot_00"))
        self.assertFalse(sched.is_quiescent())

        # In-flight p1 finishes with valid success
        sched.apply_committed(
            CommittedEvent(
                kind="outcome_committed",
                slot_id="slot_01",
                job_id=p1.job_id,
                attempt_id=p1.attempt_id,
                decision=OutcomeDecision(classification="success", retry_permission="deny"),
                commit_seq=2,
                cleanup_confirmed=True,
            )
        )
        sched.apply_committed(
            CommittedEvent(kind="archive_committed", slot_id="slot_01", job_id=p1.job_id, attempt_id=p1.attempt_id, output_states={"raw": "committed"})
        )
        self.assertTrue(sched.is_quiescent())

        # Now test --retry-blocked on j_repeat00 (which has remaining_attempts=1 and has_execution_activity=False)
        sched.apply_committed(
            CommittedEvent(kind="blocked_retried", op_id="op_rb_1", job_ids=(p0.job_id,), reason="fixed API key")
        )
        self.assertEqual(sched.jobs[p0.job_id].state, "PENDING")
        self.assertFalse(sched.dispatch_blocked)

        # If a BLOCKED job had execution_activity=True or native retryable=False, blocked_retried MUST refuse to unblock it!
        p0_again = sched.propose_claim("slot_00")
        assert p0_again is not None and p0_again.job_id == p0.job_id
        sched.apply_committed(
            CommittedEvent(
                kind="attempt_reserved",
                slot_id="slot_00",
                job_id=p0_again.job_id,
                attempt_id=p0_again.attempt_id,
                attempt_number=p0_again.attempt_number,
            )
        )
        # Fails with execution_activity=True -> even with budget_added + blocked_retried, cannot unblock
        sched.apply_committed(
            CommittedEvent(
                kind="outcome_committed",
                slot_id="slot_00",
                job_id=p0_again.job_id,
                attempt_id=p0_again.attempt_id,
                decision=prov_dec,
                commit_seq=3,
                cleanup_confirmed=True,
                has_execution_activity=True,
            )
        )
        sched.apply_committed(
            CommittedEvent(
                kind="archive_committed",
                slot_id="slot_00",
                job_id=p0_again.job_id,
                attempt_id=p0_again.attempt_id,
                output_states={"raw": "committed"},
            )
        )
        self.assertEqual(sched.jobs[p0.job_id].state, "BLOCKED")
        sched.apply_committed(
            CommittedEvent(kind="budget_added", op_id="op_add_blk", job_ids=(p0.job_id,), add_attempts=1)
        )
        sched.apply_committed(
            CommittedEvent(kind="blocked_retried", op_id="op_rb_2", job_ids=(p0.job_id,))
        )
        # Still BLOCKED because has_execution_activity=True on the last attempt!
        self.assertEqual(sched.jobs[p0.job_id].state, "BLOCKED")

    def test_archive_failure_orthogonality_and_cleanup_unconfirmed_isolation_and_interrupted_resume(self) -> None:
        clock = FakeClock(initial=1000.0)
        jobs = _make_jobs([("j0", 0, 0, 100), ("j1", 0, 0, 100)])
        slots = _make_slots(2)
        cfg = WorklistConfig(concurrency=2, max_retries_per_job=1)
        sched = WorklistScheduler(
            RecoveredState(run_id="r_arch", run_generation=1, jobs=jobs, slots=slots),
            cfg,
            clock=clock,
        )

        p0 = sched.propose_claim("slot_00")
        p1 = sched.propose_claim("slot_01")
        assert p0 is not None and p1 is not None
        for p in (p0, p1):
            sched.apply_committed(
                CommittedEvent(kind="attempt_reserved", slot_id=p.slot_id, job_id=p.job_id, attempt_id=p.attempt_id, attempt_number=p.attempt_number)
            )

        # 1. j0 succeeds, but cleanup_confirmed=False -> slot_00 is immediately isolated!
        valid_dec = OutcomeDecision(classification="success", retry_permission="deny")
        plan0 = sched.plan_outcome_transition(p0.job_id, p0.attempt_id, valid_dec, cleanup_confirmed=False)
        self.assertTrue(plan0.isolate_slot)
        sched.apply_committed(
            CommittedEvent(
                kind="outcome_committed",
                slot_id="slot_00",
                job_id=p0.job_id,
                attempt_id=p0.attempt_id,
                decision=valid_dec,
                commit_seq=plan0.commit_seq,
                cleanup_confirmed=False,
            )
        )
        self.assertFalse(sched.slots["slot_00"].healthy)

        # Archive fails on j0 -> j0 outcome remains COMPLETED_VALID, active archiving_attempt_id clears,
        # but slot_00 has archive_backpressure=True and snapshot reports archive_failed_attempts=1
        sched.apply_committed(
            CommittedEvent(
                kind="archive_committed",
                slot_id="slot_00",
                job_id=p0.job_id,
                attempt_id=p0.attempt_id,
                output_states={"raw": "failed"},
                reason="ENOSPC",
            )
        )
        self.assertEqual(sched.jobs[p0.job_id].state, "COMPLETED_VALID")
        self.assertEqual(sched.jobs[p0.job_id].selected_attempt_id, p0.attempt_id)
        self.assertIsNone(sched.slots["slot_00"].archiving_attempt_id)
        self.assertTrue(sched.slots["slot_00"].archive_backpressure)
        self.assertEqual(sched.archive_failed_count(), 1)

        # 2. j1 is interrupted on slot_01 -> transitions to INTERRUPTED; then resumed via interrupted_resumed
        sched.apply_committed(
            CommittedEvent(
                kind="outcome_committed",
                slot_id="slot_01",
                job_id=p1.job_id,
                attempt_id=p1.attempt_id,
                decision=OutcomeDecision(
                    classification="interrupted",
                    retry_permission="allow",
                    failure_code="user_cancelled",
                ),
                commit_seq=2,
                cleanup_confirmed=True,
                attempt_state="interrupted",
            )
        )
        sched.apply_committed(
            CommittedEvent(
                kind="archive_committed",
                slot_id="slot_01",
                job_id=p1.job_id,
                attempt_id=p1.attempt_id,
                output_states={"raw": "committed"},
            )
        )
        self.assertEqual(sched.jobs[p1.job_id].state, "INTERRUPTED")
        # Both slots are now quiescent even though j0 had archive failure!
        self.assertTrue(sched.is_quiescent())

        # Ordinary resume re-queues INTERRUPTED jobs that still have remaining budget
        sched.apply_committed(CommittedEvent(kind="interrupted_resumed"))
        self.assertEqual(sched.jobs[p1.job_id].state, "PENDING")
        p1_retry = sched.propose_claim("slot_01")
        assert p1_retry is not None
        self.assertEqual(p1_retry.job_id, p1.job_id)
        self.assertEqual(p1_retry.attempt_id, "attempt_002")

    def test_config_validation_for_dynamic_vs_legacy(self) -> None:
        ws = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Dynamic worklist allows concurrency = min(requested, len(units) * repeats)
            # demo_goal7 has 1 unit; with repeats=4 and concurrency=4, dynamic_worklist resolves concurrency=4!
            dyn_recipe = Path(tmp) / "dyn_1x4.yaml"
            dyn_recipe.write_text(
                yaml.safe_dump(
                    {
                        "name": "dyn_1x4",
                        "benchmark": "libero",
                        "taskset": "libero/demo_goal7",
                        "protocol": "direct_rgb_compact_v2",
                        "model": "deepseek_official",
                        "execution": {
                            "scheduler": "dynamic_worklist",
                            "repeats": 4,
                            "concurrency": 4,
                            "gpus": [0],
                            "base_port": 19690,
                            "schedule_order": "repeat_longest_first",
                            "max_retries_per_job": 2,
                            "retry_backoff_s": [10, 30],
                            "max_consecutive_invalid": 6,
                        },
                    }
                )
            )
            res_dyn = resolve_experiment(dyn_recipe, offline=True, root=ws)
            self.assertEqual(res_dyn.scheduler, "dynamic_worklist")
            self.assertEqual(len(res_dyn.units), 1)
            self.assertEqual(res_dyn.repeats, 4)
            self.assertEqual(res_dyn.concurrency, 4)
            self.assertEqual(res_dyn.to_worklist_config().initial_attempt_limit, 3)

            # 2. Explicit legacy_static truncates concurrency to len(units) == 1
            leg_recipe = Path(tmp) / "leg_1x4.yaml"
            leg_recipe.write_text(
                yaml.safe_dump(
                    {
                        "name": "leg_1x4",
                        "benchmark": "libero",
                        "taskset": "libero/demo_goal7",
                        "protocol": "direct_rgb_compact_v2",
                        "model": "deepseek_official",
                        "execution": {
                            "scheduler": "legacy_static",
                            "repeats": 4,
                            "concurrency": 4,
                        },
                    }
                )
            )
            res_leg = resolve_experiment(leg_recipe, offline=True, root=ws)
            self.assertEqual(res_leg.scheduler, "legacy_static")
            self.assertEqual(res_leg.concurrency, 1)

            # 2b. Omitting execution.scheduler defaults to dynamic_worklist (Phase E)
            def_recipe = Path(tmp) / "def_1x4.yaml"
            def_recipe.write_text(
                yaml.safe_dump(
                    {
                        "name": "def_1x4",
                        "benchmark": "libero",
                        "taskset": "libero/demo_goal7",
                        "protocol": "direct_rgb_compact_v2",
                        "model": "deepseek_official",
                        "execution": {
                            "repeats": 4,
                            "concurrency": 4,
                        },
                    }
                )
            )
            res_def = resolve_experiment(def_recipe, offline=True, root=ws)
            self.assertEqual(res_def.scheduler, "dynamic_worklist")
            self.assertEqual(res_def.concurrency, 4)

            # 3. Invalid execution configs rejected in resolve_experiment
            for bad_exec in (
                {"scheduler": "unknown_sched"},
                {"schedule_order": "random_order"},
                {"max_retries_per_job": -1},
                {"retry_backoff_s": []},
                {"retry_backoff_s": [-5]},
                {"concurrency": 0},
                {"base_port": 80},
                {"gpus": []},
            ):
                bad_path = Path(tmp) / "bad.yaml"
                bad_path.write_text(
                    yaml.safe_dump(
                        {
                            "name": "bad",
                            "benchmark": "libero",
                            "taskset": "libero/demo_goal7",
                            "protocol": "direct_rgb_compact_v2",
                            "model": "deepseek_official",
                            "execution": bad_exec,
                        }
                    )
                )
                with self.assertRaises(ValueError, msg=f"Failed to reject {bad_exec}"):
                    resolve_experiment(bad_path, offline=True, root=ws)

            # 4. Unsafe unit_key rejected
            for unsafe_uk in ("../escape", "a/b", ".hidden", ""):
                with self.assertRaises(ValueError):
                    validate_unit_key(unsafe_uk)


if __name__ == "__main__":
    unittest.main()
