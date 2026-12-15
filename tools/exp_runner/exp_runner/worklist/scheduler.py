"""Pure in-memory dynamic worklist state machine with zero filesystem or process I/O."""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from ..outcome import OutcomeDecision
from .models import (
    AttemptRecord,
    ClaimProposal,
    CommittedEvent,
    JobRecord,
    OutcomeTransitionPlan,
    RecoveredState,
    RunState,
    SlotRecord,
    WorklistConfig,
    can_requeue_interrupted_job,
    can_requeue_on_budget_added,
    can_unblock_on_blocked_retried,
    derive_run_state,
    format_attempt_id,
    is_clearable_run_block,
    next_attempt_number,
    parse_attempt_number,
    sample_backoff_delay,
    sort_attempt_ids,
)


class WorklistScheduler:
    """Pure in-memory dynamic worklist state machine with zero filesystem or process I/O."""

    def __init__(
        self,
        recovered_state: RecoveredState,
        config: WorklistConfig,
        *,
        clock: Callable[[], float],
        random_source: random.Random | Callable[[], float] | None = None,
    ) -> None:
        self.config = config
        self._clock = clock
        if random_source is None:
            self._rand_fn: Callable[[], float] = random.Random().random
        elif isinstance(random_source, random.Random):
            self._rand_fn = random_source.random
        elif callable(random_source):
            self._rand_fn = random_source
        else:
            raise TypeError(f"Unsupported random_source: {type(random_source)!r}")

        self.run_id = recovered_state.run_id
        self.run_generation = recovered_state.run_generation
        self.jobs: dict[str, JobRecord] = {j.job_id: j for j in recovered_state.jobs}
        self._job_order: list[str] = [j.job_id for j in sorted(recovered_state.jobs, key=lambda x: x.manifest_index)]
        self.slots: dict[str, SlotRecord] = {s.slot_id: s for s in recovered_state.slots}
        self._next_commit_seq = max(1, int(recovered_state.next_commit_seq))
        self.consecutive_invalid = max(0, int(recovered_state.consecutive_invalid))
        self.dispatch_blocked = bool(recovered_state.dispatch_blocked)
        self.block_reason = recovered_state.block_reason
        self.draining = bool(recovered_state.draining)
        self.interrupted = bool(recovered_state.interrupted)
        self.scratch_backpressure = False

        # Guard against concurrent proposal before reserve/apply_committed completes
        self._inflight_job_proposals: dict[str, ClaimProposal] = {}
        self._inflight_slot_proposals: dict[str, str] = {}

    def _job_sort_key(self, job: JobRecord) -> tuple[Any, ...]:
        est_steps = job.max_steps if (job.max_steps is not None and job.max_steps > 0) else self.config.default_estimated_steps
        order = self.config.schedule_order
        if order == "repeat_longest_first":
            return (job.repeat, -est_steps, job.manifest_index)
        if order == "longest_first":
            return (-est_steps, job.manifest_index)
        if order == "fifo":
            return (job.manifest_index,)
        raise ValueError(f"Unsupported schedule_order: {order!r}")

    def _promote_due_retries(self, now_mono: float) -> None:
        for job in self.jobs.values():
            if job.state == "RETRY_WAIT":
                if job.retry_deadline_mono is None or job.retry_deadline_mono <= now_mono:
                    job.state = "PENDING"
                    job.retry_deadline_mono = None
                    job.retry_until_utc = None

    def sample_backoff_s(self, retry_number: int) -> float:
        """Sample backoff with ±20% jitter for 1-indexed `retry_number`."""
        return sample_backoff_delay(self.config, retry_number, self._rand_fn)

    def can_dispatch(self) -> bool:
        return not (
            self.dispatch_blocked
            or self.draining
            or self.interrupted
            or self.scratch_backpressure
        )

    def count_ready_jobs(self) -> int:
        """Return count of currently claimable PENDING jobs (promoting due retries first)."""
        if not self.can_dispatch():
            return 0
        now_mono = float(self._clock())
        self._promote_due_retries(now_mono)
        ready = 0
        for job_id in self._job_order:
            job = self.jobs[job_id]
            if job.state != "PENDING" or job_id in self._inflight_job_proposals:
                continue
            if job.selected_attempt_id is not None:
                job.state = "COMPLETED_VALID"
                continue
            if job.active_attempt_id is not None or job.remaining_attempts(self.config) <= 0:
                continue
            ready += 1
        return ready

    def propose_claim(self, slot_id: str) -> ClaimProposal | None:
        """Select the highest-priority ready job for `slot_id` without mutating committed state."""
        if not self.can_dispatch():
            return None
        slot = self.slots.get(slot_id)
        if slot is None or not slot.is_available:
            return None
        if slot_id in self._inflight_slot_proposals:
            return None

        now_mono = float(self._clock())
        self._promote_due_retries(now_mono)

        candidates: list[JobRecord] = []
        for job_id in self._job_order:
            job = self.jobs[job_id]
            if job.state != "PENDING" or job_id in self._inflight_job_proposals:
                continue
            if job.selected_attempt_id is not None:
                # Invariant 2: once a valid outcome is selected, never execute again.
                job.state = "COMPLETED_VALID"
                continue
            if job.active_attempt_id is not None or job.remaining_attempts(self.config) <= 0:
                continue
            candidates.append(job)

        if not candidates:
            return None

        candidates.sort(key=self._job_sort_key)
        chosen = candidates[0]
        next_num = next_attempt_number(chosen.attempts.keys())
        attempt_id = format_attempt_id(next_num)
        proposal = ClaimProposal(
            slot_id=slot_id,
            job_id=chosen.job_id,
            attempt_id=attempt_id,
            attempt_number=next_num,
            unit_key=chosen.unit_key,
            raw_task_id=chosen.raw_task_id,
            suite=chosen.suite,
            seed=chosen.seed,
            repeat=chosen.repeat,
            max_steps=chosen.max_steps,
            run_generation=self.run_generation,
            reserved_attempts_after=chosen.reserved_attempts + 1,
            attempt_limit=chosen.attempt_limit(self.config),
        )
        self._inflight_job_proposals[chosen.job_id] = proposal
        self._inflight_slot_proposals[slot_id] = chosen.job_id
        return proposal

    def abort_proposal(self, proposal: ClaimProposal, *, block_reason: str | None = None) -> None:
        """Release an uncommitted proposal when reservation persistence fails and stop dispatch if needed."""
        self._inflight_job_proposals.pop(proposal.job_id, None)
        self._inflight_slot_proposals.pop(proposal.slot_id, None)
        if block_reason:
            self.dispatch_blocked = True
            self.block_reason = block_reason

    def _compute_invalid_breaker_plan(
        self,
        decision: OutcomeDecision,
        slot: SlotRecord | None,
    ) -> tuple[bool, str | None, bool, str | None]:
        """Compute `(block_run, block_run_reason, isolate_slot, isolate_reason)` for an invalid outcome."""
        next_consec_invalid = self.consecutive_invalid + 1
        scope_block = decision.failure_scope in ("run", "provider")
        block_run = bool(
            scope_block
            or self.config.stop_on_invalid
            or next_consec_invalid >= self.config.max_consecutive_invalid
        )
        if scope_block:
            block_run_reason: str | None = f"{decision.failure_scope}_blocked:{decision.failure_code}"
        elif self.config.stop_on_invalid:
            block_run_reason = self.block_reason or "stop_on_invalid"
        elif next_consec_invalid >= self.config.max_consecutive_invalid:
            block_run_reason = self.block_reason or f"max_consecutive_invalid:{next_consec_invalid}"
        else:
            block_run_reason = None

        isolate_slot = False
        isolate_reason: str | None = None
        if decision.failure_scope == "slot" and slot is not None:
            if slot.consecutive_failures + 1 >= self.config.max_slot_failures:
                isolate_slot = True
                isolate_reason = f"slot_failure_budget_exhausted:{decision.failure_code}"
        return block_run, block_run_reason, isolate_slot, isolate_reason

    def plan_outcome_transition(
        self,
        job_id: str,
        attempt_id: str,
        decision: OutcomeDecision,
        *,
        slot_id: str | None = None,
        cleanup_confirmed: bool = True,
        wall_time_utc: float = 0.0,
    ) -> OutcomeTransitionPlan:
        """Compute the deterministic outcome transition, commit sequence, and retry schedule before writing outcome.json."""
        job = self.jobs[job_id]
        att = job.attempts.get(attempt_id)
        resolved_slot_id = slot_id or (att.slot_id if att is not None else None)
        slot = self.slots.get(resolved_slot_id) if resolved_slot_id else None
        commit_seq = self._next_commit_seq
        now_mono = float(self._clock())

        if job.selected_attempt_id is not None and job.selected_attempt_id != attempt_id:
            target = "NEEDS_REVIEW" if decision.is_valid else "COMPLETED_VALID"
            return OutcomeTransitionPlan(
                job_id=job_id,
                attempt_id=attempt_id,
                commit_seq=commit_seq,
                decision=decision,
                target_job_state=target,
                isolate_slot=not cleanup_confirmed,
                isolate_reason="cleanup_unconfirmed" if not cleanup_confirmed else None,
            )

        if decision.is_valid:
            return OutcomeTransitionPlan(
                job_id=job_id,
                attempt_id=attempt_id,
                commit_seq=commit_seq,
                decision=decision,
                target_job_state="COMPLETED_VALID",
                isolate_slot=not cleanup_confirmed,
                isolate_reason="cleanup_unconfirmed" if not cleanup_confirmed else None,
            )

        if not cleanup_confirmed:
            return OutcomeTransitionPlan(
                job_id=job_id,
                attempt_id=attempt_id,
                commit_seq=commit_seq,
                decision=decision,
                target_job_state="NEEDS_REVIEW",
                isolate_slot=True,
                isolate_reason="cleanup_unconfirmed",
            )

        if decision.is_needs_review:
            return OutcomeTransitionPlan(
                job_id=job_id,
                attempt_id=attempt_id,
                commit_seq=commit_seq,
                decision=decision,
                target_job_state="NEEDS_REVIEW",
            )

        if decision.is_interrupted:
            return OutcomeTransitionPlan(
                job_id=job_id,
                attempt_id=attempt_id,
                commit_seq=commit_seq,
                decision=decision,
                target_job_state="INTERRUPTED",
            )

        block_run, block_run_reason, isolate_slot, isolate_reason = self._compute_invalid_breaker_plan(decision, slot)
        can_auto_retry = (
            decision.allows_automatic_retry
            and job.allow_automatic_retry is True
            and decision.failure_scope not in ("run", "provider")
        )
        if can_auto_retry and job.remaining_attempts(self.config) > 0:
            backoff_s = self.sample_backoff_s(job.retry_count + 1)
            return OutcomeTransitionPlan(
                job_id=job_id,
                attempt_id=attempt_id,
                commit_seq=commit_seq,
                decision=decision,
                target_job_state="RETRY_WAIT",
                sampled_backoff_s=backoff_s,
                retry_until_utc=wall_time_utc + backoff_s,
                retry_deadline_mono=now_mono + backoff_s,
                isolate_slot=isolate_slot,
                isolate_reason=isolate_reason,
                block_run=block_run,
                block_run_reason=block_run_reason,
            )

        target_state = "EXHAUSTED_INVALID" if can_auto_retry else "BLOCKED"
        return OutcomeTransitionPlan(
            job_id=job_id,
            attempt_id=attempt_id,
            commit_seq=commit_seq,
            decision=decision,
            target_job_state=target_state,
            isolate_slot=isolate_slot,
            isolate_reason=isolate_reason,
            block_run=block_run,
            block_run_reason=block_run_reason,
        )

    def _can_requeue_interrupted_job(self, job: JobRecord) -> bool:
        return can_requeue_interrupted_job(job, self.config)

    # ---- Per-event CommittedEvent handlers ----

    def _apply_attempt_reserved(self, event: CommittedEvent) -> None:
        assert event.job_id is not None and event.slot_id is not None and event.attempt_id is not None
        proposal = self._inflight_job_proposals.pop(event.job_id, None)
        self._inflight_slot_proposals.pop(event.slot_id, None)
        was_proposed = proposal is not None and proposal.attempt_id == event.attempt_id

        if not was_proposed and not self.can_dispatch():
            raise RuntimeError(f"Cannot reserve attempt while dispatch is blocked/stopped ({self.block_reason})")
        job = self.jobs[event.job_id]
        if job.selected_attempt_id is not None:
            raise RuntimeError(f"Cannot reserve attempt for already valid job {job.job_id}")
        if job.active_attempt_id is not None:
            raise RuntimeError(f"Job {job.job_id} already has active attempt {job.active_attempt_id}")
        if job.state not in ("PENDING", "RETRY_WAIT"):
            raise RuntimeError(f"Job {job.job_id} in state {job.state!r} cannot be reserved")
        if job.remaining_attempts(self.config) <= 0:
            raise RuntimeError(f"Job {job.job_id} has exhausted its attempt budget")

        slot = self.slots[event.slot_id]
        if not slot.is_available:
            raise RuntimeError(f"Slot {slot.slot_id} is not available for reservation")

        att_num = event.attempt_number or parse_attempt_number(event.attempt_id)
        att = AttemptRecord(
            attempt_id=event.attempt_id,
            attempt_number=att_num,
            slot_id=event.slot_id,
            run_generation=event.run_generation or self.run_generation,
            state="reserved",
            archive_states={out: "pending" for out in self.config.required_archive_outputs},
        )
        job.attempts[event.attempt_id] = att
        job.reserved_attempts = max(job.reserved_attempts + 1, len(job.attempts))
        job.active_attempt_id = event.attempt_id
        job.state = "RUNNING"
        job.unblock_authorized = False
        job.retry_deadline_mono = None
        job.retry_until_utc = None

        slot.active_job_id = job.job_id
        slot.active_attempt_id = event.attempt_id

    def _apply_attempt_progress(self, event: CommittedEvent) -> None:
        assert event.job_id is not None and event.attempt_id is not None
        att = self.jobs[event.job_id].attempts[event.attempt_id]
        att.state = "starting" if event.kind == "attempt_started" else "running"
        if event.kind == "attempt_running":
            att.has_execution_activity = True

    def _apply_invalid_outcome(
        self,
        job: JobRecord,
        att: AttemptRecord,
        slot: SlotRecord | None,
        event: CommittedEvent,
    ) -> None:
        assert event.decision is not None
        decision = event.decision
        self.consecutive_invalid += 1
        if self.config.stop_on_invalid:
            self.dispatch_blocked = True
            self.block_reason = self.block_reason or "stop_on_invalid"
        elif self.consecutive_invalid >= self.config.max_consecutive_invalid:
            self.dispatch_blocked = True
            self.block_reason = self.block_reason or f"max_consecutive_invalid:{self.consecutive_invalid}"

        if decision.failure_scope in ("run", "provider"):
            self.dispatch_blocked = True
            self.block_reason = f"{decision.failure_scope}_blocked:{decision.failure_code}"
        elif decision.failure_scope == "slot" and slot is not None:
            slot.consecutive_failures += 1
            if slot.consecutive_failures >= self.config.max_slot_failures:
                slot.healthy = False
                slot.isolated_reason = f"slot_failure_budget_exhausted:{decision.failure_code}"

        can_auto_retry = (
            decision.allows_automatic_retry
            and job.allow_automatic_retry is True
            and decision.failure_scope not in ("run", "provider")
        )
        if can_auto_retry:
            job.retry_count += 1
            if job.remaining_attempts(self.config) > 0:
                backoff_s = (
                    float(event.sampled_backoff_s)
                    if event.sampled_backoff_s is not None
                    else self.sample_backoff_s(job.retry_count)
                )
                att.sampled_backoff_s = backoff_s
                job.last_backoff_s = backoff_s
                job.retry_until_utc = event.retry_until_utc
                job.retry_deadline_mono = float(self._clock()) + backoff_s
                job.state = "RETRY_WAIT"
            else:
                job.state = "EXHAUSTED_INVALID"
        else:
            job.state = "BLOCKED"
            job.block_reason = decision.failure_code or "blocked"
            job.block_scope = decision.failure_scope or "job"

    def _apply_outcome_committed(self, event: CommittedEvent) -> None:
        assert event.job_id is not None and event.attempt_id is not None and event.decision is not None
        job = self.jobs[event.job_id]
        att = job.attempts[event.attempt_id]
        decision = event.decision
        commit_seq = event.commit_seq if event.commit_seq is not None else self._next_commit_seq
        self._next_commit_seq = max(self._next_commit_seq, commit_seq + 1)

        att.decision = decision
        att.commit_seq = commit_seq
        att.cleanup_confirmed = event.cleanup_confirmed
        att.has_execution_activity = bool(event.has_execution_activity)
        att.sampled_backoff_s = event.sampled_backoff_s
        att.retry_until_utc = event.retry_until_utc
        att.state = event.attempt_state

        if job.active_attempt_id == event.attempt_id:
            job.active_attempt_id = None

        slot = self.slots.get(event.slot_id or att.slot_id)
        if slot is not None and slot.active_attempt_id == event.attempt_id:
            slot.active_job_id = None
            slot.active_attempt_id = None
            if not att.is_archive_complete(self.config.required_archive_outputs):
                slot.archiving_job_id = job.job_id
                slot.archiving_attempt_id = att.attempt_id

        if not event.cleanup_confirmed and slot is not None:
            slot.healthy = False
            slot.isolated_reason = "cleanup_unconfirmed"

        if job.selected_attempt_id is not None and job.selected_attempt_id != event.attempt_id:
            if decision.is_valid:
                job.selected_attempt_id = None
                job.state = "NEEDS_REVIEW"
                job.review_reason = "conflicting_valid_outcomes"
            else:
                job.state = "COMPLETED_VALID"
            return

        if decision.is_valid:
            self.consecutive_invalid = 0
            if slot is not None and event.cleanup_confirmed:
                slot.consecutive_failures = 0
            job.selected_attempt_id = event.attempt_id
            job.state = "COMPLETED_VALID"
            job.block_reason = None
            job.block_scope = None
            job.review_reason = None
            job.retry_until_utc = None
            job.retry_deadline_mono = None
            return

        if not event.cleanup_confirmed:
            job.state = "NEEDS_REVIEW"
            job.review_reason = (
                decision.failure_code
                if (decision.is_needs_review and decision.failure_code)
                else "cleanup_unconfirmed"
            )
            return

        if decision.is_needs_review:
            job.state = "NEEDS_REVIEW"
            job.review_reason = decision.failure_code or "needs_review"
            return

        if decision.is_interrupted:
            job.state = "INTERRUPTED"
            return

        self._apply_invalid_outcome(job, att, slot, event)

    def _apply_archive_started(self, event: CommittedEvent) -> None:
        assert event.job_id is not None and event.attempt_id is not None
        att = self.jobs[event.job_id].attempts[event.attempt_id]
        targets = tuple(event.output_states.keys()) if event.output_states else self.config.required_archive_outputs
        for out in targets:
            if att.archive_states.get(out) not in ("committed", "source_lost"):
                att.archive_states[out] = "copying"

    def _apply_archive_committed(self, event: CommittedEvent) -> None:
        assert event.job_id is not None and event.attempt_id is not None
        att = self.jobs[event.job_id].attempts[event.attempt_id]
        if event.output_states:
            for out, st in event.output_states.items():
                # Never downgrade an already committed archive output
                if att.archive_states.get(out) != "committed":
                    att.archive_states[out] = st
        if event.scratch_cleaned:
            att.scratch_cleaned = True

        slot = self.slots.get(event.slot_id or att.slot_id)
        if slot is not None:
            if slot.archiving_attempt_id == event.attempt_id:
                slot.archiving_job_id = None
                slot.archiving_attempt_id = None
            slot.archive_backpressure = any(
                any(a.archive_states.get(out) == "failed" for out in self.config.required_archive_outputs)
                and not a.scratch_cleaned
                for j in self.jobs.values()
                for a in j.attempts.values()
                if a.slot_id == slot.slot_id
            )

    def _apply_slot_isolated(self, event: CommittedEvent) -> None:
        assert event.slot_id is not None
        slot = self.slots[event.slot_id]
        slot.healthy = False
        slot.isolated_reason = event.reason or "isolated"

    def _apply_budget_added(self, event: CommittedEvent) -> None:
        assert event.op_id is not None
        if event.add_attempts < 1:
            raise ValueError(f"add_attempts must be >= 1, got {event.add_attempts}")
        for jid in (event.job_ids or ()):
            job = self.jobs.get(jid)
            if job is None or event.op_id in job.applied_op_ids:
                continue
            job.applied_op_ids.add(event.op_id)
            job.extra_attempts += event.add_attempts
            if can_requeue_on_budget_added(job, self.config):
                job.state = "PENDING"
                job.unblock_authorized = False
                job.block_reason = None
                job.block_scope = None
                job.retry_deadline_mono = None
                job.retry_until_utc = None

    def _apply_blocked_retried(self, event: CommittedEvent) -> None:
        assert event.op_id is not None
        for jid in (event.job_ids or ()):
            job = self.jobs.get(jid)
            if job is None or event.op_id in job.applied_op_ids:
                continue
            job.applied_op_ids.add(event.op_id)
            if not can_unblock_on_blocked_retried(job):
                continue
            job.unblock_authorized = True
            if job.remaining_attempts(self.config) > 0:
                job.state = "PENDING"
                job.unblock_authorized = False
                job.block_reason = None
                job.block_scope = None

        if self.dispatch_blocked and is_clearable_run_block(self.block_reason):
            unresolved_run_or_provider = any(
                j.state == "BLOCKED" and j.block_scope in ("provider", "run") and not j.unblock_authorized
                for j in self.jobs.values()
            )
            if not unresolved_run_or_provider:
                if isinstance(self.block_reason, str) and (
                    self.block_reason.startswith("max_consecutive_invalid:") or self.block_reason == "stop_on_invalid"
                ):
                    self.consecutive_invalid = 0
                self.dispatch_blocked = False
                self.block_reason = None

    def _apply_interrupted_resumed(self, event: CommittedEvent) -> None:
        self.interrupted = False
        self.draining = False
        target_ids = tuple(self._job_order) if event.job_ids is None else event.job_ids
        for jid in target_ids:
            job = self.jobs.get(jid)
            if job is None:
                continue
            if event.op_id is not None:
                if event.op_id in job.applied_op_ids:
                    continue
                job.applied_op_ids.add(event.op_id)
            if self._can_requeue_interrupted_job(job):
                job.state = "PENDING"
                job.retry_deadline_mono = None
                job.retry_until_utc = None

    def _apply_run_control_updated(self, event: CommittedEvent) -> None:
        if event.draining is not None:
            self.draining = event.draining
        if event.interrupted is not None:
            was_interrupted = self.interrupted
            self.interrupted = event.interrupted
            if was_interrupted and not self.interrupted:
                for job in self.jobs.values():
                    if self._can_requeue_interrupted_job(job):
                        job.state = "PENDING"
        if event.dispatch_blocked is not None:
            self.dispatch_blocked = event.dispatch_blocked
        if event.block_reason is not None or event.dispatch_blocked is False:
            self.block_reason = event.block_reason
        if event.scratch_backpressure is not None:
            self.scratch_backpressure = event.scratch_backpressure

    def apply_committed(self, event: CommittedEvent) -> None:
        """Apply a persisted state transition event to the in-memory state machine."""
        handlers: dict[str, Callable[[CommittedEvent], None]] = {
            "attempt_reserved": self._apply_attempt_reserved,
            "attempt_started": self._apply_attempt_progress,
            "attempt_running": self._apply_attempt_progress,
            "outcome_committed": self._apply_outcome_committed,
            "archive_started": self._apply_archive_started,
            "archive_committed": self._apply_archive_committed,
            "slot_isolated": self._apply_slot_isolated,
            "budget_added": self._apply_budget_added,
            "blocked_retried": self._apply_blocked_retried,
            "interrupted_resumed": self._apply_interrupted_resumed,
            "run_control_updated": self._apply_run_control_updated,
        }
        handler = handlers.get(event.kind)
        if handler is None:
            raise ValueError(f"Unknown CommittedEvent kind: {event.kind!r}")
        handler(event)

    def next_ready_delay_s(self) -> float | None:
        """Return seconds until the next job becomes claimable, 0.0 if ready now, or None if none pending/waiting."""
        if not self.can_dispatch():
            return None
        if not any(s.is_available for s in self.slots.values()):
            return None

        now_mono = float(self._clock())
        self._promote_due_retries(now_mono)

        for jid in self._job_order:
            job = self.jobs[jid]
            if (
                job.state == "PENDING"
                and jid not in self._inflight_job_proposals
                and job.remaining_attempts(self.config) > 0
            ):
                return 0.0

        deadlines = [
            job.retry_deadline_mono
            for job in self.jobs.values()
            if job.state == "RETRY_WAIT" and job.retry_deadline_mono is not None
        ]
        if not deadlines:
            return None
        return max(0.0, min(deadlines) - now_mono)

    def archive_pending_count(self) -> int:
        """Count attempts that have finished execution but have not yet committed all required archive outputs."""
        return sum(
            1
            for job in self.jobs.values()
            for att in job.attempts.values()
            if att.has_archive_pending(self.config.required_archive_outputs)
        )

    def archive_failed_count(self) -> int:
        """Count attempts where at least one required archive output is in 'failed' or 'source_lost'."""
        return sum(
            1
            for job in self.jobs.values()
            for att in job.attempts.values()
            if any(
                att.archive_states.get(out) in ("failed", "source_lost")
                for out in self.config.required_archive_outputs
            )
        )

    def is_quiescent(self) -> bool:
        """Return True when no attempts are running/archiving and no further claims can proceed."""
        now_mono = float(self._clock())
        self._promote_due_retries(now_mono)

        if self._inflight_job_proposals:
            return False
        if any(j.state == "RUNNING" or j.active_attempt_id is not None for j in self.jobs.values()):
            return False
        if any(s.active_attempt_id is not None or s.archiving_attempt_id is not None for s in self.slots.values()):
            return False
        if not self.can_dispatch() or not any(s.is_available for s in self.slots.values()):
            return True
        return not any(
            j.state in ("PENDING", "RETRY_WAIT") and j.remaining_attempts(self.config) > 0
            for j in self.jobs.values()
        )

    def is_complete(self) -> bool:
        """Return True only when all jobs are terminal (COMPLETED_VALID or EXHAUSTED_INVALID) and all required archives are committed."""
        if not self.jobs:
            return False
        if any(job.state not in ("COMPLETED_VALID", "EXHAUSTED_INVALID") for job in self.jobs.values()):
            return False
        return self.archive_pending_count() == 0

    def run_state(self) -> RunState:
        """Compute authoritative run state (§3.2) via shared derive_run_state."""
        now_mono = float(self._clock())
        self._promote_due_retries(now_mono)
        return derive_run_state(
            jobs=tuple(self.jobs.values()),
            slots=tuple(self.slots.values()),
            dispatch_blocked=self.dispatch_blocked,
            draining=self.draining,
            interrupted=self.interrupted,
            scratch_backpressure=self.scratch_backpressure,
            has_inflight_proposals=bool(self._inflight_job_proposals),
            required_archive_outputs=self.config.required_archive_outputs,
            archive_pending_count=self.archive_pending_count(),
        )

    def _serialize_job_snapshot(self, job: JobRecord) -> tuple[dict[str, Any], int, int]:
        invalid_attempts = 0
        archive_pending = 0
        att_list: list[dict[str, Any]] = []
        for aid in sort_attempt_ids(job.attempts.keys()):
            att = job.attempts[aid]
            if att.decision and att.decision.classification == "invalid":
                invalid_attempts += 1
            if att.has_archive_pending(self.config.required_archive_outputs):
                archive_pending += 1
            att_list.append(
                {
                    "attempt_id": att.attempt_id,
                    "attempt_number": att.attempt_number,
                    "slot_id": att.slot_id,
                    "run_generation": att.run_generation,
                    "state": att.state,
                    "classification": att.decision.classification if att.decision else None,
                    "retry_permission": att.decision.retry_permission if att.decision else None,
                    "failure_code": att.decision.failure_code if att.decision else None,
                    "commit_seq": att.commit_seq,
                    "sampled_backoff_s": att.sampled_backoff_s,
                    "retry_until_utc": att.retry_until_utc,
                    "cleanup_confirmed": att.cleanup_confirmed,
                    "archive_states": dict(att.archive_states),
                    "scratch_cleaned": att.scratch_cleaned,
                }
            )
        view = {
            "job_id": job.job_id,
            "unit_key": job.unit_key,
            "raw_task_id": job.raw_task_id,
            "suite": job.suite,
            "seed": job.seed,
            "repeat": job.repeat,
            "max_steps": job.max_steps,
            "state": job.state,
            "selected_attempt_id": job.selected_attempt_id,
            "active_attempt_id": job.active_attempt_id,
            "reserved_attempts": job.reserved_attempts,
            "attempt_limit": job.attempt_limit(self.config),
            "remaining_attempts": job.remaining_attempts(self.config),
            "retry_count": job.retry_count,
            "retry_until_utc": job.retry_until_utc,
            "last_backoff_s": job.last_backoff_s,
            "block_reason": job.block_reason,
            "block_scope": job.block_scope,
            "review_reason": job.review_reason,
            "attempts": att_list,
        }
        return view, invalid_attempts, archive_pending

    def snapshot(self) -> dict[str, Any]:
        """Produce rebuildable `worklist_state.json` view with mutually exclusive job counts (§8.1)."""
        now_mono = float(self._clock())
        self._promote_due_retries(now_mono)

        counts = {
            "planned_jobs": len(self.jobs),
            "valid_jobs": 0,
            "success_jobs": 0,
            "task_failure_jobs": 0,
            "terminal_invalid_jobs": 0,
            "blocked_jobs": 0,
            "interrupted_jobs": 0,
            "needs_review_jobs": 0,
            "pending_jobs": 0,
            "retry_wait_jobs": 0,
            "running_jobs": 0,
            "invalid_attempts": 0,
            "archive_pending": 0,
        }
        state_key_map = {
            "EXHAUSTED_INVALID": "terminal_invalid_jobs",
            "BLOCKED": "blocked_jobs",
            "INTERRUPTED": "interrupted_jobs",
            "NEEDS_REVIEW": "needs_review_jobs",
            "PENDING": "pending_jobs",
            "RETRY_WAIT": "retry_wait_jobs",
            "RUNNING": "running_jobs",
        }

        jobs_view: dict[str, Any] = {}
        for jid in self._job_order:
            job = self.jobs[jid]
            if job.state == "COMPLETED_VALID":
                counts["valid_jobs"] += 1
                sel = job.selected_attempt()
                if sel and sel.decision and sel.decision.classification == "success":
                    counts["success_jobs"] += 1
                else:
                    counts["task_failure_jobs"] += 1
            elif job.state in state_key_map:
                counts[state_key_map[job.state]] += 1

            jview, inv_att, arch_pend = self._serialize_job_snapshot(job)
            counts["invalid_attempts"] += inv_att
            counts["archive_pending"] += arch_pend
            jobs_view[jid] = jview

        slots_view = {
            sid: {
                "slot_id": slot.slot_id,
                "slot_index": slot.slot_index,
                "gpu": slot.gpu,
                "healthy": slot.healthy,
                "isolated_reason": slot.isolated_reason,
                "consecutive_failures": slot.consecutive_failures,
                "active_job_id": slot.active_job_id,
                "active_attempt_id": slot.active_attempt_id,
                "archiving_job_id": slot.archiving_job_id,
                "archiving_attempt_id": slot.archiving_attempt_id,
                "archive_backpressure": slot.archive_backpressure,
            }
            for sid, slot in sorted(self.slots.items(), key=lambda kv: kv[1].slot_index)
        }

        r_state = self.run_state()
        return {
            "schema_version": 2,
            "run_id": self.run_id,
            "run_generation": self.run_generation,
            "run_state": r_state,
            "completed_with_invalid": r_state == "completed" and counts["terminal_invalid_jobs"] > 0,
            "quiescent": self.is_quiescent(),
            "dispatch_blocked": self.dispatch_blocked,
            "block_reason": self.block_reason,
            "draining": self.draining,
            "interrupted": self.interrupted,
            "scratch_backpressure": self.scratch_backpressure,
            "consecutive_invalid": self.consecutive_invalid,
            "next_commit_seq": self._next_commit_seq,
            "counts": counts,
            "slots": slots_view,
            "jobs": jobs_view,
        }
