"""Data models, attempt ID helpers, and backoff math for the dynamic worklist scheduler."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ..outcome import (
    AUTH_FAILURE_CATEGORIES,
    CONFIG_FAILURE_CATEGORIES,
    OutcomeDecision,
)

JobState = Literal[
    "PENDING",
    "RUNNING",
    "COMPLETED_VALID",
    "RETRY_WAIT",
    "EXHAUSTED_INVALID",
    "BLOCKED",
    "INTERRUPTED",
    "NEEDS_REVIEW",
]

AttemptState = Literal[
    "reserved",
    "starting",
    "running",
    "finished",
    "interrupted",
    "uncertain",
]

ArchiveState = Literal[
    "pending",
    "copying",
    "committed",
    "failed",
    "source_lost",
]

RunState = Literal[
    "prepared",
    "running",
    "draining",
    "blocked",
    "interrupted",
    "needs_review",
    "completed",
]

ScheduleOrder = Literal["repeat_longest_first", "longest_first", "fifo"]

VALID_SCHEDULE_ORDERS: frozenset[str] = frozenset({"repeat_longest_first", "longest_first", "fifo"})
VALID_SCHEDULERS: frozenset[str] = frozenset({"legacy_static", "dynamic_worklist"})

# Pre-start or configuration/auth block codes that `--retry-blocked` may re-evaluate
# when no episode execution occurred and integration permits replay.
RECOVERABLE_BLOCK_CODES: frozenset[str] = (
    AUTH_FAILURE_CATEGORIES
    | CONFIG_FAILURE_CATEGORIES
    | frozenset(
        {
            "deployment_failed",
            "pre_start_auth_failed",
            "pre_start_config_failed",
            "pre_start_coordinator_crash_before_spawn",
        }
    )
)


def parse_attempt_number(attempt_id: str) -> int:
    """Parse numeric attempt index from 'attempt_NNN' (1-indexed)."""
    if not isinstance(attempt_id, str) or not attempt_id.startswith("attempt_"):
        raise ValueError(f"Invalid attempt_id format: {attempt_id!r}")
    suffix = attempt_id[len("attempt_") :]
    if not suffix.isdigit():
        raise ValueError(f"Invalid attempt_id numeric suffix: {attempt_id!r}")
    num = int(suffix, 10)
    if num < 1:
        raise ValueError(f"Attempt number must be >= 1, got {attempt_id!r}")
    return num


def format_attempt_id(attempt_number: int) -> str:
    if isinstance(attempt_number, bool) or not isinstance(attempt_number, int) or attempt_number < 1:
        raise ValueError(f"attempt_number must be int >= 1, got {attempt_number!r}")
    return f"attempt_{attempt_number:03d}"


def sort_attempt_ids(attempt_ids: Iterable[str]) -> list[str]:
    """Sort attempt IDs strictly by numeric value, never lexicographically."""
    return sorted(attempt_ids, key=parse_attempt_number)


def next_attempt_number(existing_attempt_ids: Iterable[str]) -> int:
    """Allocate next attempt number as max(existing) + 1; never reuses gaps or len(existing)+1."""
    nums = [parse_attempt_number(aid) for aid in existing_attempt_ids]
    return (max(nums) + 1) if nums else 1


def next_attempt_id(existing_attempt_ids: Iterable[str]) -> str:
    return format_attempt_id(next_attempt_number(existing_attempt_ids))


@dataclass(frozen=True)
class WorklistConfig:
    """Validated scheduling and retry budget parameters for a dynamic_worklist run."""

    scheduler: Literal["legacy_static", "dynamic_worklist"] = "dynamic_worklist"
    concurrency: int = 1
    schedule_order: ScheduleOrder = "repeat_longest_first"
    max_retries_per_job: int = 2
    retry_backoff_s: tuple[float, ...] = (10.0, 30.0)
    max_consecutive_invalid: int = 6
    stop_on_invalid: bool = False
    max_slot_failures: int = 3
    required_archive_outputs: tuple[str, ...] = ("raw",)
    default_estimated_steps: int = 300
    jitter_ratio: float = 0.20

    def __post_init__(self) -> None:
        if self.scheduler not in VALID_SCHEDULERS:
            raise ValueError(f"Unsupported scheduler: {self.scheduler!r}")
        if isinstance(self.concurrency, bool) or not isinstance(self.concurrency, int) or self.concurrency < 1:
            raise ValueError(f"concurrency must be int >= 1, got {self.concurrency!r}")
        if self.schedule_order not in VALID_SCHEDULE_ORDERS:
            raise ValueError(f"Unsupported schedule_order: {self.schedule_order!r}")
        if (
            isinstance(self.max_retries_per_job, bool)
            or not isinstance(self.max_retries_per_job, int)
            or self.max_retries_per_job < 0
        ):
            raise ValueError(f"max_retries_per_job must be int >= 0, got {self.max_retries_per_job!r}")
        if isinstance(self.retry_backoff_s, (str, bytes)) or not self.retry_backoff_s:
            raise ValueError("retry_backoff_s must be a non-empty sequence of nonnegative numbers")
        normalized_backoff: list[float] = []
        for item in self.retry_backoff_s:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) or item < 0:
                raise ValueError(f"Invalid retry_backoff_s entry: {item!r}")
            normalized_backoff.append(float(item))
        object.__setattr__(self, "retry_backoff_s", tuple(normalized_backoff))
        if (
            isinstance(self.max_consecutive_invalid, bool)
            or not isinstance(self.max_consecutive_invalid, int)
            or self.max_consecutive_invalid < 1
        ):
            raise ValueError(f"max_consecutive_invalid must be int >= 1, got {self.max_consecutive_invalid!r}")
        if not isinstance(self.stop_on_invalid, bool):
            raise ValueError(f"stop_on_invalid must be bool, got {self.stop_on_invalid!r}")
        if (
            isinstance(self.max_slot_failures, bool)
            or not isinstance(self.max_slot_failures, int)
            or self.max_slot_failures < 1
        ):
            raise ValueError(f"max_slot_failures must be int >= 1, got {self.max_slot_failures!r}")
        if (
            isinstance(self.required_archive_outputs, (str, bytes))
            or not isinstance(self.required_archive_outputs, (tuple, list))
            or not self.required_archive_outputs
            or any(not isinstance(o, str) or not o.strip() for o in self.required_archive_outputs)
        ):
            raise ValueError("required_archive_outputs must be a non-empty tuple/list of non-empty strings")
        object.__setattr__(self, "required_archive_outputs", tuple(self.required_archive_outputs))
        if (
            isinstance(self.default_estimated_steps, bool)
            or not isinstance(self.default_estimated_steps, int)
            or self.default_estimated_steps < 1
        ):
            raise ValueError(f"default_estimated_steps must be int >= 1, got {self.default_estimated_steps!r}")
        if (
            isinstance(self.jitter_ratio, bool)
            or not isinstance(self.jitter_ratio, (int, float))
            or not math.isfinite(self.jitter_ratio)
            or not (0.0 <= float(self.jitter_ratio) <= 1.0)
        ):
            raise ValueError(f"jitter_ratio must be a float in [0.0, 1.0], got {self.jitter_ratio!r}")
        object.__setattr__(self, "jitter_ratio", float(self.jitter_ratio))

    @property
    def initial_attempt_limit(self) -> int:
        return 1 + self.max_retries_per_job


@dataclass
class AttemptRecord:
    """In-memory projection of one attempt's execution and archive lifecycle."""

    attempt_id: str
    attempt_number: int
    slot_id: str
    run_generation: int
    state: AttemptState = "reserved"
    decision: OutcomeDecision | None = None
    commit_seq: int | None = None
    sampled_backoff_s: float | None = None
    retry_until_utc: float | None = None
    cleanup_confirmed: bool | None = None
    has_execution_activity: bool = False
    archive_states: dict[str, ArchiveState] = field(default_factory=dict)
    scratch_cleaned: bool = False

    def is_archive_complete(self, required_outputs: tuple[str, ...]) -> bool:
        if self.state not in ("finished", "interrupted", "uncertain"):
            return False
        return all(self.archive_states.get(out) == "committed" for out in required_outputs)

    def has_archive_pending(self, required_outputs: tuple[str, ...]) -> bool:
        if self.state not in ("finished", "interrupted", "uncertain") and self.decision is None:
            return False
        return any(self.archive_states.get(out, "pending") != "committed" for out in required_outputs)


@dataclass
class JobRecord:
    """In-memory state of one logical evaluation sample `(unit_key, repeat)`."""

    job_id: str
    manifest_index: int
    unit_key: str
    raw_task_id: str
    suite: str
    seed: int
    repeat: int
    max_steps: int | None = None
    allow_automatic_retry: bool | None = True
    state: JobState = "PENDING"
    selected_attempt_id: str | None = None
    active_attempt_id: str | None = None
    reserved_attempts: int = 0
    extra_attempts: int = 0
    applied_op_ids: set[str] = field(default_factory=set)
    unblock_authorized: bool = False
    retry_count: int = 0
    retry_deadline_mono: float | None = None
    retry_until_utc: float | None = None
    last_backoff_s: float | None = None
    block_reason: str | None = None
    block_scope: str | None = None
    review_reason: str | None = None
    attempts: dict[str, AttemptRecord] = field(default_factory=dict)

    def attempt_limit(self, config: WorklistConfig) -> int:
        return config.initial_attempt_limit + self.extra_attempts

    def remaining_attempts(self, config: WorklistConfig) -> int:
        return max(0, self.attempt_limit(config) - self.reserved_attempts)

    def latest_attempt(self) -> AttemptRecord | None:
        if not self.attempts:
            return None
        latest_id = sort_attempt_ids(self.attempts.keys())[-1]
        return self.attempts[latest_id]

    def selected_attempt(self) -> AttemptRecord | None:
        if self.selected_attempt_id and self.selected_attempt_id in self.attempts:
            return self.attempts[self.selected_attempt_id]
        return None


@dataclass
class SlotRecord:
    """In-memory state of one execution slot."""

    slot_id: str
    slot_index: int
    gpu: int
    healthy: bool = True
    isolated_reason: str | None = None
    consecutive_failures: int = 0
    active_job_id: str | None = None
    active_attempt_id: str | None = None
    archiving_job_id: str | None = None
    archiving_attempt_id: str | None = None
    archive_backpressure: bool = False

    @property
    def is_available(self) -> bool:
        return (
            self.healthy
            and not self.archive_backpressure
            and self.active_job_id is None
            and self.active_attempt_id is None
            and self.archiving_job_id is None
            and self.archiving_attempt_id is None
        )


@dataclass
class RecoveredState:
    """Fact-derived state passed from `AttemptStore.recover()` into `WorklistScheduler`."""

    run_id: str
    run_generation: int
    jobs: list[JobRecord]
    slots: list[SlotRecord]
    next_commit_seq: int = 1
    consecutive_invalid: int = 0
    dispatch_blocked: bool = False
    block_reason: str | None = None
    draining: bool = False
    interrupted: bool = False


@dataclass(frozen=True)
class ClaimProposal:
    """Proposed assignment of a ready job to a free slot before reservation persistence."""

    slot_id: str
    job_id: str
    attempt_id: str
    attempt_number: int
    unit_key: str
    raw_task_id: str
    suite: str
    seed: int
    repeat: int
    max_steps: int | None
    run_generation: int
    reserved_attempts_after: int
    attempt_limit: int


@dataclass(frozen=True)
class OutcomeTransitionPlan:
    """Pre-computed outcome transition and retry schedule to persist into outcome.json."""

    job_id: str
    attempt_id: str
    commit_seq: int
    decision: OutcomeDecision
    target_job_state: JobState
    sampled_backoff_s: float | None = None
    retry_until_utc: float | None = None
    retry_deadline_mono: float | None = None
    isolate_slot: bool = False
    isolate_reason: str | None = None
    block_run: bool = False
    block_run_reason: str | None = None


@dataclass(frozen=True)
class CommittedEvent:
    """Notification of a fact persisted by AttemptStore, applied to WorklistScheduler."""

    kind: Literal[
        "attempt_reserved",
        "attempt_started",
        "attempt_running",
        "outcome_committed",
        "archive_started",
        "archive_committed",
        "slot_isolated",
        "budget_added",
        "blocked_retried",
        "interrupted_resumed",
        "run_control_updated",
    ]
    slot_id: str | None = None
    job_id: str | None = None
    attempt_id: str | None = None
    attempt_number: int | None = None
    run_generation: int | None = None
    decision: OutcomeDecision | None = None
    commit_seq: int | None = None
    cleanup_confirmed: bool = True
    has_execution_activity: bool = False
    sampled_backoff_s: float | None = None
    retry_until_utc: float | None = None
    attempt_state: AttemptState = "finished"
    output_states: dict[str, ArchiveState] | None = None
    scratch_cleaned: bool = False
    op_id: str | None = None
    job_ids: tuple[str, ...] | None = None
    add_attempts: int = 0
    reason: str | None = None
    draining: bool | None = None
    interrupted: bool | None = None
    dispatch_blocked: bool | None = None
    block_reason: str | None = None
    scratch_backpressure: bool | None = None


def sample_backoff_delay(
    config: WorklistConfig,
    retry_number: int,
    rand_fn: Callable[[], float] | None = None,
) -> float:
    """Sample backoff with ±jitter_ratio for 1-indexed `retry_number` (shared by Scheduler and Recovery)."""
    if retry_number < 1:
        retry_number = 1
    idx = min(retry_number - 1, len(config.retry_backoff_s) - 1)
    base = float(config.retry_backoff_s[idx])
    if base <= 0.0:
        return 0.0
    u = float(rand_fn()) if rand_fn is not None else random.Random().random()
    u = max(0.0, min(1.0, u))
    jitter = (1.0 - config.jitter_ratio) + (2.0 * config.jitter_ratio * u)
    return round(base * jitter, 6)


def compute_remaining_backoff_on_recovery(
    *,
    sampled_backoff_s: float | None,
    retry_until_utc: float | None,
    now_wall_utc: float,
) -> float:
    """Clamp remaining backoff wait on recovery to `[0.0, sampled_backoff_s]` (§4.2)."""
    if sampled_backoff_s is None or sampled_backoff_s <= 0:
        return 0.0
    if retry_until_utc is None:
        return float(sampled_backoff_s)
    remaining = retry_until_utc - now_wall_utc
    return min(float(sampled_backoff_s), max(0.0, float(remaining)))


# ---- Shared pure state-machine predicates (single source of truth for Scheduler & Projector) ----

CLEARABLE_RUN_BLOCK_PREFIXES: tuple[str, ...] = (
    "provider_blocked:",
    "run_blocked:",
    "max_consecutive_invalid:",
    "persistence_failure:",
)


def is_clearable_run_block(block_reason: str | None) -> bool:
    if not isinstance(block_reason, str) or not block_reason:
        return False
    return block_reason.startswith(CLEARABLE_RUN_BLOCK_PREFIXES) or block_reason == "stop_on_invalid"


def can_requeue_interrupted_attempt(attempt: Any | None) -> bool:
    """Shared predicate for requeueing an interrupted job's latest attempt (including pre-activity)."""
    if attempt is None:
        return True
    if attempt.cleanup_confirmed is not True:
        return False
    if attempt.decision is not None:
        return attempt.decision.retry_permission == "allow"
    return attempt.state == "interrupted" and not attempt.has_execution_activity


def _job_latest_attempt(job: Any) -> Any | None:
    latest_attr = getattr(job, "latest_attempt", None)
    if callable(latest_attr):
        return latest_attr()
    return latest_attr


def _job_remaining_attempts(job: Any, config: WorklistConfig) -> int:
    rem_attr: Any = getattr(job, "remaining_attempts", 0)
    if callable(rem_attr):
        val: Any = rem_attr(config)
        return int(val)
    return int(rem_attr or 0)


def can_requeue_interrupted_job(job: Any, config: WorklistConfig) -> bool:
    if job.state != "INTERRUPTED" or job.selected_attempt_id is not None:
        return False
    if job.allow_automatic_retry is not True or _job_remaining_attempts(job, config) <= 0:
        return False
    return can_requeue_interrupted_attempt(_job_latest_attempt(job))


def can_requeue_on_budget_added(job: Any, config: WorklistConfig) -> bool:
    if job.selected_attempt_id is not None:
        return False
    if job.state not in ("EXHAUSTED_INVALID", "INTERRUPTED") and not (
        job.state == "BLOCKED" and job.unblock_authorized
    ):
        return False
    if job.allow_automatic_retry is not True or _job_remaining_attempts(job, config) <= 0:
        return False
    last = _job_latest_attempt(job)
    if last is None:
        return True
    if last.cleanup_confirmed is not True:
        return False
    if last.decision is not None:
        return last.decision.retry_permission == "allow" or bool(job.unblock_authorized)
    return last.state == "interrupted" and not last.has_execution_activity


def can_unblock_on_blocked_retried(job: Any) -> bool:
    if job.state != "BLOCKED" or job.selected_attempt_id is not None or job.allow_automatic_retry is not True:
        return False
    last = _job_latest_attempt(job)
    if last is None:
        return True
    if last.cleanup_confirmed is not True or last.has_execution_activity or last.decision is None:
        return False
    if last.decision.native_result is not None and not bool(last.decision.native_result.get("retryable", False)):
        return False
    return last.decision.failure_code in RECOVERABLE_BLOCK_CODES


def _iter_job_attempts(job: Any) -> Sequence[Any]:
    atts = getattr(job, "attempts", ())
    if isinstance(atts, Mapping):
        return tuple(atts.values())
    return atts


def _count_archive_pending(jobs: Sequence[Any], required_archive_outputs: Sequence[str]) -> int:
    total = 0
    for job in jobs:
        for att in _iter_job_attempts(job):
            if att.has_archive_pending(required_archive_outputs):
                total += 1
    return total


def derive_run_state(
    *,
    jobs: Sequence[Any],
    slots: Sequence[Any],
    dispatch_blocked: bool,
    draining: bool,
    interrupted: bool,
    scratch_backpressure: bool = False,
    has_inflight_proposals: bool = False,
    required_archive_outputs: Sequence[str] = ("raw",),
    archive_pending_count: int | None = None,
) -> RunState:
    """Single authoritative RunState derivation shared by Projector and WorklistScheduler."""
    arch_pending = (
        archive_pending_count
        if archive_pending_count is not None
        else _count_archive_pending(jobs, required_archive_outputs)
    )
    if jobs and all(j.state in ("COMPLETED_VALID", "EXHAUSTED_INVALID") for j in jobs) and arch_pending == 0:
        return "completed"

    any_running = (
        has_inflight_proposals
        or any(j.state == "RUNNING" for j in jobs)
        or any(s.active_attempt_id is not None or s.archiving_attempt_id is not None for s in slots)
    )
    if draining:
        return "draining"
    if any_running:
        return "running"
    if any(j.state == "NEEDS_REVIEW" for j in jobs):
        return "needs_review"
    if interrupted or any(j.state == "INTERRUPTED" for j in jobs):
        return "interrupted"
    if (
        dispatch_blocked
        or scratch_backpressure
        or any(j.state == "BLOCKED" for j in jobs)
        or not any(s.is_available for s in slots)
    ):
        return "blocked"
    if any(j.state == "RETRY_WAIT" for j in jobs):
        return "running"
    if all(j.state == "PENDING" and j.reserved_attempts == 0 for j in jobs):
        return "prepared"
    if arch_pending > 0 and all(j.state in ("COMPLETED_VALID", "EXHAUSTED_INVALID") for j in jobs):
        return "blocked"
    return "running"
