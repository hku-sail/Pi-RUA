"""Single authoritative read-only state projector for dynamic_worklist v2 runs.

Replaces divergent state reconstruction across WorklistScheduler, recovery.py,
batch.py, overlay/gc.py, and viewer/. Strictly read-only: NEVER mutates files on disk.
"""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from ..archive import locate_attempt_artifact_root
from ..outcome import (
    OutcomeDecision,
    RawAttemptObservation,
    ResultFileEntry,
    collect_raw_attempt_observation,
    evaluate_attempt_outcome,
)
from ..utils import pid_alive, process_identity, read_json_optional, read_json_strict
from ..worklist.models import (
    CLEARABLE_RUN_BLOCK_PREFIXES,
    ArchiveState,
    AttemptState,
    JobState,
    RunState,
    WorklistConfig,
    can_requeue_interrupted_attempt,
    can_requeue_interrupted_job,
    can_requeue_on_budget_added,
    can_unblock_on_blocked_retried,
    derive_run_state,
    is_clearable_run_block,
    parse_attempt_number,
    sample_backoff_delay,
    sort_attempt_ids,
)
from .errors import _ATTEMPT_DIR_RE, DYNAMIC_LAYOUT_VERSION, _utc_now_iso
from .ownership import HostIdentity, _docker_container_running, _pgid_alive

LivenessMode = Literal[
    "none",
    "local_host",
    "strict_host_and_docker",
]


@runtime_checkable
class LivenessProbe(Protocol):
    """Injectable host/process/container liveness probe (eliminates sys.modules reflection shims)."""

    def current_host_id(self) -> str: ...
    def current_boot_id(self) -> str | None: ...
    def is_pid_alive(self, pid: int, *, expected_start_ticks: int | str | None = None) -> bool: ...
    def is_pgid_alive(self, pgid: int) -> bool: ...
    def is_docker_container_running(self, container_name: str) -> bool: ...


class SystemLivenessProbe:
    """Default local-host OS and Docker liveness probe."""

    def __init__(
        self,
        *,
        host_identity: HostIdentity | None = None,
        docker_running_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self._host = host_identity or HostIdentity.current()
        self._docker_running_fn = docker_running_fn or _docker_container_running

    def current_host_id(self) -> str:
        return self._host.machine_id

    def current_boot_id(self) -> str | None:
        return self._host.boot_id

    def is_pid_alive(self, pid: int, *, expected_start_ticks: int | str | None = None) -> bool:
        expected = None if expected_start_ticks is None else str(expected_start_ticks)
        return pid_alive(pid, expected_identity=expected)

    def is_pgid_alive(self, pgid: int) -> bool:
        return _pgid_alive(pgid)

    def is_docker_container_running(self, container_name: str) -> bool:
        return self._docker_running_fn(container_name)


@dataclass(frozen=True)
class OrphanSignal:
    """One live leftover process or container detected for an unsealed attempt."""

    job_id: str
    attempt_id: str
    role: str = "episode"
    pid: int | None = None
    pgid: int | None = None
    container_name: str | None = None
    process_identity: str | None = None

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "job_id": self.job_id,
            "attempt_id": self.attempt_id,
            "role": self.role,
        }
        if self.pid is not None:
            doc["pid"] = self.pid
        if self.pgid is not None:
            doc["pgid"] = self.pgid
        if self.process_identity is not None:
            doc["process_identity"] = self.process_identity
        if self.container_name is not None:
            doc["container_name"] = self.container_name
        return doc


@dataclass(frozen=True)
class AttemptFact:
    """Authoritative, immutable projection of one attempt directory on disk."""

    attempt_id: str
    attempt_number: int
    slot_id: str
    run_generation: int
    state: AttemptState
    decision: OutcomeDecision | None
    commit_seq: int | None
    sampled_backoff_s: float | None
    retry_until_utc: float | None
    cleanup_confirmed: bool | None
    has_execution_activity: bool
    archive_states: Mapping[str, ArchiveState]
    scratch_cleaned: bool
    has_persisted_outcome: bool
    synthesized_outcome_doc: Mapping[str, Any] | None = None
    reconciled_status_doc: Mapping[str, Any] | None = None
    artifact_root: Path | None = None
    attempt_dir: Path | None = None
    scratch_dir: Path | None = None
    predates_reboot: bool = False
    orphans: tuple[OrphanSignal, ...] = ()
    status_raw: Mapping[str, Any] = field(default_factory=dict)
    outcome_raw: Mapping[str, Any] | None = None
    archive_commit_raw: Mapping[str, Any] | None = None

    def is_archive_complete(self, required_outputs: Sequence[str]) -> bool:
        return all(self.archive_states.get(out) == "committed" for out in required_outputs)

    def has_archive_pending(self, required_outputs: Sequence[str]) -> bool:
        if self.state not in ("finished", "interrupted", "uncertain") and self.decision is None:
            return False
        return not self.is_archive_complete(required_outputs)


@dataclass(frozen=True)
class ControlOpEffect:
    """Normalized record of one control operation from run_control.json."""

    op_id: str
    kind: Literal["budget_added", "blocked_retried", "interrupted_resumed"]
    job_ids: tuple[str, ...]
    add_attempts: int = 0
    reason: str = ""
    applied_at_utc: str | None = None


@dataclass(frozen=True)
class SlotSnapshot:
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


@dataclass(frozen=True)
class JobSnapshot:
    """Authoritative read-only projection of one logical job."""

    job_id: str
    manifest_index: int
    unit_key: str
    raw_task_id: str
    suite: str
    seed: int
    repeat: int
    max_steps: int | None
    allow_automatic_retry: bool | None
    state: JobState
    selected_attempt_id: str | None
    active_attempt_id: str | None
    reserved_attempts: int
    extra_attempts: int
    attempt_limit: int
    remaining_attempts: int
    retry_count: int
    retry_until_utc: float | None
    last_backoff_s: float | None
    block_reason: str | None
    block_scope: str | None
    review_reason: str | None
    applied_op_ids: frozenset[str]
    unblock_authorized: bool
    attempts: tuple[AttemptFact, ...]

    @property
    def latest_attempt(self) -> AttemptFact | None:
        return self.attempts[-1] if self.attempts else None

    @property
    def selected_attempt(self) -> AttemptFact | None:
        if not self.selected_attempt_id:
            return None
        for att in self.attempts:
            if att.attempt_id == self.selected_attempt_id:
                return att
        return None


@dataclass(frozen=True)
class RunCountsSnapshot:
    planned_jobs: int
    pending_jobs: int
    running_jobs: int
    retry_wait_jobs: int
    completed_valid_jobs: int
    valid_jobs: int
    success_jobs: int
    task_failure_jobs: int
    exhausted_invalid_jobs: int
    terminal_invalid_jobs: int
    blocked_jobs: int
    interrupted_jobs: int
    needs_review_jobs: int
    archive_pending: int
    invalid_attempts: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "planned_jobs": self.planned_jobs,
            "valid_jobs": self.valid_jobs,
            "success_jobs": self.success_jobs,
            "task_failure_jobs": self.task_failure_jobs,
            "terminal_invalid_jobs": self.terminal_invalid_jobs,
            "blocked_jobs": self.blocked_jobs,
            "interrupted_jobs": self.interrupted_jobs,
            "needs_review_jobs": self.needs_review_jobs,
            "pending_jobs": self.pending_jobs,
            "retry_wait_jobs": self.retry_wait_jobs,
            "running_jobs": self.running_jobs,
            "invalid_attempts": self.invalid_attempts,
            "archive_pending": self.archive_pending,
        }


def _serialize_attempt_fact(att: AttemptFact) -> dict[str, Any]:
    return {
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


@dataclass(frozen=True)
class RunSnapshot:
    """Single source of truth read-only projection of a dynamic_worklist v2 run."""

    run_id: str
    run_dir: Path
    run_generation: int
    revision: int | None
    source: Literal["consistent_views", "projected_from_ledger"]
    run_state: RunState
    worklist_config: WorklistConfig
    jobs: tuple[JobSnapshot, ...]
    jobs_by_id: Mapping[str, JobSnapshot]
    slots: tuple[SlotSnapshot, ...]
    counts: RunCountsSnapshot
    next_commit_seq: int
    consecutive_invalid: int
    dispatch_blocked: bool
    block_reason: str | None
    draining: bool
    interrupted: bool
    scratch_backpressure: bool
    coordinator_alive: bool | None
    orphans: tuple[OrphanSignal, ...]
    applied_ops: tuple[ControlOpEffect, ...]
    warnings: tuple[str, ...] = ()
    boot_id_changed: bool = False
    _raw_worklist_view: Mapping[str, Any] | None = field(default=None, repr=False, compare=False)
    _raw_live_index_view: Mapping[str, Any] | None = field(default=None, repr=False, compare=False)

    def to_worklist_state_dict(self) -> dict[str, Any]:
        """Serialize into backward-compatible worklist_state.json schema."""
        if self.source == "consistent_views" and self._raw_worklist_view is not None:
            out = dict(self._raw_worklist_view)
            out.setdefault("reconstructed_from_facts", False)
            return out

        jobs_view: dict[str, Any] = {}
        for job in self.jobs:
            jobs_view[job.job_id] = {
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
                "attempt_limit": job.attempt_limit,
                "remaining_attempts": job.remaining_attempts,
                "retry_count": job.retry_count,
                "retry_until_utc": job.retry_until_utc,
                "last_backoff_s": job.last_backoff_s,
                "block_reason": job.block_reason,
                "block_scope": job.block_scope,
                "review_reason": job.review_reason,
                "attempts": [_serialize_attempt_fact(att) for att in job.attempts],
            }
        slots_view = {
            slot.slot_id: {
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
            for slot in sorted(self.slots, key=lambda s: s.slot_index)
        }
        counts_dict = self.counts.to_dict()
        return {
            "schema_version": 2,
            "run_id": self.run_id,
            "run_generation": self.run_generation,
            "revision": self.revision,
            "run_state": self.run_state,
            "completed_with_invalid": self.run_state == "completed" and self.counts.terminal_invalid_jobs > 0,
            "dispatch_blocked": self.dispatch_blocked,
            "block_reason": self.block_reason,
            "draining": self.draining,
            "interrupted": self.interrupted,
            "scratch_backpressure": self.scratch_backpressure,
            "consecutive_invalid": self.consecutive_invalid,
            "next_commit_seq": self.next_commit_seq,
            "counts": counts_dict,
            "slots": slots_view,
            "jobs": jobs_view,
            "reconstructed_from_facts": self.source != "consistent_views",
        }

    def to_live_index_dict(self) -> dict[str, Any]:
        """Serialize into backward-compatible live_index.json schema."""
        if self.source == "consistent_views" and self._raw_live_index_view is not None:
            return dict(self._raw_live_index_view)

        ws_doc = self.to_worklist_state_dict()
        live_jobs = {
            jid: {
                "state": jv["state"],
                "selected_attempt_id": jv["selected_attempt_id"],
                "active_attempt_id": jv["active_attempt_id"],
                "reserved_attempts": jv["reserved_attempts"],
                "attempt_limit": jv["attempt_limit"],
                "block_reason": jv["block_reason"],
                "review_reason": jv["review_reason"],
                "attempts": jv["attempts"],
            }
            for jid, jv in ws_doc["jobs"].items()
        }
        return {
            "schema_version": 2,
            "layout_version": DYNAMIC_LAYOUT_VERSION,
            "scheduler": "dynamic_worklist",
            "run_id": self.run_id,
            "run_generation": self.run_generation,
            "revision": self.revision,
            "state": self.run_state,
            "completed_with_invalid": ws_doc["completed_with_invalid"],
            "dispatch_blocked": self.dispatch_blocked,
            "block_reason": self.block_reason,
            "counts": ws_doc["counts"],
            "jobs": live_jobs,
        }


# ---- Consistent view validation & fast-path loading ----


def worklist_config_from_manifest(manifest: Mapping[str, Any]) -> WorklistConfig:
    wc = manifest.get("worklist_config") or {}
    return WorklistConfig(
        scheduler="dynamic_worklist",
        concurrency=max(1, int(wc.get("concurrency", len(manifest.get("slots") or []) or 1))),
        schedule_order=wc.get("schedule_order", "repeat_longest_first"),
        max_retries_per_job=int(wc.get("max_retries_per_job", 2)),
        retry_backoff_s=tuple(float(x) for x in wc.get("retry_backoff_s", [10.0, 30.0])),
        max_consecutive_invalid=int(wc.get("max_consecutive_invalid", 6)),
        stop_on_invalid=bool(wc.get("stop_on_invalid", False)),
        max_slot_failures=int(wc.get("max_slot_failures", 3)),
        required_archive_outputs=tuple(wc.get("required_archive_outputs", ["raw"])),
        default_estimated_steps=int(wc.get("default_estimated_steps", 300)),
        jitter_ratio=float(wc.get("jitter_ratio", 0.20)),
    )


_VIEW_LEDGER_FILES: tuple[str, ...] = ("status.json", "outcome.json", "archive_commit.json", "result.json")


def _cached_view_reports_active_state(ws_view: Mapping[str, Any]) -> bool:
    if ws_view.get("run_state") in {"running", "draining"}:
        return True
    jobs = ws_view.get("jobs")
    if isinstance(jobs, Mapping):
        for jv in jobs.values():
            if isinstance(jv, Mapping) and jv.get("state") == "RUNNING":
                return True
    return False


def _attempt_dir_newer_than(att_dir: Path, ws_mtime_ns: int) -> bool:
    for fname in _VIEW_LEDGER_FILES:
        try:
            if (att_dir / fname).stat().st_mtime_ns > ws_mtime_ns:
                return True
        except OSError:
            continue
    return False


def _is_cached_view_stale_by_mtime(run_dir: Path, ws_path: Path) -> bool:
    try:
        ws_mtime_ns = ws_path.stat().st_mtime_ns
    except OSError:
        return True
    rc_path = run_dir / "run_control.json"
    try:
        if rc_path.is_file() and rc_path.stat().st_mtime_ns > ws_mtime_ns:
            return True
    except OSError:
        pass
    episodes_dir = run_dir / "episodes"
    if not episodes_dir.is_dir():
        return False
    try:
        with os.scandir(episodes_dir) as job_it:
            for job_ent in job_it:
                if not job_ent.is_dir(follow_symlinks=False):
                    continue
                try:
                    with os.scandir(job_ent.path) as att_it:
                        for att_ent in att_it:
                            if att_ent.is_dir(follow_symlinks=False) and _attempt_dir_newer_than(
                                Path(att_ent.path), ws_mtime_ns
                            ):
                                return True
                except OSError:
                    continue
    except OSError:
        pass
    return False


def try_load_consistent_views(
    run_dir: Path,
    manifest: Mapping[str, Any],
    run_control: Mapping[str, Any] | None = None,
    *,
    coordinator_alive: bool | None = None,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Single canonical consistency validator for (worklist_state.json, live_index.json, run_control.json)."""
    run_dir = Path(run_dir)
    ws_path = run_dir / "worklist_state.json"
    ws_view = read_json_optional(ws_path)
    li_view = read_json_optional(run_dir / "live_index.json")
    rc_doc = run_control if run_control is not None else read_json_optional(run_dir / "run_control.json")
    rc_gen = rc_doc.get("run_generation") if isinstance(rc_doc, Mapping) else None
    manifest_run_id = manifest.get("run_id")
    consistent = bool(
        ws_view
        and li_view
        and ws_view.get("run_id") == manifest_run_id
        and li_view.get("run_id") == manifest_run_id
        and ws_view.get("run_generation") == li_view.get("run_generation")
        and ws_view.get("revision") == li_view.get("revision")
        and (rc_gen is None or ws_view.get("run_generation") == rc_gen)
        and isinstance(ws_view.get("jobs"), dict)
        and isinstance(ws_view.get("counts"), dict)
    )
    if not consistent:
        return None
    if coordinator_alive is False and _cached_view_reports_active_state(ws_view):
        return None
    if _is_cached_view_stale_by_mtime(run_dir, ws_path):
        return None
    return ws_view, li_view


def _snapshot_from_consistent_views(
    run_dir: Path,
    manifest: Mapping[str, Any],
    config: WorklistConfig,
    ws_view: dict[str, Any],
    li_view: dict[str, Any],
    *,
    coordinator_alive: bool | None,
) -> RunSnapshot:
    jobs_map_raw = ws_view.get("jobs") or {}
    manifest_jobs = list(manifest.get("jobs") or [])
    jobs: list[JobSnapshot] = []
    for idx, jm in enumerate(manifest_jobs):
        jid = str(jm["id"])
        jv = jobs_map_raw.get(jid) or {}
        att_facts: list[AttemptFact] = []
        for av in jv.get("attempts") or []:
            if not isinstance(av, Mapping):
                continue
            cls = av.get("classification")
            dec = (
                OutcomeDecision(
                    classification=cls,
                    retry_permission=av.get("retry_permission") or "deny",
                    failure_code=av.get("failure_code"),
                )
                if cls in ("success", "task_failure", "invalid", "interrupted", "needs_review")
                else None
            )
            att_facts.append(
                AttemptFact(
                    attempt_id=str(av.get("attempt_id") or ""),
                    attempt_number=int(av.get("attempt_number") or 0),
                    slot_id=str(av.get("slot_id") or "slot_00"),
                    run_generation=int(av.get("run_generation") or 0),
                    state=av.get("state") or "reserved",
                    decision=dec,
                    commit_seq=av.get("commit_seq"),
                    sampled_backoff_s=av.get("sampled_backoff_s"),
                    retry_until_utc=av.get("retry_until_utc"),
                    cleanup_confirmed=av.get("cleanup_confirmed"),
                    has_execution_activity=bool(av.get("has_execution_activity", False)),
                    archive_states=dict(av.get("archive_states") or {}),
                    scratch_cleaned=bool(av.get("scratch_cleaned", False)),
                    has_persisted_outcome=dec is not None,
                )
            )
        attempt_limit = int(jv.get("attempt_limit", 1 + config.max_retries_per_job))
        reserved = int(jv.get("reserved_attempts", len(att_facts)))
        jobs.append(
            JobSnapshot(
                job_id=jid,
                manifest_index=int(jm.get("manifest_index", idx)),
                unit_key=str(jv.get("unit_key") or jm.get("unit_key") or jm.get("task") or jid),
                raw_task_id=str(jv.get("raw_task_id") or jm.get("raw_task_id") or jm.get("task") or jid),
                suite=str(jv.get("suite") or jm.get("suite") or "default"),
                seed=int(jv.get("seed", jm.get("seed", 0))),
                repeat=int(jv.get("repeat", jm.get("repeat", 0))),
                max_steps=jv.get("max_steps", jm.get("max_steps")),
                allow_automatic_retry=jm.get("allow_automatic_retry"),
                state=jv.get("state") or "PENDING",
                selected_attempt_id=jv.get("selected_attempt_id"),
                active_attempt_id=jv.get("active_attempt_id"),
                reserved_attempts=reserved,
                extra_attempts=max(0, attempt_limit - (1 + config.max_retries_per_job)),
                attempt_limit=attempt_limit,
                remaining_attempts=int(jv.get("remaining_attempts", max(0, attempt_limit - reserved))),
                retry_count=int(jv.get("retry_count", 0)),
                retry_until_utc=jv.get("retry_until_utc"),
                last_backoff_s=jv.get("last_backoff_s"),
                block_reason=jv.get("block_reason"),
                block_scope=jv.get("block_scope"),
                review_reason=jv.get("review_reason"),
                applied_op_ids=frozenset(),
                unblock_authorized=False,
                attempts=tuple(att_facts),
            )
        )

    slots_raw = ws_view.get("slots") or {}
    slots: list[SlotSnapshot] = []
    if isinstance(slots_raw, Mapping) and slots_raw:
        for sid, sv in sorted(slots_raw.items(), key=lambda kv: int((kv[1] or {}).get("slot_index", 0))):
            if not isinstance(sv, Mapping):
                continue
            slots.append(
                SlotSnapshot(
                    slot_id=str(sv.get("slot_id") or sid),
                    slot_index=int(sv.get("slot_index", 0)),
                    gpu=int(sv.get("gpu", 0)),
                    healthy=bool(sv.get("healthy", True)),
                    isolated_reason=sv.get("isolated_reason"),
                    consecutive_failures=int(sv.get("consecutive_failures", 0)),
                    active_job_id=sv.get("active_job_id"),
                    active_attempt_id=sv.get("active_attempt_id"),
                    archiving_job_id=sv.get("archiving_job_id"),
                    archiving_attempt_id=sv.get("archiving_attempt_id"),
                    archive_backpressure=bool(sv.get("archive_backpressure", False)),
                )
            )
    else:
        slots = [
            SlotSnapshot(slot_id=str(s["slot_id"]), slot_index=int(s["slot_index"]), gpu=int(s["gpu"]))
            for s in (manifest.get("slots") or [])
        ]

    cnt = ws_view.get("counts") or {}
    valid_jobs = int(cnt.get("valid_jobs", 0))
    term_inv = int(cnt.get("terminal_invalid_jobs", 0))
    counts = RunCountsSnapshot(
        planned_jobs=int(cnt.get("planned_jobs", len(jobs))),
        pending_jobs=int(cnt.get("pending_jobs", 0)),
        running_jobs=int(cnt.get("running_jobs", 0)),
        retry_wait_jobs=int(cnt.get("retry_wait_jobs", 0)),
        completed_valid_jobs=valid_jobs,
        valid_jobs=valid_jobs,
        success_jobs=int(cnt.get("success_jobs", 0)),
        task_failure_jobs=int(cnt.get("task_failure_jobs", max(0, valid_jobs - int(cnt.get("success_jobs", 0))))),
        exhausted_invalid_jobs=term_inv,
        terminal_invalid_jobs=term_inv,
        blocked_jobs=int(cnt.get("blocked_jobs", 0)),
        interrupted_jobs=int(cnt.get("interrupted_jobs", 0)),
        needs_review_jobs=int(cnt.get("needs_review_jobs", 0)),
        archive_pending=int(cnt.get("archive_pending", 0)),
        invalid_attempts=int(cnt.get("invalid_attempts", 0)),
    )

    jobs_tuple = tuple(jobs)
    return RunSnapshot(
        run_id=str(ws_view.get("run_id") or manifest.get("run_id") or ""),
        run_dir=run_dir,
        run_generation=int(ws_view.get("run_generation", 0)),
        revision=ws_view.get("revision"),
        source="consistent_views",
        run_state=ws_view.get("run_state") or "prepared",
        worklist_config=config,
        jobs=jobs_tuple,
        jobs_by_id={j.job_id: j for j in jobs_tuple},
        slots=tuple(slots),
        counts=counts,
        next_commit_seq=int(ws_view.get("next_commit_seq", 1)),
        consecutive_invalid=int(ws_view.get("consecutive_invalid", 0)),
        dispatch_blocked=bool(ws_view.get("dispatch_blocked", False)),
        block_reason=ws_view.get("block_reason"),
        draining=bool(ws_view.get("draining", False)),
        interrupted=bool(ws_view.get("interrupted", False)),
        scratch_backpressure=bool(ws_view.get("scratch_backpressure", False)),
        coordinator_alive=coordinator_alive,
        orphans=(),
        applied_ops=(),
        _raw_worklist_view=ws_view,
        _raw_live_index_view=li_view,
    )


# ---- Liveness & orphan inspection helpers (C901-clean decomposition) ----


def _normalize_start_ticks(proc_id: Any) -> int | str | None:
    if proc_id is None:
        return None
    s = str(proc_id)
    if not s:
        return None
    return int(s) if s.isdigit() else s


def _is_coordinator_alive(
    run_dir: Path,
    manifest: Mapping[str, Any],
    *,
    liveness: LivenessMode,
    probe: LivenessProbe | None,
) -> bool | None:
    if liveness == "none" or probe is None:
        return None
    orch = read_json_optional(run_dir / "orchestrator.json")
    orch_gen = orch.get("run_generation")
    if not isinstance(orch_gen, int) or orch_gen < 1:
        return False
    exit_doc = read_json_optional(run_dir / "exit_codes.json")
    latest_exit_gen = exit_doc.get("latest_generation") if isinstance(exit_doc, dict) else None
    if isinstance(latest_exit_gen, int) and latest_exit_gen >= orch_gen:
        return False

    orch_host = orch.get("host_identity") if isinstance(orch.get("host_identity"), Mapping) else None
    man_host = manifest.get("host_identity") if isinstance(manifest.get("host_identity"), Mapping) else None
    host_info = orch_host or man_host or {}
    recorded_mid = host_info.get("machine_id")
    if recorded_mid and str(recorded_mid) != probe.current_host_id():
        return None
    recorded_boot = host_info.get("boot_id")
    cur_boot = probe.current_boot_id()
    if recorded_boot and cur_boot and str(recorded_boot) != cur_boot:
        return False

    pid = orch.get("pid")
    if not pid:
        return False
    proc_id = orch.get("process_identity")
    return probe.is_pid_alive(int(pid), expected_start_ticks=_normalize_start_ticks(proc_id))


def _check_pid_orphan(
    jid: str,
    aid: str,
    pid: Any,
    proc_id: Any,
    pgid: Any,
    role: str,
    probe: LivenessProbe,
    checked_pids: set[int],
    *,
    require_identity: bool = True,
) -> OrphanSignal | None:
    if pid is None:
        return None
    if require_identity and not proc_id:
        return None
    pid_int = int(pid)
    if pid_int in checked_pids:
        return None
    checked_pids.add(pid_int)
    expected = _normalize_start_ticks(proc_id)
    if not probe.is_pid_alive(pid_int, expected_start_ticks=expected):
        return None
    resolved_pgid = pgid
    if resolved_pgid is None:
        try:
            resolved_pgid = os.getpgid(pid_int)
        except OSError:
            resolved_pgid = pid_int
    resolved_ident = str(proc_id) if proc_id else process_identity(pid_int)
    return OrphanSignal(
        job_id=jid,
        attempt_id=aid,
        role=role,
        pid=pid_int,
        pgid=int(resolved_pgid) if resolved_pgid is not None else None,
        process_identity=resolved_ident,
    )


def _check_container_orphan(
    jid: str,
    aid: str,
    container_name: Any,
    role: str,
    probe: LivenessProbe,
    seen_containers: set[str],
    *,
    check_docker: bool,
) -> OrphanSignal | None:
    if not check_docker or not container_name:
        return None
    cname = str(container_name).strip()
    if not cname or cname in seen_containers:
        return None
    seen_containers.add(cname)
    if not probe.is_docker_container_running(cname):
        return None
    return OrphanSignal(job_id=jid, attempt_id=aid, role=role, container_name=cname)


def _collect_deployment_orphans(
    jid: str,
    aid: str,
    scratch_raw: Any,
    probe: LivenessProbe,
    checked_pids: set[int],
    seen_containers: set[str],
    *,
    check_docker: bool,
) -> list[OrphanSignal]:
    if not scratch_raw:
        return []
    sc_dir = Path(str(scratch_raw))
    if not sc_dir.is_dir():
        return []

    found: list[OrphanSignal] = []
    for dep_p in sorted(sc_dir.glob("runs/*/deployment.json")):
        dep = read_json_optional(dep_p)
        if not dep:
            continue
        entries: list[dict[str, Any]] = []
        top_owned = dep.get("owned") is True
        if top_owned and not dep.get("closed"):
            entries.append(dep)
        raw_subs = dep.get("services")
        if isinstance(raw_subs, list):
            for sub in raw_subs:
                if isinstance(sub, dict) and sub.get("owned", top_owned) is True and not sub.get("closed"):
                    entries.append(sub)
        for entry in entries:
            sig = _check_pid_orphan(
                jid,
                aid,
                entry.get("pid"),
                entry.get("process_identity") or entry.get("identity"),
                None,
                "service_from_deployment_json",
                probe,
                checked_pids,
                require_identity=False,
            )
            if sig is not None:
                found.append(sig)
            csig = _check_container_orphan(
                jid,
                aid,
                entry.get("container_name"),
                "docker_service_from_deployment_json",
                probe,
                seen_containers,
                check_docker=check_docker,
            )
            if csig is not None:
                found.append(csig)
    return found


def check_attempt_orphans(
    jid: str,
    aid: str,
    status_data: Mapping[str, Any],
    *,
    liveness: LivenessMode,
    probe: LivenessProbe | None,
) -> tuple[OrphanSignal, ...]:
    """Return any live episode/service processes or Docker containers still active for this attempt."""
    if liveness == "none" or probe is None:
        return ()
    att_boot_id = status_data.get("boot_id")
    cur_boot = probe.current_boot_id()
    if att_boot_id and cur_boot and str(att_boot_id) != cur_boot:
        return ()

    check_docker = liveness == "strict_host_and_docker"
    orphans: list[OrphanSignal] = []
    checked_pids: set[int] = set()
    seen_containers: set[str] = set()

    for pid, ident, pgid, role in (
        (status_data.get("pid"), status_data.get("process_identity"), status_data.get("pgid"), "episode"),
        (
            status_data.get("service_pid"),
            status_data.get("service_identity"),
            status_data.get("service_pgid"),
            "service",
        ),
    ):
        sig = _check_pid_orphan(jid, aid, pid, ident, pgid, role, probe, checked_pids)
        if sig is not None:
            orphans.append(sig)

    top_csig = _check_container_orphan(
        jid,
        aid,
        status_data.get("service_container_name"),
        "docker_service",
        probe,
        seen_containers,
        check_docker=check_docker,
    )
    if top_csig is not None:
        orphans.append(top_csig)

    raw_owned = status_data.get("owned_services")
    if isinstance(raw_owned, list):
        for entry in raw_owned:
            if not isinstance(entry, Mapping):
                continue
            sig = _check_pid_orphan(
                jid,
                aid,
                entry.get("pid"),
                entry.get("identity") or entry.get("process_identity"),
                entry.get("pgid"),
                str(entry.get("role") or "service"),
                probe,
                checked_pids,
            )
            if sig is not None:
                orphans.append(sig)
            csig = _check_container_orphan(
                jid,
                aid,
                entry.get("container_name"),
                "docker_service",
                probe,
                seen_containers,
                check_docker=check_docker,
            )
            if csig is not None:
                orphans.append(csig)

    orphans.extend(
        _collect_deployment_orphans(
            jid,
            aid,
            status_data.get("scratch"),
            probe,
            checked_pids,
            seen_containers,
            check_docker=check_docker,
        )
    )
    return tuple(orphans)


# ---- Attempt observation & archive reconstruction ----


def extract_attempt_observation(
    *,
    attempt_dir: Path,
    scratch_dir: Path | None,
    status: Mapping[str, Any],
    job_meta: Mapping[str, Any],
    integration: str | None,
    allow_automatic_retry: bool | None,
    require_outcome_contract_v2: bool,
) -> RawAttemptObservation:
    """Combine evidence across `attempt_dir/artifacts` and `scratch_dir` without losing conflicts."""
    artifacts_dir = attempt_dir / "artifacts"
    roots: list[Path] = []
    if artifacts_dir.is_dir():
        roots.append(artifacts_dir)
    if scratch_dir is not None and scratch_dir.is_dir():
        try:
            if not artifacts_dir.is_dir() or scratch_dir.resolve() != artifacts_dir.resolve():
                roots.append(scratch_dir)
        except OSError:
            roots.append(scratch_dir)

    obs_list = [
        collect_raw_attempt_observation(
            root,
            expected_task=job_meta.get("raw_task_id"),
            expected_unit_key=job_meta.get("unit_key") or job_meta.get("task"),
            expected_seed=job_meta.get("seed"),
            expected_integration=integration,
            allow_automatic_retry=allow_automatic_retry,
        )
        for root in roots
    ]

    dedup_results: list[ResultFileEntry] = []
    seen_keys: set[tuple[str, str | None]] = set()
    corrupt_errors: list[str] = []
    supervisor_record: dict[str, Any] | None = None
    deployment_record: dict[str, Any] | None = None
    episode_outcome_record: dict[str, Any] | None = None
    has_activity = False
    has_native_outcome = False

    for obs in obs_list:
        has_activity = has_activity or obs.has_execution_activity
        has_native_outcome = has_native_outcome or obs.has_native_outcome
        if obs.corrupt_metadata_error:
            corrupt_errors.append(obs.corrupt_metadata_error)
        if obs.supervisor_record is not None:
            supervisor_record = obs.supervisor_record
        if obs.deployment_record is not None:
            deployment_record = obs.deployment_record
        if obs.episode_outcome_record is not None:
            episode_outcome_record = obs.episode_outcome_record
        for rf in obs.result_files:
            sess_name = Path(rf.path).parent.name
            dedup_key = (sess_name, rf.sha256)
            if rf.parse_error is None and rf.sha256 is not None and dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            dedup_results.append(rf)

    spawn_attempted = bool(status.get("spawn_attempted", False))
    pid_registered = bool(status.get("pid_registered", bool(status.get("pid") and status.get("process_identity"))))
    confirmed_not_started = bool(status.get("confirmed_not_started", False))
    raw_state = status.get("state")

    pre_start_failure_code = status.get("pre_start_failure_code")
    spawn_succeeded = bool(status.get("spawn_succeeded", True))
    if (
        raw_state == "reserved"
        and not spawn_attempted
        and confirmed_not_started
        and not has_activity
        and not dedup_results
    ):
        spawn_succeeded = False
        pre_start_failure_code = pre_start_failure_code or "pre_start_coordinator_crash_before_spawn"
    elif spawn_attempted and not pid_registered and not dedup_results:
        spawn_succeeded = True
        confirmed_not_started = False

    if raw_state == "running" and pid_registered:
        has_activity = True

    cancelled = bool(status.get("cancelled") is True or raw_state == "interrupted")
    timed_out = bool(status.get("timed_out") is True)

    return RawAttemptObservation(
        expected_task=job_meta.get("raw_task_id"),
        expected_unit_key=job_meta.get("unit_key") or job_meta.get("task"),
        expected_seed=job_meta.get("seed"),
        expected_integration=integration,
        allow_automatic_retry=allow_automatic_retry,
        executor_verified=bool(status.get("executor_verified", False)),
        exit_code=status.get("exit_code"),
        cancelled=cancelled,
        timed_out=timed_out,
        spawn_succeeded=spawn_succeeded,
        pid_registered=pid_registered,
        confirmed_not_started=confirmed_not_started,
        has_execution_activity=has_activity,
        has_native_outcome=has_native_outcome,
        require_outcome_contract_v2=require_outcome_contract_v2,
        result_files=tuple(dedup_results),
        supervisor_record=supervisor_record,
        deployment_record=deployment_record,
        episode_outcome_record=episode_outcome_record,
        pre_start_error=status.get("pre_start_error") or status.get("error"),
        pre_start_failure_code=pre_start_failure_code,
        corrupt_metadata_error="; ".join(corrupt_errors) if corrupt_errors else None,
    )


def _reconstruct_archive_states(
    adir: Path,
    jid: str,
    aid: str,
    config: WorklistConfig,
    warnings: list[str],
) -> tuple[dict[str, ArchiveState], dict[str, Any] | None]:
    archive_states: dict[str, ArchiveState] = {out: "pending" for out in config.required_archive_outputs}
    commit_path = adir / "archive_commit.json"
    if not commit_path.is_file():
        return archive_states, None
    try:
        archive_commit_data = read_json_strict(commit_path)
    except (OSError, ValueError) as exc:
        warnings.append(f"Corrupt archive_commit.json for {jid}/{aid}: {exc}")
        return archive_states, None

    for out_name, out_rec in (archive_commit_data.get("outputs") or {}).items():
        if not isinstance(out_rec, Mapping):
            continue
        st = out_rec.get("state")
        if st == "committed":
            art_dir = out_rec.get("artifact_dir")
            if out_name == "raw" and art_dir and not Path(art_dir).is_dir() and not (adir / "artifacts").is_dir():
                archive_states[out_name] = "pending"
                continue
            archive_states[out_name] = "committed"
        elif st in ("pending", "copying", "failed", "source_lost"):
            archive_states[out_name] = st
    return archive_states, archive_commit_data


def _infer_cleanup_confirmed(
    status_data: Mapping[str, Any],
    *,
    attempt_predates_reboot: bool,
    host_matches: bool,
    liveness: LivenessMode,
    probe: LivenessProbe | None,
    att_orphans: Sequence[OrphanSignal] = (),
) -> bool:
    if att_orphans:
        return False
    if status_data.get("cleanup_confirmed") is True:
        return True
    spawn_attempted = bool(status_data.get("spawn_attempted", False))
    confirmed_not_started = bool(status_data.get("confirmed_not_started", False))
    if confirmed_not_started and not spawn_attempted:
        return True
    pid_registered = bool(
        status_data.get("pid_registered", bool(status_data.get("pid") and status_data.get("process_identity")))
    )
    if not pid_registered or liveness == "none" or probe is None or not host_matches:
        return False
    if attempt_predates_reboot:
        return True
    pgid = status_data.get("pgid")
    svc_pgid = status_data.get("service_pgid")
    if not pgid:
        return False
    if probe.is_pgid_alive(int(pgid)):
        return False
    if svc_pgid and probe.is_pgid_alive(int(svc_pgid)):
        return False
    raw_owned = status_data.get("owned_services")
    if isinstance(raw_owned, list):
        for entry in raw_owned:
            if isinstance(entry, Mapping) and entry.get("pgid") and probe.is_pgid_alive(int(entry["pgid"])):
                return False
    return True


def _synthesize_missing_outcome(
    *,
    run_id: str,
    job_id: str,
    job_meta: Mapping[str, Any],
    aid: str,
    adir: Path,
    att_num: int,
    slot_id: str,
    att_gen: int,
    scratch_path: Path | None,
    status_data: dict[str, Any] | None,
    status_err: str | None,
    integration: str | None,
    allow_retry: bool | None,
    require_outcome_contract_v2: bool,
    attempt_predates_reboot: bool,
    host_matches: bool,
    liveness: LivenessMode,
    probe: LivenessProbe | None,
    config: WorklistConfig,
    remaining_attempts: int,
    is_latest_entry: bool,
    prior_retryable_invalids: int,
    now_w: float,
    rand_fn: Callable[[], float],
    commit_seq: int,
    att_orphans: Sequence[OrphanSignal] = (),
) -> tuple[
    OutcomeDecision,
    AttemptState,
    bool,
    bool,
    float | None,
    float | None,
    dict[str, Any],
    dict[str, Any] | None,
]:
    if status_data is None:
        decision = OutcomeDecision(
            classification="needs_review",
            retry_permission="deny",
            failure_code="corrupt_or_missing_status_json",
            failure_scope="job",
            evidence={"status_error": status_err},
        )
        has_exec_activity = True
        cleanup_confirmed = False
    else:
        obs = extract_attempt_observation(
            attempt_dir=adir,
            scratch_dir=scratch_path,
            status=status_data,
            job_meta=job_meta,
            integration=integration,
            allow_automatic_retry=allow_retry,
            require_outcome_contract_v2=require_outcome_contract_v2,
        )
        decision = evaluate_attempt_outcome(obs)
        has_exec_activity = obs.has_execution_activity
        cleanup_confirmed = _infer_cleanup_confirmed(
            status_data,
            attempt_predates_reboot=attempt_predates_reboot,
            host_matches=host_matches,
            liveness=liveness,
            probe=probe,
            att_orphans=att_orphans,
        )

    att_state: AttemptState = (
        "interrupted" if decision.is_interrupted else ("uncertain" if decision.is_needs_review else "finished")
    )
    sampled_backoff_s: float | None = None
    retry_until_utc: float | None = None
    if decision.is_valid:
        target_job_state = "COMPLETED_VALID"
    elif not cleanup_confirmed or decision.is_needs_review:
        target_job_state = "NEEDS_REVIEW"
    elif decision.is_interrupted:
        target_job_state = "INTERRUPTED"
    else:
        can_auto_rec = (
            decision.allows_automatic_retry
            and allow_retry is True
            and decision.failure_scope not in ("run", "provider")
        )
        if can_auto_rec:
            if remaining_attempts > 0:
                target_job_state = "RETRY_WAIT"
                if is_latest_entry:
                    sampled_backoff_s = sample_backoff_delay(config, prior_retryable_invalids + 1, rand_fn)
                    retry_until_utc = now_w + sampled_backoff_s
            else:
                target_job_state = "EXHAUSTED_INVALID"
        else:
            target_job_state = "BLOCKED"

    now_iso = _utc_now_iso()
    synthesized_outcome_doc: dict[str, Any] = {
        "schema_version": 2,
        "policy_version": decision.policy_version,
        "run_id": run_id,
        "job_id": job_id,
        "attempt_id": aid,
        "attempt_number": att_num,
        "slot_id": slot_id,
        "run_generation": att_gen,
        "commit_seq": commit_seq,
        "target_job_state": target_job_state,
        "attempt_state": att_state,
        "cleanup_confirmed": cleanup_confirmed,
        "has_execution_activity": has_exec_activity,
        "sampled_backoff_s": sampled_backoff_s,
        "retry_until_utc": retry_until_utc,
        "committed_at_utc": now_iso,
        "decision": decision.to_dict(),
    }
    reconciled_status: dict[str, Any] | None = None
    if status_data is not None:
        reconciled_status = dict(status_data)
        reconciled_status.update(
            state=att_state,
            classification=decision.classification,
            retry_permission=decision.retry_permission,
            failure_code=decision.failure_code,
            cleanup_confirmed=cleanup_confirmed,
            recovered_at_utc=now_iso,
        )
    return (
        decision,
        att_state,
        cleanup_confirmed,
        has_exec_activity,
        sampled_backoff_s,
        retry_until_utc,
        synthesized_outcome_doc,
        reconciled_status,
    )


# ---- Mutable working containers for 4-pass pure projection ----


@dataclass
class _MutableSlot:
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

    def freeze(self) -> SlotSnapshot:
        return SlotSnapshot(
            slot_id=self.slot_id,
            slot_index=self.slot_index,
            gpu=self.gpu,
            healthy=self.healthy,
            isolated_reason=self.isolated_reason,
            consecutive_failures=self.consecutive_failures,
            active_job_id=self.active_job_id,
            active_attempt_id=self.active_attempt_id,
            archiving_job_id=self.archiving_job_id,
            archiving_attempt_id=self.archiving_attempt_id,
            archive_backpressure=self.archive_backpressure,
        )


@dataclass
class _MutableJob:
    job_id: str
    manifest_index: int
    unit_key: str
    raw_task_id: str
    suite: str
    seed: int
    repeat: int
    max_steps: int | None
    allow_automatic_retry: bool | None
    state: JobState = "PENDING"
    selected_attempt_id: str | None = None
    active_attempt_id: str | None = None
    reserved_attempts: int = 0
    extra_attempts: int = 0
    retry_count: int = 0
    retry_until_utc: float | None = None
    last_backoff_s: float | None = None
    block_reason: str | None = None
    block_scope: str | None = None
    review_reason: str | None = None
    applied_op_ids: set[str] = field(default_factory=set)
    unblock_authorized: bool = False
    attempts: list[AttemptFact] = field(default_factory=list)

    def attempt_limit(self, config: WorklistConfig) -> int:
        return 1 + config.max_retries_per_job + self.extra_attempts

    def remaining_attempts(self, config: WorklistConfig) -> int:
        return max(0, self.attempt_limit(config) - self.reserved_attempts)

    @property
    def latest_attempt(self) -> AttemptFact | None:
        return self.attempts[-1] if self.attempts else None

    def freeze(self, config: WorklistConfig) -> JobSnapshot:
        return JobSnapshot(
            job_id=self.job_id,
            manifest_index=self.manifest_index,
            unit_key=self.unit_key,
            raw_task_id=self.raw_task_id,
            suite=self.suite,
            seed=self.seed,
            repeat=self.repeat,
            max_steps=self.max_steps,
            allow_automatic_retry=self.allow_automatic_retry,
            state=self.state,
            selected_attempt_id=self.selected_attempt_id,
            active_attempt_id=self.active_attempt_id,
            reserved_attempts=self.reserved_attempts,
            extra_attempts=self.extra_attempts,
            attempt_limit=self.attempt_limit(config),
            remaining_attempts=self.remaining_attempts(config),
            retry_count=self.retry_count,
            retry_until_utc=self.retry_until_utc,
            last_backoff_s=self.last_backoff_s,
            block_reason=self.block_reason,
            block_scope=self.block_scope,
            review_reason=self.review_reason,
            applied_op_ids=frozenset(self.applied_op_ids),
            unblock_authorized=self.unblock_authorized,
            attempts=tuple(self.attempts),
        )


_RawAttemptScan = tuple[str, Path, dict[str, Any] | None, dict[str, Any] | None, str | None, str | None, tuple[OrphanSignal, ...]]
_TimelineEntry = tuple[int, int, int, str, str, OutcomeDecision, bool, bool, int]


def _scan_raw_attempts(
    run_dir: Path,
    manifest: Mapping[str, Any],
    *,
    liveness: LivenessMode,
    probe: LivenessProbe | None,
    host_matches: bool,
    warnings: list[str],
) -> tuple[dict[str, list[_RawAttemptScan]], list[OrphanSignal], int]:
    episodes_root = run_dir / "episodes"
    all_orphans: list[OrphanSignal] = []
    max_commit_seq = 0
    raw_by_job: dict[str, list[_RawAttemptScan]] = {}
    eff_liveness: LivenessMode = liveness if host_matches else "none"

    for job_meta in manifest.get("jobs") or []:
        jid = str(job_meta["id"])
        jdir = episodes_root / jid
        attempt_names = (
            sort_attempt_ids(p.name for p in jdir.iterdir() if p.is_dir() and _ATTEMPT_DIR_RE.match(p.name))
            if jdir.is_dir()
            else []
        )
        if jdir.is_dir():
            for p in sorted(jdir.iterdir()):
                if p.is_dir() and p.name.startswith("attempt_") and not _ATTEMPT_DIR_RE.match(p.name):
                    warnings.append(f"Ignored non-numeric attempt directory under {jid}: {p.name}")

        entries: list[_RawAttemptScan] = []
        for aid in attempt_names:
            adir = jdir / aid
            status_data: dict[str, Any] | None = None
            status_err: str | None = None
            status_path = adir / "status.json"
            if status_path.is_file():
                try:
                    status_data = read_json_strict(status_path)
                except (OSError, ValueError) as exc:
                    status_err = f"corrupt status.json: {exc}"
            else:
                status_err = "missing status.json"

            outcome_data: dict[str, Any] | None = None
            outcome_err: str | None = None
            outcome_path = adir / "outcome.json"
            if outcome_path.is_file():
                try:
                    outcome_data = read_json_strict(outcome_path)
                    cseq = outcome_data.get("commit_seq")
                    if isinstance(cseq, int) and cseq > max_commit_seq:
                        max_commit_seq = cseq
                except (OSError, ValueError) as exc:
                    outcome_err = f"corrupt outcome.json: {exc}"

            att_orphans: tuple[OrphanSignal, ...] = ()
            if status_data is not None and eff_liveness != "none":
                att_orphans = check_attempt_orphans(jid, aid, status_data, liveness=eff_liveness, probe=probe)
                all_orphans.extend(att_orphans)
            entries.append((aid, adir, status_data, outcome_data, status_err, outcome_err, att_orphans))
        raw_by_job[jid] = entries
    return raw_by_job, all_orphans, max_commit_seq


def _compute_job_reserved_attempts(raw_entries: Sequence[_RawAttemptScan]) -> int:
    max_att_num = max((parse_attempt_number(e[0]) for e in raw_entries), default=0)
    max_reserved_hint = max(
        (
            int(e[2]["reserved_attempts_after"])
            for e in raw_entries
            if isinstance(e[2], dict) and isinstance(e[2].get("reserved_attempts_after"), int)
        ),
        default=0,
    )
    return max(len(raw_entries), max_att_num, max_reserved_hint)


def _latest_attempt_commit_seq(raw_entries: Sequence[_RawAttemptScan]) -> int | None:
    if not raw_entries:
        return None
    outcome_data = raw_entries[-1][3]
    if isinstance(outcome_data, dict):
        raw_seq = outcome_data.get("commit_seq")
        if isinstance(raw_seq, int) and not isinstance(raw_seq, bool):
            return raw_seq
    return None


def _is_pre_attempt_budget_op(
    op: Mapping[str, Any],
    jid: str,
    *,
    job_reserved: int,
    latest_commit_seq: int | None,
) -> bool:
    reserved_snapshot = op.get("job_reserved_at_op")
    if isinstance(reserved_snapshot, Mapping) and jid in reserved_snapshot:
        return int(reserved_snapshot[jid]) < job_reserved
    raw_at_seq = op.get("at_commit_seq")
    if (
        latest_commit_seq is not None
        and isinstance(raw_at_seq, int)
        and not isinstance(raw_at_seq, bool)
    ):
        return raw_at_seq < latest_commit_seq
    return False


def _compute_budget_ops_map(
    ops_list: Sequence[Mapping[str, Any]],
    raw_by_job: Mapping[str, Sequence[_RawAttemptScan]],
) -> tuple[dict[str, int], dict[str, set[str]], set[tuple[int, str]]]:
    """Pre-apply only `budget_added` ops that were already active before a job's latest attempt.

    Post-attempt `budget_added` ops are deferred to `_replay_control_ops` so `EXHAUSTED_INVALID`
    transitions cleanly to `PENDING` via `can_requeue_on_budget_added` (matching `WorklistScheduler`).
    """
    extra_by_job: dict[str, int] = {}
    applied_by_job: dict[str, set[str]] = {}
    pre_applied_indices: set[tuple[int, str]] = set()
    reserved_by_job = {jid: _compute_job_reserved_attempts(entries) for jid, entries in raw_by_job.items()}
    latest_seq_by_job = {jid: _latest_attempt_commit_seq(entries) for jid, entries in raw_by_job.items()}
    for op_idx, op in enumerate(ops_list):
        op_id = str(op.get("op_id") or "")
        if op.get("kind") != "budget_added":
            continue
        add_n = int(op.get("add_attempts", 0))
        for raw_jid in op.get("job_ids") or ():
            jid = str(raw_jid)
            if not _is_pre_attempt_budget_op(
                op,
                jid,
                job_reserved=reserved_by_job.get(jid, 0),
                latest_commit_seq=latest_seq_by_job.get(jid),
            ):
                continue
            seen = applied_by_job.setdefault(jid, set())
            if op_id:
                if op_id in seen:
                    pre_applied_indices.add((op_idx, jid))
                    continue
                seen.add(op_id)
            pre_applied_indices.add((op_idx, jid))
            extra_by_job[jid] = extra_by_job.get(jid, 0) + add_n
    return extra_by_job, applied_by_job, pre_applied_indices


def _derive_job_initial_state(
    job: _MutableJob,
    *,
    config: WorklistConfig,
    prior_retryable_invalids: int,
) -> None:
    valid_attempts = [a for a in job.attempts if a.decision is not None and a.decision.is_valid]
    if len(valid_attempts) > 1:
        job.selected_attempt_id = None
        job.state = "NEEDS_REVIEW"
        job.review_reason = "conflicting_valid_outcomes"
        return
    if len(valid_attempts) == 1:
        job.selected_attempt_id = valid_attempts[0].attempt_id
        job.state = "COMPLETED_VALID"
        return
    if not job.attempts:
        job.state = "PENDING"
        return
    if job.active_attempt_id is not None:
        job.retry_count = prior_retryable_invalids
        job.state = "RUNNING"
        return

    job.retry_count = prior_retryable_invalids
    last = job.latest_attempt
    assert last is not None and last.decision is not None
    dec = last.decision
    if last.cleanup_confirmed is not True:
        job.state = "NEEDS_REVIEW"
        job.review_reason = dec.failure_code if (dec.is_needs_review and dec.failure_code) else "cleanup_unconfirmed"
    elif dec.is_needs_review:
        job.state = "NEEDS_REVIEW"
        job.review_reason = dec.failure_code or "needs_review"
    elif dec.is_interrupted:
        job.state = "INTERRUPTED"
    else:
        can_auto = (
            dec.allows_automatic_retry
            and job.allow_automatic_retry is True
            and dec.failure_scope not in ("run", "provider")
        )
        if can_auto:
            if job.remaining_attempts(config) > 0:
                job.state = "RETRY_WAIT"
                job.last_backoff_s = last.sampled_backoff_s
                job.retry_until_utc = last.retry_until_utc
            else:
                job.state = "EXHAUSTED_INVALID"
        else:
            job.state = "BLOCKED"
            job.block_reason = dec.failure_code or "blocked"
            job.block_scope = dec.failure_scope or "job"


def _parse_persisted_outcome(
    outcome_data: dict[str, Any],
    next_commit_seq: int,
) -> tuple[OutcomeDecision, int, float | None, float | None, bool, bool, AttemptState]:
    raw_dec = outcome_data.get("decision")
    if not isinstance(raw_dec, dict):
        raise TypeError(f"outcome.json 'decision' must be a JSON object, got {type(raw_dec).__name__}")
    decision = OutcomeDecision.from_dict(raw_dec)
    raw_seq = outcome_data.get("commit_seq")
    if raw_seq is None:
        commit_seq = next_commit_seq
    elif isinstance(raw_seq, bool):
        raise TypeError("outcome.json 'commit_seq' must be an integer, got bool")
    else:
        commit_seq = int(raw_seq)
    sampled_backoff_s = outcome_data.get("sampled_backoff_s")
    retry_until_utc = outcome_data.get("retry_until_utc")
    cleanup_confirmed = bool(outcome_data.get("cleanup_confirmed", True))
    has_exec_activity = bool(outcome_data.get("has_execution_activity", False))
    raw_att_state = outcome_data.get("attempt_state")
    if raw_att_state in ("reserved", "starting", "running", "finished", "interrupted", "uncertain"):
        att_state: AttemptState = raw_att_state
    else:
        att_state = (
            "interrupted" if decision.is_interrupted else ("uncertain" if decision.is_needs_review else "finished")
        )
    return decision, commit_seq, sampled_backoff_s, retry_until_utc, cleanup_confirmed, has_exec_activity, att_state


def _project_job_attempts(
    *,
    run_id: str,
    job: _MutableJob,
    job_meta: Mapping[str, Any],
    raw_entries: list[_RawAttemptScan],
    slots_by_id: dict[str, _MutableSlot],
    config: WorklistConfig,
    integration: str | None,
    require_outcome_contract_v2: bool,
    liveness: LivenessMode,
    probe: LivenessProbe | None,
    host_matches: bool,
    coordinator_alive: bool | None,
    next_commit_seq: int,
    now_w: float,
    rand_fn: Callable[[], float],
    ordered_outcomes: list[_TimelineEntry],
    warnings: list[str],
) -> int:
    job.reserved_attempts = _compute_job_reserved_attempts(raw_entries)

    cur_boot = probe.current_boot_id() if (probe is not None and host_matches) else None
    allow_retry = job.allow_automatic_retry
    prior_retryable_invalids = 0

    for idx, (aid, adir, status_data, outcome_data, status_err, outcome_err, att_orphans) in enumerate(raw_entries):
        is_latest = idx == len(raw_entries) - 1
        att_num = parse_attempt_number(aid)
        slot_id = str((status_data or {}).get("slot_id") or (outcome_data or {}).get("slot_id") or "slot_00")
        att_gen = int((status_data or {}).get("run_generation") or (outcome_data or {}).get("run_generation") or 0)
        scratch_raw = (status_data or {}).get("scratch")
        scratch_path = Path(str(scratch_raw)) if scratch_raw else None
        att_boot_id = (status_data or {}).get("boot_id")
        predates_reboot = bool(att_boot_id and cur_boot and str(att_boot_id) != cur_boot)
        archive_states, archive_commit_raw = _reconstruct_archive_states(adir, job.job_id, aid, config, warnings)
        art_root = locate_attempt_artifact_root(adir, status=status_data or {}, archive_commit=archive_commit_raw or {})
        scratch_cleaned = bool((status_data or {}).get("scratch_cleaned", False)) or (
            scratch_path is not None and not scratch_path.exists()
        )

        synthesized_outcome: dict[str, Any] | None = None
        reconciled_status: dict[str, Any] | None = None
        has_persisted_outcome = False
        commit_seq: int | None = None
        sampled_backoff_s: float | None = None
        retry_until_utc: float | None = None
        decision: OutcomeDecision | None = None
        cleanup_confirmed: bool | None = None
        has_exec_activity = False
        att_state: AttemptState = "reserved"

        if outcome_err is not None:
            decision = OutcomeDecision(
                classification="needs_review",
                retry_permission="deny",
                failure_code="corrupt_outcome_json",
                failure_scope="job",
                evidence={"error": outcome_err},
            )
            commit_seq = next_commit_seq
            next_commit_seq += 1
            att_state = "uncertain"
            cleanup_confirmed = False
            has_exec_activity = True
        elif outcome_data is not None:
            try:
                (
                    decision,
                    commit_seq,
                    sampled_backoff_s,
                    retry_until_utc,
                    cleanup_confirmed,
                    has_exec_activity,
                    att_state,
                ) = _parse_persisted_outcome(outcome_data, next_commit_seq)
                has_persisted_outcome = True
                next_commit_seq = max(next_commit_seq, commit_seq + 1)
                if status_data is not None and status_data.get("state") in ("reserved", "starting", "running"):
                    reconciled_status = dict(status_data)
                    reconciled_status.update(
                        state=att_state,
                        classification=decision.classification,
                        retry_permission=decision.retry_permission,
                        failure_code=decision.failure_code,
                        cleanup_confirmed=cleanup_confirmed,
                        reconciled_from_outcome_at_utc=_utc_now_iso(),
                    )
            except (KeyError, TypeError, ValueError) as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                warnings.append(f"Corrupt schema in outcome.json for {job.job_id}/{aid}: {err_msg}")
                decision = OutcomeDecision(
                    classification="needs_review",
                    retry_permission="deny",
                    failure_code="corrupt_outcome_json",
                    failure_scope="job",
                    evidence={"error": err_msg},
                )
                commit_seq = next_commit_seq
                next_commit_seq += 1
                att_state = "uncertain"
                cleanup_confirmed = False
                has_exec_activity = True
        elif (
            liveness != "strict_host_and_docker"
            and coordinator_alive is not False
            and is_latest
            and (status_data or {}).get("state") in ("reserved", "starting", "running")
            and not (adir / "result.json").is_file()
            and not (art_root is not None and list(art_root.glob("runs/*/result.json")))
        ):
            raw_st = str((status_data or {}).get("state") or "reserved")
            att_state = raw_st  # type: ignore[assignment]
            has_exec_activity = raw_st == "running"
            job.active_attempt_id = aid
            slot_obj = slots_by_id.get(slot_id)
            if slot_obj is not None:
                slot_obj.active_job_id = job.job_id
                slot_obj.active_attempt_id = aid
        else:
            commit_seq = next_commit_seq
            next_commit_seq += 1
            (
                decision,
                att_state,
                cleanup_confirmed,
                has_exec_activity,
                sampled_backoff_s,
                retry_until_utc,
                synthesized_outcome,
                reconciled_status,
            ) = _synthesize_missing_outcome(
                run_id=run_id,
                job_id=job.job_id,
                job_meta=job_meta,
                aid=aid,
                adir=adir,
                att_num=att_num,
                slot_id=slot_id,
                att_gen=att_gen,
                scratch_path=scratch_path,
                status_data=status_data,
                status_err=status_err,
                integration=integration,
                allow_retry=allow_retry,
                require_outcome_contract_v2=require_outcome_contract_v2,
                attempt_predates_reboot=predates_reboot,
                host_matches=host_matches,
                liveness=liveness,
                probe=probe,
                config=config,
                remaining_attempts=job.remaining_attempts(config),
                is_latest_entry=is_latest,
                prior_retryable_invalids=prior_retryable_invalids,
                now_w=now_w,
                rand_fn=rand_fn,
                commit_seq=commit_seq,
                att_orphans=att_orphans,
            )

        if (
            decision is not None
            and cleanup_confirmed is True
            and decision.allows_automatic_retry
            and allow_retry is True
            and decision.failure_scope not in ("run", "provider")
        ):
            prior_retryable_invalids += 1

        fact = AttemptFact(
            attempt_id=aid,
            attempt_number=att_num,
            slot_id=slot_id,
            run_generation=att_gen,
            state=att_state,
            decision=decision,
            commit_seq=commit_seq,
            sampled_backoff_s=sampled_backoff_s,
            retry_until_utc=retry_until_utc,
            cleanup_confirmed=cleanup_confirmed,
            has_execution_activity=has_exec_activity,
            archive_states=archive_states,
            scratch_cleaned=scratch_cleaned,
            has_persisted_outcome=has_persisted_outcome,
            synthesized_outcome_doc=synthesized_outcome,
            reconciled_status_doc=reconciled_status,
            artifact_root=art_root,
            attempt_dir=adir,
            scratch_dir=scratch_path,
            predates_reboot=predates_reboot,
            orphans=att_orphans,
            status_raw=dict(status_data) if status_data is not None else {},
            outcome_raw=dict(outcome_data) if outcome_data is not None else None,
            archive_commit_raw=dict(archive_commit_raw) if archive_commit_raw is not None else None,
        )
        job.attempts.append(fact)

        if decision is not None and commit_seq is not None:
            ordered_outcomes.append(
                (
                    commit_seq,
                    att_num,
                    job.manifest_index,
                    job.job_id,
                    slot_id,
                    decision,
                    bool(cleanup_confirmed),
                    predates_reboot,
                    att_gen,
                )
            )

    _derive_job_initial_state(job, config=config, prior_retryable_invalids=prior_retryable_invalids)
    return next_commit_seq


def _replay_outcome_timeline(
    ordered_outcomes: list[_TimelineEntry],
    ops_list: Sequence[Mapping[str, Any]],
    slots_by_id: dict[str, _MutableSlot],
    config: WorklistConfig,
    run_control: Mapping[str, Any],
) -> tuple[int, bool, str | None, int]:
    """Replay committed outcomes in deterministic `(commit_seq, attempt_number, manifest_index)` order."""
    ordered_outcomes.sort(key=lambda item: (item[0], item[1], item[2]))
    sorted_blocked_ops = sorted(
        (op for op in ops_list if op.get("kind") == "blocked_retried"),
        key=lambda o: (int(o.get("at_commit_seq", 0)), int(o.get("run_generation", 0))),
    )
    max_blocked_op_seq = max((int(o.get("at_commit_seq", 0)) for o in sorted_blocked_ops), default=-1)
    max_blocked_op_gen = max((int(o.get("run_generation", 0)) for o in sorted_blocked_ops), default=-1)

    consecutive_invalid = 0
    timeline_dispatch_blocked = False
    timeline_block_reason: str | None = None
    last_interrupted_attempt_gen = 0

    def _apply_timeline_clear(reason_str: str | None) -> None:
        nonlocal consecutive_invalid, timeline_dispatch_blocked, timeline_block_reason
        if not timeline_dispatch_blocked or not is_clearable_run_block(reason_str):
            return
        if isinstance(reason_str, str) and (
            reason_str.startswith("max_consecutive_invalid:") or reason_str == "stop_on_invalid"
        ):
            consecutive_invalid = 0
        timeline_dispatch_blocked = False
        timeline_block_reason = None

    blk_idx = 0
    for seq, _anum, _midx, _jid, sid, dec, c_conf, predates_reboot, att_gen in ordered_outcomes:
        while blk_idx < len(sorted_blocked_ops) and int(sorted_blocked_ops[blk_idx].get("at_commit_seq", 0)) < seq:
            _apply_timeline_clear(timeline_block_reason)
            blk_idx += 1

        if dec.is_interrupted and att_gen > last_interrupted_attempt_gen:
            last_interrupted_attempt_gen = att_gen

        slot_rec = slots_by_id.get(sid)
        if slot_rec is not None:
            if dec.is_valid and c_conf:
                slot_rec.consecutive_failures = 0
            elif not c_conf and not predates_reboot:
                slot_rec.healthy = False
                slot_rec.isolated_reason = "cleanup_unconfirmed"
            elif dec.is_invalid and c_conf and dec.failure_scope == "slot":
                slot_rec.consecutive_failures += 1
                if slot_rec.consecutive_failures >= config.max_slot_failures:
                    slot_rec.healthy = False
                    slot_rec.isolated_reason = f"slot_failure_budget_exhausted:{dec.failure_code}"

        if c_conf:
            if dec.is_valid:
                consecutive_invalid = 0
            elif dec.is_invalid:
                consecutive_invalid += 1
                if dec.failure_scope in ("run", "provider"):
                    timeline_dispatch_blocked = True
                    timeline_block_reason = f"{dec.failure_scope}_blocked:{dec.failure_code}"
                elif config.stop_on_invalid:
                    timeline_dispatch_blocked = True
                    timeline_block_reason = timeline_block_reason or "stop_on_invalid"
                elif consecutive_invalid >= config.max_consecutive_invalid:
                    timeline_dispatch_blocked = True
                    timeline_block_reason = timeline_block_reason or f"max_consecutive_invalid:{consecutive_invalid}"

        while blk_idx < len(sorted_blocked_ops) and int(sorted_blocked_ops[blk_idx].get("at_commit_seq", 0)) <= seq:
            _apply_timeline_clear(timeline_block_reason)
            blk_idx += 1

    while blk_idx < len(sorted_blocked_ops):
        _apply_timeline_clear(timeline_block_reason)
        blk_idx += 1

    rc_blocked = bool(run_control.get("dispatch_blocked", False))
    rc_block_reason = run_control.get("block_reason") if rc_blocked else None
    rc_block_gen = int(run_control.get("block_at_generation") or 0)
    rc_block_seq = int(run_control.get("block_at_commit_seq") or 0)
    rc_block_cleared = bool(
        rc_blocked and max_blocked_op_gen > rc_block_gen and max_blocked_op_seq >= rc_block_seq and max_blocked_op_gen > 0
    )

    dispatch_blocked = timeline_dispatch_blocked
    block_reason = timeline_block_reason
    if not dispatch_blocked and rc_blocked and not rc_block_cleared:
        dispatch_blocked = True
        block_reason = rc_block_reason

    return consecutive_invalid, dispatch_blocked, block_reason, last_interrupted_attempt_gen


def _apply_budget_added_op(
    jobs_by_id: dict[str, _MutableJob],
    config: WorklistConfig,
    *,
    op_idx: int,
    op_id: str,
    add_n: int,
    raw_jids: tuple[str, ...],
    eligible_set: set[str],
    pre_applied_set: set[tuple[int, str]],
) -> None:
    for jid in raw_jids:
        job = jobs_by_id.get(jid)
        if job is None or (op_idx, jid) in pre_applied_set:
            continue
        if op_id:
            if op_id in job.applied_op_ids:
                continue
            job.applied_op_ids.add(op_id)
        job.extra_attempts += add_n
        if jid in eligible_set and can_requeue_on_budget_added(job, config):
            job.state = "PENDING"
            job.unblock_authorized = False
            job.block_reason = None
            job.block_scope = None
            job.retry_until_utc = None


def _apply_blocked_retried_op(
    jobs_by_id: dict[str, _MutableJob],
    config: WorklistConfig,
    *,
    op_id: str,
    eligible_jids: tuple[str, ...],
) -> None:
    for jid in eligible_jids:
        job = jobs_by_id[jid]
        if op_id and op_id in job.applied_op_ids:
            continue
        if op_id:
            job.applied_op_ids.add(op_id)
        if not can_unblock_on_blocked_retried(job):
            continue
        job.unblock_authorized = True
        if job.remaining_attempts(config) > 0:
            job.state = "PENDING"
            job.unblock_authorized = False
            job.block_reason = None
            job.block_scope = None


def _apply_interrupted_resumed_op(
    jobs_by_id: dict[str, _MutableJob],
    config: WorklistConfig,
    *,
    op_id: str,
    target_ids: tuple[str, ...],
) -> None:
    for jid in target_ids:
        job = jobs_by_id.get(jid)
        if job is None:
            continue
        if op_id:
            if op_id in job.applied_op_ids:
                continue
            job.applied_op_ids.add(op_id)
        if can_requeue_interrupted_job(job, config):
            job.state = "PENDING"
            job.retry_until_utc = None


def _replay_control_ops(
    jobs_by_id: dict[str, _MutableJob],
    config: WorklistConfig,
    ops_list: Sequence[Mapping[str, Any]],
    *,
    run_control: Mapping[str, Any],
    last_interrupted_attempt_gen: int,
    dispatch_blocked: bool,
    block_reason: str | None,
    pre_applied_budget_ops: set[tuple[int, str]] | None = None,
) -> tuple[bool, str | None, bool, bool, tuple[ControlOpEffect, ...]]:
    """Replay run_control.json operations with op_id dedup and unified predicates."""
    rc_interrupted = bool(run_control.get("interrupted", False))
    rc_draining = bool(run_control.get("draining", False))
    rc_interrupted_gen = int(run_control.get("interrupted_at_generation") or 0)
    latest_interruption_gen = max(rc_interrupted_gen, last_interrupted_attempt_gen)
    pre_applied_set = pre_applied_budget_ops or set()

    interrupted = rc_interrupted
    draining = rc_draining
    applied_effects: list[ControlOpEffect] = []

    for op_idx, op in enumerate(ops_list):
        kind = op.get("kind")
        if kind not in ("budget_added", "blocked_retried", "interrupted_resumed"):
            continue
        op_id = str(op.get("op_id") or "")
        op_gen = int(op.get("run_generation") or 0)
        reserved_snapshot = op.get("job_reserved_at_op") or {}
        raw_jids = tuple(str(jid) for jid in (op.get("job_ids") or ()))
        eligible_jids = tuple(
            jid
            for jid in raw_jids
            if jid in jobs_by_id
            and (jid not in reserved_snapshot or jobs_by_id[jid].reserved_attempts == int(reserved_snapshot[jid]))
        )
        applied_effects.append(
            ControlOpEffect(
                op_id=op_id,
                kind=kind,
                job_ids=raw_jids,
                add_attempts=int(op.get("add_attempts", 0)) if kind == "budget_added" else 0,
                reason=str(op.get("reason") or ""),
                applied_at_utc=op.get("applied_at_utc"),
            )
        )

        if kind == "budget_added":
            _apply_budget_added_op(
                jobs_by_id,
                config,
                op_idx=op_idx,
                op_id=op_id,
                add_n=int(op.get("add_attempts", 0)),
                raw_jids=raw_jids,
                eligible_set=set(eligible_jids),
                pre_applied_set=pre_applied_set,
            )
        elif kind == "blocked_retried":
            _apply_blocked_retried_op(jobs_by_id, config, op_id=op_id, eligible_jids=eligible_jids)
        elif kind == "interrupted_resumed":
            clears_run_interrupt = op_gen > latest_interruption_gen and op_gen > 0
            if not eligible_jids and not clears_run_interrupt:
                continue
            if clears_run_interrupt:
                interrupted = False
                draining = False
            target_ids = tuple(jobs_by_id.keys()) if op.get("job_ids") is None else eligible_jids
            _apply_interrupted_resumed_op(jobs_by_id, config, op_id=op_id, target_ids=target_ids)

    if not dispatch_blocked:
        for job in jobs_by_id.values():
            if job.state == "BLOCKED" and job.block_scope in ("run", "provider") and not job.unblock_authorized:
                dispatch_blocked = True
                block_reason = f"{job.block_scope}_blocked:{job.block_reason}"
                break

    return dispatch_blocked, block_reason, draining, interrupted, tuple(applied_effects)


def _compute_run_counts(jobs: Sequence[JobSnapshot], config: WorklistConfig) -> RunCountsSnapshot:
    valid_jobs = 0
    success_jobs = 0
    task_failure_jobs = 0
    terminal_invalid_jobs = 0
    blocked_jobs = 0
    interrupted_jobs = 0
    needs_review_jobs = 0
    pending_jobs = 0
    retry_wait_jobs = 0
    running_jobs = 0
    invalid_attempts = 0
    archive_pending = 0

    for job in jobs:
        if job.state == "COMPLETED_VALID":
            valid_jobs += 1
            sel = job.selected_attempt
            if sel and sel.decision and sel.decision.classification == "success":
                success_jobs += 1
            else:
                task_failure_jobs += 1
        elif job.state == "EXHAUSTED_INVALID":
            terminal_invalid_jobs += 1
        elif job.state == "BLOCKED":
            blocked_jobs += 1
        elif job.state == "INTERRUPTED":
            interrupted_jobs += 1
        elif job.state == "NEEDS_REVIEW":
            needs_review_jobs += 1
        elif job.state == "PENDING":
            pending_jobs += 1
        elif job.state == "RETRY_WAIT":
            retry_wait_jobs += 1
        elif job.state == "RUNNING":
            running_jobs += 1

        for att in job.attempts:
            if att.decision and att.decision.classification == "invalid":
                invalid_attempts += 1
            if att.has_archive_pending(config.required_archive_outputs):
                archive_pending += 1

    return RunCountsSnapshot(
        planned_jobs=len(jobs),
        pending_jobs=pending_jobs,
        running_jobs=running_jobs,
        retry_wait_jobs=retry_wait_jobs,
        completed_valid_jobs=valid_jobs,
        valid_jobs=valid_jobs,
        success_jobs=success_jobs,
        task_failure_jobs=task_failure_jobs,
        exhausted_invalid_jobs=terminal_invalid_jobs,
        terminal_invalid_jobs=terminal_invalid_jobs,
        blocked_jobs=blocked_jobs,
        interrupted_jobs=interrupted_jobs,
        needs_review_jobs=needs_review_jobs,
        archive_pending=archive_pending,
        invalid_attempts=invalid_attempts,
    )


def _build_effective_slots(
    manifest: Mapping[str, Any],
    config: WorklistConfig,
    ops_list: Sequence[Mapping[str, Any]],
) -> list[_MutableSlot]:
    """Build effective slot table by replaying `topology_updated` ops over `manifest['slots']`."""
    raw_slots = manifest.get("slots") or []
    if raw_slots:
        slots_mut = [
            _MutableSlot(slot_id=str(s["slot_id"]), slot_index=int(s["slot_index"]), gpu=int(s["gpu"]))
            for s in raw_slots
        ]
    else:
        slots_mut = [
            _MutableSlot(slot_id=f"slot_{i:02d}", slot_index=i, gpu=0)
            for i in range(max(1, config.concurrency))
        ]
    raw_runtime = manifest.get("runtime")
    runtime_cfg: Mapping[str, Any] = raw_runtime if isinstance(raw_runtime, Mapping) else {}
    cur_gpus = [int(g) for g in (runtime_cfg.get("gpus") or [s.gpu for s in slots_mut] or [0])]
    cur_conc = len(slots_mut)

    for op in ops_list:
        if op.get("kind") != "topology_updated":
            continue
        raw_extra = op.get("extra")
        topo = raw_extra if isinstance(raw_extra, Mapping) else op
        raw_gpus = topo.get("gpus")
        if isinstance(raw_gpus, (list, tuple)) and raw_gpus:
            try:
                cur_gpus = [int(g) for g in raw_gpus]
            except (TypeError, ValueError):
                pass
        raw_conc = topo.get("concurrency")
        if raw_conc is not None and not isinstance(raw_conc, bool):
            try:
                parsed_conc = int(raw_conc)
                if parsed_conc >= 1:
                    cur_conc = parsed_conc
            except (TypeError, ValueError):
                pass
        slots_mut = [
            _MutableSlot(
                slot_id=f"slot_{idx:02d}",
                slot_index=idx,
                gpu=int(cur_gpus[idx % len(cur_gpus)]),
            )
            for idx in range(cur_conc)
        ]
    return slots_mut


def project_dynamic_run(
    run_dir: Path | str,
    *,
    manifest: Mapping[str, Any] | None = None,
    liveness: LivenessMode = "none",
    liveness_probe: LivenessProbe | None = None,
    trust_consistent_views: bool = True,
    require_outcome_contract_v2: bool = True,
    now_wall_utc: float | None = None,
    random_source: random.Random | Callable[[], float] | None = None,
) -> RunSnapshot:
    """Project authoritative read-only state of a dynamic_worklist v2 run.

    NEVER mutates any file on disk.
    """
    rdir = Path(run_dir).resolve()
    man = dict(manifest) if manifest is not None else read_json_strict(rdir / "manifest.json")
    run_control = read_json_optional(rdir / "run_control.json")
    config = worklist_config_from_manifest(man)
    probe: LivenessProbe | None = (
        liveness_probe if liveness_probe is not None else (SystemLivenessProbe() if liveness != "none" else None)
    )
    coord_alive = _is_coordinator_alive(rdir, man, liveness=liveness, probe=probe)

    if trust_consistent_views and liveness != "strict_host_and_docker":
        views = try_load_consistent_views(rdir, man, run_control=run_control, coordinator_alive=coord_alive)
        if views is not None:
            ws_view, li_view = views
            return _snapshot_from_consistent_views(
                rdir,
                man,
                config,
                ws_view,
                li_view,
                coordinator_alive=coord_alive,
            )

    raw_man_host = man.get("host_identity")
    man_host: Mapping[str, Any] = raw_man_host if isinstance(raw_man_host, Mapping) else {}
    host_matches = bool(
        probe is not None
        and (not man_host.get("machine_id") or str(man_host["machine_id"]) == probe.current_host_id())
    )
    cur_boot = probe.current_boot_id() if (probe is not None and host_matches) else None
    boot_id_changed = bool(man_host.get("boot_id") and cur_boot and str(man_host["boot_id"]) != cur_boot)

    warnings: list[str] = []
    raw_by_job, all_orphans, max_commit_seq = _scan_raw_attempts(
        rdir,
        man,
        liveness=liveness,
        probe=probe,
        host_matches=host_matches,
        warnings=warnings,
    )

    if random_source is None:
        rand_fn: Callable[[], float] = random.Random().random
    elif isinstance(random_source, random.Random):
        rand_fn = random_source.random
    else:
        rand_fn = random_source

    now_w = float(time.time() if now_wall_utc is None else now_wall_utc)
    integration = str((man.get("benchmark") or {}).get("integration") or "") or None
    ops_list: list[dict[str, Any]] = list(run_control.get("operations") or [])
    extra_by_job, applied_budget_by_job, pre_applied_budget_ops = _compute_budget_ops_map(ops_list, raw_by_job)

    slots_mut = _build_effective_slots(man, config, ops_list)
    slots_by_id = {s.slot_id: s for s in slots_mut}

    next_commit_seq = max_commit_seq + 1
    ordered_outcomes: list[_TimelineEntry] = []
    jobs_mut: list[_MutableJob] = []
    run_id = str(man.get("run_id") or "")

    for idx, jm in enumerate(man.get("jobs") or []):
        jid = str(jm["id"])
        job = _MutableJob(
            job_id=jid,
            manifest_index=int(jm.get("manifest_index", idx)),
            unit_key=str(jm.get("unit_key") or jm.get("task") or jid),
            raw_task_id=str(jm.get("raw_task_id") or jm.get("task") or jid),
            suite=str(jm.get("suite") or "default"),
            seed=int(jm.get("seed", 0)),
            repeat=int(jm.get("repeat", 0)),
            max_steps=jm.get("max_steps"),
            allow_automatic_retry=jm.get("allow_automatic_retry"),
            extra_attempts=extra_by_job.get(jid, 0),
            applied_op_ids=set(applied_budget_by_job.get(jid, set())),
        )
        next_commit_seq = _project_job_attempts(
            run_id=run_id,
            job=job,
            job_meta=jm,
            raw_entries=raw_by_job.get(jid, []),
            slots_by_id=slots_by_id,
            config=config,
            integration=integration,
            require_outcome_contract_v2=require_outcome_contract_v2,
            liveness=liveness,
            probe=probe,
            host_matches=host_matches,
            coordinator_alive=coord_alive,
            next_commit_seq=next_commit_seq,
            now_w=now_w,
            rand_fn=rand_fn,
            ordered_outcomes=ordered_outcomes,
            warnings=warnings,
        )
        jobs_mut.append(job)

    for slot in slots_mut:
        slot.archive_backpressure = any(
            any(a.archive_states.get(out) == "failed" for out in config.required_archive_outputs)
            and not a.scratch_cleaned
            for j in jobs_mut
            for a in j.attempts
            if a.slot_id == slot.slot_id
        )

    consecutive_invalid, dispatch_blocked, block_reason, last_int_gen = _replay_outcome_timeline(
        ordered_outcomes,
        ops_list,
        slots_by_id,
        config,
        run_control,
    )

    jobs_by_id_mut = {j.job_id: j for j in jobs_mut}
    dispatch_blocked, block_reason, draining, interrupted, applied_ops = _replay_control_ops(
        jobs_by_id_mut,
        config,
        ops_list,
        run_control=run_control,
        last_interrupted_attempt_gen=last_int_gen,
        dispatch_blocked=dispatch_blocked,
        block_reason=block_reason,
        pre_applied_budget_ops=pre_applied_budget_ops,
    )

    frozen_jobs = tuple(j.freeze(config) for j in jobs_mut)
    frozen_slots = tuple(s.freeze() for s in slots_mut)
    counts = _compute_run_counts(frozen_jobs, config)
    scratch_backpressure = bool(run_control.get("scratch_backpressure", False))
    rstate = derive_run_state(
        jobs=frozen_jobs,
        slots=frozen_slots,
        dispatch_blocked=dispatch_blocked,
        draining=draining,
        interrupted=interrupted,
        scratch_backpressure=scratch_backpressure,
        required_archive_outputs=config.required_archive_outputs,
        archive_pending_count=counts.archive_pending,
    )

    return RunSnapshot(
        run_id=run_id,
        run_dir=rdir,
        run_generation=int(run_control.get("run_generation", 0)),
        revision=None,
        source="projected_from_ledger",
        run_state=rstate,
        worklist_config=config,
        jobs=frozen_jobs,
        jobs_by_id={j.job_id: j for j in frozen_jobs},
        slots=frozen_slots,
        counts=counts,
        next_commit_seq=next_commit_seq,
        consecutive_invalid=consecutive_invalid,
        dispatch_blocked=dispatch_blocked,
        block_reason=block_reason,
        draining=draining,
        interrupted=interrupted,
        scratch_backpressure=scratch_backpressure,
        coordinator_alive=coord_alive,
        orphans=tuple(all_orphans),
        applied_ops=applied_ops,
        warnings=tuple(warnings),
        boot_id_changed=boot_id_changed,
    )


__all__ = [
    "CLEARABLE_RUN_BLOCK_PREFIXES",
    "AttemptFact",
    "ControlOpEffect",
    "JobSnapshot",
    "LivenessMode",
    "LivenessProbe",
    "OrphanSignal",
    "RunCountsSnapshot",
    "RunSnapshot",
    "SlotSnapshot",
    "SystemLivenessProbe",
    "can_requeue_interrupted_attempt",
    "can_requeue_interrupted_job",
    "can_requeue_on_budget_added",
    "can_unblock_on_blocked_retried",
    "check_attempt_orphans",
    "derive_run_state",
    "extract_attempt_observation",
    "is_clearable_run_block",
    "project_dynamic_run",
    "try_load_consistent_views",
    "worklist_config_from_manifest",
]
