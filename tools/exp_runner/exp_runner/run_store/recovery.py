"""Staged crash recovery for dynamic_worklist runs backed by the single authoritative projector."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..archive import FinishedAttempt
from ..utils import read_json_strict
from ..worklist import (
    AttemptRecord,
    JobRecord,
    RecoveredState,
    SlotRecord,
    WorklistConfig,
    compute_remaining_backoff_on_recovery,
)
from .errors import ActiveOrphanProcessError, HostMismatchError, write_json_durable
from .ownership import HostIdentity, RunOwner
from .projector import (
    LivenessProbe,
    RunSnapshot,
    SystemLivenessProbe,
    check_attempt_orphans,
    extract_attempt_observation,
    project_dynamic_run,
)

if TYPE_CHECKING:
    from .store import AttemptStore


@dataclass
class RecoveryReport:
    """Result of `AttemptStore.recover()`: scheduler state + archive/cleanup compensation work."""

    state: RecoveredState
    config: WorklistConfig
    manifest: dict[str, Any]
    run_control: dict[str, Any]
    pending_archives: list[FinishedAttempt] = field(default_factory=list)
    scratch_cleanups: list[FinishedAttempt] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    boot_id_changed: bool = False


_extract_observation_for_recovery = extract_attempt_observation


def _check_attempt_orphans(
    jid: str,
    aid: str,
    status_data: dict[str, Any],
    host: HostIdentity,
    *,
    probe: LivenessProbe | None = None,
) -> list[dict[str, Any]]:
    """Thin dict-adapter wrapper over `projector.check_attempt_orphans`."""
    resolved_probe = probe if probe is not None else SystemLivenessProbe(host_identity=host)
    signals = check_attempt_orphans(
        jid,
        aid,
        status_data,
        liveness="strict_host_and_docker",
        probe=resolved_probe,
    )
    return [sig.to_dict() for sig in signals]


def _snapshot_to_recovered_state(
    snapshot: RunSnapshot,
    *,
    owner: RunOwner,
    now_m: float,
    now_w: float,
) -> tuple[RecoveredState, list[FinishedAttempt], list[FinishedAttempt]]:
    """Persist synthesized outcomes/reconciled statuses and convert RunSnapshot into mutable RecoveredState."""
    config = snapshot.worklist_config
    jobs_list: list[JobRecord] = []
    pending_archives: list[FinishedAttempt] = []
    scratch_cleanups: list[FinishedAttempt] = []

    for jsnap in snapshot.jobs:
        job = JobRecord(
            job_id=jsnap.job_id,
            manifest_index=jsnap.manifest_index,
            unit_key=jsnap.unit_key,
            raw_task_id=jsnap.raw_task_id,
            suite=jsnap.suite,
            seed=jsnap.seed,
            repeat=jsnap.repeat,
            max_steps=jsnap.max_steps,
            allow_automatic_retry=jsnap.allow_automatic_retry,
            state=jsnap.state,
            selected_attempt_id=jsnap.selected_attempt_id,
            active_attempt_id=jsnap.active_attempt_id,
            reserved_attempts=jsnap.reserved_attempts,
            extra_attempts=jsnap.extra_attempts,
            applied_op_ids=set(jsnap.applied_op_ids),
            unblock_authorized=jsnap.unblock_authorized,
            retry_count=jsnap.retry_count,
            retry_until_utc=jsnap.retry_until_utc,
            last_backoff_s=jsnap.last_backoff_s,
            block_reason=jsnap.block_reason,
            block_scope=jsnap.block_scope,
            review_reason=jsnap.review_reason,
        )

        if job.state == "RETRY_WAIT":
            rem = compute_remaining_backoff_on_recovery(
                sampled_backoff_s=jsnap.last_backoff_s,
                retry_until_utc=jsnap.retry_until_utc,
                now_wall_utc=now_w,
            )
            job.retry_deadline_mono = now_m + rem

        for att in jsnap.attempts:
            adir = att.attempt_dir or (snapshot.run_dir / "episodes" / jsnap.job_id / att.attempt_id)
            if att.synthesized_outcome_doc is not None:
                outcome_doc = dict(att.synthesized_outcome_doc)
                outcome_doc["recovered_by_generation"] = owner.run_generation
                write_json_durable(adir / "outcome.json", outcome_doc)
            if att.reconciled_status_doc is not None:
                write_json_durable(adir / "status.json", dict(att.reconciled_status_doc))

            job.attempts[att.attempt_id] = AttemptRecord(
                attempt_id=att.attempt_id,
                attempt_number=att.attempt_number,
                slot_id=att.slot_id,
                run_generation=att.run_generation,
                state=att.state,
                decision=att.decision,
                commit_seq=att.commit_seq,
                sampled_backoff_s=att.sampled_backoff_s,
                retry_until_utc=att.retry_until_utc,
                cleanup_confirmed=att.cleanup_confirmed,
                has_execution_activity=att.has_execution_activity,
                archive_states=dict(att.archive_states),
                scratch_cleaned=att.scratch_cleaned,
            )

            fin_attempt = FinishedAttempt(
                run_id=owner.run_id,
                job_id=jsnap.job_id,
                attempt_id=att.attempt_id,
                slot_id=att.slot_id,
                attempt_dir=adir,
                scratch_dir=att.scratch_dir,
                expected_result_sha256=att.decision.source_result_sha256 if att.decision else None,
            )
            all_req_committed = all(att.archive_states.get(o) == "committed" for o in config.required_archive_outputs)
            if any(
                att.archive_states.get(o, "pending") in ("pending", "copying", "failed")
                for o in config.required_archive_outputs
            ):
                pending_archives.append(fin_attempt)
            elif all_req_committed and att.scratch_dir is not None and att.scratch_dir.exists():
                scratch_cleanups.append(fin_attempt)

        jobs_list.append(job)

    slots_list = [
        SlotRecord(
            slot_id=s.slot_id,
            slot_index=s.slot_index,
            gpu=s.gpu,
            healthy=s.healthy,
            isolated_reason=s.isolated_reason,
            consecutive_failures=s.consecutive_failures,
            active_job_id=s.active_job_id,
            active_attempt_id=s.active_attempt_id,
            archiving_job_id=s.archiving_job_id,
            archiving_attempt_id=s.archiving_attempt_id,
            archive_backpressure=s.archive_backpressure,
        )
        for s in snapshot.slots
    ]

    recovered_state = RecoveredState(
        run_id=owner.run_id,
        run_generation=owner.run_generation,
        jobs=jobs_list,
        slots=slots_list,
        next_commit_seq=snapshot.next_commit_seq,
        consecutive_invalid=snapshot.consecutive_invalid,
        dispatch_blocked=snapshot.dispatch_blocked,
        block_reason=snapshot.block_reason,
        draining=snapshot.draining,
        interrupted=snapshot.interrupted,
    )
    return recovered_state, pending_archives, scratch_cleanups


def recover_run_store(
    store: AttemptStore,
    owner: RunOwner,
    *,
    now_mono: float | None = None,
    now_wall_utc: float | None = None,
    verify_frozen_assets: bool = True,
    allow_live_processes: bool = False,
    host_identity: HostIdentity | None = None,
    liveness_probe: LivenessProbe | None = None,
    random_source: random.Random | Callable[[], float] | None = None,
) -> RecoveryReport:
    """Reconstruct authoritative scheduler state and pending compensations from disk facts (§5.3)."""
    owner.assert_held()
    manifest = store._load_manifest_and_verify(verify_frozen_assets=verify_frozen_assets)
    host = host_identity or owner.host_identity
    ok, mismatch_err = host.check_matches(manifest.get("host_identity") or {})
    if not ok:
        raise HostMismatchError(mismatch_err or "Host identity mismatch")

    run_control = read_json_strict(store.run_control_path) if store.run_control_path.is_file() else {}
    now_m = float(time.monotonic() if now_mono is None else now_mono)
    now_w = float(time.time() if now_wall_utc is None else now_wall_utc)
    probe = liveness_probe if liveness_probe is not None else SystemLivenessProbe(host_identity=host)

    snapshot = project_dynamic_run(
        store.run_dir,
        manifest=manifest,
        liveness="strict_host_and_docker",
        liveness_probe=probe,
        trust_consistent_views=False,
        require_outcome_contract_v2=store.require_outcome_contract_v2,
        now_wall_utc=now_w,
        random_source=random_source,
    )

    if snapshot.orphans and not allow_live_processes:
        raise ActiveOrphanProcessError([o.to_dict() for o in snapshot.orphans])

    recovered_state, pending_archives, scratch_cleanups = _snapshot_to_recovered_state(
        snapshot,
        owner=owner,
        now_m=now_m,
        now_w=now_w,
    )

    rc_blocked = bool(run_control.get("dispatch_blocked", False))
    if recovered_state.dispatch_blocked != rc_blocked:
        store.update_run_control(
            owner,
            dispatch_blocked=recovered_state.dispatch_blocked,
            block_reason=recovered_state.block_reason,
            block_at_commit_seq=max(0, recovered_state.next_commit_seq - 1)
            if recovered_state.dispatch_blocked
            else None,
        )

    return RecoveryReport(
        state=recovered_state,
        config=snapshot.worklist_config,
        manifest=manifest,
        run_control=run_control,
        pending_archives=pending_archives,
        scratch_cleanups=scratch_cleanups,
        warnings=list(snapshot.warnings),
        boot_id_changed=snapshot.boot_id_changed,
    )
