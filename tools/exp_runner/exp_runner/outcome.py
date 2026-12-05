"""Versioned outcome normalization and retry permission policy (Milestone 2a §4.1).

Separates:
1. Result identity, schema, and field consistency verification.
2. Terminal valid evaluation outcomes (`success` / `task_failure`), which are never replayed.
3. Retry permission (`allow` / `deny` / `unknown`) governed by integration replay permission,
   structured `result.json` fields, and verified pre-start failure evidence.
4. Legacy result classification (`legacy_classify_result`) preserved for historical runs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

OUTCOME_POLICY_VERSION = "m2a.outcome.v1"

Classification = Literal["success", "task_failure", "invalid", "interrupted", "needs_review"]
RetryPermission = Literal["allow", "deny", "unknown"]
FailureScope = Literal["job", "slot", "provider", "run"]

AUTH_FAILURE_CATEGORIES = frozenset(
    {
        "auth_error",
        "authentication_error",
        "permission_error",
        "invalid_api_key",
        "unauthorized",
        "forbidden",
        "quota_exceeded",
        "provider_auth_or_config",
    }
)

CONFIG_FAILURE_CATEGORIES = frozenset(
    {
        "config_error",
        "invalid_config",
        "validation_error",
        "task_config_error",
        "harness_config_error",
    }
)

# Structured failure categories in result.json that are eligible for automatic retry
# when allow_automatic_retry=True and result.retryable=True.
# Note: `execution_uncertain` is intentionally excluded per §1.2 Invariant 7 & §4.1 rule 5
# ("执行是否完成无法确认时，进入 NEEDS_REVIEW，不静默重放").
TRUSTED_RETRYABLE_RESULT_CATEGORIES = frozenset(
    {
        "provider_transport",
        "rate_limit",
        "provider_rate_limit",
        "provider_timeout",
        "env_transient",
        "service_transient",
        "connection_error",
    }
)

# Categories that conflict with accepted=True under the unified contract
CONFLICTING_ACCEPTED_CATEGORIES = (
    AUTH_FAILURE_CATEGORIES
    | CONFIG_FAILURE_CATEGORIES
    | TRUSTED_RETRYABLE_RESULT_CATEGORIES
    | frozenset(
        {
            "agent_error",
            "user_interrupted",
            "interrupted",
            "cancelled",
            "execution_uncertain",
            "provider_error",
            "provider_client_error",
            "session_finalize_failed",
            "session_start_failed",
            "deployment_failed",
            "environment_error",
            "environment_failed",
            "robolab_result_unavailable",
        }
    )
)

PRE_START_RETRYABLE_CODES = frozenset(
    {
        "port_bind_failed",
        "service_port_unavailable",
        "pre_start_port_conflict",
        "service_identity_mismatch",
        "pre_start_identity_mismatch",
    }
)


def legacy_classify_result(record: dict[str, Any]) -> str:
    """Historical worker.py classification retained for legacy_static runs and historical readers."""
    if (
        record.get("accepted") is True
        and type(record.get("task_success")) is bool
        and not record.get("error")
        and record.get("failure_category") not in ("provider_transport", "agent_error")
    ):
        return "success" if record["task_success"] else "task_failure"
    return "invalid"


@dataclass(frozen=True)
class ResultFileEntry:
    """One candidate result.json file discovered in scratch or archive."""

    path: str
    record: dict[str, Any] | None = None
    sha256: str | None = None
    parse_error: str | None = None

    @classmethod
    def from_path(cls, path: Path) -> ResultFileEntry:
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            return cls(path=str(path), parse_error=f"{type(exc).__name__}: {exc}")
        digest = hashlib.sha256(raw_bytes).hexdigest()
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            return cls(path=str(path), sha256=digest, parse_error=f"Invalid JSON: {exc}")
        if not isinstance(parsed, dict):
            return cls(path=str(path), sha256=digest, parse_error="Expected JSON object in result.json")
        return cls(path=str(path), record=parsed, sha256=digest)

    @classmethod
    def from_dict(cls, record: dict[str, Any], *, path: str = "<memory>/result.json") -> ResultFileEntry:
        canonical = json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return cls(
            path=path,
            record=dict(record),
            sha256=hashlib.sha256(canonical).hexdigest(),
        )


@dataclass(frozen=True)
class RawAttemptObservation:
    """Structured execution facts collected from an attempt before outcome normalization."""

    expected_task: str | None = None
    expected_unit_key: str | None = None
    expected_seed: int | None = None
    expected_integration: str | None = None
    allow_automatic_retry: bool | None = None
    executor_verified: bool = False
    exit_code: int | None = None
    cancelled: bool = False
    timed_out: bool = False
    spawn_succeeded: bool = True
    pid_registered: bool = True
    confirmed_not_started: bool = False
    has_execution_activity: bool = False
    has_native_outcome: bool = False
    require_outcome_contract_v2: bool = True
    result_files: tuple[ResultFileEntry, ...] = ()
    supervisor_record: dict[str, Any] | None = None
    deployment_record: dict[str, Any] | None = None
    episode_outcome_record: dict[str, Any] | None = None
    pre_start_error: str | None = None
    pre_start_failure_code: str | None = None
    corrupt_metadata_error: str | None = None


@dataclass(frozen=True)
class OutcomeDecision:
    """Immutable normalized outcome decision persisted in outcome.json."""

    classification: Classification
    retry_permission: RetryPermission
    failure_code: str | None = None
    failure_scope: FailureScope | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    policy_version: str = OUTCOME_POLICY_VERSION
    source_result_sha256: str | None = None
    native_result: dict[str, Any] | None = None

    @property
    def is_valid(self) -> bool:
        return self.classification in ("success", "task_failure")

    @property
    def is_invalid(self) -> bool:
        return self.classification == "invalid"

    @property
    def is_needs_review(self) -> bool:
        return self.classification == "needs_review"

    @property
    def is_interrupted(self) -> bool:
        return self.classification == "interrupted"

    @property
    def allows_automatic_retry(self) -> bool:
        return self.classification == "invalid" and self.retry_permission == "allow"

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "classification": self.classification,
            "retry_permission": self.retry_permission,
            "failure_code": self.failure_code,
            "failure_scope": self.failure_scope,
            "source_result_sha256": self.source_result_sha256,
            "evidence": dict(self.evidence),
            "native_result": self.native_result,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OutcomeDecision:
        return cls(
            policy_version=str(data.get("policy_version") or OUTCOME_POLICY_VERSION),
            classification=data["classification"],
            retry_permission=data.get("retry_permission", "deny"),
            failure_code=data.get("failure_code"),
            failure_scope=data.get("failure_scope"),
            source_result_sha256=data.get("source_result_sha256"),
            evidence=dict(data.get("evidence") or {}),
            native_result=data.get("native_result"),
        )


def _check_result_identity(record: dict[str, Any], obs: RawAttemptObservation) -> str | None:
    """Verify task, seed, and integration identity in result.json against expected job parameters."""
    raw_cfg = record.get("config")
    cfg_block: dict[str, Any] = raw_cfg if isinstance(raw_cfg, dict) else {}
    require_fields = record.get("accepted") is True

    # 1. Task identity check
    if obs.expected_task is not None or obs.expected_unit_key is not None:
        allowed_tasks = {str(x) for x in (obs.expected_task, obs.expected_unit_key) if x is not None}
        task_candidates = [
            record.get("task_id"),
            record.get("task"),
            cfg_block.get("task"),
        ]
        present_tasks = [str(t) for t in task_candidates if t is not None]
        if not present_tasks:
            if require_fields:
                return f"missing task identity in accepted result; expected one of {sorted(allowed_tasks)!r}"
        else:
            for t_val in present_tasks:
                if t_val not in allowed_tasks:
                    return f"task mismatch: result={t_val!r}, expected={sorted(allowed_tasks)!r}"

    # 2. Seed identity check
    if obs.expected_seed is not None:
        seed_candidates = [record.get("seed"), cfg_block.get("seed")]
        present_seeds = [s for s in seed_candidates if s is not None]
        if not present_seeds:
            if require_fields:
                return f"missing seed identity in accepted result; expected {obs.expected_seed!r}"
        else:
            for s_val in present_seeds:
                try:
                    if isinstance(s_val, bool) or int(s_val) != int(obs.expected_seed):
                        return f"seed mismatch: result={s_val!r}, expected={obs.expected_seed!r}"
                except (TypeError, ValueError):
                    return f"invalid seed in result: {s_val!r}"

    # 3. Integration identity check
    if obs.expected_integration is not None:
        int_candidates = [record.get("integration"), cfg_block.get("integration")]
        present_ints = [str(i) for i in int_candidates if i is not None]
        if not present_ints:
            if require_fields:
                return f"missing integration identity in accepted result; expected {obs.expected_integration!r}"
        else:
            for i_val in present_ints:
                if i_val != str(obs.expected_integration):
                    return f"integration mismatch: result={i_val!r}, expected={obs.expected_integration!r}"

    return None


def _classify_pre_start_error_code(
    *,
    explicit_code: str | None,
    supervisor_record: dict[str, Any] | None,
    deployment_record: dict[str, Any] | None,
    pre_start_error: str | None,
    spawn_succeeded: bool = True,
) -> tuple[str | None, bool]:
    """Identify whether a pre-start failure is a confirmed pre-start fault.

    Returns (failure_code, is_confirmed_pre_start).
    Note: `dep_state in ('preparing', 'starting')` alone without `sup_state == 'deployment_failed'`
    or `dep_state == 'failed'` indicates an unclosed mid-startup crash and is NOT treated as a
    confirmed pre-start failure unless `confirmed_not_started` or `not spawn_succeeded` holds.
    """
    sup = supervisor_record or {}
    dep = deployment_record or {}
    sup_state = sup.get("state")
    dep_state = dep.get("state")
    is_confirmed_pre_start = bool(
        not spawn_succeeded
        or sup_state == "deployment_failed"
        or dep_state == "failed"
        or explicit_code
    )

    if explicit_code:
        if explicit_code in ("port_bind_failed", "service_port_unavailable", "pre_start_port_conflict"):
            return "pre_start_port_conflict", True
        if explicit_code in ("service_identity_mismatch", "pre_start_identity_mismatch"):
            return "pre_start_identity_mismatch", True
        return explicit_code, True

    combined_err = " | ".join(
        str(x)
        for x in (
            dep.get("error"),
            sup.get("error"),
            pre_start_error,
        )
        if x
    )
    if is_confirmed_pre_start:
        if "Service port is unavailable" in combined_err:
            return "pre_start_port_conflict", True
        if "Service identity mismatch" in combined_err:
            return "pre_start_identity_mismatch", True
        return "deployment_failed", True
    return None, False


def _retry_permission_for_integration(allow_automatic_retry: bool | None) -> RetryPermission:
    if allow_automatic_retry is True:
        return "allow"
    if allow_automatic_retry is False:
        return "deny"
    return "unknown"


def _decision_for_retry_gate(
    allow_automatic_retry: bool | None,
    *,
    allow_code: str,
    scope: FailureScope,
    evidence: dict[str, Any],
    source_result_sha256: str | None = None,
    native_result: dict[str, Any] | None = None,
) -> OutcomeDecision:
    if allow_automatic_retry is True:
        return OutcomeDecision(
            classification="invalid",
            retry_permission="allow",
            failure_code=allow_code,
            failure_scope=scope,
            source_result_sha256=source_result_sha256,
            native_result=native_result,
            evidence=evidence,
        )
    if allow_automatic_retry is False:
        return OutcomeDecision(
            classification="invalid",
            retry_permission="deny",
            failure_code="integration_retry_forbidden",
            failure_scope=scope,
            source_result_sha256=source_result_sha256,
            native_result=native_result,
            evidence=evidence,
        )
    return OutcomeDecision(
        classification="invalid",
        retry_permission="unknown",
        failure_code="integration_permission_unknown",
        failure_scope=scope,
        source_result_sha256=source_result_sha256,
        native_result=native_result,
        evidence=evidence,
    )


def _needs_review_decision(
    failure_code: str,
    evidence: dict[str, Any],
    *,
    source_result_sha256: str | None = None,
    native_result: dict[str, Any] | None = None,
) -> OutcomeDecision:
    return OutcomeDecision(
        classification="needs_review",
        retry_permission="deny",
        failure_code=failure_code,
        failure_scope="job",
        source_result_sha256=source_result_sha256,
        native_result=native_result,
        evidence=evidence,
    )


def _evaluate_accepted_result(
    entry: ResultFileEntry,
    record: dict[str, Any],
    result_evidence: dict[str, Any],
) -> OutcomeDecision:
    task_success = record.get("task_success")
    failure_category = record.get("failure_category")
    if type(task_success) is not bool:
        return _needs_review_decision(
            "accepted_missing_task_success",
            result_evidence,
            source_result_sha256=entry.sha256,
            native_result=record,
        )
    if failure_category in CONFLICTING_ACCEPTED_CATEGORIES:
        code = (
            "accepted_agent_error_conflict"
            if failure_category == "agent_error"
            else f"accepted_{failure_category}_conflict"
        )
        return _needs_review_decision(
            code,
            result_evidence,
            source_result_sha256=entry.sha256,
            native_result=record,
        )
    if task_success is True and failure_category is not None:
        return _needs_review_decision(
            "conflicting_success_and_failure_category",
            result_evidence,
            source_result_sha256=entry.sha256,
            native_result=record,
        )
    # Valid terminal evaluation result (success or task_failure, including agent_stopped_early / max_turns).
    # Cancellation signals or non-fatal error strings do not erase a valid accepted result.
    return OutcomeDecision(
        classification="success" if task_success else "task_failure",
        retry_permission="deny",
        failure_code=None,
        failure_scope=None,
        source_result_sha256=entry.sha256,
        native_result=record,
        evidence=result_evidence,
    )


def _evaluate_unaccepted_result(
    obs: RawAttemptObservation,
    entry: ResultFileEntry,
    record: dict[str, Any],
    result_evidence: dict[str, Any],
) -> OutcomeDecision:
    task_success = record.get("task_success")
    retryable = record.get("retryable", False)
    failure_category = record.get("failure_category")
    contract_version = record.get("outcome_contract_version")

    if task_success is True:
        return _needs_review_decision(
            "conflicting_unaccepted_task_success",
            result_evidence,
            source_result_sha256=entry.sha256,
            native_result=record,
        )

    # User interruption emitted cleanly by the unified Harness contract
    if failure_category in ("user_interrupted", "interrupted"):
        sup_state_res = (obs.supervisor_record or {}).get("state")
        is_timeout_conflict = (
            (obs.timed_out or sup_state_res == "episode_timeout" or obs.exit_code == 124)
            and not obs.cancelled
        )
        if is_timeout_conflict:
            return _needs_review_decision(
                "timeout_interrupted_conflict",
                result_evidence,
                source_result_sha256=entry.sha256,
                native_result=record,
            )
        return OutcomeDecision(
            classification="interrupted",
            retry_permission=_retry_permission_for_integration(obs.allow_automatic_retry),
            failure_code="user_interrupted",
            failure_scope="job",
            source_result_sha256=entry.sha256,
            native_result=record,
            evidence=result_evidence,
        )

    if failure_category in AUTH_FAILURE_CATEGORIES:
        return OutcomeDecision(
            classification="invalid",
            retry_permission="deny",
            failure_code=str(failure_category),
            failure_scope="provider",
            source_result_sha256=entry.sha256,
            native_result=record,
            evidence=result_evidence,
        )

    if failure_category in CONFIG_FAILURE_CATEGORIES:
        scope: FailureScope = "job" if failure_category == "task_config_error" else "run"
        return OutcomeDecision(
            classification="invalid",
            retry_permission="deny",
            failure_code=str(failure_category),
            failure_scope=scope,
            source_result_sha256=entry.sha256,
            native_result=record,
            evidence=result_evidence,
        )

    # Hard constraint: explicit retryable=False in result.json cannot be overridden by exit code or category
    if retryable is False:
        return OutcomeDecision(
            classification="invalid",
            retry_permission="deny",
            failure_code=str(failure_category or "explicit_non_retryable"),
            failure_scope="job",
            source_result_sha256=entry.sha256,
            native_result=record,
            evidence=result_evidence,
        )

    # Hard constraint: integration forbids automatic retry or permission is unknown
    if obs.allow_automatic_retry is not True:
        return _decision_for_retry_gate(
            obs.allow_automatic_retry,
            allow_code=str(failure_category or "unclassified_failure"),
            scope="job",
            evidence=result_evidence,
            source_result_sha256=entry.sha256,
            native_result=record,
        )

    # §4.1: Do not enable automatic retry policy against unadapted Harness producers
    if obs.require_outcome_contract_v2 and (
        isinstance(contract_version, bool) or not isinstance(contract_version, int) or contract_version < 2
    ):
        return OutcomeDecision(
            classification="invalid",
            retry_permission="deny",
            failure_code="unadapted_outcome_contract",
            failure_scope="run",
            source_result_sha256=entry.sha256,
            native_result=record,
            evidence=result_evidence,
        )

    # allow_automatic_retry is True and retryable is True: verify trusted category
    if failure_category in TRUSTED_RETRYABLE_RESULT_CATEGORIES:
        return OutcomeDecision(
            classification="invalid",
            retry_permission="allow",
            failure_code=str(failure_category),
            failure_scope="job",
            source_result_sha256=entry.sha256,
            native_result=record,
            evidence=result_evidence,
        )

    # Broad or unknown failure_category (e.g. agent_error, generic deployment_failed, None)
    return OutcomeDecision(
        classification="invalid",
        retry_permission="deny",
        failure_code=str(failure_category or "unclassified_failure"),
        failure_scope="job",
        source_result_sha256=entry.sha256,
        native_result=record,
        evidence=result_evidence,
    )


def _evaluate_single_result_file(
    obs: RawAttemptObservation,
    entry: ResultFileEntry,
    base_evidence: dict[str, Any],
) -> OutcomeDecision:
    if entry.parse_error is not None or entry.record is None:
        return _needs_review_decision(
            "corrupt_result_json",
            {**base_evidence, "result_path": entry.path, "parse_error": entry.parse_error},
            source_result_sha256=entry.sha256,
        )

    record = entry.record
    identity_err = _check_result_identity(record, obs)
    if identity_err is not None:
        return _needs_review_decision(
            "result_identity_mismatch",
            {**base_evidence, "identity_error": identity_err},
            source_result_sha256=entry.sha256,
            native_result=record,
        )

    accepted = record.get("accepted")
    retryable = record.get("retryable", False)
    failure_category = record.get("failure_category")
    execution_uncertain_flag = bool(
        record.get("execution_uncertain") is True
        or (isinstance(record.get("metadata"), dict) and record["metadata"].get("execution_uncertain") is True)
    )
    result_evidence = {
        **base_evidence,
        "outcome_contract_version": record.get("outcome_contract_version"),
        "accepted": accepted,
        "retryable": retryable,
        "task_success": record.get("task_success"),
        "failure_category": failure_category,
        "execution_uncertain": execution_uncertain_flag,
        "stop_reason": record.get("stop_reason"),
        "error": record.get("error"),
    }

    if type(accepted) is not bool or type(retryable) is not bool:
        return _needs_review_decision(
            "invalid_result_schema",
            result_evidence,
            source_result_sha256=entry.sha256,
            native_result=record,
        )
    if accepted is True and retryable is True:
        return _needs_review_decision(
            "conflicting_accepted_and_retryable",
            result_evidence,
            source_result_sha256=entry.sha256,
            native_result=record,
        )
    # Invariant 7 & §4.1 rule 5: execution_uncertain ALWAYS enters NEEDS_REVIEW before any other branch
    if failure_category == "execution_uncertain" or execution_uncertain_flag:
        return _needs_review_decision(
            "execution_uncertain",
            result_evidence,
            source_result_sha256=entry.sha256,
            native_result=record,
        )
    if accepted is True:
        return _evaluate_accepted_result(entry, record, result_evidence)
    return _evaluate_unaccepted_result(obs, entry, record, result_evidence)


def _evaluate_missing_result_pre_start(
    obs: RawAttemptObservation,
    extra_evidence: dict[str, Any],
) -> OutcomeDecision | None:
    if obs.pre_start_failure_code in AUTH_FAILURE_CATEGORIES:
        return OutcomeDecision(
            classification="invalid",
            retry_permission="deny",
            failure_code=str(obs.pre_start_failure_code),
            failure_scope="provider",
            evidence=extra_evidence,
        )
    if obs.pre_start_failure_code in CONFIG_FAILURE_CATEGORIES:
        scope: FailureScope = "job" if obs.pre_start_failure_code == "task_config_error" else "run"
        return OutcomeDecision(
            classification="invalid",
            retry_permission="deny",
            failure_code=str(obs.pre_start_failure_code),
            failure_scope=scope,
            evidence=extra_evidence,
        )

    pre_code, is_confirmed_pre_start = _classify_pre_start_error_code(
        explicit_code=obs.pre_start_failure_code,
        supervisor_record=obs.supervisor_record,
        deployment_record=obs.deployment_record,
        pre_start_error=obs.pre_start_error,
        spawn_succeeded=obs.spawn_succeeded,
    )

    if obs.exit_code == 75:
        verified_75_codes = PRE_START_RETRYABLE_CODES | TRUSTED_RETRYABLE_RESULT_CATEGORIES
        has_verified_75_evidence = bool(
            obs.executor_verified
            and (obs.pre_start_failure_code in verified_75_codes or pre_code in PRE_START_RETRYABLE_CODES)
        )
        if not has_verified_75_evidence:
            return _needs_review_decision("exit_75_missing_result_unverified", extra_evidence)
        scope_75: FailureScope = (
            "slot"
            if (pre_code in PRE_START_RETRYABLE_CODES or obs.pre_start_failure_code in PRE_START_RETRYABLE_CODES)
            else "job"
        )
        return _decision_for_retry_gate(
            obs.allow_automatic_retry,
            allow_code=str(pre_code or obs.pre_start_failure_code or "exit_75_verified_fallback"),
            scope=scope_75,
            evidence=extra_evidence,
        )

    if is_confirmed_pre_start or obs.confirmed_not_started:
        if pre_code in ("pre_start_port_conflict", "pre_start_identity_mismatch"):
            return _decision_for_retry_gate(
                obs.allow_automatic_retry,
                allow_code=pre_code,
                scope="slot",
                evidence=extra_evidence,
            )
        return OutcomeDecision(
            classification="invalid",
            retry_permission="deny",
            failure_code=str(pre_code or "deployment_failed"),
            failure_scope="job",
            evidence=extra_evidence,
        )
    return None


def _evaluate_missing_result(
    obs: RawAttemptObservation,
    base_evidence: dict[str, Any],
) -> OutcomeDecision:
    sup = obs.supervisor_record or {}
    dep = obs.deployment_record or {}
    sup_state = sup.get("state")
    extra_evidence = {
        **base_evidence,
        "supervisor_state": sup_state,
        "deployment_state": dep.get("state"),
        "pre_start_failure_code": obs.pre_start_failure_code,
        "pre_start_error": obs.pre_start_error or dep.get("error") or sup.get("error"),
        "corrupt_metadata_error": obs.corrupt_metadata_error,
    }

    if obs.corrupt_metadata_error is not None:
        return _needs_review_decision("corrupt_metadata_json", extra_evidence)
    if not obs.pid_registered and not obs.confirmed_not_started and obs.spawn_succeeded:
        return _needs_review_decision("spawn_registration_window_uncertain", extra_evidence)
    if obs.pre_start_failure_code == "execution_uncertain":
        return _needs_review_decision("execution_uncertain", extra_evidence)

    if obs.cancelled or sup_state == "cancelled" or obs.exit_code == 130:
        if obs.has_native_outcome or sup_state == "finished":
            return _needs_review_decision("cancelled_missing_result_after_native_outcome", extra_evidence)
        return OutcomeDecision(
            classification="interrupted",
            retry_permission=_retry_permission_for_integration(obs.allow_automatic_retry),
            failure_code="user_interrupted",
            failure_scope="job",
            evidence=extra_evidence,
        )

    if not obs.has_execution_activity:
        pre_decision = _evaluate_missing_result_pre_start(obs, extra_evidence)
        if pre_decision is not None:
            return pre_decision

    return _needs_review_decision(
        "missing_result_after_execution_started"
        if obs.has_execution_activity
        else "execution_completion_uncertain",
        extra_evidence,
    )


def evaluate_attempt_outcome(obs: RawAttemptObservation) -> OutcomeDecision:
    """Evaluate raw execution evidence into a versioned, immutable OutcomeDecision."""
    base_evidence: dict[str, Any] = {
        "exit_code": obs.exit_code,
        "cancelled": obs.cancelled,
        "timed_out": obs.timed_out,
        "allow_automatic_retry": obs.allow_automatic_retry,
        "executor_verified": obs.executor_verified,
        "spawn_succeeded": obs.spawn_succeeded,
        "pid_registered": obs.pid_registered,
        "confirmed_not_started": obs.confirmed_not_started,
        "has_execution_activity": obs.has_execution_activity,
        "result_file_count": len(obs.result_files),
    }
    if isinstance(obs.episode_outcome_record, dict):
        eo = obs.episode_outcome_record
        base_evidence["episode_outcome"] = {
            "status": eo.get("status"),
            "trace_format": eo.get("trace_format"),
            "stop_reason": eo.get("stop_reason"),
            "provider_error": eo.get("provider_error"),
            "http_status": eo.get("http_status"),
            "agent_error": eo.get("agent_error"),
            "usage_summary": eo.get("usage_summary"),
        }

    # 1. Multiple result.json files -> NEEDS_REVIEW (never pick the successful one)
    if len(obs.result_files) > 1:
        return _needs_review_decision(
            "multiple_result_files",
            {**base_evidence, "result_paths": [r.path for r in obs.result_files]},
        )

    # 2. Single result.json present
    if len(obs.result_files) == 1:
        return _evaluate_single_result_file(obs, obs.result_files[0], base_evidence)

    # 3. Missing result.json
    return _evaluate_missing_result(obs, base_evidence)


def _read_metadata_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return None, f"{path.name}: {type(exc).__name__}: {exc}"
    if not isinstance(parsed, dict):
        return None, f"{path.name}: expected JSON object"
    return parsed, None


def collect_raw_attempt_observation(
    root_dir: Path,
    *,
    expected_task: str | None = None,
    expected_unit_key: str | None = None,
    expected_seed: int | None = None,
    expected_integration: str | None = None,
    allow_automatic_retry: bool | None = None,
    executor_verified: bool = False,
    exit_code: int | None = None,
    cancelled: bool = False,
    timed_out: bool = False,
    spawn_succeeded: bool = True,
    pid_registered: bool = True,
    confirmed_not_started: bool = False,
    pre_start_error: str | None = None,
    pre_start_failure_code: str | None = None,
) -> RawAttemptObservation:
    """Scan an attempt's scratch or archived directory for result.json, supervisor.json, and activity markers."""
    runs_dir = Path(root_dir) / "runs"
    result_entries: list[ResultFileEntry] = []
    supervisor_record: dict[str, Any] | None = None
    deployment_record: dict[str, Any] | None = None
    episode_outcome_record: dict[str, Any] | None = None
    corrupt_errors: list[str] = []
    has_activity = False
    has_native_outcome = False

    if runs_dir.is_dir():
        session_dirs = [p for p in sorted(runs_dir.iterdir()) if p.is_dir()]
        if len(session_dirs) > 1:
            has_activity = True
        for res_path in sorted(runs_dir.glob("*/result.json")):
            result_entries.append(ResultFileEntry.from_path(res_path))
        for sup_path in sorted(runs_dir.glob("*/supervisor.json")):
            data, err = _read_metadata_json(sup_path)
            if err:
                corrupt_errors.append(err)
            elif data:
                supervisor_record = data
                if data.get("state") in ("evaluating", "episode_timeout", "environment_failed", "finished"):
                    has_activity = True
        for dep_path in sorted(runs_dir.glob("*/deployment.json")):
            data, err = _read_metadata_json(dep_path)
            if err:
                corrupt_errors.append(err)
            elif data:
                deployment_record = data
                if data.get("state") == "ready":
                    has_activity = True
        for eo_path in sorted(runs_dir.glob("*/episode_outcome.json")):
            has_activity = True
            data, err = _read_metadata_json(eo_path)
            if err:
                corrupt_errors.append(err)
            elif data:
                episode_outcome_record = data
        if list(runs_dir.glob("*/native_outcome.json")):
            has_native_outcome = True
            has_activity = True
        if (
            list(runs_dir.glob("*/trajectory.jsonl"))
            or list(runs_dir.glob("*/model_metrics.jsonl"))
            or list(runs_dir.glob("*/effective_harness.json"))
            or list(runs_dir.glob("*/codex_responses"))
            or list(runs_dir.glob("*/claude_messages"))
            or list(runs_dir.glob("*/pi_agent_responses"))
        ):
            has_activity = True

    return RawAttemptObservation(
        expected_task=expected_task,
        expected_unit_key=expected_unit_key,
        expected_seed=expected_seed,
        expected_integration=expected_integration,
        allow_automatic_retry=allow_automatic_retry,
        executor_verified=executor_verified,
        exit_code=exit_code,
        cancelled=cancelled,
        timed_out=timed_out,
        spawn_succeeded=spawn_succeeded,
        pid_registered=pid_registered,
        confirmed_not_started=confirmed_not_started,
        has_execution_activity=has_activity,
        has_native_outcome=has_native_outcome,
        result_files=tuple(result_entries),
        supervisor_record=supervisor_record,
        deployment_record=deployment_record,
        episode_outcome_record=episode_outcome_record,
        pre_start_error=pre_start_error,
        pre_start_failure_code=pre_start_failure_code,
        corrupt_metadata_error="; ".join(corrupt_errors) if corrupt_errors else None,
    )
