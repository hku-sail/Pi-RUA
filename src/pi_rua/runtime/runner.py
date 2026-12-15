"""Agent execution, provider gateway lifecycle, error classification, and run finalization."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from pi_rua.core.integration_contracts import EpisodeOutcome
from pi_rua.runtime.agents.contracts import AgentInterrupted, AgentResult
from pi_rua.runtime.artifacts.records import RunResult
from pi_rua.runtime.artifacts.run import build_run_result, write_result_json
from pi_rua.runtime.artifacts.store import ArtifactStore
from pi_rua.runtime.events import AgentRunFinished, ErrorEvent, SessionClosed
from pi_rua.runtime.telemetry.logging import get_logger

logger = get_logger("session")


def close_resource(resource) -> None:
    if resource is None or not callable(getattr(resource, "close", None)):
        return
    try:
        resource.close()
    except Exception as exc:  # noqa: BLE001 - one close failure must not block remaining cleanup.
        logger.warning("Failed to close run resource: %s", exc)


def finish_artifacts(artifacts: ArtifactStore) -> dict:
    """Finish the sole image writer without changing the official task outcome."""
    error = None
    try:
        artifacts.close()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logger.warning("Could not finish artifact storage: %s", error)
    status = artifacts.status()
    if error:
        status["close_error"] = error
    if status["failed"] or status["pending"]:
        logger.warning("Incomplete artifact storage: %s", status)
    return status


def _log_agent_result(result) -> None:
    if result.train_path and result.train_partial:
        logger.warning(
            "Partial training trajectory saved: %s (%s)",
            result.train_path,
            result.train_stop_reason,
        )
    elif result.train_path:
        logger.info("Training trajectory saved: %s", result.train_path)
    if result.train_error:
        if result.train_debug_path:
            logger.warning(
                "Training trajectory validation failed: %s; diagnostic trajectory saved: %s",
                result.train_error,
                result.train_debug_path,
            )
        else:
            logger.warning("Training trajectory not saved: %s", result.train_error)

    if result.success:
        logger.info(
            "Completed (turns=%d): %s", result.turns_used, result.message[:200]
        )
    else:
        logger.error(
            "Failed (turns=%d): %s",
            result.turns_used,
            (result.error or result.message)[:200],
        )


def _is_memory_policy_error(
    provider_http_status: Any,
    provider_error: Any,
    result: Any,
) -> bool:
    if getattr(result, "provider_error_code", None) == "memory_policy_error":
        return True
    if provider_http_status == 422:
        text = str(provider_error or "")
        return "memory_policy_error" in text.lower() or "MemoryPolicyError" in text
    return False


def _finalize_run(assembly, subscriptions, args, result, error_msg, started, *, bus=None) -> RunResult:
    """Drain physical work, seal the episode, then publish its result."""
    lifecycle_outcome: EpisodeOutcome | None = (
        EpisodeOutcome(
            success=None,
            accepted=False,
            retryable=False,
            failure_category="execution_uncertain",
            metadata={"execution_uncertain": True},
        )
        if result is not None and result.cleanup_error
        else None
    )
    # Drain background physical actions before reading the official outcome;
    # otherwise terminated would describe an intermediate state.
    try:
        assembly.executor.close()
    except Exception as exc:
        logger.error("Runtime did not finish physical actions: %s", exc)
        lifecycle_outcome = lifecycle_outcome or EpisodeOutcome(
            success=None,
            accepted=False,
            retryable=False,
            failure_category="execution_uncertain",
            metadata={"execution_uncertain": True},
        )

    close_resource(assembly.observation_profile)

    # Integration sessions own sealing and outcome reads; finalize before closing resources.
    # Persistent simulators and hardware both require this order, not agent-reported success.
    storage_errors = None
    try:
        finalized = assembly.integration_session.finalize(
            agent_result=result,
            error=error_msg,
        )
        # Keep file errors and metadata even when lifecycle policy replaces the evaluation outcome.
        storage_errors = finalized.metadata.get("storage_errors")
        if lifecycle_outcome is not None:
            outcome = replace(
                lifecycle_outcome,
                metadata={**finalized.metadata, **lifecycle_outcome.metadata, "execution_uncertain": True},
            )
        else:
            outcome = finalized
    except Exception as e:  # noqa: BLE001 - persist results and reclaim resources even on failure.
        logger.warning("Integration session finalization failed: %s", e)
        outcome = lifecycle_outcome or EpisodeOutcome(
            success=None,
            accepted=False,
            retryable=False,
            failure_category="session_finalize_failed",
        )

    provider_error = getattr(result, "provider_error", None)
    provider_http_status = getattr(result, "provider_http_status", None)
    if (
        provider_error
        and lifecycle_outcome is None
        and not outcome.accepted
        and outcome.failure_category in (None, "agent_error", "provider_error")
        and not outcome.metadata.get("execution_uncertain")
    ):
        # Classify provider failures deterministically by structured HTTP status / error code.
        if _is_memory_policy_error(provider_http_status, provider_error, result):
            outcome = EpisodeOutcome(
                success=None,
                accepted=False,
                retryable=False,
                failure_category="context_policy_error",
                metadata=outcome.metadata,
            )
        elif provider_http_status == 401:
            outcome = EpisodeOutcome(
                success=None,
                accepted=False,
                retryable=False,
                failure_category="authentication_error",
                metadata=outcome.metadata,
            )
        elif provider_http_status == 403:
            outcome = EpisodeOutcome(
                success=None,
                accepted=False,
                retryable=False,
                failure_category="permission_error",
                metadata=outcome.metadata,
            )
        elif provider_http_status == 402:
            outcome = EpisodeOutcome(
                success=None,
                accepted=False,
                retryable=False,
                failure_category="quota_exceeded",
                metadata=outcome.metadata,
            )
        elif provider_http_status == 429:
            outcome = EpisodeOutcome(
                success=None,
                accepted=False,
                retryable=True,
                failure_category="rate_limit",
                metadata=outcome.metadata,
            )
        elif provider_http_status == 404:
            outcome = EpisodeOutcome(
                success=None,
                accepted=False,
                retryable=False,
                failure_category="config_error",
                metadata=outcome.metadata,
            )
        elif (
            isinstance(provider_http_status, int)
            and 400 <= provider_http_status < 500
            and provider_http_status != 408
        ):
            outcome = EpisodeOutcome(
                success=None,
                accepted=False,
                retryable=False,
                failure_category="provider_client_error",
                metadata=outcome.metadata,
            )
        else:
            outcome = EpisodeOutcome(
                success=None,
                accepted=False,
                retryable=True,
                failure_category="provider_transport",
                metadata=outcome.metadata,
            )
    # Physical episodes must not be replayed by provider/lifecycle overrides.
    if not assembly.allow_automatic_retry and outcome.retryable:
        outcome = replace(outcome, retryable=False)
    task_success = outcome.success

    if bus is not None:
        try:
            bus.emit(
                SessionClosed(
                    task_success=outcome.success,
                    accepted=outcome.accepted,
                    failure_category=outcome.failure_category,
                )
            )
        except Exception as error:
            # User callbacks cannot prevent cleanup or erase the official verdict.
            storage_errors = {**(storage_errors or {}), "session_events": str(error)}
    close_resource(subscriptions)
    sub_errors = subscriptions.errors if subscriptions is not None else {}
    storage_errors = {**(storage_errors or {}), **sub_errors} or None
    artifact_storage = finish_artifacts(assembly.artifacts)
    finally_error = None
    record = build_run_result(
        args,
        agent_result=result,
        error_msg=error_msg,
        elapsed_s=time.time() - started,
        outcome=outcome,
        storage_errors=storage_errors,
        artifact_storage=artifact_storage,
    )
    try:
        record = write_result_json(assembly.session_dir, record)
    except Exception as e:  # noqa: BLE001 - result-write failure must not bypass resource cleanup.
        finally_error = e

    if finally_error:
        logger.error("Failed to write result.json: %s", finally_error)
        record.setdefault("storage_errors", {})["result.json"] = str(finally_error)

    exit_code = _result_exit_code(
        outcome=outcome,
        task_success=task_success,
        agent_result=result,
        error_msg=error_msg,
    )
    if finally_error:
        exit_code = 1
    return RunResult(assembly.session_dir, record, exit_code)


def _result_exit_code(*, outcome, task_success, agent_result, error_msg) -> int:
    """Return 75 for retryable outcomes, 130 for user interruption, 0 for accepted success, 1 otherwise."""
    if outcome.retryable:
        return 75
    if outcome.failure_category == "user_interrupted" and not outcome.accepted:
        return 130
    if not outcome.accepted:
        return 1
    return 0 if task_success is True else 1


def _run_agent(
    agent,
    *,
    model_config,
    context_config,
    artifacts=None,
    save_raw_request=False,
    save_exchanges=True,
    interaction_mode="tool_calling",
    image_format=None,
    backend_policy=None,
    allowed_mcp_tool_names=None,
    memory_domain_adapter=None,
    tool_metadata=None,
    tracer=None,
    **request,
):
    """Own the model endpoint for one SDK run and finalize its immutable records."""
    from pi_rua.runtime.provider import ProviderGateway

    if interaction_mode != "tool_calling":
        raise ValueError(f"Unsupported interaction mode: {interaction_mode!r}")

    session_dir = request.get("session_dir")
    event_bus = request.get("event_bus")
    gateway = None
    model_runtime = None
    if model_config is not None and model_config.base_url:
        model_runtime = agent.model_runtime(model_config.adapter, event_bus)
        gateway = ProviderGateway(
            model_config.base_url,
            adapter=model_runtime.adapter,
            image_format=image_format,
            protocol=model_runtime.protocol,
            trace_dir=Path(session_dir) / model_runtime.trace_directory if session_dir else None,
            artifacts=artifacts,
            request_timeout_s=model_config.request_timeout_s,
            max_retries=model_config.max_retries,
            retry_backoff_initial_s=model_config.retry_backoff_initial_s,
            model_parallel_tool_calls=model_config.parallel_tool_calls,
            save_raw_request=save_raw_request,
            save_exchanges=save_exchanges,
            backend_policy=backend_policy,
            allowed_mcp_tool_names=allowed_mcp_tool_names,
            tracer=tracer,
            model_binding=model_runtime.binding,
            event_bus=event_bus,
            context_domain_adapter=memory_domain_adapter,
            context_tool_metadata=tool_metadata,
            **context_config,
            memory_api_key=model_config.api_key if context_config.get("context_policy") == "memory" else None,
        )
    result = None
    interruption = None
    propagating = False
    cleanup_errors = []

    def cancel_agent(reason):
        try:
            agent.cancel(reason)
        except Exception as exc:
            cleanup_errors.append(f"Cancellation failed: {exc}")

    try:
        endpoint = gateway.start() if gateway is not None else None
        result = agent.run(model_endpoint=endpoint, **request)
        if result is not None and (result.stop_reason or result.error):
            cancel_agent(result.stop_reason or "agent_error")
    except AgentInterrupted as error:
        result = error.result
        interruption = error
        cancel_agent("interrupted")
    except BaseException:
        propagating = True
        cancel_agent("interrupted")
        raise
    finally:
        try:
            agent.close()
        except Exception as exc:
            cleanup_errors.append(f"Agent cleanup failed: {exc}")
        if gateway is not None:
            try:
                gateway.stop()
            except Exception as exc:
                cleanup_errors.append(f"Provider cleanup failed: {exc}")
        if propagating and cleanup_errors:
            logger.error(
                "Cleanup failed while propagating run exception: %s",
                "; ".join(cleanup_errors),
            )
    if result is None:
        result = AgentResult(
            success=False,
            error="; ".join(cleanup_errors) or "Agent returned no result",
        )
    if cleanup_errors:
        result.cleanup_error = "; ".join(cleanup_errors)
        result.error = result.error or result.cleanup_error
        result.train_error = result.cleanup_error
        logger.error(result.cleanup_error)
        if event_bus is not None:
            event_bus.emit(ErrorEvent(message=result.cleanup_error))
        if gateway is not None:
            gateway.persist_report(
                {
                    "cleanup_error": result.cleanup_error,
                    "records_frozen": False,
                    "agent_error": result.error,
                    "train_error": result.train_error,
                    "generated_at": time.time(),
                }
            )
    elif gateway is not None and model_runtime is not None:
        try:
            model_runtime.finalize_records(gateway, result, session_dir, event_bus)
        except Exception as exc:
            result.train_error = f"Model record finalization failed: {exc}"
            result.error = result.error or result.train_error
            logger.exception("Model record finalization failed")
            if event_bus is not None:
                event_bus.emit(ErrorEvent(message=result.train_error))
    else:
        agent.finalize_without_provider(result, session_dir)
    task_success: bool | None = None
    solved = getattr(request.get("toolkit"), "task_succeeded", None)
    if callable(solved):
        try:
            raw_success = solved()
            task_success = raw_success if raw_success is None or isinstance(raw_success, bool) else bool(raw_success)
        except Exception as exc:
            logger.warning("Failed to read task_success: %s", exc)
    if event_bus is not None:
        event_bus.emit(
            AgentRunFinished(
                success=result.success,
                task_success=task_success,
                turns=result.turns_used,
                steps=result.steps_used,
                tool_calls=result.tool_calls,
                message=result.error or result.message,
                elapsed_s=result.elapsed_s,
            )
        )
    if interruption is not None:
        raise interruption
    return result
