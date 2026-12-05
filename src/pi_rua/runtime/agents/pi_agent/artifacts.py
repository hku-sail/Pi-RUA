"""Finalize Pi Coding Agent Responses wire traces with diagnostics and lightweight outcome."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from pi_rua.runtime.artifacts.outcome_writer import write_episode_outcome
from pi_rua.runtime.events import ErrorEvent
from pi_rua.runtime.provider.recording.exchanges import (
    get_model_exchange_error_code,
    get_model_exchange_failure,
)

TRACE_DIRECTORY = "pi_agent_responses"
TRACE_FORMAT = "pi_agent_responses"


def finalize_model_records(
    gateway: Any,
    result: Any,
    session_dir: Path | None,
    event_bus: Any,
) -> None:
    """Diagnose frozen Pi Agent exchanges, write `episode_outcome.json`, and persist gateway report."""
    records = list(gateway.trace_records)
    main_thread_id = getattr(result, "main_thread_id", "") or ""
    if main_thread_id:
        main_records = [item for item in records if item.get("thread_id") == main_thread_id]
    else:
        main_records = records
    effective_records = main_records or records

    interrupted = result.stop_reason in {
        "max_turns",
        "wall_time_limit",
        "interrupted",
        "cancelled",
        "episode_ended",
    }
    result.provider_error, result.provider_http_status = get_model_exchange_failure(
        effective_records,
        interrupted=interrupted,
    )
    result.provider_error_code = get_model_exchange_error_code(
        effective_records,
        interrupted=interrupted,
    )
    if result.provider_error:
        if event_bus is not None:
            event_bus.emit(ErrorEvent(message=result.provider_error))
        result.error = result.error or result.provider_error

    trace_format = getattr(result, "trace_format", None) or TRACE_FORMAT
    if session_dir is not None:
        result.provider_log_path = str(Path(session_dir) / TRACE_DIRECTORY)
        write_episode_outcome(
            session_dir,
            trace_format=trace_format,
            records=effective_records,
            stop_reason=result.stop_reason,
            provider_error=result.provider_error,
            http_status=result.provider_http_status,
            agent_error=result.error,
            main_thread_id=main_thread_id,
        )

    gateway.persist_report(
        {
            "trace_format": trace_format,
            "records_frozen": True,
            "provider_error": result.provider_error,
            "agent_error": result.error,
            "agent_traceback": getattr(result, "traceback", None),
            "stop_reason": result.stop_reason,
            "main_thread_id": main_thread_id,
            "exchange_count": len(records),
            "exchange_persistence_errors": [
                {"index": item.get("index", index), "error": item["persistence_error"]}
                for index, item in enumerate(records)
                if item.get("persistence_error")
            ],
            "generated_at": time.time(),
        }
    )
