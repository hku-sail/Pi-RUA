"""Finalize Claude Messages wire traces with provider failure diagnostics and lightweight outcome."""

from __future__ import annotations

import time
from pathlib import Path

from pi_rua.runtime.artifacts.outcome_writer import write_episode_outcome
from pi_rua.runtime.events import ErrorEvent
from pi_rua.runtime.provider.recording.exchanges import (
    get_model_exchange_error_code,
    get_model_exchange_failure,
)


def finalize_model_records(gateway, result, session_dir, event_bus) -> None:
    """Diagnose frozen Claude exchanges, write `episode_outcome.json`, and persist gateway report."""
    records = gateway.trace_records
    interrupted = result.stop_reason in {
        "max_turns",
        "wall_time_limit",
        "interrupted",
        "cancelled",
        "episode_ended",
    }
    result.provider_error, result.provider_http_status = get_model_exchange_failure(
        records,
        interrupted=interrupted,
    )
    result.provider_error_code = get_model_exchange_error_code(
        records,
        interrupted=interrupted,
    )
    if result.provider_error:
        result.error = result.error or result.provider_error
        if event_bus:
            event_bus.emit(ErrorEvent(message=result.provider_error))
    if session_dir is not None:
        result.provider_log_path = str(Path(session_dir) / "claude_messages")
        write_episode_outcome(
            session_dir,
            trace_format="claude_messages",
            records=records,
            stop_reason=result.stop_reason,
            provider_error=result.provider_error,
            http_status=result.provider_http_status,
            agent_error=result.error,
            main_thread_id=result.main_thread_id,
        )
    gateway.persist_report(
        {
            "trace_format": "claude_messages",
            "records_frozen": True,
            "exchange_count": len(records),
            "provider_error": result.provider_error,
            "agent_error": result.error,
            "stop_reason": result.stop_reason,
            "main_thread_id": result.main_thread_id,
            "exchange_persistence_errors": [
                {"index": item["index"], "error": item["persistence_error"]}
                for item in records
                if item.get("persistence_error")
            ],
            "generated_at": time.time(),
        }
    )
