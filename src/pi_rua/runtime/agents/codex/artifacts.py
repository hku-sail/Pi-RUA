"""Finalize Codex Responses wire traces with provider failure diagnostics and lightweight outcome."""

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
    """Diagnose frozen Codex exchanges, write `episode_outcome.json`, and persist gateway report.

    Full trajectory decoding and SFT dataset export live exclusively in `traj_store`
    (`traj_store/ingest/wire_codex.py` and `traj_store/exporter.py`).
    """
    records = gateway.trace_records
    main_records = [
        item for item in records if item.get("thread_id") == result.main_thread_id
    ]
    interrupted = result.stop_reason in {
        "max_turns",
        "wall_time_limit",
        "interrupted",
        "cancelled",
        "episode_ended",
    }
    result.provider_error, result.provider_http_status = get_model_exchange_failure(
        main_records,
        interrupted=interrupted,
    )
    result.provider_error_code = get_model_exchange_error_code(
        main_records,
        interrupted=interrupted,
    )
    if result.provider_error:
        if event_bus is not None:
            event_bus.emit(ErrorEvent(message=result.provider_error))
        result.error = result.error or result.provider_error

    if session_dir is not None:
        result.provider_log_path = str(Path(session_dir) / "codex_responses")
        write_episode_outcome(
            session_dir,
            trace_format=getattr(result, "trace_format", None) or "codex_responses",
            records=main_records or records,
            stop_reason=result.stop_reason,
            provider_error=result.provider_error,
            http_status=result.provider_http_status,
            agent_error=result.error,
            main_thread_id=result.main_thread_id,
        )

    gateway.persist_report(
        {
            "trace_format": getattr(result, "trace_format", None) or "codex_responses",
            "records_frozen": True,
            "provider_error": result.provider_error,
            "agent_error": result.error,
            "agent_traceback": result.traceback,
            "stop_reason": result.stop_reason,
            "main_thread_id": result.main_thread_id,
            "exchange_count": len(records),
            "exchange_persistence_errors": [
                {"index": item.get("index", index), "error": item["persistence_error"]}
                for index, item in enumerate(records)
                if item.get("persistence_error")
            ],
            "generated_at": time.time(),
        }
    )
