"""Lightweight episode outcome writer (`episode_outcome.json`) for runtime agents."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeGuard

from pi_rua.runtime.artifacts.atomic import write_json_atomic
from pi_rua.runtime.artifacts.contracts import EPISODE_OUTCOME_JSON


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def summarize_exchange_usage(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Aggregate basic token counters across frozen gateway exchange records."""
    input_tokens = 0
    output_tokens = 0
    cached_tokens = 0
    cache_write_tokens = 0
    total_tokens = 0
    exchanges_with_usage = 0

    for item in records:
        if not isinstance(item, dict):
            continue
        usage = item.get("usage")
        if not isinstance(usage, dict):
            continue
        in_tok = usage.get("input_tokens")
        out_tok = usage.get("output_tokens")
        cache_read = usage.get("cache_read_input_tokens")
        cache_write = usage.get("cache_creation_input_tokens")
        is_anthropic_cache = _is_int(cache_read) or _is_int(cache_write)
        if cache_read is None and isinstance(usage.get("input_tokens_details"), dict):
            cache_read = usage["input_tokens_details"].get("cached_tokens")
            if cache_write is None:
                cache_write = usage["input_tokens_details"].get("cache_write_tokens")
        if cache_read is None:
            cache_read = usage.get("cached_tokens")
        tot_tok = usage.get("total_tokens")
        if any(_is_int(v) for v in (in_tok, out_tok, tot_tok, cache_read, cache_write)):
            exchanges_with_usage += 1
        eff_in = 0
        if _is_int(in_tok):
            eff_in += in_tok
        if is_anthropic_cache:
            if _is_int(cache_read):
                eff_in += cache_read
            if _is_int(cache_write):
                eff_in += cache_write
        input_tokens += eff_in
        if _is_int(out_tok):
            output_tokens += out_tok
        if _is_int(cache_read):
            cached_tokens += cache_read
        if _is_int(cache_write):
            cache_write_tokens += cache_write
        if _is_int(tot_tok):
            total_tokens += tot_tok
        elif eff_in or _is_int(out_tok):
            total_tokens += eff_in + (out_tok if _is_int(out_tok) else 0)

    return {
        "exchange_count": len(records),
        "exchanges_with_usage": exchanges_with_usage,
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def write_episode_outcome(
    session_dir: Path | str,
    *,
    trace_format: str,
    records: Sequence[dict[str, Any]],
    stop_reason: str | None = None,
    provider_error: str | None = None,
    http_status: int | None = None,
    agent_error: str | None = None,
    main_thread_id: str | None = None,
) -> Path:
    """Persist lightweight `episode_outcome.json` atomically alongside wire traces."""
    sdir = Path(session_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    status = "error" if (provider_error or agent_error) else "completed"
    payload = {
        "schema_version": 1,
        "status": status,
        "trace_format": trace_format,
        "stop_reason": stop_reason,
        "provider_error": provider_error,
        "http_status": http_status,
        "agent_error": agent_error,
        "main_thread_id": main_thread_id,
        "usage_summary": summarize_exchange_usage(records),
        "generated_at": time.time(),
    }
    target = sdir / EPISODE_OUTCOME_JSON
    write_json_atomic(target, payload, indent=2, ensure_ascii=False, trailing_newline=True)
    return target


__all__ = ["summarize_exchange_usage", "write_episode_outcome"]
