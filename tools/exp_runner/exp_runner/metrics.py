"""Idempotent token usage and wall-time metrics aggregation across HTTP retries and exchanges."""

from __future__ import annotations

import math
from typing import Any

from pi_rua.runtime.provider.preflight import normalize_usage as _adapter_normalize_usage

USAGE_KEYS = (
    "total_tokens",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
)


def number(value: Any) -> int | float | None:
    return (
        value
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
        else None
    )


def percentile(values: list[float], q: float) -> float | None:
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def normalize_usage(raw: dict[str, Any] | None) -> dict[str, Any]:
    parsed = _adapter_normalize_usage(raw)
    # Preserve raw provider total_tokens presence semantics when summarizing subsets
    raw_total = number((raw or {}).get("total_tokens"))
    return {
        "total_tokens": raw_total,
        "input_tokens": parsed["input_tokens"],
        "output_tokens": parsed["output_tokens"],
        "cached_tokens": parsed["cached_tokens"],
        "cache_write_tokens": parsed["cache_write_tokens"],
        "reasoning_tokens": parsed["reasoning_tokens"],
    }


def infer_context_window(model: str | None = None, configured: Any = None) -> int | None:
    explicit = number(configured)
    if explicit is not None and explicit > 0:
        return int(explicit)
    if not model:
        return None
    low = str(model).lower()
    if "qwen3.8" in low or "qwen3" in low or "qwen-3" in low:
        return 262144
    if "deepseek" in low:
        return 128000
    if any(tok in low for tok in ("gpt-6", "gpt-5", "sol", "astra")):
        return 1000000
    if "claude" in low:
        return 200000
    if "gemini" in low:
        return 1000000
    return None


def normalize_pricing(pricing: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(pricing, dict):
        return None
    inp = number(pricing.get("input_per_1m"))
    out = number(pricing.get("output_per_1m"))
    cached = number(pricing.get("cached_input_per_1m"))
    write = number(pricing.get("cache_write_per_1m"))
    if inp is None and out is None and cached is None and write is None:
        return None
    return {
        "input_per_1m": float(inp or 0.0),
        "cached_input_per_1m": float(cached if cached is not None else (inp or 0.0)),
        "cache_write_per_1m": float(write if write is not None else (inp or 0.0)),
        "output_per_1m": float(out or 0.0),
        "currency": str(pricing.get("currency") or "USD"),
    }


def estimate_cost(
    usage: dict[str, Any] | None,
    pricing: dict[str, Any] | None,
) -> tuple[float | None, float | None]:
    norm_p = normalize_pricing(pricing)
    if not norm_p or not usage:
        return None, None
    u = normalize_usage(usage)
    inp = u["input_tokens"]
    out = u["output_tokens"]
    if inp is None and out is None:
        return None, None
    cached = u["cached_tokens"] or 0
    write = u["cache_write_tokens"] or 0
    uncached = max(0.0, (inp or 0) - cached - write)
    cost = (
        uncached * norm_p["input_per_1m"]
        + cached * norm_p["cached_input_per_1m"]
        + write * norm_p["cache_write_per_1m"]
        + (out or 0) * norm_p["output_per_1m"]
    ) / 1_000_000.0
    saved = (cached * max(0.0, norm_p["input_per_1m"] - norm_p["cached_input_per_1m"])) / 1_000_000.0
    return cost, saved


def summarize(
    requests: list[dict[str, Any]],
    *,
    context_window: int | None = None,
    pricing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    usages = [normalize_usage(r.get("usage")) for r in requests]
    sums: dict[str, Any] = {}
    for key in USAGE_KEYS:
        known = [u[key] for u in usages if u[key] is not None]
        sums[key] = sum(known) if known else None
        sums[key + "_reports"] = len(known)
    paired = [
        u["total_tokens"] if u["total_tokens"] is not None else u["input_tokens"] + u["output_tokens"]
        for u in usages
        if u["total_tokens"] is not None or (u["input_tokens"] is not None and u["output_tokens"] is not None)
    ]
    sums["total_tokens"] = sum(paired) if paired else None
    sums["usage_reports"] = len(paired)
    sums["requests"] = len(requests)
    complete = [r for r in requests if r.get("complete") and not r.get("error")]
    latency = [r["elapsed_s"] for r in complete if number(r.get("elapsed_s")) is not None]
    rated = [
        (r, normalize_usage(r.get("usage")))
        for r in complete
        if number(r.get("elapsed_s")) is not None and r["elapsed_s"] > 0
    ]
    rated = [(r, u) for r, u in rated if u["output_tokens"] is not None]
    elapsed = sum(r["elapsed_s"] for r, u in rated)
    cache_pairs = [u for u in usages if u["input_tokens"] is not None and u["cached_tokens"] is not None]
    cache_denominator = sum(u["input_tokens"] for u in cache_pairs)
    recent_pairs = cache_pairs[-5:]
    recent_denom = sum(u["input_tokens"] for u in recent_pairs)
    inputs_known = [u for u in usages if u["input_tokens"] is not None]
    outputs_known = [u for u in usages if u["output_tokens"] is not None]
    uncached_input_tokens = (
        sum(
            max(0, u["input_tokens"] - (u["cached_tokens"] or 0) - (u["cache_write_tokens"] or 0))
            for u in inputs_known
        )
        if inputs_known
        else None
    )
    visible_output_tokens = (
        sum(max(0, u["output_tokens"] - (u["reasoning_tokens"] or 0)) for u in outputs_known)
        if outputs_known
        else None
    )
    latest_input_tokens = inputs_known[-1]["input_tokens"] if inputs_known else None
    context_peak = max((u["input_tokens"] for u in inputs_known), default=None)
    ctx_num = number(context_window)
    ctx_win = int(ctx_num) if ctx_num is not None and ctx_num > 0 else None

    norm_p = normalize_pricing(pricing)
    est_cost = None
    saved_cost = None
    if norm_p:
        costs = [estimate_cost(r.get("usage"), norm_p) for r in requests]
        valid_costs = [(c0, c1) for c0, c1 in costs if c0 is not None]
        if valid_costs:
            est_cost = sum(c0 for c0, _ in valid_costs)
            saved_cost = sum(c1 or 0.0 for _, c1 in valid_costs)

    sums.update(
        completed_requests=len(complete),
        error_requests=sum(bool(r.get("error")) for r in requests),
        retries=sum(r.get("retry_count", 0) for r in requests),
        latency_p50_s=percentile(latency, 0.5),
        latency_p95_s=percentile(latency, 0.95),
        effective_output_tokens_per_s=sum(u["output_tokens"] for r, u in rated) / elapsed if elapsed else None,
        cache_hit_ratio=(
            sum(u["cached_tokens"] for u in cache_pairs) / cache_denominator if cache_denominator else None
        ),
        recent_cache_hit_ratio=(
            sum(u["cached_tokens"] for u in recent_pairs) / recent_denom if recent_denom else None
        ),
        uncached_input_tokens=uncached_input_tokens,
        visible_output_tokens=visible_output_tokens,
        latest_input_tokens=latest_input_tokens,
        context_peak=context_peak,
        context_window=ctx_win,
        context_usage_ratio=(
            latest_input_tokens / ctx_win if latest_input_tokens is not None and ctx_win else None
        ),
        context_peak_ratio=(
            context_peak / ctx_win if context_peak is not None and ctx_win else None
        ),
        estimated_cost_usd=est_cost,
        cache_saved_usd=saved_cost,
    )
    return sums


def attempt_requests(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[Any, dict[str, Any]]]:
    """Upsert snapshots by attempt identity; replay and duplicate delivery are harmless."""
    attempts: dict[str, dict[str, Any]] = {}
    exchanges: dict[Any, dict[str, Any]] = {}
    for event in events:
        exchange = event.get("exchange_id")
        if event.get("event_type") == "exchange_finished":
            exchanges[exchange] = event
            continue
        key = event.get("provider_attempt_id")
        if not key:
            continue
        current = attempts.setdefault(
            key,
            {"id": key, "exchange_id": exchange, "complete": False, "retry_count": 0, "tools": []},
        )
        for name in (
            "request_started",
            "timestamp",
            "status",
            "http_status",
            "error_category",
            "timing",
            "elapsed_s",
            "provider_response_id",
        ):
            if name in event:
                current[name] = event[name]
        if event.get("raw_usage") is not None:
            current["usage"] = event["raw_usage"]
        if event.get("event_type") == "request_finished":
            current["complete"] = True
            current["error"] = event.get("error_category") or (
                "provider_error" if event.get("status") == "error" else None
            )
        current["started_at"] = current.get("request_started")
    return list(attempts.values()), exchanges


def summarize_attempts(
    events: list[dict[str, Any]],
    *,
    context_window: int | None = None,
    pricing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    requests, exchanges = attempt_requests(events)
    result = summarize(requests, context_window=context_window, pricing=pricing)
    result.update(
        http_attempts=len(requests),
        completed_requests=sum(bool(e.get("complete")) and not e.get("error") for e in exchanges.values()),
        model_rounds=sum(bool(e.get("complete")) and not e.get("error") for e in exchanges.values()),
        failed_exchanges=sum(not e.get("complete") or bool(e.get("error")) for e in exchanges.values()),
        in_progress_exchanges=len({r["exchange_id"] for r in requests} - exchanges.keys()),
        sdk_turns=None,
        unknown_attempts=sum(not bool(r.get("usage")) for r in requests),
        retries=len(requests) - len({r["exchange_id"] for r in requests}),
    )
    return result
