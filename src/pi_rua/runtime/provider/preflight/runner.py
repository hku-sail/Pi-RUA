"""Parameterized two-image, mock-tool, full-history SSE preflight gate."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from pi_rua.runtime.provider.contracts import SessionAdapter
from pi_rua.runtime.provider.protocols.sse import decode_events
from pi_rua.runtime.provider.registry import build_provider_adapter
from pi_rua.runtime.transport.http import HttpTransport

TERMINAL_RESPONSE_EVENTS = frozenset({"response.completed", "response.incomplete", "response.failed"})


def _nonneg_number(value: Any) -> int | float | None:
    return (
        value
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
        else None
    )


def normalize_usage(raw: dict[str, Any] | None) -> dict[str, Any]:
    raw = raw or {}
    in_details = raw.get("input_tokens_details") or raw.get("prompt_tokens_details") or {}
    out_details = raw.get("output_tokens_details") or raw.get("completion_tokens_details") or {}
    raw_input = _nonneg_number(raw.get("input_tokens", raw.get("prompt_tokens")))
    cached = _nonneg_number(
        in_details.get(
            "cached_tokens",
            raw.get("prompt_cache_hit_tokens", raw.get("cache_read_input_tokens")),
        )
    )
    cache_write = _nonneg_number(
        in_details.get(
            "cache_write_tokens",
            in_details.get(
                "cache_creation_input_tokens",
                raw.get("cache_creation_input_tokens"),
            ),
        )
    )
    # Anthropic Messages reports input_tokens as uncached input only; normalize to full
    # prompt input tokens so context_peak, total_tokens, and cache_hit_ratio match Responses/Chat.
    is_anthropic_split = (
        "input_tokens" in raw
        and "prompt_tokens" not in raw
        and "input_tokens_details" not in raw
        and ("cache_read_input_tokens" in raw or "cache_creation_input_tokens" in raw)
    )
    effective_input = (
        raw_input + (cached or 0) + (cache_write or 0)
        if raw_input is not None and is_anthropic_split
        else raw_input
    )
    result: dict[str, Any] = {
        "input_tokens": effective_input,
        "output_tokens": _nonneg_number(raw.get("output_tokens", raw.get("completion_tokens"))),
        "total_tokens": _nonneg_number(raw.get("total_tokens")),
    }
    result["total_tokens_source"] = "provider" if result["total_tokens"] is not None else None
    if result["total_tokens"] is None and result["input_tokens"] is not None and result["output_tokens"] is not None:
        result["total_tokens"] = result["input_tokens"] + result["output_tokens"]
        result["total_tokens_source"] = "input_plus_output"
    result["cached_tokens"] = cached
    result["cache_write_tokens"] = cache_write
    result["reasoning_tokens"] = _nonneg_number(
        out_details.get(
            "reasoning_tokens",
            out_details.get("thinking_tokens", raw.get("reasoning_tokens")),
        )
    )
    return result


def extract_terminal_response(raw: bytes) -> dict[str, Any]:
    """Extract terminal response object from SSE bytes or non-stream JSON bytes."""
    decoded = decode_events(raw)
    if decoded is None:
        try:
            value = json.loads(raw)
            return value if isinstance(value, dict) else {}
        except (ValueError, UnicodeDecodeError):
            return {}
    return next(
        (
            event.get("response", {})
            for event in reversed(decoded[0])
            if event.get("type") in TERMINAL_RESPONSE_EVENTS and isinstance(event.get("response"), dict)
        ),
        {},
    )


def run_preflight(
    *,
    output: Path,
    profile: str,
    base_url: str,
    model: str,
    api_key_env: str | None = None,
    api_key: str | None = None,
    proxy: str | None = None,
    timeout_s: float = 300,
    max_retries: int = 4,
    retry_backoff_s: float = 6.0,
    reasoning_effort: str | None = None,
    first_tool_choice: str = "auto",
    second_tool_choice: str = "auto",
) -> dict[str, Any]:
    key = api_key if api_key is not None else (os.environ[api_key_env] if api_key_env else "")
    if not key:
        raise ValueError("run_preflight requires either api_key or a populated api_key_env")
    output.mkdir(parents=True, exist_ok=False)
    adapter = build_provider_adapter(profile, client_protocol="responses")
    transport = HttpTransport(timeout_s=timeout_s, trust_env=proxy is None)
    session = None
    summary: dict[str, Any] = {
        "passed": False,
        "profile": profile,
        "model": model,
        "base_url": base_url,
        "started_at": datetime.now(UTC).isoformat(),
        "requests": [],
        "provider_retries": 0,
        "timeout_s": timeout_s,
        "source_hashes": {
            Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }

    def save(name: str, obj: Any) -> None:
        (output / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False))

    def call(name: str, history: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "stream": True,
            "max_output_tokens": 4096,
            "store": False,
            "input": history,
            **kwargs,
        }
        if reasoning_effort is not None:
            payload["reasoning"] = {"effort": reasoning_effort}
        encoded = adapter.encode_request(payload)
        headers: dict[str, str] = {"Authorization": "Bearer " + key}
        exchange: dict[str, Any] = {
            "provider_attempts": [],
            "_decode_state": encoded.decode_state,
        }
        if session is not None:
            session.prepare_request(encoded.body, headers, exchange)
        save(name + ".request.json", encoded.body)
        report: dict[str, Any] = {
            "name": name,
            "usage_available": False,
            "normalized_usage": normalize_usage(None),
        }
        summary["requests"].append(report)
        start = time.monotonic()
        chunks: list[bytes] = []
        target = (
            adapter.target_url(base_url, "/v1/responses")
            if hasattr(adapter, "target_url")
            else base_url.rstrip("/") + "/responses"
        )
        client_kwargs: dict[str, Any] = {"timeout": timeout_s, "trust_env": proxy is None}
        if proxy:
            client_kwargs["proxy"] = proxy
        try:
            with httpx.Client(**client_kwargs) as client:
                for attempt_idx in range(max_retries + 1):
                    chunks = []
                    report.pop("first_bytes_s", None)
                    with client.stream(
                        "POST",
                        target,
                        json=encoded.body,
                        headers=headers,
                    ) as response:
                        report["http_status"] = response.status_code
                        report["request_id"] = response.headers.get("x-request-id")
                        retry_after = response.headers.get("retry-after")
                        for chunk in response.iter_bytes():
                            chunks.append(chunk)
                            report.setdefault("first_bytes_s", round(time.monotonic() - start, 3))
                    if (
                        report["http_status"] == 200
                        or attempt_idx >= max_retries
                        or report["http_status"] not in (429, 500, 502, 503, 504)
                    ):
                        break
                    summary["provider_retries"] += 1
                    wait_s = min(retry_backoff_s * (2**attempt_idx), 60.0)
                    if retry_after:
                        try:
                            wait_s = max(wait_s, min(float(retry_after.strip()), 60.0))
                        except ValueError:
                            pass
                    time.sleep(wait_s)
            raw = b"".join(chunks)
            (output / (name + ".response.sse")).write_bytes(raw)
            if report["http_status"] != 200:
                raise RuntimeError(f'{name}: HTTP {report["http_status"]}; see saved response')
            decoded = adapter.decode_response(raw, encoded.decode_state).body
            events = decode_events(decoded)
            if events is None:
                raise RuntimeError("Expected SSE response")
            report["event_types"] = sorted({event.get("type", "") for event in events[0]})
            final = extract_terminal_response(decoded)
            if not final:
                raise RuntimeError("Missing terminal response event")
            report.update(
                raw_usage=final.get("usage"),
                usage_available=bool(final.get("usage")),
                normalized_usage=normalize_usage(final.get("usage")),
                response_id=final.get("id"),
                status=final.get("status"),
                thinking=final.get("thinking"),
                caching=final.get("caching"),
            )
            if final.get("status") != "completed":
                raise RuntimeError(f'Response status {final.get("status")}')
            return final
        finally:
            if session is not None:
                session.finish_request(exchange)
            report["elapsed_s"] = round(time.monotonic() - start, 3)
            if chunks:
                (output / (name + ".response.sse")).write_bytes(b"".join(chunks))
            save("summary.json", summary)

    images = []
    for color in ("red", "blue"):
        buffer = io.BytesIO()
        Image.new("RGB", (224, 224), color).save(buffer, format="PNG")
        (output / (color + ".png")).write_bytes(buffer.getvalue())
        images.append(
            {
                "type": "input_image",
                "image_url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(),
            }
        )
    tools = [
        {
            "type": "function",
            "name": "report_colors",
            "description": "Report the observed colors of the two images in order.",
            "parameters": {
                "type": "object",
                "properties": {"colors": {"type": "array", "items": {"type": "string"}}},
                "required": ["colors"],
                "additionalProperties": False,
            },
        }
    ]
    history: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": (
                        "Inspect both images. Call report_colors with their English colors in order. "
                        "After receiving the tool result, report its verification code."
                    ),
                },
                *images,
            ],
        }
    ]
    summary["passed"] = False
    try:
        session = (
            adapter.open_session(transport, base_url)
            if isinstance(adapter, SessionAdapter)
            else None
        )
        answer = call("dual_image_tool", history, tools=tools, tool_choice=first_tool_choice)
        calls = [item for item in answer.get("output", []) if item.get("type") == "function_call"]
        if len(calls) != 1 or calls[0]["name"] != "report_colors":
            raise RuntimeError("Expected one report_colors tool call")
        if json.loads(calls[0]["arguments"]).get("colors") != ["red", "blue"]:
            raise RuntimeError("Image content verification failed")
        history += answer["output"] + [
            {
                "type": "function_call_output",
                "call_id": calls[0]["call_id"],
                "output": '{"verification_code":"739162"}',
            }
        ]
        answer = call("tool_feedback", history, tools=tools, tool_choice=second_tool_choice)
        text = "".join(
            part.get("text", "")
            for item in answer.get("output", [])
            if isinstance(item, dict)
            for part in (item.get("content") or [])
            if isinstance(part, dict)
        )
        if "739162" not in text:
            raise RuntimeError("Tool feedback verification failed")
        if not all(r["usage_available"] for r in summary["requests"]):
            raise RuntimeError("Missing provider usage")
        summary["passed"] = True
    except Exception as exc:
        summary["error"] = str(exc).replace(key, "[REDACTED]") if key else str(exc)
    finally:
        try:
            if session is not None:
                session.close()
        finally:
            transport.close()
        summary["finished_at"] = datetime.now(UTC).isoformat()
        save("summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", required=True, help="Registered provider profile, e.g. qwen.responses")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", required=True)
    parser.add_argument("--proxy", default=None)
    parser.add_argument("--timeout-s", type=float, default=300)
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--first-tool-choice", default="auto")
    parser.add_argument("--second-tool-choice", default="auto")
    args = parser.parse_args(argv)
    summary = run_preflight(
        output=args.output,
        profile=args.profile,
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
        proxy=args.proxy,
        timeout_s=args.timeout_s,
        reasoning_effort=args.reasoning_effort,
        first_tool_choice=args.first_tool_choice,
        second_tool_choice=args.second_tool_choice,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["passed"] else 1
