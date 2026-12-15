"""Layer-1 runtime adapter for isolated multi-turn sub-loop model calls.

Encapsulates HTTP transport, Responses API wire encoding, auth headers, SSE
terminal event extraction, and normalized token usage accounting so Layer-2
domain loops remain completely decoupled from provider transport details.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from pi_rua.runtime.provider.client import ModelClient
from pi_rua.runtime.provider.preflight.runner import (
    extract_terminal_response,
    normalize_usage,
)
from pi_rua.runtime.provider.protocols.responses import ResponsesProtocol
from pi_rua.runtime.provider.registry import build_provider_adapter


@dataclass(frozen=True, slots=True)
class SubloopToolCall:
    """One model-requested function call decoded from a sub-loop turn."""

    call_id: str
    name: str
    arguments_json: str


@dataclass(frozen=True, slots=True)
class SubloopTurnRequest:
    """Transport-agnostic request payload for a single sub-loop turn."""

    instructions: str
    input_items: Sequence[dict[str, Any]]
    tools: Sequence[dict[str, Any]]
    tool_choice: Literal["auto", "none", "required"]
    max_output_tokens: int
    previous_response_id: str | None = None


@dataclass(frozen=True, slots=True)
class SubloopTurnResponse:
    """Decoded response payload and normalized usage for a single sub-loop turn."""

    response_id: str | None
    output_items: tuple[dict[str, Any], ...]
    tool_calls: tuple[SubloopToolCall, ...]
    assistant_text: str
    usage: dict[str, int] = field(default_factory=dict)


class SubloopTurnError(RuntimeError):
    """Raised when a sub-loop model turn fails while preserving partial usage accounting."""

    def __init__(
        self,
        message: str,
        *,
        usage: Mapping[str, int] | None = None,
        incomplete_details: Any = None,
    ) -> None:
        super().__init__(message)
        self.usage: dict[str, int] = dict(usage) if usage else {}
        self.incomplete_details = incomplete_details


@runtime_checkable
class SubloopModelClient(Protocol):
    """Protocol for Layer-1 injected multi-turn sub-loop model clients."""

    def complete_turn(self, request: SubloopTurnRequest) -> SubloopTurnResponse: ...

    def close(self) -> None: ...


class SubloopModelClientFactory(Protocol):
    """Factory protocol creating a SubloopModelClient from provider parameters."""

    def __call__(
        self,
        *,
        provider: str,
        model: str,
        base_url: str | None,
        api_key_env: str | None = None,
        api_key: str | None = None,
        timeout_s: float = ...,
        reasoning_effort: str | None = None,
    ) -> SubloopModelClient: ...


def _extract_assistant_text(output_items: Sequence[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for item in output_items:
        if item.get("type") != "message":
            continue
        for part in item.get("content") or []:
            if isinstance(part, dict) and part.get("type") in {"output_text", "text"}:
                text = part.get("text")
                if isinstance(text, str):
                    chunks.append(text)
    return "".join(chunks).strip()


def _aggregate_turn_usage(
    attempts: Sequence[dict[str, Any]],
    fallback_usage: dict[str, Any] | None,
) -> dict[str, int]:
    totals = {
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "exchanges": 0,
    }
    recorded = False
    for att in attempts:
        if not isinstance(att, dict):
            continue
        raw_usage = att.get("raw_usage")
        if isinstance(raw_usage, dict) and raw_usage:
            norm = normalize_usage(raw_usage)
            totals["exchanges"] += 1
            totals["input_tokens"] += int(norm.get("input_tokens") or 0)
            totals["cached_tokens"] += int(norm.get("cached_tokens") or 0)
            totals["output_tokens"] += int(norm.get("output_tokens") or 0)
            totals["reasoning_tokens"] += int(norm.get("reasoning_tokens") or 0)
            recorded = True
    if not recorded and isinstance(fallback_usage, dict) and fallback_usage:
        norm = normalize_usage(fallback_usage)
        totals["exchanges"] += 1
        totals["input_tokens"] += int(norm.get("input_tokens") or 0)
        totals["cached_tokens"] += int(norm.get("cached_tokens") or 0)
        totals["output_tokens"] += int(norm.get("output_tokens") or 0)
        totals["reasoning_tokens"] += int(norm.get("reasoning_tokens") or 0)
    return totals


def _decode_tool_calls(output_items: Sequence[dict[str, Any]]) -> tuple[SubloopToolCall, ...]:
    calls: list[SubloopToolCall] = []
    for item in output_items:
        if item.get("type") != "function_call":
            continue
        raw_args = item.get("arguments", "{}")
        args_json = (
            raw_args
            if isinstance(raw_args, str)
            else json.dumps(raw_args, ensure_ascii=False)
        )
        calls.append(
            SubloopToolCall(
                call_id=str(item.get("call_id") or ""),
                name=str(item.get("name") or ""),
                arguments_json=args_json,
            )
        )
    return tuple(calls)


class RuntimeSubloopModelClient:
    """Layer-1 SubloopModelClient backed by ``ModelClient`` and Responses API."""

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        request_path: str = "/v1/responses",
        owns_client: bool = True,
    ) -> None:
        self._client = client
        self._model = model
        self._api_key = api_key
        self._reasoning_effort = reasoning_effort
        self._request_path = request_path
        self._owns_client = owns_client

    def _build_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _build_body(self, request: SubloopTurnRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._model,
            "stream": True,
            "store": False,
            "instructions": request.instructions,
            "tools": list(request.tools),
            "tool_choice": request.tool_choice,
            "parallel_tool_calls": True,
            "max_output_tokens": request.max_output_tokens,
            "input": list(request.input_items),
        }
        if request.previous_response_id:
            body["previous_response_id"] = request.previous_response_id
        if self._reasoning_effort:
            body["reasoning"] = {"effort": self._reasoning_effort}
        return body

    def complete_turn(self, request: SubloopTurnRequest) -> SubloopTurnResponse:
        attempts: list[dict[str, Any]] = []
        payload: dict[str, Any] | None = None
        body = self._build_body(request)
        headers = self._build_headers()

        try:
            reply = self._client.request(
                body,
                headers=headers,
                request_path=self._request_path,
                attempts=attempts,
            )
            if not 200 <= reply.status < 300:
                detail = reply.body.decode(errors="replace")[:400]
                turn_usage = _aggregate_turn_usage(attempts, None)
                raise SubloopTurnError(
                    f"subloop model HTTP {reply.status}: {detail}",
                    usage=turn_usage,
                )
            payload = extract_terminal_response(reply.body)
            if not payload:
                turn_usage = _aggregate_turn_usage(attempts, None)
                raise SubloopTurnError(
                    "subloop received empty or unparseable model response",
                    usage=turn_usage,
                )
        except SubloopTurnError:
            raise
        except Exception as exc:
            turn_usage = _aggregate_turn_usage(attempts, None)
            raise SubloopTurnError(str(exc), usage=turn_usage) from exc

        turn_usage = _aggregate_turn_usage(
            attempts,
            payload.get("usage") if isinstance(payload, dict) else None,
        )
        resp_status = payload.get("status")
        resp_error = payload.get("error")
        if resp_status == "failed" or resp_error is not None:
            detail = (
                resp_error
                if isinstance(resp_error, dict)
                else {"message": str(resp_error or "response failed")}
            )
            raise SubloopTurnError(
                f"subloop provider response failed ({detail.get('code') or resp_status}): "
                f"{detail.get('message') or detail}",
                usage=turn_usage,
            )
        if resp_status == "incomplete":
            inc = payload.get("incomplete_details")
            raise SubloopTurnError(
                f"subloop response incomplete: {inc}",
                usage=turn_usage,
                incomplete_details=inc,
            )

        output_items = tuple(
            item for item in (payload.get("output") or []) if isinstance(item, dict)
        )
        resp_id = payload.get("id")
        return SubloopTurnResponse(
            response_id=str(resp_id) if isinstance(resp_id, str) and resp_id else None,
            output_items=output_items,
            tool_calls=_decode_tool_calls(output_items),
            assistant_text=_extract_assistant_text(output_items),
            usage=turn_usage,
        )

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            close_fn = getattr(self._client, "close", None)
            if callable(close_fn):
                close_fn()


def create_runtime_subloop_client(
    *,
    provider: str = "passthrough.responses",
    model: str,
    base_url: str | None = None,
    api_key_env: str | None = None,
    api_key: str | None = None,
    timeout_s: float = 300.0,
    reasoning_effort: str | None = None,
    image_format: str | None = None,
    max_retries: int = 2,
    retry_backoff_initial_s: float = 2.0,
    tracer: Any = None,
    client: Any | None = None,
) -> RuntimeSubloopModelClient:
    """Create a ``RuntimeSubloopModelClient`` wrapping a Layer-1 ``ModelClient``."""
    resolved_key = api_key if api_key is not None else (os.environ.get(api_key_env) if api_key_env else None)
    if client is not None:
        return RuntimeSubloopModelClient(
            client=client,
            model=model,
            api_key=resolved_key,
            reasoning_effort=reasoning_effort,
            owns_client=False,
        )
    adapter = build_provider_adapter(provider, client_protocol="responses")
    model_client = ModelClient(
        base_url or "",
        adapter=adapter,
        protocol=ResponsesProtocol(),
        image_format=image_format,
        request_timeout_s=timeout_s,
        max_retries=max_retries,
        retry_backoff_initial_s=retry_backoff_initial_s,
        tracer=tracer,
    )
    return RuntimeSubloopModelClient(
        client=model_client,
        model=model,
        api_key=resolved_key,
        reasoning_effort=reasoning_effort,
        owns_client=True,
    )


__all__ = [
    "RuntimeSubloopModelClient",
    "SubloopModelClient",
    "SubloopModelClientFactory",
    "SubloopToolCall",
    "SubloopTurnError",
    "SubloopTurnRequest",
    "SubloopTurnResponse",
    "create_runtime_subloop_client",
]
