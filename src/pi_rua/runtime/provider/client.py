"""Upstream model calls, context preparation and bounded exchange retries."""

from __future__ import annotations

import json
import random
import threading
import time
from typing import Any

import httpx

from pi_rua.runtime.context import ContextManager, PreparedContext
from pi_rua.runtime.context.history import create_context_policy
from pi_rua.runtime.provider.contracts import (
    EncodedRequest,
    ModelProtocol,
    ModelResponse,
    ProviderAdapter,
    RequestValidatingAdapter,
    SessionAdapter,
)
from pi_rua.runtime.provider.image_encoding import encode_for_provider
from pi_rua.runtime.provider.protocols.responses import ResponsesProtocol
from pi_rua.runtime.provider.recording.exchanges import response_error_detail
from pi_rua.runtime.provider.registry import (
    build_provider_adapter,
    validate_provider_profile,
)
from pi_rua.runtime.provider.transport import ModelRequestCancelled, ModelTransport
from pi_rua.runtime.telemetry.logging import get_logger
from pi_rua.runtime.transport.errors import HttpCallError
from pi_rua.runtime.transport.http import HttpTransport

logger = get_logger("provider.client")

TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
NON_RETRYABLE_RESPONSE_ERROR_CODES = frozenset({
    "context_length_exceeded",
    "invalid_request_error",
    "invalid_request",
    "authentication_error",
    "invalid_api_key",
    "permission_error",
    "permission_denied",
    "insufficient_quota",
    "billing_hard_limit_reached",
    "model_not_found",
    "not_found_error",
    "content_policy_violation",
    "unsupported_parameter",
    "invalid_value",
})
DEFAULT_RETRYABLE_EXCEPTIONS: tuple[type[Exception], ...] = (
    httpx.HTTPError,
    OSError,
    TimeoutError,
)


def _is_retryable_response_failure(failure: dict[str, Any] | None) -> bool:
    if not failure:
        return False
    code = str(failure.get("code") or "").strip().lower()
    err_type = str(failure.get("type") or "").strip().lower()
    return (
        code not in NON_RETRYABLE_RESPONSE_ERROR_CODES
        and err_type not in NON_RETRYABLE_RESPONSE_ERROR_CODES
    )


class ModelClient:
    """Request a model without starting an HTTP server or sharing role state."""

    def __init__(
        self,
        base_url: str,
        *,
        adapter: ProviderAdapter | None = None,
        protocol: ModelProtocol | None = None,
        context_manager: ContextManager | None = None,
        image_format: str | None = None,
        request_timeout_s: float = 600,
        max_retries: int = 0,
        retry_backoff_initial_s: float = 2,
        retry_http_errors: bool = True,
        retry_response_errors: bool = True,
        retryable_exceptions: tuple[type[Exception], ...] = DEFAULT_RETRYABLE_EXCEPTIONS,
        tracer=None,
    ) -> None:
        if request_timeout_s <= 0 or max_retries < 0 or retry_backoff_initial_s < 0:
            raise ValueError("Invalid provider request timeout/retry budget")
        self.base_url = base_url.rstrip("/")
        self._image_format = image_format
        self.protocol = protocol or ResponsesProtocol()
        self.adapter = adapter or build_provider_adapter(
            f"passthrough.{self.protocol.name}", client_protocol=self.protocol.name
        )
        profile = validate_provider_profile(
            self.adapter.profile_name, client_protocol=self.protocol.name
        )
        if profile.upstream_protocol == "messages":
            from pi_rua.runtime.provider.protocols.messages import (
                response_failure,
                response_usage,
            )
        elif profile.upstream_protocol == "chat_completions":
            from pi_rua.runtime.provider.protocols.chat_completions import (
                response_failure,
                response_usage,
            )
        else:
            from pi_rua.runtime.provider.protocols.responses import (
                response_failure,
                response_usage,
            )
        self._response_failure = response_failure
        self._response_usage = response_usage
        self.context_manager = context_manager or ContextManager(
            create_context_policy("identity")
        )
        self._transport = HttpTransport(
            timeout_s=request_timeout_s, trust_env=True, tracer=tracer
        )
        self._model_transport = ModelTransport(timeout_s=request_timeout_s, tracer=tracer)
        self._cancelled = threading.Event()
        self._session = (
            self.adapter.open_session(self._transport, self.base_url)
            if isinstance(self.adapter, SessionAdapter)
            else None
        )
        self._max_retries = max_retries
        self._retry_backoff_initial_s = retry_backoff_initial_s
        self._retry_http_errors = retry_http_errors
        self._retry_response_errors = retry_response_errors
        self._retryable_exceptions = retryable_exceptions

    def prepare_request(
        self,
        request: dict[str, Any],
        *,
        preserve_history: bool = False,
        thread_id: str = "",
    ) -> tuple[PreparedContext, EncodedRequest]:
        if self._cancelled.is_set():
            raise ModelRequestCancelled("Model request cancelled")
        self.protocol.validate_context(self.context_manager)
        if isinstance(self.adapter, RequestValidatingAdapter):
            self.adapter.validate_request(request)
        prepared = self.context_manager.prepare(
            request, preserve_history=preserve_history, wire_format=self.protocol.name, thread_id=thread_id
        )
        return prepared, encode_for_provider(self.adapter, prepared.effective, self._image_format)

    def request(
        self,
        body: dict[str, Any],
        *,
        headers: dict[str, str],
        request_path: str | None = None,
        attempts: list | None = None,
    ) -> ModelResponse:
        """Run one direct request with this role's context, adapter, and retry policy."""
        _, encoded = self.prepare_request(body)
        exchange: dict[str, Any] = {
            "provider_attempts": attempts if attempts is not None else [],
            "_decode_state": encoded.decode_state,
        }
        self.prepare_wire(encoded.body, headers, exchange)
        status, response_headers, response = self.send(
            target=self.adapter.target_url(
                self.base_url, request_path or f"/{self.protocol.name}"
            ),
            request_bytes=_encode_json(encoded.body),
            headers=headers,
            exchange=exchange,
        )
        if 200 <= status < 300 and not exchange.get("response_error"):
            response = self.adapter.decode_response(response, encoded.decode_state).body
        if self._cancelled.is_set():
            raise ModelRequestCancelled("Model request cancelled")
        return ModelResponse(
            status, response_headers, response, tuple(exchange["provider_attempts"])
        )

    def prepare_wire(self, body: dict, headers: dict, exchange: dict) -> None:
        if self._cancelled.is_set():
            raise ModelRequestCancelled("Model request cancelled")
        if self._session is not None:
            self._session.prepare_request(body, headers, exchange)

    def send(
        self,
        *,
        target: str,
        request_bytes: bytes,
        headers: dict[str, str],
        exchange: dict[str, Any] | None = None,
    ) -> tuple[int, Any, bytes]:
        try:
            return self._send(
                target=target,
                request_bytes=request_bytes,
                headers=headers,
                exchange=exchange,
            )
        finally:
            if self._session is not None:
                self._session.finish_request(exchange)

    def _send(
        self,
        *,
        target: str,
        request_bytes: bytes,
        headers: dict[str, str],
        exchange: dict[str, Any] | None = None,
    ) -> tuple[int, Any, bytes]:
        """Retry one fixed body only before any bytes reach its consumer."""
        attempts = exchange["provider_attempts"] if exchange is not None else []
        for attempt in range(self._max_retries + 1):
            if self._cancelled.is_set():
                raise ModelRequestCancelled("Model request cancelled")
            started_at = time.monotonic()
            from pi_rua.runtime.provider.recording.metrics import LiveTiming
            emit = exchange.get('_metrics') if exchange is not None else None
            timing = LiveTiming(emit, attempt + 1)
            if emit:
                emit('request_started', attempt + 1, request_started=time.time())
            try:
                options = {} if self._retry_http_errors else {"raise_http_errors": True}
                status, response_headers, body = _send_provider_request(
                    self._model_transport,
                    target,
                    request_bytes=request_bytes,
                    headers=_headers_for_attempt(headers, attempt),
                    timing=timing,
                    **options,
                )
            except Exception as exc:
                cancelled_response = exc.response if isinstance(exc, ModelRequestCancelled) else None
                attempts.append(
                    {
                        "attempt": attempt + 1,
                        "timing": dict(timing),
                        "status": cancelled_response.status_code if cancelled_response is not None else None,
                        "elapsed_s": round(time.monotonic() - started_at, 3),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                if emit:
                    emit('request_finished', attempt + 1, status='error',
                         error_category=type(exc).__name__, timing=dict(timing),
                         raw_usage=timing.get('raw_usage'), usage_available=bool(timing.get('raw_usage')))
                is_transient_http_exc = (
                    isinstance(exc, HttpCallError)
                    and self._retry_http_errors
                    and exc.status in TRANSIENT_HTTP_STATUSES
                )
                is_retryable_exc = is_transient_http_exc or (
                    not isinstance(exc, HttpCallError)
                    and isinstance(exc, self._retryable_exceptions)
                )
                if (
                    self._cancelled.is_set()
                    or isinstance(exc, ModelRequestCancelled)
                    or attempt >= self._max_retries
                    or not is_retryable_exc
                ):
                    raise
                self._wait_before_retry(attempt, "transport error")
                continue
            record = {
                "attempt": attempt + 1,
                "timing": dict(timing),
                "status": status,
                "elapsed_s": round(time.monotonic() - started_at, 3),
            }
            if request_id := _header_value(response_headers, "x-request-id"):
                record["request_id"] = request_id
            failure = (
                self._response_failure(body)
                if self._retry_response_errors
                and exchange is not None
                and 200 <= status < 300
                else None
            )
            if failure:
                record["response_error"] = failure
                record["error"] = f"{failure['code']}: {failure['message']}"
            elif not 200 <= status < 300:
                if detail := response_error_detail(body, max_chars=500):
                    record["error"] = detail
            raw_usage = self._response_usage(body) or timing.get('raw_usage')
            record['raw_usage'] = raw_usage
            record['usage_available'] = bool(raw_usage)
            attempts.append(record)
            if emit:
                emit('request_finished', attempt + 1, raw=body, raw_usage=raw_usage,
                     usage_available=bool(raw_usage), status='completed' if 200 <= status < 300 and not failure else 'error',
                     http_status=status, error_category=record.get('error'), timing=dict(timing),
                     elapsed_s=record['elapsed_s'], provider_response_id=timing.get('provider_response_id'))
            if self._cancelled.is_set():
                raise ModelRequestCancelled("Model request cancelled")
            succeeded = 200 <= status < 300 and failure is None
            retryable_status = _is_retryable_response_failure(failure) or (
                self._retry_http_errors and status in TRANSIENT_HTTP_STATUSES
            )
            if succeeded or not retryable_status or attempt >= self._max_retries:
                if failure and exchange is not None:
                    exchange["response_error"] = failure
                    exchange["error"] = record["error"]
                if attempt:
                    logger.info(
                        "Provider request %s after %d retries",
                        "completed" if succeeded else "failed",
                        attempt,
                    )
                return status, response_headers, body
            self._wait_before_retry(
                attempt,
                failure["code"] if failure else f"HTTP {status}",
                response_headers=response_headers,
                status=status,
            )
        raise RuntimeError("provider retry loop ended unexpectedly")

    def cancel(self) -> None:
        """Cancel model I/O and retry waits; adapter preparation still drains."""
        self._cancelled.set()
        self._model_transport.cancel()

    def close(self) -> None:
        self.cancel()
        # Retain adapter resources if model shutdown fails, so cleanup can be
        # retried without racing an unfinished request's finish_request callback.
        self._model_transport.close()
        try:
            if self._session is not None:
                self._session.close()
        finally:
            self._transport.close()

    def _wait_before_retry(
        self,
        attempt: int,
        reason: str,
        *,
        response_headers: Any = None,
        status: int | None = None,
    ) -> None:
        base_delay = min(self._retry_backoff_initial_s * (2**attempt), 90.0)
        header_delay = _rate_limit_delay_s(response_headers) if status == 429 else 0.0
        delay_s = max(base_delay, header_delay)
        if delay_s > 0:
            # Add randomized jitter on HTTP 429 so concurrent workers don't stampede on the exact same second
            jitter_max = min(5.0, max(1.0, delay_s * 0.25)) if status == 429 else min(1.0, delay_s * 0.1)
            delay_s += random.uniform(0.0, jitter_max)
        logger.warning(
            "Provider request failed (%s); retry %d/%d in %.1fs",
            reason,
            attempt + 1,
            self._max_retries,
            delay_s,
        )
        if self._cancelled.wait(delay_s):
            raise ModelRequestCancelled("Model request cancelled")


def _encode_json(value: dict[str, Any]) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def _send_provider_request(
    transport: ModelTransport,
    target: str,
    *,
    request_bytes: bytes,
    headers: dict[str, str],
    raise_http_errors: bool = False,
    timing: dict | None = None,
) -> tuple[int, Any, bytes]:
    # HTTPX consumes the complete response and rejects truncated Content-Length bodies.
    response = transport.request(
        "POST",
        target,
        content=request_bytes,
        headers=headers,
        check=raise_http_errors,
        **({"timing": timing} if timing is not None else {}),
    )
    # Keep original casing for persisted provider headers and diagnostics.
    return (
        response.status_code,
        {
            key.decode("latin-1"): value.decode("latin-1")
            for key, value in response.headers.raw
        },
        response.content,
    )


def _headers_for_attempt(headers: dict[str, str], attempt: int) -> dict[str, str]:
    if attempt == 0:
        return headers
    return {
        key: value
        for key, value in headers.items()
        if key.lower() != "x-client-request-id"
    }


def _header_value(headers: Any, name: str) -> str | None:
    for key, value in headers.items():
        if key.lower() == name:
            return str(value)
    return None


def _rate_limit_delay_s(headers: Any) -> float:
    """Extract server-advised sleep seconds from Retry-After or X-Ratelimit-Reset headers."""
    if not headers:
        return 0.0
    wait_s = 0.0
    if raw_retry := _header_value(headers, "retry-after"):
        try:
            wait_s = max(wait_s, float(raw_retry.strip()))
        except ValueError:
            pass
    if raw_reset := _header_value(headers, "x-ratelimit-reset"):
        try:
            reset_val = float(raw_reset.strip())
            # Epoch timestamp (seconds or ms) vs relative seconds
            if reset_val > 1_000_000_000_000:
                reset_val /= 1000.0
            delta = (reset_val - time.time()) if reset_val > 1_000_000_000 else reset_val
            if 0 < delta <= 300:
                wait_s = max(wait_s, delta)
        except ValueError:
            pass
    return min(wait_s, 120.0)
