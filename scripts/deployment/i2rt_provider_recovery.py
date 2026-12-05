"""Deployment-only Responses recovery. No tools execute until a whole response is received.

Retries require an operator command matching this request and failed attempt.
The original agent connection stays open with SSE comments; no core session replay.
"""

import gzip
import json
import queue
import threading
import time
import uuid
from pathlib import Path

import httpx

RETRY_HTTP = {408, 429, 500, 502, 503, 504}


def atomic(path, value):
    temp = path.with_suffix(".new")
    temp.write_text(json.dumps(value, ensure_ascii=False))
    temp.replace(path)


def inspect_response(status, body):
    if status >= 400:
        return f"HTTP {status}", status in RETRY_HTTP
    events = []
    for line in body.splitlines():
        if line.startswith(b"data:"):
            try:
                events.append(json.loads(line[5:].strip()))
            except ValueError:
                pass
    if not events:
        try:
            events = [json.loads(body)]
        except ValueError:
            pass
    for event in events:
        if event.get("type") in ("error", "response.failed", "response.incomplete") or event.get("status") in (
            "failed",
            "incomplete",
        ):
            error = event.get("error") or event.get("response", {}).get("error") or {}
            code = str(error.get("code") or error.get("type") or event.get("type"))
            return code, code in ("server_error", "rate_limit_exceeded", "overloaded_error")
    if any(e.get("type") == "response.completed" or e.get("status") == "completed" for e in events):
        return None, False
    return "incomplete_response_stream", True


class ProviderRecovery:
    def __init__(self, root, gate, request_func=None):
        self.root, self.gate = Path(root), gate
        self.request_func = request_func or self.fetch
        self.serial = threading.Lock()

    @staticmethod
    def fetch(target, headers, payload):
        with httpx.Client(trust_env=False, timeout=httpx.Timeout(90, connect=15)) as client:
            with client.stream("POST", target, headers=headers, content=payload) as response:
                chunks, size = [], 0
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > 64 * 1024 * 1024:
                        raise ValueError("Provider response exceeded 64 MiB")
                    chunks.append(chunk)
                return response.status_code, b"".join(chunks)

    def run(self, target, headers, payload, heartbeat, deliver, record):
        # Codex can issue multiple requests; never overlap retry ownership or journal writes.
        if not self.serial.acquire(blocking=False):
            raise RuntimeError("Concurrent model requests are not supported by recovery")
        ident = uuid.uuid4().hex
        attempt, started = 0, time.time()
        archive = self.root / "agent/provider-attempts" / ident
        archive.mkdir(parents=True, exist_ok=True)
        (archive / "request.json.gz").write_bytes(gzip.compress(payload))
        state = dict(request_id=ident, attempt=0, started_at=started, status="requesting", http_status=None, error=None)

        def publish(**values):
            state.update(values, observed_monotonic_s=time.monotonic())
            atomic(self.root / "provider-state.json", state)

        try:
            while True:
                attempt += 1
                publish(
                    status="requesting", attempt=attempt, attempt_started_at=time.time(), error=None, http_status=None
                )
                outcome = queue.Queue()

                def work(outcome=outcome):
                    try:
                        outcome.put(self.request_func(target, headers, payload))
                    except Exception as exc:
                        outcome.put(exc)

                threading.Thread(target=work, daemon=True).start()
                while True:
                    try:
                        result = outcome.get(timeout=0.5)
                        break
                    except queue.Empty:
                        publish()
                        heartbeat()
                if isinstance(result, Exception):
                    status, body = None, b""
                    error = type(result).__name__
                    retryable = isinstance(result, (httpx.TransportError, TimeoutError))
                else:
                    status, body = result
                    error, retryable = inspect_response(status, body)
                record.update(status=status, upstream_attempts=attempt)
                (archive / f"{attempt:03}.response.gz").write_bytes(gzip.compress(body))
                receipt = dict(
                    request_id=ident,
                    attempt=attempt,
                    time=time.time(),
                    http_status=status,
                    error=error,
                    retryable=retryable,
                )
                with (self.root / "provider-events.jsonl").open("a") as stream:
                    stream.write(json.dumps(receipt) + "\n")
                if error is None:
                    # All previous partial tool deltas remained buffered; only this complete response is forwarded.
                    deliver(body)
                    publish(status="completed", finished_at=time.time(), http_status=status)
                    return True
                publish(
                    status="waiting_retry" if retryable else "failed",
                    http_status=status,
                    error=error,
                    failed_at=time.time(),
                )
                if not retryable:
                    record["error"] = error
                    deliver(
                        (
                            "event: error\ndata: "
                            + json.dumps(
                                {
                                    "type": "error",
                                    "error": {"type": "provider_error", "message": f"Provider failed: {error}"},
                                }
                            )
                            + "\n\n"
                        ).encode()
                    )
                    return False
                self.gate.set_recovery(True)
                while True:
                    heartbeat()
                    publish()
                    command = self.root / "provider-command.json"
                    if command.exists():
                        action = json.loads(command.read_text())
                        if (
                            action.get("request_id") == ident
                            and action.get("attempt") == attempt
                            and action.get("action") == "retry"
                        ):
                            with self.gate.lock:
                                self.gate.refresh()
                                if not self.gate.paused:
                                    break
                    time.sleep(0.5)
                self.gate.set_recovery(False)
        except (BrokenPipeError, ConnectionResetError):
            record["error"] = "client_disconnected"
            publish(status="disconnected", error="Agent connection closed; cannot retry in place")
            return False
        finally:
            self.serial.release()
