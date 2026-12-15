"""LF-only JSONL RPC subprocess transport for `@earendil-works/pi-coding-agent`."""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pi_rua.runtime.telemetry.logging import get_logger

logger = get_logger("pi_agent.transport")

_EOF_SENTINEL = object()
_STDERR_MAX_LINES = 256
_READ_CHUNK_BYTES = 65536


class PiRpcError(RuntimeError):
    """Base error for Pi RPC transport or command failures."""


class PiRpcTimeoutError(PiRpcError, TimeoutError):
    """Raised when a Pi RPC command or handshake exceeds its deadline."""


class PiRpcClosedError(PiRpcError):
    """Raised when the Pi subprocess terminates before completing an RPC operation."""


@dataclass
class _PendingCommand:
    event: threading.Event
    response: dict[str, Any] | None = None
    error: Exception | None = None


def parse_lf_jsonl_buffer(buf: bytearray) -> list[str]:
    """Extract complete LF-delimited lines from *buf* without splitting on U+2028/U+2029."""
    lines: list[str] = []
    start = 0
    while True:
        idx = buf.find(b"\n", start)
        if idx == -1:
            break
        raw_line = bytes(buf[start:idx])
        if raw_line.endswith(b"\r"):
            raw_line = raw_line[:-1]
        if raw_line:
            lines.append(raw_line.decode("utf-8", errors="replace"))
        start = idx + 1
    if start > 0:
        del buf[:start]
    return lines


class PiRpcTransport:
    """Manage a `pi --mode rpc` child process over strict LF-only JSONL stdio."""

    def __init__(
        self,
        argv: Sequence[str],
        *,
        cwd: str,
        env: Mapping[str, str],
    ) -> None:
        self._argv = tuple(argv)
        self._cwd = cwd
        self._env = dict(env)
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[str, _PendingCommand] = {}
        self._seq = 0
        self._events: queue.Queue[Any] = queue.Queue()
        self._stderr_lines: deque[str] = deque(maxlen=_STDERR_MAX_LINES)
        self._stderr_lock = threading.Lock()
        self._closed = False
        self._eof_seen = False
        self._close_lock = threading.Lock()

        self._proc = subprocess.Popen(
            list(self._argv),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self._cwd,
            env=self._env,
            bufsize=0,
            start_new_session=(os.name != "nt"),
        )
        self._stdout_thread = threading.Thread(
            target=self._read_stdout_loop,
            name="pi-rpc-stdout",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._read_stderr_loop,
            name="pi-rpc-stderr",
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

    @property
    def pid(self) -> int:
        return self._proc.pid

    @property
    def returncode(self) -> int | None:
        return self._proc.poll()

    def stderr_tail(self, max_chars: int = 2000) -> str:
        with self._stderr_lock:
            joined = "\n".join(self._stderr_lines).strip()
        if len(joined) > max_chars:
            return joined[-max_chars:]
        return joined

    def _fail_pending(self, error: Exception) -> None:
        with self._pending_lock:
            self._eof_seen = True
            pending = list(self._pending.values())
            self._pending.clear()
        for waiter in pending:
            waiter.error = error
            waiter.event.set()

    def _read_stdout_loop(self) -> None:
        stdout = self._proc.stdout
        buf = bytearray()
        try:
            if stdout is not None:
                fd = stdout.fileno()
                while True:
                    chunk = os.read(fd, _READ_CHUNK_BYTES)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    for line in parse_lf_jsonl_buffer(buf):
                        self._handle_line(line)
                if buf:
                    trailing = bytes(buf).rstrip(b"\r").decode("utf-8", errors="replace").strip()
                    if trailing:
                        self._handle_line(trailing)
        except Exception as exc:
            logger.debug("Pi RPC stdout reader stopped with error: %s", exc)
        finally:
            rc = self._proc.poll()
            tail = self.stderr_tail(600)
            detail = f" (exit={rc})" if rc is not None else ""
            if tail:
                detail += f": {tail}"
            self._fail_pending(PiRpcClosedError(f"Pi RPC process closed stdout{detail}"))
            self._events.put(_EOF_SENTINEL)

    def _read_stderr_loop(self) -> None:
        stderr = self._proc.stderr
        buf = bytearray()
        try:
            if stderr is not None:
                fd = stderr.fileno()
                while True:
                    chunk = os.read(fd, _READ_CHUNK_BYTES)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    for line in parse_lf_jsonl_buffer(buf):
                        with self._stderr_lock:
                            self._stderr_lines.append(line)
                if buf:
                    trailing = bytes(buf).rstrip(b"\r").decode("utf-8", errors="replace").strip()
                    if trailing:
                        with self._stderr_lock:
                            self._stderr_lines.append(trailing)
        except Exception as exc:
            logger.debug("Pi RPC stderr reader stopped with error: %s", exc)

    def _handle_line(self, line: str) -> None:
        try:
            payload = json.loads(line)
        except ValueError:
            logger.warning("Ignoring non-JSON line on Pi RPC stdout: %.200s", line)
            return
        if not isinstance(payload, dict):
            return
        if payload.get("type") == "response":
            cmd_id = payload.get("id")
            if isinstance(cmd_id, str):
                with self._pending_lock:
                    waiter = self._pending.pop(cmd_id, None)
                if waiter is not None:
                    waiter.response = payload
                    waiter.event.set()
                    return
        self._events.put(payload)

    def send_command(
        self,
        command: dict[str, Any],
        *,
        timeout_s: float | None = 30.0,
    ) -> dict[str, Any]:
        """Send an RPC command and wait for its correlated `response` envelope."""
        waiter = _PendingCommand(event=threading.Event())
        with self._pending_lock:
            if self._eof_seen or self._closed:
                raise PiRpcClosedError("Pi RPC transport is already closed")
            self._seq += 1
            cmd_id = str(command.get("id") or f"rpc_{self._seq}")
            self._pending[cmd_id] = waiter

        payload = dict(command)
        payload["id"] = cmd_id
        encoded = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")

        try:
            with self._write_lock:
                stdin = self._proc.stdin
                if stdin is None or stdin.closed:
                    raise PiRpcClosedError("Pi RPC stdin is closed")
                stdin.write(encoded)
                stdin.flush()
        except BaseException as exc:
            with self._pending_lock:
                self._pending.pop(cmd_id, None)
            if isinstance(exc, PiRpcError):
                raise
            raise PiRpcClosedError(f"Failed to write Pi RPC command {command.get('type')!r}: {exc}") from exc

        if not waiter.event.wait(timeout=timeout_s):
            with self._pending_lock:
                self._pending.pop(cmd_id, None)
            tail = self.stderr_tail(600)
            suffix = f"; stderr: {tail}" if tail else ""
            raise PiRpcTimeoutError(
                f"Timed out waiting {timeout_s}s for Pi RPC response to {command.get('type')!r}{suffix}"
            )
        if waiter.error is not None:
            raise waiter.error
        assert waiter.response is not None
        return waiter.response

    def call(
        self,
        command: dict[str, Any],
        *,
        timeout_s: float | None = 30.0,
    ) -> dict[str, Any]:
        """Send an RPC command and require `success: true`, returning its `data` payload."""
        resp = self.send_command(command, timeout_s=timeout_s)
        if not resp.get("success"):
            err = resp.get("error") or f"Pi RPC command {command.get('type')!r} failed"
            raise PiRpcError(str(err))
        data = resp.get("data")
        return data if isinstance(data, dict) else {}

    def get_state(self, *, timeout_s: float = 60.0) -> dict[str, Any]:
        return self.call({"type": "get_state"}, timeout_s=timeout_s)

    def prompt(self, message: str, *, timeout_s: float | None = 60.0) -> dict[str, Any]:
        return self.call({"type": "prompt", "message": message}, timeout_s=timeout_s)

    def abort(self) -> None:
        """Best-effort, thread-safe non-blocking abort command."""
        try:
            with self._pending_lock:
                if self._eof_seen or self._closed:
                    return
                self._seq += 1
                cmd_id = f"rpc_abort_{self._seq}"
            encoded = (
                json.dumps({"id": cmd_id, "type": "abort"}, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            with self._write_lock:
                stdin = self._proc.stdin
                if stdin is not None and not stdin.closed:
                    stdin.write(encoded)
                    stdin.flush()
        except Exception as exc:
            logger.debug("Ignoring error sending Pi RPC abort: %s", exc)

    def next_event(self, *, timeout_s: float | None = None) -> tuple[bool, dict[str, Any] | None]:
        """Return `(is_eof, event_dict_or_none_on_timeout)` from the RPC event queue."""
        try:
            item = self._events.get(timeout=timeout_s)
        except queue.Empty:
            return (False, None)
        if item is _EOF_SENTINEL:
            return (True, None)
        return (False, item)

    def close(self, *, grace_timeout_s: float = 5.0) -> None:
        """Idempotently shut down the Pi subprocess and join reader threads."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True

        # 1. Close stdin to trigger graceful RPC EOF shutdown.
        with self._write_lock:
            stdin = self._proc.stdin
            if stdin is not None and not stdin.closed:
                try:
                    stdin.close()
                except OSError as exc:
                    logger.debug("Ignoring error closing Pi stdin: %s", exc)

        # 2. Wait briefly for clean exit, then escalate to SIGTERM -> SIGKILL.
        try:
            self._proc.wait(timeout=max(0.1, grace_timeout_s))
        except subprocess.TimeoutExpired:
            self._signal_process_group(signal.SIGTERM)
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._signal_process_group(signal.SIGKILL)
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    logger.warning("Pi subprocess pid=%s did not exit after SIGKILL", self._proc.pid)

        for stream in (self._proc.stdout, self._proc.stderr):
            if stream is not None and not stream.closed:
                try:
                    stream.close()
                except OSError as exc:
                    logger.debug("Ignoring error closing Pi stdio pipe: %s", exc)

        self._stdout_thread.join(timeout=2.0)
        self._stderr_thread.join(timeout=2.0)

    def _signal_process_group(self, sig: signal.Signals) -> None:
        try:
            if os.name != "nt":
                os.killpg(self._proc.pid, sig)
            else:
                self._proc.terminate() if sig == signal.SIGTERM else self._proc.kill()
        except ProcessLookupError:
            return
        except OSError as exc:
            logger.debug("Failed sending %s to Pi process group %s: %s", sig.name, self._proc.pid, exc)
