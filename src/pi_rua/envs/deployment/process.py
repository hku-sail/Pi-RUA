"""Own exact process groups and wait for structured service identity."""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

import httpx

# Bounded post-SIGKILL reap budget (<= 2.0s so worst-case OwnedProcess.close()
# fits strictly inside manager.py's shared join_budget_s and Ray's 30s cancel grace).
_POST_KILL_REAP_S = 2.0


def clean_python_env(
    base_env: Mapping[str, str] | None = None,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build an isolated Python subprocess environment without empty ``PYTHONPATH``.

    Strips any inherited ``PYTHONPATH`` from ``base_env`` so host source trees never
    leak into child runtimes, preserves a non-empty ``PYTHONPATH`` only when explicitly
    provided in ``overrides``, and sets ``PYTHONNOUSERSITE=1`` and ``PYTHONSAFEPATH=1``.
    """
    env = dict(os.environ if base_env is None else base_env)
    env.pop("PYTHONPATH", None)
    if overrides:
        for key, val in overrides.items():
            key_s = str(key)
            val_s = str(val)
            if key_s == "PYTHONPATH" and not val_s:
                continue
            env[key_s] = val_s
    env["PYTHONNOUSERSITE"] = "1"
    env.setdefault("PYTHONSAFEPATH", "1")
    return env


def enable_child_reaping():
    """CLI-only Linux ownership: reap orphaned native helpers after their leader exits."""
    if sys.platform == 'linux':
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), 'Cannot enable deployment child reaping')


@contextmanager
def cancellation_signals():
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    previous = {}
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, interrupt)
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def _shield_spawn():
    """Defer SIGTERM/SIGINT across Popen registration so a signal cannot orphan a child session."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    received: list[int] = []
    previous: dict[int, Any] = {}

    def _record(signum, _frame):
        received.append(signum)

    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, _record)
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if received:
        handler = previous.get(received[0])
        if callable(handler):
            handler(received[0], None)
        elif handler == signal.SIG_DFL:
            os.kill(os.getpid(), received[0])


def gpu_environment(index):
    if index < 0:
        raise ValueError('GPU index must be nonnegative')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is None:
        selected = str(index)
    else:
        devices = [s.strip() for s in visible.split(',') if s.strip() and s.strip() != '-1']
        if index >= len(devices):
            raise ValueError(f'GPU {index} is not in CUDA_VISIBLE_DEVICES')
        selected = devices[index]
    return {'CUDA_VISIBLE_DEVICES': selected}


def require_free_port(url):
    address = urlsplit(url)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((address.hostname, address.port))
        except OSError as exc:
            raise RuntimeError(f'Service port is unavailable: {url}') from exc


def check_identity(info, expected):
    for key, value in expected.items():
        actual = info
        for component in key.split('.'):
            actual = actual.get(component) if isinstance(actual, dict) else None
        if actual != value:
            raise RuntimeError(f'Service identity mismatch for {key}: expected {value!r}, received {actual!r}')


class OwnedProcess:
    def __init__(
        self,
        command: Sequence[str | os.PathLike[str]],
        *,
        environment: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        log_path: Path | str | None = None,
        shutdown_timeout: float = 30.0,
        isolate_python: bool = False,
    ) -> None:
        self.command = list(map(str, command))
        self.environment: dict[str, str] = dict(environment or {})
        self.cwd = cwd
        self.log_path = Path(log_path) if log_path else None
        self.shutdown_timeout = float(shutdown_timeout)
        self.isolate_python = bool(isolate_python)
        self.process: subprocess.Popen[bytes] | None = None
        self._log: IO[bytes] | None = None
        self.forced = False
        self._closed = False
        self._reap_lock = threading.Lock()

    def start(self, *, input_data: bytes | None = None) -> OwnedProcess:
        if self.process is not None:
            raise RuntimeError('Process already started')
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = self.log_path.open('ab')
        try:
            child_env = (
                clean_python_env(os.environ, self.environment)
                if self.isolate_python
                else {**os.environ, **self.environment}
            )
            with _shield_spawn():
                self.process = subprocess.Popen(
                    self.command,
                    cwd=self.cwd,
                    env=child_env,
                    start_new_session=True,
                    stdin=subprocess.PIPE if input_data is not None else subprocess.DEVNULL,
                    stdout=self._log,
                    stderr=subprocess.STDOUT if self._log else None,
                )
            if input_data is not None:
                try:
                    stdin = self.process.stdin
                    if stdin is None:
                        raise RuntimeError('Process stdin pipe is unavailable')
                    stdin.write(input_data)
                    stdin.close()
                except BaseException:
                    self.close()
                    raise
        except BaseException:
            if self._log is not None:
                try:
                    self._log.close()
                finally:
                    self._log = None
            raise
        return self

    def send_signal(self, sig: int) -> None:
        proc = self.process
        if proc is None:
            return
        pgid = proc.pid
        if pgid <= 0 or pgid == os.getpgrp():
            return
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def _group_alive(self, pgid: int) -> bool:
        if pgid <= 0 or pgid == os.getpgrp():
            return False
        try:
            os.killpg(pgid, 0)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    def is_alive(self) -> bool:
        return self._poll_and_reap()

    def force_kill(self, *, reap_timeout: float = _POST_KILL_REAP_S) -> None:
        proc = self.process
        if proc is None:
            return
        self.forced = True
        self.send_signal(signal.SIGKILL)
        if reap_timeout <= 0.0:
            self._poll_and_reap()
            return
        deadline = time.monotonic() + float(reap_timeout)
        while time.monotonic() < deadline:
            if not self._poll_and_reap() and proc.returncode is not None:
                return
            time.sleep(0.05)
        self._poll_and_reap()

    def close(
        self,
        *,
        sig: int = signal.SIGTERM,
        send_initial_signal: bool = True,
    ) -> None:
        proc = self.process
        if proc is None or self._closed:
            return
        self._closed = True
        try:
            # The child has its own group; grandchildren must not survive a parent exit.
            # Skip initial graceful signal when the caller already signaled this process
            # (e.g., manager Phase 1 evaluator finalization) to avoid nested interrupts.
            if send_initial_signal:
                self.send_signal(sig)
            deadline = time.monotonic() + max(0.0, self.shutdown_timeout)
            while True:
                if not self._poll_and_reap() and proc.returncode is not None:
                    return
                if time.monotonic() >= deadline:
                    break
                time.sleep(.05)

            # SIGKILL is asynchronous. Reap leader and adopted native helpers within one
            # bounded post-SIGKILL window under _reap_lock (no blocking proc.wait() race).
            self.forced = True
            self.send_signal(signal.SIGKILL)
            finish = time.monotonic() + _POST_KILL_REAP_S
            while time.monotonic() < finish:
                if not self._poll_and_reap() and proc.returncode is not None:
                    return
                time.sleep(.05)
            self._poll_and_reap()
        finally:
            if self._log is not None:
                try:
                    self._log.close()
                finally:
                    self._log = None

    def _poll_and_reap(self) -> bool:
        """Serialize leader poll and process-group waitpid under ``_reap_lock``."""
        proc = self.process
        if proc is None:
            return False
        with self._reap_lock:
            if proc.returncode is None:
                proc.poll()
            self._reap_group_locked()
            return self._group_alive(proc.pid)

    def _reap_group_locked(self) -> None:
        proc = self.process
        if proc is None:
            return
        while True:
            try:
                pid, status = os.waitpid(-proc.pid, os.WNOHANG)
            except ChildProcessError:
                return
            if not pid:
                return
            if pid == proc.pid and proc.returncode is None:
                proc.returncode = os.waitstatus_to_exitcode(status)

    def _reap_group(self) -> None:
        with self._reap_lock:
            self._reap_group_locked()

    def wait_ready(self, url: str, expected: Mapping[str, Any], timeout: float) -> dict[str, Any]:
        proc = self.process
        if proc is None:
            raise RuntimeError('Process has not started')

        def alive() -> None:
            if proc.poll() is not None:
                raise RuntimeError(f'Service exited {proc.returncode}; see {self.log_path}')

        return wait_for_service(url, expected, timeout, check_alive=alive)

    def wait(self) -> int:
        proc = self.process
        if proc is None:
            raise RuntimeError('Process has not started')
        return proc.wait()


def wait_for_service(url, expected, timeout, *, check_alive=None, contract=None):
    """Read-only readiness check; never reset an episode or own an external process."""
    deadline = time.monotonic() + timeout
    last_error = None
    with httpx.Client(trust_env=False, timeout=2) as client:
        while time.monotonic() < deadline:
            if check_alive:
                check_alive()
            try:
                response = client.get(url.rstrip('/') + '/info', timeout=min(2, max(.01, deadline-time.monotonic())))
                response.raise_for_status()
                info = response.json()
                check_identity(info, expected)
                if contract:
                    contract.model_validate(info)
                return info
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_error = exc
            time.sleep(min(.2, max(0, deadline - time.monotonic())))
    raise TimeoutError(f'Service readiness timed out: {url}') from last_error
