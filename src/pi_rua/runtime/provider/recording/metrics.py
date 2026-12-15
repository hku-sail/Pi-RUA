"""Append-only attempt facts; observers never change provider delivery semantics."""

from __future__ import annotations

import asyncio
import atexit
import copy
import json
import os
import threading
import time
import uuid
import weakref
from collections import deque
from pathlib import Path

from pi_rua.runtime.artifacts.atomic import write_gzip_bytes_atomic
from pi_rua.runtime.artifacts.contracts import MODEL_METRICS_JSONL
from pi_rua.runtime.telemetry.logging import get_logger

logger = get_logger("provider.metrics")


class _PathLock:
    __slots__ = ("lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.Lock()


_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: weakref.WeakValueDictionary[Path, _PathLock] = weakref.WeakValueDictionary()


def _get_path_lock(path: Path) -> _PathLock:
    key = path.resolve()
    with _FILE_LOCKS_GUARD:
        holder = _FILE_LOCKS.get(key)
        if holder is None:
            holder = _PathLock()
            _FILE_LOCKS[key] = holder
        return holder


def _in_running_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class _MetricsWorker:
    """Single lightweight background writer so asyncio SSE loops never block on disk I/O."""

    def __init__(self, maxsize: int = 4096) -> None:
        self._max_progress = max(1, int(maxsize))
        self._cond = threading.Condition()
        self._pending: deque[tuple[bool, tuple]] = deque()
        self._progress_count = 0
        self._thread: threading.Thread | None = None

    def _ensure_started_locked(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run,
            name="provider-metrics-writer",
            daemon=True,
        )
        self._thread.start()

    def submit(
        self,
        path_lock: _PathLock,
        metrics_path: Path,
        raw_target: Path | None,
        raw: bytes | None,
        event: dict,
        *,
        sync: bool,
        sheddable: bool = False,
    ) -> None:
        done = threading.Event() if sync else None
        payload = (path_lock, metrics_path, raw_target, raw, event, done)
        with self._cond:
            self._ensure_started_locked()
            if sheddable:
                if self._progress_count >= self._max_progress:
                    logger.warning("Metrics progress queue full; dropping progress sample")
                    return
                self._progress_count += 1
            self._pending.append((sheddable, payload))
            self._cond.notify()
        if done is not None:
            done.wait(timeout=10.0)

    def flush(self, timeout: float = 5.0) -> None:
        done = threading.Event()
        with self._cond:
            if self._thread is None or not self._thread.is_alive():
                return
            self._pending.append((False, (None, None, None, None, None, done)))
            self._cond.notify()
        done.wait(timeout=timeout)

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._pending:
                    self._cond.wait()
                is_progress, item = self._pending.popleft()
                if is_progress:
                    self._progress_count = max(0, self._progress_count - 1)
            path_lock, metrics_path, raw_target, raw, event, done = item
            try:
                if metrics_path is not None and path_lock is not None:
                    _write_metrics_record(path_lock.lock, metrics_path, raw_target, raw, event)
            except Exception as error:
                logger.error("Metrics persistence failed: %s", type(error).__name__)
            finally:
                if done is not None:
                    done.set()


def _write_metrics_record(
    lock: threading.Lock,
    metrics_path: Path,
    raw_target: Path | None,
    raw: bytes | None,
    event: dict,
) -> None:
    line = json.dumps(event, ensure_ascii=False, default=str) + "\n"
    with lock:
        if raw is not None and raw_target is not None:
            write_gzip_bytes_atomic(raw_target, raw, compresslevel=1)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()


_WORKER = _MetricsWorker()
atexit.register(_WORKER.flush, 2.0)


def flush_metrics(timeout: float = 5.0) -> None:
    """Wait for all queued background metrics writes to reach disk."""
    _WORKER.flush(timeout=timeout)


class MetricsWriter:
    def __init__(
        self,
        trace_dir,
        exchange_id,
        *,
        run_id: str | None = None,
        job_id: str | None = None,
        attempt_id: str | None = None,
    ):
        self.root = Path(trace_dir)
        self.exchange_id = exchange_id
        self._metrics_path = self.root.parent / MODEL_METRICS_JSONL
        self._path_lock = _get_path_lock(self._metrics_path)
        self.lock = self._path_lock.lock
        self._run_id = run_id
        self._job_id = job_id
        self._attempt_id = attempt_id

    def flush(self, timeout: float = 5.0) -> None:
        """Wait for previously queued metrics writes to reach disk."""
        _WORKER.flush(timeout=timeout)

    def __call__(self, event_type, attempt, *, raw=None, **fields):
        try:
            event = dict(
                run_id=(
                    self._run_id
                    if self._run_id is not None
                    else (os.environ.get("PI_RUA_RUN_ID") or os.environ.get("ROBOT_EXP_RUN_ID"))
                ),
                job_id=(
                    self._job_id
                    if self._job_id is not None
                    else (os.environ.get("PI_RUA_JOB_ID") or os.environ.get("ROBOT_EXP_JOB_ID"))
                ),
                attempt_id=(
                    self._attempt_id
                    if self._attempt_id is not None
                    else (
                        os.environ.get("PI_RUA_ATTEMPT_ID")
                        or os.environ.get("ROBOT_EXP_ATTEMPT_ID")
                    )
                ),
                session_id=self.root.parent.name,
                exchange_id=self.exchange_id,
                provider_attempt_id=f"{self.exchange_id}:{attempt}",
                event_id=uuid.uuid4().hex,
                event_type=event_type,
                timestamp=time.time(),
                **copy.deepcopy(fields),
            )
            raw_target = (
                self.root / self.exchange_id / f"attempt_{attempt:03d}.response.gz"
                if raw is not None
                else None
            )
            sheddable = event_type == "progress"
            sync = (not sheddable) and (not _in_running_event_loop())
            _WORKER.submit(
                self._path_lock,
                self._metrics_path,
                raw_target,
                raw,
                event,
                sync=sync,
                sheddable=sheddable,
            )
        except Exception as error:
            logger.error("Metrics persistence failed: %s", type(error).__name__)


class LiveTiming(dict):
    def __init__(self, emit, attempt):
        super().__init__()
        self.emit = emit
        self.attempt = attempt
        self.last_emit = 0.0
        self._last_usage = None

    def publish(self):
        if not self.emit:
            return
        now = time.monotonic()
        usage = self.get("raw_usage")
        usage_changed = usage is not None and usage != self._last_usage
        if now - self.last_emit >= 0.5 or usage_changed:
            self.last_emit = now
            usage_snapshot = copy.deepcopy(usage) if usage is not None else None
            if usage_changed:
                self._last_usage = copy.deepcopy(usage_snapshot)
            timing_snapshot = copy.deepcopy(dict(self))
            self.emit(
                "progress",
                self.attempt,
                timing=timing_snapshot,
                raw_usage=usage_snapshot,
                provider_response_id=self.get("provider_response_id"),
            )
