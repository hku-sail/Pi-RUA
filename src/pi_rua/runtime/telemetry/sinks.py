"""Telemetry sinks independent of the control hot path."""

from __future__ import annotations

import json
import queue
import threading
from collections import defaultdict
from pathlib import Path
from typing import Protocol

from pi_rua.runtime.artifacts.atomic import write_json_atomic
from pi_rua.runtime.telemetry.logging import get_logger
from pi_rua.runtime.telemetry.model import MetricRecord, SpanRecord

logger = get_logger("telemetry.sinks")
Record = SpanRecord | MetricRecord


class TelemetrySink(Protocol):
    def emit(self, record: Record) -> None: ...

    def close(self) -> None: ...


class MemorySink:
    """In-memory sink for tests and interactive inspection."""

    def __init__(self) -> None:
        self.records: list[Record] = []

    def emit(self, record: Record) -> None:
        self.records.append(record)

    def close(self) -> None:
        pass


class JsonlSink:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")

    def emit(self, record: Record) -> None:
        self._file.write(
            json.dumps(record.to_dict(), ensure_ascii=False, default=str) + "\n"
        )

    def close(self) -> None:
        self._file.close()


class SummarySink:
    """Generate comparable timing summaries when the session closes."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._durations: dict[str, list[int]] = defaultdict(list)
        self._metrics: dict[str, list[dict[str, int | float]]] = defaultdict(list)

    def emit(self, record: Record) -> None:
        if isinstance(record, SpanRecord):
            self._durations[record.name].append(record.duration_ns)
        else:
            self._metrics[record.name].append(dict(record.values))

    def close(self) -> None:
        spans = {}
        for name, values in sorted(self._durations.items()):
            ordered = sorted(values)
            spans[name] = {
                "count": len(values),
                "total_ms": round(sum(values) / 1e6, 3),
                "mean_ms": round(sum(values) / len(values) / 1e6, 3),
                "p50_ms": round(ordered[(len(ordered) - 1) // 2] / 1e6, 3),
                "max_ms": round(ordered[-1] / 1e6, 3),
            }
        metrics = {}
        for name, samples in sorted(self._metrics.items()):
            fields = {}
            for key in sorted({key for sample in samples for key in sample}):
                values = [sample[key] for sample in samples if key in sample]
                fields[key] = {
                    "sum": sum(values),
                    "mean": sum(values) / len(values),
                    "min": min(values),
                    "max": max(values),
                    "last": values[-1],
                }
            metrics[name] = {"samples": len(samples), "fields": fields}
        write_json_atomic(self._path, {"spans": spans, "metrics": metrics}, indent=2)


class CompositeSink:
    def __init__(self, *sinks: TelemetrySink) -> None:
        self._sinks = sinks

    def emit(self, record: Record) -> None:
        for sink in self._sinks:
            sink.emit(record)

    def close(self) -> None:
        first_error: Exception | None = None
        for sink in self._sinks:
            try:
                sink.close()
            except Exception as exc:
                first_error = first_error or exc
        if first_error is not None:
            raise first_error


class AsyncSink:
    """Bounded asynchronous sink; drop metrics on overflow without blocking environment control."""

    class _StopSentinel:
        pass

    _STOP = _StopSentinel()

    def __init__(self, sink: TelemetrySink, *, capacity: int = 4096) -> None:
        self._sink = sink
        self._queue: queue.Queue[Record | AsyncSink._StopSentinel] = queue.Queue(max(1, int(capacity)))
        self._lock = threading.Lock()
        self._sink_lock = threading.Lock()
        self._stop = threading.Event()
        self._dropped = 0
        self._errors = 0
        self._closed = False
        self._sink_closed = False
        self._close_error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._drain,
            name="pi_rua-telemetry",
            daemon=True,
        )
        self._thread.start()

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    @property
    def errors(self) -> int:
        with self._lock:
            return self._errors

    def _close_sink_once(self) -> None:
        with self._sink_lock:
            if self._sink_closed:
                return
            self._sink_closed = True
            try:
                self._sink.close()
            except BaseException as exc:
                self._close_error = exc
                raise

    def emit(self, record: Record) -> None:
        with self._lock:
            if self._closed:
                self._dropped += 1
                return
            try:
                self._queue.put_nowait(record)
            except queue.Full:
                self._dropped += 1

    def close(self, *, timeout: float = 5.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._stop.set()
        if self._thread.is_alive():
            try:
                self._queue.put(self._STOP, timeout=min(1.0, max(0.0, timeout)))
            except queue.Full:
                pass
            self._thread.join(timeout=max(0.0, timeout))
            if self._thread.is_alive():
                logger.warning(
                    "Telemetry AsyncSink worker did not exit within timeout; "
                    "deferring sink close until worker exits"
                )
                return
        self._close_sink_once()
        with self._sink_lock:
            close_error = self._close_error
        if close_error is not None:
            raise close_error

    def _drain(self) -> None:
        try:
            while True:
                try:
                    record = self._queue.get(timeout=0.2)
                except queue.Empty:
                    if self._stop.is_set():
                        return
                    continue
                if isinstance(record, self._StopSentinel):
                    return
                try:
                    self._sink.emit(record)
                except Exception:
                    with self._lock:
                        self._errors += 1
                    logger.exception("Telemetry sink emit failed; continuing drain")
        finally:
            if self._stop.is_set():
                try:
                    self._close_sink_once()
                except Exception:
                    logger.exception("Deferred telemetry sink close failed")
