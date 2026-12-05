"""Telemetry lifecycle for one harness run."""

from __future__ import annotations

import json
import platform
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pi_rua.runtime.artifacts.atomic import write_json_atomic
from pi_rua.runtime.telemetry.sinks import AsyncSink, CompositeSink, JsonlSink, SummarySink
from pi_rua.runtime.telemetry.tracer import NullTracer, Tracer

TelemetryMode = Literal["off", "standard", "debug"]


@dataclass
class TelemetrySession:
    mode: TelemetryMode
    tracer: NullTracer | Tracer
    _sink: AsyncSink | None = None
    _manifest_path: Path | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def annotate(self, **values) -> None:
        if self._manifest_path is None:
            return
        with self._lock:
            manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            manifest.update(values)
            write_json_atomic(self._manifest_path, manifest, indent=2)

    def close(self) -> None:
        if self._sink is not None:
            self._sink.close()


def create_telemetry(
    session_dir: str | Path,
    mode: TelemetryMode = "off",
    *,
    component: str = "harness",
) -> TelemetrySession:
    """Create telemetry; off mode allocates no runtime resources."""
    if mode == "off":
        return TelemetrySession(mode=mode, tracer=NullTracer())

    output_dir = Path(session_dir) / "telemetry"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_manifest.json"
    write_json_atomic(
        manifest_path,
        {
            "component": component,
            "mode": mode,
            "started_wall_ns": time.time_ns(),
            "python": platform.python_version(),
        },
        indent=2,
    )

    sink = AsyncSink(CompositeSink(
        JsonlSink(output_dir / "trace.jsonl"),
        SummarySink(output_dir / "timing_summary.json"),
    ))
    return TelemetrySession(
        mode=mode,
        tracer=Tracer(sink),
        _sink=sink,
        _manifest_path=manifest_path,
    )
