"""Targeted regression & hardening tests for Architecture v2.3 Wave A5."""

from __future__ import annotations

import asyncio
import datetime
import gzip
import json
import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from pydantic import ValidationError

import pi_rua
from pi_rua.core.integration_contracts import EpisodeOutcome
from pi_rua.core.tool_contracts import ToolExecutionPolicy
from pi_rua.runtime.agents.codex.agent import CodexAgent
from pi_rua.runtime.agents.codex.events import (
    _SUPPORTED_VERSION as CODEX_SDK_VERSION,
)
from pi_rua.runtime.agents.codex.events import (
    CodexAgentEventAdapter,
    CodexEventSource,
)
from pi_rua.runtime.agents.codex.model_binding import CodexResponsesBinding
from pi_rua.runtime.agents.contracts import AgentResult
from pi_rua.runtime.artifacts.atomic import (
    write_bytes_atomic,
    write_gzip_bytes_atomic,
    write_json_atomic,
    write_text_atomic,
)
from pi_rua.runtime.artifacts.contracts import (
    EVENT_WIRE_TYPE_MAP,
    MODEL_METRICS_JSONL,
    TRAJECTORY_JSONL,
    NullTelemetryExtractor,
)
from pi_rua.runtime.artifacts.mirror import RemoteArtifactMirror
from pi_rua.runtime.artifacts.run_reader import ArchivedSnapshots, RunReader
from pi_rua.runtime.artifacts.store import ArtifactStore
from pi_rua.runtime.events import EventBus, ToolCall
from pi_rua.runtime.events.subscribers import EventJsonlSubscriber, EventSubscriptions
from pi_rua.runtime.execution.parallel import ParallelToolExecutor
from pi_rua.runtime.execution.scheduler import JobRegistry, JobSnapshot, ResourceScheduler
from pi_rua.runtime.mcp.http import HttpMcpServer
from pi_rua.runtime.provider.backends.deepseek.files import parse_image_data_url
from pi_rua.runtime.provider.client import (
    DEFAULT_RETRYABLE_EXCEPTIONS,
    TRANSIENT_HTTP_STATUSES,
    ModelClient,
)
from pi_rua.runtime.provider.contracts import RequestPreparingBinding
from pi_rua.runtime.provider.recording.metrics import LiveTiming, MetricsWriter
from pi_rua.runtime.runner import _finalize_run, _is_memory_policy_error, _run_agent
from pi_rua.runtime.telemetry.model import SpanRecord
from pi_rua.runtime.telemetry.session import create_telemetry
from pi_rua.runtime.telemetry.sinks import AsyncSink, CompositeSink, JsonlSink
from pi_rua.runtime.tools.toolkit import Toolkit, ToolOutput, ToolProvider, tool
from pi_rua.runtime.tools.workspace import WorkspaceProvider, _ReadTextFileArgs


class AtomicAndContractsTests(unittest.TestCase):
    def test_atomic_writes_roundtrip_and_leave_no_tmp_files(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b_path = root / "sub" / "data.bin"
            write_bytes_atomic(b_path, b"hello-bytes")
            self.assertEqual(b_path.read_bytes(), b"hello-bytes")

            t_path = root / "sub" / "note.txt"
            write_text_atomic(t_path, "hello-text")
            self.assertEqual(t_path.read_text(encoding="utf-8"), "hello-text")

            j_path = root / "sub" / "meta.json"
            write_json_atomic(j_path, {"a": 1}, trailing_newline=True)
            raw_json = j_path.read_text(encoding="utf-8")
            self.assertTrue(raw_json.endswith("\n"))
            self.assertEqual(json.loads(raw_json), {"a": 1})

            g_path = root / "sub" / "payload.json.gz"
            write_gzip_bytes_atomic(g_path, b'{"ok":true}')
            self.assertEqual(gzip.decompress(g_path.read_bytes()), b'{"ok":true}')

            leftovers = [p for p in (root / "sub").iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

    def test_atomic_write_cleans_up_temp_on_replace_failure(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "existing.txt"
            target.write_text("original", encoding="utf-8")

            with patch("os.replace", side_effect=OSError("simulated replace failure")):
                with self.assertRaises(OSError):
                    write_text_atomic(target, "corrupted")

            self.assertEqual(target.read_text(encoding="utf-8"), "original")
            leftovers = [p for p in Path(tmp).iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

    def test_contracts_defaults(self) -> None:
        self.assertEqual(TRAJECTORY_JSONL, "trajectory.jsonl")
        self.assertEqual(MODEL_METRICS_JSONL, "model_metrics.jsonl")
        self.assertEqual(EVENT_WIRE_TYPE_MAP["AgentRunStarted"], "SessionStart")
        self.assertEqual(EVENT_WIRE_TYPE_MAP["AgentRunFinished"], "SessionEnd")
        ext = NullTelemetryExtractor()
        self.assertIsNone(ext.extract_point("any_tool", {}))
        self.assertEqual(ext.extract_steps({"state": {"steps": 7}}), 7)


class ModelClientRetryTests(unittest.TestCase):
    def _make_client(self) -> ModelClient:
        return ModelClient(
            "https://example.invalid",
            max_retries=3,
            retry_backoff_initial_s=0.0,
        )

    def test_non_transient_4xx_never_retried(self) -> None:
        for status in (400, 401, 403, 404, 413, 422):
            with self.subTest(status=status):
                calls = 0

                def fake_send(_transport, _target, _status=status, **kw):
                    nonlocal calls
                    calls += 1
                    return _status, {"content-type": "application/json"}, b'{"error":"bad"}'

                client = self._make_client()
                try:
                    with patch(
                        "pi_rua.runtime.provider.client._send_provider_request",
                        side_effect=fake_send,
                    ):
                        got_status, _, _ = client.send(
                            target="https://example.invalid/v1/responses",
                            request_bytes=b"{}",
                            headers={},
                        )
                    self.assertEqual(got_status, status)
                    self.assertEqual(calls, 1)
                finally:
                    client.close()

    def test_transient_statuses_are_retried(self) -> None:
        self.assertEqual(TRANSIENT_HTTP_STATUSES, frozenset({408, 429, 500, 502, 503, 504}))
        for status in (408, 429, 500, 502, 503, 504):
            with self.subTest(status=status):
                calls = 0

                def fake_send(_transport, _target, _status=status, **kw):
                    nonlocal calls
                    calls += 1
                    return (
                        (_status, {}, b'{"error":"retry"}')
                        if calls == 1
                        else (200, {}, b'{"status":"completed"}')
                    )

                client = self._make_client()
                try:
                    with patch(
                        "pi_rua.runtime.provider.client._send_provider_request",
                        side_effect=fake_send,
                    ):
                        got_status, _, _ = client.send(
                            target="https://example.invalid/v1/responses",
                            request_bytes=b"{}",
                            headers={},
                        )
                    self.assertEqual(got_status, 200)
                    self.assertEqual(calls, 2)
                finally:
                    client.close()

    def test_retryable_exceptions_narrowed_from_bare_exception(self) -> None:
        self.assertNotIn(Exception, DEFAULT_RETRYABLE_EXCEPTIONS)
        calls = 0

        def bad_send(_transport, _target, **kw):
            nonlocal calls
            calls += 1
            raise ValueError("programmer bug")

        client = self._make_client()
        try:
            with patch(
                "pi_rua.runtime.provider.client._send_provider_request",
                side_effect=bad_send,
            ):
                with self.assertRaises(ValueError):
                    client.send(
                        target="https://example.invalid/v1/responses",
                        request_bytes=b"{}",
                        headers={},
                    )
            self.assertEqual(calls, 1)
        finally:
            client.close()

        retry_calls = 0

        def flaky_send(_transport, _target, **kw):
            nonlocal retry_calls
            retry_calls += 1
            if retry_calls == 1:
                raise TimeoutError("transient timeout")
            return 200, {}, b'{"status":"completed"}'

        client2 = self._make_client()
        try:
            with patch(
                "pi_rua.runtime.provider.client._send_provider_request",
                side_effect=flaky_send,
            ):
                got_status, _, _ = client2.send(
                    target="https://example.invalid/v1/responses",
                    request_bytes=b"{}",
                    headers={},
                )
            self.assertEqual(got_status, 200)
            self.assertEqual(retry_calls, 2)
        finally:
            client2.close()


class MetricsAndLiveTimingTests(unittest.TestCase):
    def test_live_timing_throttles_identical_usage_and_emits_on_change(self) -> None:
        emitted: list[dict[str, Any]] = []

        def emit(event_type, attempt, **fields):
            emitted.append({"event_type": event_type, "attempt": attempt, **fields})

        lt = LiveTiming(emit, attempt=1)
        lt.last_emit = time.monotonic()

        # First usage transition triggers immediately even within 0.5s
        usage = {"input_tokens": 10, "output_tokens": 5}
        lt["raw_usage"] = usage
        lt.publish()
        self.assertEqual(len(emitted), 1)

        # Repeated identical usage within 0.5s is throttled
        lt.publish()
        lt.publish()
        self.assertEqual(len(emitted), 1)

        # In-place mutation of raw_usage IS detected as a change
        usage["output_tokens"] = 9
        lt.publish()
        self.assertEqual(len(emitted), 2)

    def test_metrics_writer_uses_pi_rua_env_vars_and_non_blocking_async(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "session_1"
            trace_dir = session_dir / "codex_responses"
            trace_dir.mkdir(parents=True, exist_ok=True)
            env = {
                "PI_RUA_RUN_ID": "run-abc",
                "PI_RUA_JOB_ID": "job-def",
                "PI_RUA_ATTEMPT_ID": "att-1",
                "LIBERO_RUN_ID": "legacy-ignored",
            }
            with patch.dict(os.environ, env, clear=False):
                writer = MetricsWriter(trace_dir, "ex-001")

                async def run_in_loop() -> None:
                    writer("progress", 1, timing={"elapsed_s": 0.1})
                    writer("finished", 1, status=200, raw=b'{"done":true}')

                asyncio.run(run_in_loop())
                writer.flush()

            metrics_file = session_dir / MODEL_METRICS_JSONL
            self.assertTrue(metrics_file.is_file())
            rows = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["run_id"], "run-abc")
            self.assertEqual(rows[0]["job_id"], "job-def")
            self.assertEqual(rows[0]["attempt_id"], "att-1")
            raw_gz = trace_dir / "ex-001" / "attempt_001.response.gz"
            self.assertTrue(raw_gz.is_file())
            self.assertEqual(gzip.decompress(raw_gz.read_bytes()), b'{"done":true}')


class TelemetryAndSubscribersTests(unittest.TestCase):
    def test_jsonl_sink_default_str_and_composite_closes_all(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "telemetry.jsonl"
            sink = JsonlSink(path)
            sink.emit(
                SpanRecord(
                    name="op",
                    trace_id="t1",
                    span_id="s1",
                    parent_span_id=None,
                    start_wall_ns=1,
                    duration_ns=1000,
                    status="ok",
                    attributes={"path": Path("/tmp/x"), "when": datetime.date(2026, 12, 3)},
                )
            )
            sink.close()
            row = json.loads(path.read_text(encoding="utf-8").strip())
            self.assertEqual(row["attributes"]["path"], "/tmp/x")
            self.assertEqual(row["attributes"]["when"], "2026-12-03")

            closed: list[str] = []

            class _BoomSink:
                def emit(self, record): ...
                def close(self):
                    closed.append("boom")
                    raise RuntimeError("close failure")

            class _OkSink:
                def emit(self, record): ...
                def close(self):
                    closed.append("ok")

            comp = CompositeSink(_BoomSink(), _OkSink())
            with self.assertRaises(RuntimeError):
                comp.close()
            self.assertEqual(closed, ["boom", "ok"])

    def test_async_sink_survives_downstream_exceptions_and_closes_cleanly(self) -> None:
        seen: list[str] = []

        class _FlakySink:
            def emit(self, record):
                seen.append(record.name)
                if record.name == "bad":
                    raise RuntimeError("boom")

            def close(self):
                raise RuntimeError("close boom")

        sink = AsyncSink(_FlakySink(), capacity=16)
        for name in ("bad", "good"):
            sink.emit(
                SpanRecord(
                    name=name,
                    trace_id="t",
                    span_id=name,
                    parent_span_id=None,
                    start_wall_ns=1,
                    duration_ns=10,
                    status="ok",
                )
            )
        with self.assertRaises(RuntimeError):
            sink.close(timeout=2.0)
        self.assertEqual(seen, ["bad", "good"])
        self.assertEqual(sink.errors, 1)

    def test_telemetry_session_annotate_atomic(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            session = create_telemetry(tmp, mode="standard")
            try:
                session.annotate(status="done", score=1.0)
            finally:
                session.close()
            manifest_path = Path(tmp) / "telemetry" / "run_manifest.json"
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "done")
            self.assertEqual(data["score"], 1.0)

    def test_event_subscriptions_concurrent_deliver_and_close(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus()
            subs = EventSubscriptions(bus)
            artifacts = ArtifactStore(root=None)
            subs.add(EventJsonlSubscriber(Path(tmp), artifacts=artifacts))
            errors: list[Exception] = []

            def emitter() -> None:
                for i in range(100):
                    try:
                        bus.emit(ToolCall(tool_name="noop", arguments={"i": i}, call_id=f"c{i}"))
                    except Exception as exc:  # noqa: BLE001
                        errors.append(exc)

            threads = [threading.Thread(target=emitter) for _ in range(4)]
            for t in threads:
                t.start()
            time.sleep(0.005)
            subs.close()
            for t in threads:
                t.join(timeout=5.0)

            self.assertEqual(errors, [])
            self.assertEqual(subs.errors, {})
            self.assertTrue((Path(tmp) / TRAJECTORY_JSONL).is_file())


class RunReaderAndArtifactsTests(unittest.TestCase):
    def test_run_reader_sorts_none_event_seq_and_supports_custom_telemetry_extractor(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            # monitor_frames with no linked snapshots -> ArchivedSnapshots.loaded stays False
            (run_dir / "monitor_frames.jsonl").write_text(
                json.dumps({"snapshot": {"step": 1}}) + "\n",
                encoding="utf-8",
            )
            snaps = ArchivedSnapshots(run_dir)
            snaps.load([])
            self.assertFalse(snaps.loaded)

            # trajectory with mixed None and int event_seq plus malformed non-dict line
            lines = [
                json.dumps({"type": "ToolResult", "event_seq": None, "tool_name": "a", "output": {"v": 1}}),
                json.dumps({"type": "ToolResult", "event_seq": 2, "tool_name": "b", "output": {"v": 2}}),
                json.dumps(["not", "a", "dict"]),
                json.dumps({"type": "ToolResult", "event_seq": 1, "tool_name": "c", "output": {"v": 3}}),
            ]
            (run_dir / TRAJECTORY_JSONL).write_text("\n".join(lines) + "\n", encoding="utf-8")

            class _CustomExtractor:
                domain = "custom"

                def extract_point(self, tool_name, output):
                    return {"metric": output.get("v")}

                def extract_steps(self, output):
                    return output.get("v")

            reader = RunReader(run_dir, telemetry_extractor=_CustomExtractor())
            state = reader.refresh()
            self.assertEqual(len(state["telemetry"]), 3)
            self.assertEqual([pt["metric"] for pt in state["telemetry"]], [1, 3, 2])

    def test_artifact_store_memory_eviction_and_failed_retry_and_close_wakeup(self) -> None:
        import tempfile

        # Memory-only LRU eviction
        mem_store = ArtifactStore(root=None, max_memory_bytes=20)
        r1 = mem_store.put_bytes(b"111111111111")  # 12 bytes
        r2 = mem_store.put_bytes(b"222222222222")  # 12 bytes -> evicts r1
        self.assertLessEqual(mem_store.status()["memory_bytes"], 20)
        with self.assertRaises(KeyError):
            mem_store.read_bytes(r1["artifact_id"])
        self.assertEqual(mem_store.read_bytes(r2["artifact_id"]), b"222222222222")

        # Disk mode: failed persistence can be retried on subsequent put_bytes
        with tempfile.TemporaryDirectory() as tmp:
            attempts = 0
            real_write = ArtifactStore._atomic_write

            def flaky_write(path: Path, data: bytes) -> None:
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise OSError("disk hiccup")
                real_write(path, data)

            store = ArtifactStore(root=Path(tmp))
            try:
                with patch.object(ArtifactStore, "_atomic_write", staticmethod(flaky_write)):
                    ref1 = store.put_bytes(b"retry-me", "text/plain")
                    with self.assertRaises(OSError):
                        store.local_path(ref1["artifact_id"], timeout=2.0)
                    self.assertEqual(store.describe(ref1["artifact_id"])["persistence"], "failed")

                    ref2 = store.put_bytes(b"retry-me", "text/plain")
                    local = store.local_path(ref2["artifact_id"], timeout=2.0)
                    self.assertEqual(local.read_bytes(), b"retry-me")
            finally:
                store.close()

        # Timeout & close wakeup for pending artifact
        with tempfile.TemporaryDirectory() as tmp:
            class _NoopWriter:
                def submit(self, name, fn, *, estimated_bytes=0):
                    return "req-1"

                def close(self):
                    pass

            store = ArtifactStore(root=Path(tmp), persistence=_NoopWriter())
            ref = store.put_bytes(b"pending-data", "text/plain")
            with self.assertRaises(TimeoutError):
                store.local_path(ref["artifact_id"], timeout=0.02)

            err_box: list[Exception] = []

            def waiter():
                try:
                    store.local_path(ref["artifact_id"], timeout=5.0)
                except Exception as exc:  # noqa: BLE001
                    err_box.append(exc)

            t = threading.Thread(target=waiter)
            t.start()
            time.sleep(0.02)
            store.close()
            t.join(timeout=2.0)
            self.assertEqual(len(err_box), 1)
            self.assertIsInstance(err_box[0], OSError)

    def test_remote_artifact_mirror_singleflight_and_non_mutating_snapshot(self) -> None:
        fetch_calls = 0
        barrier = threading.Barrier(4)

        def fetch(remote_id: str) -> bytes:
            nonlocal fetch_calls
            fetch_calls += 1
            time.sleep(0.03)
            return f"payload:{remote_id}".encode()

        store = ArtifactStore(root=None)
        client = SimpleNamespace(artifact_bytes=fetch)
        mirror = RemoteArtifactMirror(client, store)
        valid_remote_id = "a" * 64
        remote_ref = {"artifact_id": valid_remote_id, "media_type": "image/png"}

        def worker():
            barrier.wait()
            return mirror.mirror_ref(remote_ref)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: worker(), range(4)))

        self.assertEqual(fetch_calls, 1)
        self.assertEqual(len({r["artifact_id"] for r in results}), 1)

        original = {"cameras": {"cam": {"rgb": dict(remote_ref)}}, "state": {"x": 1}}
        mirrored = mirror.mirror_snapshot(original)
        self.assertEqual(original["cameras"]["cam"]["rgb"]["artifact_id"], valid_remote_id)
        self.assertNotEqual(mirrored["cameras"]["cam"]["rgb"]["artifact_id"], valid_remote_id)
        self.assertEqual(mirrored["cameras"]["cam"]["rgb"]["remote_artifact_id"], valid_remote_id)


class CodexAndSchedulerTests(unittest.TestCase):
    def test_codex_event_source_catches_adapter_error_and_closes(self) -> None:
        routed: list[Any] = []
        seen: list[Any] = []

        class _FakeRouter:
            def route_notification(self, notification):
                routed.append(notification)

        class _FlakyAdapter(CodexAgentEventAdapter):
            def from_sdk_event(self, notification):
                seen.append(notification)
                if notification == "bad":
                    raise RuntimeError("adapter boom")
                return ()

        fake_codex = SimpleNamespace(_client=SimpleNamespace(_router=_FakeRouter()))
        bus = EventBus()
        with CodexEventSource(
            fake_codex,
            CODEX_SDK_VERSION,
            bus,
            _FlakyAdapter(),
            max_queue_size=16,
        ):
            fake_codex._client._router.route_notification("bad")
            fake_codex._client._router.route_notification("ok")

        self.assertEqual(routed, ["bad", "ok"])
        self.assertEqual(seen, ["bad", "ok"])

    def test_codex_agent_close_runs_finally_cleanup(self) -> None:
        agent = CodexAgent.__new__(CodexAgent)
        cleaned: list[str] = []
        agent._state_lock = threading.RLock()
        agent._cancel_event = threading.Event()
        agent._cancel_reason = None
        agent._state = {}
        agent._worker = SimpleNamespace(
            is_alive=lambda: True,
            join=lambda timeout=None: None,
        )
        agent._mcp_server = SimpleNamespace(stop=lambda: cleaned.append("mcp"))
        agent._instructions_dir = SimpleNamespace(cleanup=lambda: cleaned.append("dir"))

        with self.assertRaises(RuntimeError):
            agent.close()
        self.assertEqual(cleaned, ["mcp", "dir"])

    def test_codex_binding_implements_request_preparing_protocol_and_skips_none_bus(self) -> None:
        called: list[str] = []
        spy_sdk = SimpleNamespace(
            prepare_provider_calls=lambda calls: called.append("prepare"),
            discard_provider_calls=lambda calls: called.append("discard"),
        )
        binding = CodexResponsesBinding(event_bus=None, sdk_events=spy_sdk)
        self.assertIsInstance(binding, RequestPreparingBinding)
        reply = binding.prepare_response(b"{}", "ex-1", {})
        binding.response_failed(reply)
        self.assertEqual(called, [])
        req = {
            "input": [
                {"role": "user", "content": "<environment_context>secret</environment_context>"},
                {"role": "user", "content": "hello"},
            ]
        }
        prepared = binding.prepare_request(req)
        self.assertEqual(len(prepared["input"]), 1)
        self.assertEqual(prepared["input"][0]["content"], "hello")

    def test_scheduler_cancel_prunes_queue_snapshots_frozen_and_close_cancels_queued(self) -> None:
        registry = JobRegistry()
        scheduler = ResourceScheduler(registry)
        gate = threading.Event()
        started: list[str] = []

        j1 = registry.create("t", {}, "arm")
        j2 = registry.create("t", {}, "arm")
        j3 = registry.create("t", {}, "arm")

        scheduler.submit(j1, lambda: (started.append("j1"), gate.wait(2.0)), concurrency="exclusive")
        scheduler.submit(j2, lambda: started.append("j2"), concurrency="exclusive")
        scheduler.submit(j3, lambda: started.append("j3"), concurrency="exclusive")

        # Wait until j1 is running
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and (registry.snapshot(j1.job_id).status != "running"):
            time.sleep(0.005)

        # Snapshot is frozen
        snap = registry.snapshot(j2.job_id)
        self.assertIsInstance(snap, JobSnapshot)
        with self.assertRaises(FrozenInstanceError):
            snap.status = "failed"  # type: ignore[misc]

        # Cancelling j2 prunes it from scheduler._queues["arm"]
        self.assertTrue(scheduler.cancel(j2.job_id))
        self.assertEqual(scheduler.queue_status("arm")["queues"]["arm"], [j3.job_id])
        self.assertEqual(registry.snapshot(j3.job_id).queue_position, 1)

        # Closing scheduler cancels queued j3 BEFORE worker can start it
        gate_release = threading.Timer(0.02, gate.set)
        gate_release.start()
        unfinished = scheduler.close(drain_timeout=2.0)
        self.assertEqual(unfinished, [])
        self.assertEqual(registry.snapshot(j3.job_id).status, "cancelled")
        self.assertEqual(started, ["j1"])

    def test_parallel_executor_cleans_up_job_calls_on_completion(self) -> None:
        class _DummyProvider(ToolProvider):
            provider_id = "dummy"
            group = "@dummy"

            @tool(description="Echo value")
            def echo(self, text: str = "hi") -> ToolOutput:
                return ToolOutput(extra={"echo": text})

        tk = Toolkit()
        tk.register_tools(_DummyProvider().get_tools())
        executor = ParallelToolExecutor(
            tk,
            policies={
                "echo": ToolExecutionPolicy(
                    resource_key="cpu",
                    concurrency="parallel",
                    return_mode="background",
                )
            },
        )
        try:
            res = executor.call("echo", {"text": "ok"})
            self.assertIsNotNone(res.job_id)
            done = executor.job_result(res.job_id, timeout=2.0)
            self.assertEqual(done.status, "completed")
            # Wait briefly for finally block
            deadline = time.monotonic() + 1.0
            while res.job_id in executor._job_calls and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertNotIn(res.job_id, executor._job_calls)
        finally:
            executor.close()


class WorkspaceMcpAndHygieneTests(unittest.TestCase):
    def test_workspace_provider_root_dir_containment_and_max_chars(self) -> None:
        import tempfile

        with self.assertRaises(ValidationError):
            _ReadTextFileArgs(path="a.txt", max_chars=0)
        with self.assertRaises(ValidationError):
            _ReadTextFileArgs(path="a.txt", max_chars=-5)

        with tempfile.TemporaryDirectory() as outer:
            root = Path(outer) / "ws"
            root.mkdir()
            secret = Path(outer) / "secret.txt"
            secret.write_text("top-secret", encoding="utf-8")
            escape_link = root / "link.txt"
            escape_link.symlink_to(secret)

            ws = WorkspaceProvider(root_dir=root)
            ok_write = ws.write_text_file("sub/hello.txt", "world")
            self.assertTrue(ok_write.success)
            ok_read = ws.read_text_file("sub/hello.txt", max_chars=3)
            self.assertTrue(ok_read.success)
            self.assertEqual(ok_read.extra["content"], "wor")
            self.assertTrue(ok_read.extra["truncated"])

            bad_max = ws.read_text_file("sub/hello.txt", max_chars=0)
            self.assertFalse(bad_max.success)

            # Parent traversal blocked
            trav = ws.read_text_file("../secret.txt")
            self.assertFalse(trav.success)
            self.assertIn("escapes workspace root", trav.error)

            # Absolute escape blocked
            abs_esc = ws.write_text_file(str(secret), "pwned")
            self.assertFalse(abs_esc.success)
            self.assertEqual(secret.read_text(encoding="utf-8"), "top-secret")

            # Symlink escape blocked
            sym_esc = ws.read_text_file("link.txt")
            self.assertFalse(sym_esc.success)
            self.assertIn("escapes workspace root", sym_esc.error)

    def test_http_mcp_server_atomic_source_step(self) -> None:
        fake_exec = SimpleNamespace(tool_execution_seq=0)
        server = HttpMcpServer(fake_exec)  # type: ignore[arg-type]
        barrier = threading.Barrier(8)

        def grab(_):
            barrier.wait()
            return [server._next_source_step() for _ in range(25)]

        with ThreadPoolExecutor(max_workers=8) as pool:
            nested = list(pool.map(grab, range(8)))
        steps = [s for batch in nested for s in batch]
        self.assertEqual(sorted(steps), list(range(1, 201)))

    def test_deepseek_data_url_validation(self) -> None:
        # DeepSeek data URL validation rejects bad prefixes, non-image media types, and invalid base64
        for bad_url in (
            "not-a-data-url",
            "data:text/plain;base64,aGVsbG8=",
            "data:image/png;base64,!!!invalid!!!",
        ):
            with self.subTest(bad_url=bad_url):
                with self.assertRaises(ValueError):
                    parse_image_data_url(bad_url)
        parsed = parse_image_data_url("data:image/png;base64,aGVsbG8=")
        self.assertEqual(parsed, ("image/png", b"hello", "png"))

        # Zero hardcoded corporate URLs or LIBERO_ env names in src/pi_rua/runtime
        runtime_root = Path(pi_rua.__file__).resolve().parent / "runtime"
        for py_file in sorted(runtime_root.rglob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            for forbidden in ("bytedance.net", "/etc/tce_dynamic", "LIBERO_RUN_ID", "LIBERO_JOB_ID"):
                self.assertNotIn(forbidden, src, f"Forbidden literal {forbidden!r} in {py_file}")


class RunnerHardeningTests(unittest.TestCase):
    def test_memory_policy_error_structured_code_and_finalize_subscriptions_none(self) -> None:
        import tempfile

        self.assertTrue(
            _is_memory_policy_error(
                422,
                "generic error text",
                AgentResult(provider_error_code="memory_policy_error"),
            )
        )
        self.assertTrue(_is_memory_policy_error(422, "MemoryPolicyError: budget", AgentResult()))
        self.assertFalse(_is_memory_policy_error(400, "MemoryPolicyError: budget", AgentResult()))

        with tempfile.TemporaryDirectory() as tmp:
            assembly = SimpleNamespace(
                session_dir=Path(tmp),
                executor=SimpleNamespace(close=lambda: None),
                observation_profile=None,
                integration_session=SimpleNamespace(
                    finalize=lambda **kw: EpisodeOutcome(
                        success=None,
                        accepted=False,
                        retryable=False,
                        failure_category="provider_error",
                        metadata={},
                    )
                ),
                allow_automatic_retry=True,
                artifacts=ArtifactStore(root=None),
            )
            args = SimpleNamespace(
                task="t",
                model="m",
                integration="sim",
                agent_backend="codex",
                instruction="do task",
                max_turns=10,
                episode_timeout_s=60,
                reasoning_effort="medium",
            )
            agent_res = AgentResult(
                success=False,
                provider_error="policy rejected request",
                provider_http_status=422,
                provider_error_code="memory_policy_error",
            )
            run_res = _finalize_run(assembly, None, args, agent_res, None, time.time())
            self.assertEqual(run_res.record["failure_category"], "context_policy_error")
            self.assertEqual(run_res.exit_code, 1)

    def test_run_agent_handles_none_result_and_logs_cleanup_on_base_exception(self) -> None:
        class _NoneAgent:
            def run(self, **kw):
                return None

            def cancel(self, reason): ...
            def close(self): ...
            def finalize_without_provider(self, result, session_dir): ...

        res = _run_agent(_NoneAgent(), model_config=None, context_config={})
        self.assertIsInstance(res, AgentResult)
        self.assertFalse(res.success)

        class _ExplodingAgent:
            def run(self, **kw):
                raise KeyboardInterrupt("user stop")

            def cancel(self, reason): ...
            def close(self):
                raise RuntimeError("close fail")

        with self.assertLogs("pi_rua.session", level="ERROR") as cm:
            with self.assertRaises(KeyboardInterrupt):
                _run_agent(_ExplodingAgent(), model_config=None, context_config={})
        self.assertTrue(any("Agent cleanup failed" in msg for msg in cm.output))


if __name__ == "__main__":
    unittest.main()
