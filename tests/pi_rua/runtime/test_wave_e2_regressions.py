"""Targeted regression tests for Wave E2 fixes across Layer-1 runtime modules."""

from __future__ import annotations

import base64
import json
import os
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from pi_rua.core.tool_contracts import TOOL_TAG_COMPLETION, ToolMetadata
from pi_rua.runtime.agents.codex.events import CodexAgentEventAdapter, CodexEventSource
from pi_rua.runtime.artifacts.mirror import RemoteArtifactMirror
from pi_rua.runtime.artifacts.store import ArtifactStore
from pi_rua.runtime.artifacts.writer import AsyncPersistence
from pi_rua.runtime.context.memory.contracts import (
    GenericMemoryDomainAdapter,
    RoundEvidence,
    ToolCallRecord,
    _extract_generic_step_budget,
    get_memory_domain_adapter,
    register_memory_domain_adapter,
    set_default_memory_domain_adapter,
)
from pi_rua.runtime.context.policies.memory import _ThreadMemoryCache
from pi_rua.runtime.context.prompt import Prompt
from pi_rua.runtime.context.responses_items import ImageHashCache
from pi_rua.runtime.events import EventBus
from pi_rua.runtime.execution.parallel import ParallelToolExecutor
from pi_rua.runtime.execution.scheduler import JobRegistry, ResourceScheduler
from pi_rua.runtime.provider.backends.deepseek.file_broker import FileBroker
from pi_rua.runtime.provider.backends.deepseek.files import DeepSeekFiles, _BrokerFiles
from pi_rua.runtime.provider.backends.passthrough import PassthroughAdapter
from pi_rua.runtime.provider.client import _is_retryable_response_failure
from pi_rua.runtime.provider.recording.metrics import (
    LiveTiming,
    MetricsWriter,
    _get_path_lock,
    _MetricsWorker,
    _write_metrics_record,
    flush_metrics,
)
from pi_rua.runtime.telemetry.sinks import AsyncSink
from pi_rua.runtime.tools.jobs import JobTools
from pi_rua.runtime.tools.toolkit import Toolkit, ToolOutput


class _FakeHttpResponse:
    def __init__(self, payload: dict, *, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.is_success = 200 <= status_code < 300

    def json(self) -> dict:
        return self._payload


class MemoryAndContextRegressionsTests(unittest.TestCase):
    def test_extract_generic_step_budget_preserves_falsy_zero(self) -> None:
        rem, max_steps, _taken = _extract_generic_step_budget(
            {
                "state": {
                    "remaining_subtask_steps": 0,
                    "remaining_steps": 42,
                    "max_subtask_steps": 0,
                    "max_steps": 100,
                }
            }
        )
        self.assertEqual(rem, 0)
        self.assertEqual(max_steps, 0)

    def test_generic_memory_adapter_liveness_scans_completion_after_status_and_round_fallback(
        self,
    ) -> None:
        adapter = GenericMemoryDomainAdapter()
        meta = {"done_tool": ToolMetadata(tags=frozenset({TOOL_TAG_COMPLETION}))}
        # Put completion tool BEFORE a later status-reporting tool to verify we never break early!
        raw_items = [
            {"type": "function_call", "call_id": "c1", "name": "done_tool", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": json.dumps({"call_ok": True, "submitted": True}),
            },
            {"type": "function_call", "call_id": "c2", "name": "act", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "c2",
                "output": json.dumps({"call_ok": True, "state": {"remaining_steps": 5}}),
            },
        ]
        live_raw = adapter.inspect_liveness(rounds=(), raw_items=raw_items, tool_metadata=meta)
        self.assertEqual(live_raw.phase, "finalized")
        self.assertTrue(live_raw.is_terminal)
        self.assertEqual(live_raw.terminal_reason, "completion_tool")

        def _mk_ev(tool_name: str, payload: dict) -> RoundEvidence:
            rec = ToolCallRecord(
                round_index=1,
                call_seq=1,
                eid="e1",
                call_id="c",
                tool_name=tool_name,
                arguments={},
                output_payload=payload,
                call_ok=True,
                error=None,
                state_version=None,
                step_index=None,
            )
            return RoundEvidence(
                round_index=1,
                round_digest="d",
                records=(rec,),
                keyframes=(),
                assistant_notes=(),
                visible_parts=(),
                facts={},
            )

        # Round-fallback path detects remaining_steps=0, native_end, and completion tool even before later status
        round_ended = _mk_ev("act", {"call_ok": True, "state": {"remaining_steps": 0}})
        live_rnd = adapter.inspect_liveness(rounds=[round_ended], raw_items=(), tool_metadata=meta)
        self.assertEqual(live_rnd.phase, "env_ended")
        self.assertEqual(live_rnd.terminal_reason, "env_ended")

        round_native = _mk_ev("act", {"call_ok": True, "feedback": {"stop_reason": "native_end"}})
        self.assertEqual(
            adapter.inspect_liveness(rounds=[round_native], raw_items=(), tool_metadata=meta).phase,
            "env_ended",
        )

        round_done = _mk_ev("done_tool", {"call_ok": True, "ended": True})
        round_later_status = _mk_ev("act", {"call_ok": True, "state": {"remaining_steps": 5}})
        live_done = adapter.inspect_liveness(
            rounds=[round_done, round_later_status], raw_items=(), tool_metadata=meta
        )
        self.assertEqual(live_done.phase, "finalized")
        self.assertEqual(live_done.terminal_reason, "completion_tool")

    def test_memory_adapter_registry_unknown_raises_and_default_configurable(self) -> None:
        with self.assertRaises(KeyError):
            get_memory_domain_adapter("definitely_unregistered_domain_xyz")

        custom = GenericMemoryDomainAdapter()
        register_memory_domain_adapter("test_custom_e2", lambda: custom)
        try:
            set_default_memory_domain_adapter("test_custom_e2")
            self.assertIs(get_memory_domain_adapter(None), custom)
            self.assertIs(get_memory_domain_adapter("default"), custom)
            with self.assertRaises(KeyError):
                set_default_memory_domain_adapter("missing_default_xyz")
        finally:
            set_default_memory_domain_adapter("generic")

    def test_thread_memory_cache_and_image_hash_cache_are_thread_safe(self) -> None:
        cache = _ThreadMemoryCache(max_threads=8)
        entry = cache.get_entry("thread-1")
        img_cache = ImageHashCache(max_entries=16)
        errors: list[BaseException] = []
        dummy_ev = RoundEvidence(
            round_index=1,
            round_digest="d",
            records=(),
            keyframes=(),
            assistant_notes=(),
            visible_parts=(),
            facts={},
        )

        def worker(idx: int) -> None:
            try:
                for step in range(40):
                    entry.put_round((idx, f"fp-{step}"), dummy_ev)
                    _ = entry.get_round((idx, f"fp-{step}"))
                    payload = base64.b64encode(f"img-{idx}-{step % 20}".encode()).decode()
                    h = img_cache.hash_part({"image_url": f"data:image/png;base64,{payload}"})
                    self.assertEqual(len(h), 64)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        self.assertEqual(errors, [])

    def test_passthrough_encode_request_returns_independent_copy(self) -> None:
        adapter = PassthroughAdapter("responses")
        original = {"model": "test", "input": [{"role": "user", "content": "hi"}]}
        encoded = adapter.encode_request(original)
        encoded.body["model"] = "mutated"
        self.assertEqual(original["model"], "test")


class ProviderMetricsAndClientRegressionsTests(unittest.TestCase):
    def test_metrics_writer_env_fallback_deep_copy_and_flush(self) -> None:
        with TemporaryDirectory() as tmp:
            trace_dir = Path(tmp) / "session-1" / "trace"
            writer = MetricsWriter(trace_dir, "exch-1")
            payload = ["initial"]
            with patch.dict(
                os.environ,
                {
                    "PI_RUA_RUN_ID": "",
                    "PI_RUA_JOB_ID": "",
                    "PI_RUA_ATTEMPT_ID": "",
                    "ROBOT_EXP_RUN_ID": "run-123",
                    "ROBOT_EXP_JOB_ID": "job-456",
                    "ROBOT_EXP_ATTEMPT_ID": "att-789",
                },
                clear=False,
            ):
                writer("turn_complete", 1, nested=payload)
            # Mutate caller list immediately after emit — emitted event keeps original snapshot
            payload.append("mutated_later")
            flush_metrics(timeout=5.0)

            metrics_path = Path(tmp) / "session-1" / "model_metrics.jsonl"
            rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["run_id"], "run-123")
            self.assertEqual(rows[0]["job_id"], "job-456")
            self.assertEqual(rows[0]["attempt_id"], "att-789")
            self.assertEqual(rows[0]["nested"], ["initial"])

    def test_live_timing_publish_deep_copies_nested_dicts(self) -> None:
        emitted: list[dict] = []

        def capture(event_type, attempt, **fields):
            emitted.append({"event_type": event_type, "attempt": attempt, **fields})

        timing = LiveTiming(capture, 1)
        timing["raw_usage"] = {"input_tokens": 10, "details": {"cached": 5}}
        timing["phases"] = {"prefill": 10.0}
        timing.publish()
        # Mutate nested dicts after publish — captured event must remain unchanged
        timing["raw_usage"]["details"]["cached"] = 999
        timing["phases"]["prefill"] = 999.0
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0]["raw_usage"]["details"]["cached"], 5)
        self.assertEqual(emitted[0]["timing"]["phases"]["prefill"], 10.0)

    def test_metrics_worker_sheds_only_progress_never_critical_events(self) -> None:
        with TemporaryDirectory() as tmp:
            worker = _MetricsWorker(maxsize=2)
            metrics_path = Path(tmp) / "metrics.jsonl"
            block_write = threading.Event()
            release_write = threading.Event()

            def slow_first_write(path_lock, mpath, raw_target, raw, event):
                if event.get("id") == "blocker":
                    block_write.set()
                    release_write.wait(timeout=5.0)
                _write_metrics_record(path_lock, mpath, raw_target, raw, event)

            lock = _get_path_lock(metrics_path)
            with patch(
                "pi_rua.runtime.provider.recording.metrics._write_metrics_record",
                side_effect=slow_first_write,
            ):
                worker.submit(lock, metrics_path, None, None, {"id": "blocker"}, sync=False, sheddable=False)
                self.assertTrue(block_write.wait(timeout=3.0))
                # Saturate progress budget (maxsize=2) with 5 progress events -> 3 dropped
                for i in range(5):
                    worker.submit(
                        lock,
                        metrics_path,
                        None,
                        None,
                        {"id": f"prog-{i}"},
                        sync=False,
                        sheddable=True,
                    )
                # Critical events MUST NOT be dropped even while progress queue is saturated
                for i in range(4):
                    worker.submit(
                        lock,
                        metrics_path,
                        None,
                        None,
                        {"id": f"crit-{i}"},
                        sync=False,
                        sheddable=False,
                    )
                release_write.set()
                worker.flush(timeout=5.0)

            rows = [json.loads(line)["id"] for line in metrics_path.read_text(encoding="utf-8").splitlines()]
            for i in range(4):
                self.assertIn(f"crit-{i}", rows)
            prog_rows = [r for r in rows if r.startswith("prog-")]
            self.assertEqual(len(prog_rows), 2)

    def test_non_retryable_sse_response_failure_classification(self) -> None:
        for code in (
            "context_length_exceeded",
            "invalid_request_error",
            "authentication_error",
            "permission_error",
            "insufficient_quota",
            "model_not_found",
        ):
            self.assertFalse(_is_retryable_response_failure({"code": code, "message": "err"}))
            self.assertFalse(_is_retryable_response_failure({"type": code, "message": "err"}))

        self.assertTrue(_is_retryable_response_failure({"code": "server_error", "message": "transient"}))
        self.assertTrue(_is_retryable_response_failure({"code": "rate_limit_exceeded", "message": "429"}))
        self.assertFalse(_is_retryable_response_failure(None))


class ConcurrencyAndSchedulerRegressionsTests(unittest.TestCase):
    def test_job_registry_atomic_completion_idempotent_and_locked_snapshot_reads(self) -> None:
        registry = JobRegistry()
        job = registry.create("demo_tool", {"x": 1}, "r1")
        out = ToolOutput(success=True, extra={"ok": True})
        self.assertTrue(registry.complete(job.job_id, out))
        # Second terminal transition is a no-op returning False
        self.assertFalse(registry.fail(job.job_id, RuntimeError("late error")))

        snap = registry.snapshot(job.job_id)
        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(snap.status, "succeeded")
        self.assertIs(snap.result, out)
        self.assertIsNone(snap.error)

        # JobTools reads through locked snapshots cleanly
        scheduler = ResourceScheduler(registry, max_parallel=2)
        jtools = JobTools(registry, scheduler)
        res = jtools.get_tool_result(job.job_id)
        self.assertTrue(res.output.success)
        self.assertEqual(res.output.extra["ok"], True)
        scheduler.close()

        # ParallelToolExecutor shares JobRegistry and reads locked snapshot cleanly
        executor = ParallelToolExecutor(Toolkit())
        executor._registry = registry  # noqa: SLF001
        job_exec_res = executor.job_result(job.job_id)
        self.assertIsNotNone(job_exec_res)
        assert job_exec_res is not None
        self.assertIs(job_exec_res.output, out)
        executor.close()

    def test_deepseek_files_singleflight_error_propagation_and_mid_upload_close(self) -> None:
        # 1. Singleflight error propagation: 1 POST for N concurrent callers on failure
        started = threading.Event()
        release = threading.Event()
        post_calls = 0

        class FailingTransport:
            def request(self, method, url, **kwargs):
                nonlocal post_calls
                post_calls += 1
                started.set()
                release.wait(timeout=5.0)
                raise RuntimeError("upload boom")

        files = DeepSeekFiles(FailingTransport(), "https://api.example/v1")  # type: ignore[arg-type]
        img_url = "data:image/png;base64," + base64.b64encode(b"pngbytes").decode()
        errs: list[BaseException] = []

        def run_prepare() -> None:
            body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}]}]}
            try:
                files.prepare_request(body, {"Authorization": "Bearer k"}, {})
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        t1 = threading.Thread(target=run_prepare)
        t2 = threading.Thread(target=run_prepare)
        t1.start()
        self.assertTrue(started.wait(timeout=3.0))
        t2.start()
        release.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        self.assertEqual(post_calls, 1)
        self.assertEqual(len(errs), 2)
        self.assertTrue(all("upload boom" in str(e) for e in errs))

        # 2. Mid-upload close() triggers best-effort DELETE and raises RuntimeError
        started2 = threading.Event()
        release2 = threading.Event()
        deleted_urls: list[str] = []

        class SlowSuccessTransport:
            def request(self, method, url, **kwargs):
                if method == "POST":
                    started2.set()
                    release2.wait(timeout=5.0)
                    return _FakeHttpResponse({"id": "file-orphan-1", "expires_at": 10**12})
                if method == "DELETE":
                    deleted_urls.append(url)
                    return _FakeHttpResponse({"deleted": True})
                raise AssertionError(f"unexpected {method}")

        files2 = DeepSeekFiles(SlowSuccessTransport(), "https://api.example/v1")  # type: ignore[arg-type]
        err2: list[BaseException] = []

        def upload_thread() -> None:
            body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}]}]}
            try:
                files2.prepare_request(body, {"Authorization": "Bearer k"}, {})
            except BaseException as exc:  # noqa: BLE001
                err2.append(exc)

        tu = threading.Thread(target=upload_thread)
        tu.start()
        self.assertTrue(started2.wait(timeout=3.0))
        files2.close()
        release2.set()
        tu.join(timeout=5.0)
        self.assertEqual(len(err2), 1)
        self.assertIsInstance(err2[0], RuntimeError)
        self.assertEqual(deleted_urls, ["https://api.example/files/file-orphan-1"])

    def test_broker_files_post_acquire_close_releases_lease_and_broker_closed_guard(self) -> None:
        with TemporaryDirectory() as tmp:
            # 1. FileBroker closed guard refuses acquire & _record after close()
            broker = FileBroker(
                Path(tmp) / "broker",
                transport=SimpleNamespace(),
                api_url="https://api.example/v1",
                authorization="Bearer k",
                capacity=4,
            )
            broker.close()
            with self.assertRaises(RuntimeError):
                broker.acquire("req-1", "sess-1", [{"sha256": "a" * 64, "bytes": 10, "media_type": "image/png"}])
            with self.assertRaises(RuntimeError):
                broker._record("release", request_id="req-1")  # noqa: SLF001

            # 2. _BrokerFiles releases newly acquired lease if closed during /v1/acquire
            started = threading.Event()
            release = threading.Event()
            released_bodies: list[dict] = []

            class SlowBrokerTransport:
                def request(self, method, url, **kwargs):
                    body = json.loads(kwargs["content"].decode())
                    if url.endswith("/acquire"):
                        started.set()
                        release.wait(timeout=5.0)
                        sha = body["images"][0]["sha256"]
                        return _FakeHttpResponse(
                            {
                                "request_id": body["request_id"],
                                "files": {sha: {"file_id": "file-reused", "expires_at": 10**12}},
                            }
                        )
                    if url.endswith("/release"):
                        released_bodies.append(body)
                        return _FakeHttpResponse({"released": True})
                    raise AssertionError(f"unexpected {url}")

            bf = _BrokerFiles(SlowBrokerTransport(), "http://broker.local", tmp)
            img_url = "data:image/png;base64," + base64.b64encode(b"imgdata").decode()
            errs: list[BaseException] = []

            def prep() -> None:
                body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}]}]}
                try:
                    bf.prepare_request(body, {"Authorization": "Bearer k"}, {})
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            t = threading.Thread(target=prep)
            t.start()
            self.assertTrue(started.wait(timeout=3.0))
            bf.close()
            release.set()
            t.join(timeout=5.0)
            self.assertEqual(len(errs), 1)
            self.assertIsInstance(errs[0], RuntimeError)
            self.assertEqual(len(released_bodies), 1)

    def test_async_sink_defers_underlying_close_when_drain_is_blocked(self) -> None:
        entered = threading.Event()
        unblock = threading.Event()
        events_log: list[str] = []

        class BlockingSink:
            def emit(self, _record):
                events_log.append("emit_start")
                entered.set()
                unblock.wait(timeout=5.0)
                events_log.append("emit_end")

            def close(self):
                events_log.append("close")

        sink = AsyncSink(BlockingSink(), capacity=4)  # type: ignore[arg-type]
        sink.emit({"k": 1})  # type: ignore[arg-type]
        self.assertTrue(entered.wait(timeout=3.0))
        # close() times out quickly while emit() is still running — MUST NOT call underlying close() yet!
        sink.close(timeout=0.05)
        self.assertNotIn("close", events_log)
        # Emit after close is safely dropped
        sink.emit({"k": 2})  # type: ignore[arg-type]
        self.assertGreaterEqual(sink.dropped, 1)

        unblock.set()
        sink._thread.join(timeout=5.0)  # noqa: SLF001
        self.assertEqual(events_log, ["emit_start", "emit_end", "close"])

    def test_remote_artifact_mirror_singleflight_propagates_error(self) -> None:
        with TemporaryDirectory() as tmp:
            store = ArtifactStore(Path(tmp))
            started = threading.Event()
            release = threading.Event()
            calls = 0

            class FailingClient:
                def artifact_bytes(self, _remote_id: str) -> bytes:
                    nonlocal calls
                    calls += 1
                    started.set()
                    release.wait(timeout=5.0)
                    raise RuntimeError("remote fetch failed")

            mirror = RemoteArtifactMirror(FailingClient(), store)
            errs: list[BaseException] = []

            def run() -> None:
                try:
                    mirror.mirror_ref({"artifact_id": "a" * 64})
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            t1 = threading.Thread(target=run)
            t2 = threading.Thread(target=run)
            t1.start()
            self.assertTrue(started.wait(timeout=3.0))
            t2.start()
            release.set()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            self.assertEqual(calls, 1)
            self.assertEqual(len(errs), 2)
            self.assertTrue(all("remote fetch failed" in str(e) for e in errs))

    def test_async_persistence_concurrent_close_both_wait_for_worker_drain(self) -> None:
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def slow_write() -> None:
            started.set()
            release.wait(timeout=5.0)
            finished.set()

        persistence = AsyncPersistence()
        persistence.submit("slow", slow_write, estimated_bytes=10)
        self.assertTrue(started.wait(timeout=3.0))

        saw_finished: list[bool] = []

        def closer() -> None:
            persistence.close()
            saw_finished.append(finished.is_set())

        c1 = threading.Thread(target=closer)
        c2 = threading.Thread(target=closer)
        c1.start()
        c2.start()
        release.set()
        c1.join(timeout=5.0)
        c2.join(timeout=5.0)
        self.assertEqual(saw_finished, [True, True])

    def test_codex_event_source_route_lock_prevents_post_exit_enqueue(self) -> None:
        class FakeRouter:
            def route_notification(self, _note):
                return None

        fake_codex = SimpleNamespace(_client=SimpleNamespace(_router=FakeRouter()))
        bus = EventBus()
        src = CodexEventSource(fake_codex, "0.147.0", bus, CodexAgentEventAdapter())
        with src:
            wrapped = fake_codex._client._router.route_notification  # noqa: SLF001
        # After __exit__, calling the old wrapped handler must NOT enqueue anything
        wrapped(SimpleNamespace(method="item/started", payload=None))
        self.assertTrue(src._queue.empty())  # noqa: SLF001

    def test_codex_agent_prestart_validation_does_not_leak_mcp_server(self) -> None:
        from pi_rua.runtime.agents.codex.agent import CodexAgent

        # isolated=True without session_dir MUST fail BEFORE starting HttpMcpServer
        agent = CodexAgent(model="test-model", isolated=True)
        with (
            patch("pi_rua.runtime.mcp.http.HttpMcpServer") as mock_mcp,
            patch.dict("sys.modules", {"openai_codex": SimpleNamespace()}),
        ):
            with self.assertRaises(ValueError):
                agent.run(
                    prompt=Prompt(user="hi", system="sys"),
                    task="hi",
                    toolkit=Toolkit(),
                    executor=ParallelToolExecutor(Toolkit()),
                    session_dir=None,
                )
            mock_mcp.assert_not_called()


if __name__ == "__main__":
    unittest.main()
