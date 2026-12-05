import copy
import gzip
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from exp_runner.batch import BatchReader
from exp_runner.metrics import summarize_attempts
from exp_runner.reconcile import provider_response
from exp_runner.utils import JsonLines
from fastapi.testclient import TestClient
from viewer.server import create_app

from pi_rua.runtime.provider.backends import ArkDeepSeekResponsesAdapter
from pi_rua.runtime.provider.client import ModelClient
from pi_rua.runtime.provider.recording.metrics import MetricsWriter
from pi_rua.runtime.provider.registry import build_provider_adapter


class ArkBatchTests(unittest.TestCase):
    def events(self):
        return [
            dict(event_type="request_started", exchange_id="e", provider_attempt_id="e:1"),
            dict(event_type="request_finished", exchange_id="e", provider_attempt_id="e:1", status="error"),
            dict(event_type="request_started", exchange_id="e", provider_attempt_id="e:2"),
            dict(
                event_type="request_finished",
                exchange_id="e",
                provider_attempt_id="e:2",
                status="completed",
                raw_usage={
                    "input_tokens": 100,
                    "output_tokens": 10,
                    "total_tokens": 115,
                    "input_tokens_details": {"cached_tokens": 80},
                    "output_tokens_details": {"reasoning_tokens": 5},
                },
            ),
            dict(event_type="exchange_finished", exchange_id="e", provider_attempt_id="e:0", complete=True),
        ]

    def test_retry_duplicate_and_usage_subsets(self):
        events = self.events()
        m = summarize_attempts(events + events)
        self.assertEqual((m["total_tokens"], m["http_attempts"], m["model_rounds"], m["unknown_attempts"]), (115, 2, 1, 1))
        self.assertEqual((m["cached_tokens"], m["reasoning_tokens"], m["retries"]), (80, 5, 1))
        self.assertIsNone(summarize_attempts(events[:2])["total_tokens"])

    def test_partial_tail_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events"
            path.write_text('{"x":1}\n{"x":')
            reader = JsonLines(path)
            reader.refresh()
            self.assertEqual(reader.records, [{"x": 1}])
            with path.open("a") as f:
                f.write("2}\nbroken\n")
            reader.refresh()
            fresh = JsonLines(path)
            fresh.refresh()
            self.assertEqual(reader.records, fresh.records)
            self.assertEqual(fresh.errors, 1)

    def test_pending_dynamic_archive_and_media_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch = root / "batch"
            batch.mkdir()
            jobs = [{"id": f"job{i}", "task": f"task{i}"} for i in range(12)]
            (batch / "manifest.json").write_text(json.dumps({"jobs": jobs}))
            reader = BatchReader(batch)
            self.assertEqual(len(reader.refresh()["runs"]), 12)
            attempt = batch / "episodes/job0/attempt_001"
            attempt.mkdir(parents=True)
            scratch = root / "scratch"
            session = scratch / "runs/session"
            session.mkdir(parents=True)
            (session / "model_metrics.jsonl").write_text("".join(json.dumps(e) + "\n" for e in self.events()))
            status = {"state": "running", "scratch": str(scratch)}
            (attempt / "status.json").write_text(json.dumps(status))
            self.assertEqual(reader.refresh()["metrics"]["total_tokens"], 115)
            shutil.copytree(scratch, attempt / "artifacts")
            status.update(archived=True, state="completed")
            (attempt / "status.json").write_text(json.dumps(status))
            self.assertEqual(reader.refresh()["metrics"], BatchReader(batch).refresh()["metrics"])
            self.assertEqual(reader.refresh()["metrics"]["total_tokens"], 115)
            with TestClient(create_app(batch)) as client:
                data = client.get("/api/evaluation").json()
                self.assertEqual(len(data["runs"]), 12)
                self.assertEqual(data["metrics"]["total_tokens"], 115)
                rid = data["runs"][0]["run_id"]
                self.assertEqual(client.get(f"/api/runs/{rid}/media/model_metrics.jsonl").status_code, 404)
                self.assertEqual(client.get("/api/evaluation?batch_id=unknown").status_code, 404)

    def test_adapter_policy_and_registry(self):
        adapter = build_provider_adapter("ark_deepseek.responses", client_protocol="responses")
        original = {"input": [{"role": "user", "content": "hello"}], "reasoning": {"effort": "high"}}
        request = copy.deepcopy(original)
        body = adapter.encode_request(request).body
        self.assertEqual(original, request)
        self.assertNotIn("reasoning", body)
        self.assertEqual(body["thinking"], {"type": "enabled"})
        self.assertEqual(body["caching"], {"type": "disabled"})
        with self.assertRaises(ValueError):
            adapter.encode_request({"previous_response_id": "x"})

    def test_incomplete_response_usage(self):
        raw = b'data: {"type":"response.incomplete","response":{"status":"incomplete","usage":{"input_tokens":10,"output_tokens":4096,"total_tokens":4106}}}\n\n'
        self.assertEqual(provider_response(raw)["usage"]["total_tokens"], 4106)
        self.assertEqual(provider_response(raw)["status"], "incomplete")

    def test_actual_client_retry_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "codex_responses"
            trace.mkdir()
            writer = MetricsWriter(trace, "exchange_0000")
            client = ModelClient("https://fixture.invalid", adapter=ArkDeepSeekResponsesAdapter(), max_retries=1, retry_backoff_initial_s=0)
            response = b'data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":4,"output_tokens":2,"total_tokens":6}}}\n\n'
            replies = [(500, {}, b'{"error":"retry"}'), (200, {}, response)]
            try:
                with patch("pi_rua.runtime.provider.client._send_provider_request", side_effect=replies):
                    exchange = {"provider_attempts": [], "_metrics": writer}
                    result = client.send(target="https://fixture.invalid/responses", request_bytes=b"{}", headers={}, exchange=exchange)
                    self.assertEqual(copy.deepcopy(exchange["provider_attempts"]), exchange["provider_attempts"])
                self.assertEqual(result[2], response)
            finally:
                client.close()
            ledger = JsonLines(Path(tmp) / "model_metrics.jsonl")
            ledger.refresh()
            m = summarize_attempts(ledger.records)
            self.assertEqual((m["total_tokens"], m["http_attempts"], m["unknown_attempts"]), (6, 2, 1))
            self.assertEqual(gzip.open(trace / "exchange_0000/attempt_002.response.gz").read(), response)


if __name__ == "__main__":
    unittest.main()
