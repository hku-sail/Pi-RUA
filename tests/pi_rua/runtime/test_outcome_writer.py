"""Unit tests for pi_rua.runtime.artifacts.outcome_writer and slimmed agent artifact finalizers."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pi_rua.runtime.agents.claude_code.artifacts import finalize_model_records as finalize_claude
from pi_rua.runtime.agents.codex.artifacts import finalize_model_records as finalize_codex
from pi_rua.runtime.artifacts.outcome_writer import summarize_exchange_usage, write_episode_outcome


class _FakeGateway:
    def __init__(self, trace_records: list[dict]) -> None:
        self.trace_records = trace_records
        self.reports: list[dict] = []

    def persist_report(self, report: dict) -> None:
        self.reports.append(report)


class _FakeEventBus:
    def __init__(self) -> None:
        self.events: list[object] = []

    def emit(self, event: object) -> None:
        self.events.append(event)


class OutcomeWriterTest(unittest.TestCase):
    def test_write_episode_outcome_and_usage_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "session_001"
            records = [
                {
                    "index": 1,
                    "usage": {
                        "input_tokens": 800,
                        "output_tokens": 200,
                        "total_tokens": 1000,
                        "input_tokens_details": {"cached_tokens": 400},
                    },
                },
                {
                    "index": 2,
                    "usage": {
                        "input_tokens": 400,
                        "output_tokens": 100,
                        "cache_read_input_tokens": 200,
                    },
                },
            ]
            out_path = write_episode_outcome(
                session_dir,
                trace_format="codex_responses",
                records=records,
                stop_reason="finish",
                main_thread_id="th_1",
            )
            self.assertEqual(out_path, session_dir / "episode_outcome.json")
            doc = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(doc["schema_version"], 1)
            self.assertEqual(doc["status"], "completed")
            self.assertEqual(doc["stop_reason"], "finish")
            self.assertEqual(doc["main_thread_id"], "th_1")
            self.assertEqual(doc["usage_summary"]["exchange_count"], 2)
            self.assertEqual(doc["usage_summary"]["exchanges_with_usage"], 2)
            self.assertEqual(doc["usage_summary"]["input_tokens"], 1400)
            self.assertEqual(doc["usage_summary"]["cached_tokens"], 600)
            self.assertEqual(doc["usage_summary"]["output_tokens"], 300)
            self.assertEqual(doc["usage_summary"]["total_tokens"], 1700)

    def test_codex_finalize_writes_outcome_and_diagnoses_provider_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "codex_sess"
            session_dir.mkdir(parents=True)
            gateway = _FakeGateway(
                [
                    {
                        "index": 1,
                        "thread_id": "th_main",
                        "status": 429,
                        "complete": False,
                        "error": "Rate limit exceeded",
                    }
                ]
            )
            result = SimpleNamespace(
                main_thread_id="th_main",
                trace_format="codex_responses",
                stop_reason="error",
                provider_error=None,
                provider_http_status=None,
                provider_log_path=None,
                error=None,
                traceback=None,
            )
            bus = _FakeEventBus()
            finalize_codex(gateway, result, session_dir, bus)

            self.assertEqual(result.provider_http_status, 429)
            self.assertIsNotNone(result.provider_error)
            self.assertEqual(result.error, result.provider_error)
            self.assertEqual(len(bus.events), 1)
            self.assertEqual(len(gateway.reports), 1)
            self.assertTrue(gateway.reports[0]["records_frozen"])

            outcome = json.loads((session_dir / "episode_outcome.json").read_text(encoding="utf-8"))
            self.assertEqual(outcome["status"], "error")
            self.assertEqual(outcome["http_status"], 429)
            self.assertFalse((session_dir / "train.jsonl").exists())

    def test_claude_finalize_writes_outcome_and_gateway_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "claude_sess"
            session_dir.mkdir(parents=True)
            gateway = _FakeGateway(
                [
                    {
                        "index": 1,
                        "status": 200,
                        "complete": True,
                        "usage": {"input_tokens": 300, "output_tokens": 200},
                    }
                ]
            )
            result = SimpleNamespace(
                main_thread_id="cl_main",
                stop_reason="finish",
                provider_error=None,
                provider_http_status=None,
                provider_log_path=None,
                error=None,
            )
            bus = _FakeEventBus()
            finalize_claude(gateway, result, session_dir, bus)

            self.assertIsNone(result.provider_error)
            self.assertEqual(len(bus.events), 0)
            self.assertEqual(len(gateway.reports), 1)
            outcome = json.loads((session_dir / "episode_outcome.json").read_text(encoding="utf-8"))
            self.assertEqual(outcome["status"], "completed")
            self.assertEqual(outcome["trace_format"], "claude_messages")
            self.assertEqual(outcome["usage_summary"]["total_tokens"], 500)

    def test_anthropic_cache_usage_summation_and_bool_exclusion(self) -> None:
        summary = summarize_exchange_usage(
            [
                {
                    "usage": {
                        "input_tokens": 100,
                        "cache_read_input_tokens": 400,
                        "cache_creation_input_tokens": 50,
                        "output_tokens": 30,
                    }
                },
                {
                    "usage": {
                        "input_tokens": True,
                        "output_tokens": False,
                        "total_tokens": True,
                    }
                },
            ]
        )
        self.assertEqual(summary["exchanges_with_usage"], 1)
        self.assertEqual(summary["input_tokens"], 550)
        self.assertEqual(summary["cached_tokens"], 400)
        self.assertEqual(summary["cache_write_tokens"], 50)
        self.assertEqual(summary["output_tokens"], 30)
        self.assertEqual(summary["total_tokens"], 580)


if __name__ == "__main__":
    unittest.main()
