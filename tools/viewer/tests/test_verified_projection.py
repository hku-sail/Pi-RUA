"""API contract for verified infrastructure replacements and their replay identities."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from exp_runner.utils import batch_id
from fastapi.testclient import TestClient
from viewer.server import create_app


class VerifiedProjectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.main = self.root / "main"
        self.retry = self.root / "retry"
        self.job = "object-2_repeat00"
        self.audit = self.main / "verified_results.json"
        self.attempt = Path("episodes") / self.job / "attempt_001"
        self.status = self.attempt / "status.json"
        self.replay = self.attempt / "artifacts/runs/session"
        for directory, classification in ((self.main, "invalid"), (self.retry, "task_failure")):
            session = directory / self.replay
            session.mkdir(parents=True)
            self.write(directory / "manifest.json", {
                "jobs": [{"id": self.job, "task": "object-2", "seed": 0, "repeat": 0}],
                "tasks": [{"id": "object-2", "max_steps": 280}],
            })
            self.write(directory / self.status, {
                "archived": True, "state": "completed", "classification": classification,
                "result_error": "provider failure" if directory == self.main else None,
                "native_result": {"accepted": directory == self.retry, "task_success": False},
            })
            self.write(session / "native_outcome.json", {
                "task_success": False, "native_steps": 211, "native_outcome": "done",
                "reason": "completion_claimed", "private_secret": "do-not-publish",
            })
            self.write(session / "result.json", {
                "agent_message": "Placed bottle. api_key=secret-value", "config": {"secret": "do-not-publish"},
            })
            (session / "trajectory.jsonl").write_text("")
            tokens = 19 if directory == self.retry else 250
            (session / "model_metrics.jsonl").write_text(json.dumps({
                "event_type": "request_finished", "exchange_id": "e", "provider_attempt_id": "e:1",
                "raw_usage": {"total_tokens": tokens}, "status": "completed",
            }) + "\n")
        self.evidence = {
            "task": "object-2", "verdict": "task_failure", "original_verdict": "invalid",
            "original_status_file": str(self.status), "used_infrastructure_retry": True,
            "selected_status_file": str("../retry" / self.status),
            "trajectory": str("../retry" / self.replay / "trajectory.jsonl"),
            "steps": 211, "outcome": "done",
        }
        self.write(self.audit, {"episodes": [self.evidence]})
        self.links = self.main / "infrastructure_retries.jsonl"
        self.write(self.links, {"tasks": ["object-2"], "run": str(self.retry)})
        self.app = create_app([self.main, self.retry])
        self.client = TestClient(self.app)

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value) + "\n")

    def evaluation(self, bid=None):
        response = self.client.get("/api/evaluation", params={"batch_id": bid} if bid else {})
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_selected_replay_metrics_and_original_remain_available(self):
        data = self.evaluation()
        row, = data["runs"]
        self.assertTrue(data["verified_projection"])
        self.assertEqual((row["source_batch_name"], row["trace_orig_episode"]), ("retry", self.job))
        self.assertEqual(row["agent_message"], "Placed bottle. api_key=[redacted]")
        self.assertEqual((row["native_success"], row["native_outcome"], row["native_reason"]),
                         (False, "done", "completion_claimed"))
        self.assertEqual(data["metrics"]["total_tokens"], row["metrics"]["total_tokens"])
        self.assertEqual(row["metrics"]["total_tokens"], 19)
        history = row["attempt_history"]
        self.assertEqual([(a["batch_name"], a["classification"], a["reason"]) for a in history],
                         [("main", "invalid", "provider failure"), ("retry", "task_failure", "completion_claimed")])
        self.assertEqual(row["run_id"], self.evaluation(batch_id(self.retry))["runs"][0]["run_id"])
        originals = self.evaluation(batch_id(self.main) + "-raw")
        self.assertEqual(originals["runs"][0]["run_id"], history[0]["run_id"])
        self.assertEqual(originals["metrics"]["total_tokens"], 250)
        self.assertNotEqual(history[0]["run_id"], row["run_id"])
        for attempt in history:
            self.assertEqual(self.client.get("/api/runs/" + attempt["run_id"]).status_code, 200)
        self.assertEqual(len(self.client.get("/api/batches").json()), 3)
        self.assertNotIn("do-not-publish", str(row))
        self.assertNotIn("secret-value", str(row))

    def test_sse_first_frame_uses_get_projection(self):
        class Connected:
            async def is_disconnected(self):
                return False

        async def first_event():
            endpoint = next(r.endpoint for r in self.app.routes if r.path == "/api/evaluation/events")
            stream = (await endpoint(Connected())).body_iterator
            try:
                return json.loads((await anext(stream)).split("data: ", 1)[1])
            finally:
                await stream.aclose()

        frame = asyncio.run(first_event())
        get = self.evaluation()
        self.assertEqual((get["metrics"], get["runs"]), (frame["metrics"], frame["runs"]))

    def test_unregistered_unmapped_or_stale_records_cannot_replace(self):
        c = TestClient(create_app(self.main))
        self.assertEqual(c.get("/api/evaluation").json()["runs"][0]["classification"], "invalid")
        for change in ({"task": "wrong-task"}, {"steps": 10}, {"outcome": "success_reached"},
                       {"selected_status_file": "../other/episodes/x/attempt_001/status.json"},
                       {"trajectory": "bogus/trajectory.jsonl"}):
            with self.subTest(change=change):
                self.write(self.audit, {"episodes": [{**self.evidence, **change}]})
                self.assertEqual(self.evaluation()["runs"][0]["classification"], "invalid")
        self.write(self.audit, {"episodes": [self.evidence]})
        self.links.write_text("{")
        self.assertNotIn("verified_projection", self.evaluation())

    def test_original_failed_before_session_creation(self):
        (self.main / self.replay).rename(self.root / "detached")
        row = self.evaluation()["runs"][0]
        self.assertEqual(row["classification"], "task_failure")
        self.assertIsNone(row["attempt_history"][0]["run_id"])

    def test_sse_rejects_unknown_batch_before_streaming(self):
        response = self.client.get("/api/evaluation/events", params={"batch_id": "nonexistent"})
        self.assertEqual(response.status_code, 404)

    def test_blank_lines_in_retry_ledger_and_english_raw_label(self):
        self.links.write_text("\n" + json.dumps({"tasks": ["object-2"], "run": str(self.retry)}) + "\n\n")
        self.assertTrue(self.evaluation()["verified_projection"])
        batches = self.client.get("/api/batches").json()
        raw = next(b for b in batches if b["id"].endswith("-raw"))
        self.assertTrue(raw["name"].endswith(" (Original)"))
        self.assertNotIn("原始批次", raw["name"])

    def test_describe_run_handles_missing_selected_attempt_across_multiple_attempts(self):
        from types import SimpleNamespace

        from viewer.server import _describe_run

        session_root = self.main / self.replay
        collection = SimpleNamespace(readers={"r1": SimpleNamespace(root=session_root)})
        row = {
            "run_id": "r1",
            "selected_attempt": None,
            "attempts": [{"id": "attempt_001", "selected": False}, {"id": "attempt_002", "selected": True}],
        }
        described = _describe_run(row, self.main, collection)
        self.assertEqual(described["trace_orig_episode"], f"{self.job}_attempt_002")

    def test_dynamic_worklist_unselected_attempt_history_and_verified_plan_guard(self):
        from types import SimpleNamespace

        from viewer.server import _describe_run, _verified_plan

        session_root = self.main / self.replay
        collection = SimpleNamespace(readers={"r1": SimpleNamespace(root=session_root)})
        row = {
            "run_id": "r1",
            "error": "rate_limit_exhausted",
            "selected_attempt": None,
            "attempts": [
                {"id": "attempt_001", "selected": False, "classification": "invalid", "failure_code": "http_429"},
                {"id": "attempt_002", "selected": False, "classification": "invalid", "failure_code": "timeout"},
            ],
        }
        described = _describe_run(row, self.main, collection, is_dynamic=True)
        self.assertEqual(described["trace_orig_episode"], self.job)
        self.assertEqual(described["attempt_history"][0]["reason"], "http_429")
        self.assertIsNone(described["attempt_history"][0]["run_id"])
        self.assertEqual(described["attempt_history"][1]["run_id"], "r1")
        self.assertEqual(described["attempt_history"][1]["reason"], "rate_limit_exhausted")

        # Dynamic worklist runs must not trigger legacy verified_results.json projection
        manifest_path = self.main / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["scheduler"] = "dynamic_worklist"
        manifest["layout_version"] = 2
        self.write(manifest_path, manifest)
        self.assertEqual(_verified_plan(self.main, {self.main: "m", self.retry: "r"}), {})

    def test_eval_cache_invalidates_when_retry_batch_updates_and_bypasses_active_retry(self):
        import os

        from viewer.catalog import _quick_batch_status

        # 1. Populate eval_cache on initial request
        first = self.evaluation()
        self.assertEqual(first["metrics"]["total_tokens"], 19)

        # 2. Append to ONLY the referenced retry batch's model_metrics.jsonl (leave self.main untouched)
        retry_metrics = self.retry / self.replay / "model_metrics.jsonl"
        with retry_metrics.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "event_type": "request_finished",
                        "exchange_id": "e2",
                        "provider_attempt_id": "e2:1",
                        "raw_usage": {"total_tokens": 58},
                        "status": "completed",
                    }
                )
                + "\n"
            )
        st = retry_metrics.stat()
        os.utime(retry_metrics, (st.st_atime + 2.0, st.st_mtime + 2.0))

        updated = self.evaluation()
        self.assertEqual(updated["metrics"]["total_tokens"], 77)

        # 3. Updating infrastructure_retries.jsonl updates _quick_batch_status mtime
        _, mtime_before = _quick_batch_status(self.main)
        links_st = self.links.stat()
        os.utime(self.links, (links_st.st_atime + 5.0, links_st.st_mtime + 5.0))
        _, mtime_after = _quick_batch_status(self.main)
        self.assertGreater(mtime_after, mtime_before)

        # 4. Active retry batch must bypass eval_cache writes/reads
        retry_status = self.retry / self.status
        self.write(
            retry_status,
            {
                "archived": False,
                "state": "running",
                "classification": "task_failure",
                "native_result": {"accepted": True, "task_success": False},
            },
        )
        rst = retry_status.stat()
        os.utime(retry_status, (rst.st_atime + 3.0, rst.st_mtime + 3.0))
        self.app.state.viewer_state.eval_cache.clear()
        _ = self.evaluation()
        self.assertEqual(len(self.app.state.viewer_state.eval_cache), 0)

