"""Dashboard Web API, redaction, and multi-batch registration tests."""

import json
import tempfile
import unittest
from pathlib import Path

from exp_runner.metrics import summarize
from exp_runner.utils import batch_id, redact
from fastapi.testclient import TestClient
from viewer.server import create_app


class MetricsAndMultiBatchTests(unittest.TestCase):
    def test_weighted_speed_and_subset_usage(self):
        rows = [
            dict(
                complete=True,
                elapsed_s=2,
                usage={
                    "input_tokens": 100,
                    "output_tokens": 10,
                    "input_tokens_details": {"cached_tokens": 80},
                    "output_tokens_details": {"reasoning_tokens": 8},
                },
            ),
            dict(complete=True, elapsed_s=8, usage={"input_tokens": 300, "output_tokens": 30}),
            dict(complete=False, elapsed_s=12, usage={}),
        ]
        m = summarize(rows)
        self.assertEqual(m["effective_output_tokens_per_s"], 4)
        self.assertEqual(m["total_tokens"], 440)
        self.assertEqual(m["reasoning_tokens"], 8)
        self.assertEqual(m["cache_hit_ratio"], 0.8)
        self.assertEqual(m["cache_write_tokens"], None)
        self.assertEqual(m["latency_p50_s"], 5)
        self.assertEqual(m["usage_reports"], 2)
        self.assertIsNone(summarize([])["total_tokens"])

    def test_redaction(self):
        clean = redact({"api_key": "fixture", "call": "Bearer foo sk-abcdefghijk", "safe": "x"})
        self.assertNotIn("fixture", str(clean))
        self.assertNotIn("abcdefghijk", str(clean))
        self.assertEqual(clean["safe"], "x")

    def test_task_errors_are_exposed_and_redacted(self):
        with tempfile.TemporaryDirectory() as directory:
            b = Path(directory)
            (b / "manifest.json").write_text(json.dumps({"model": {"model": "ark"}, "jobs": [{"id": "j0", "task": "t0"}]}))
            attempt = b / "episodes/j0/attempt_001"
            attempt.mkdir(parents=True)
            (attempt / "status.json").write_text(
                json.dumps(
                    {
                        "state": "completed",
                        "classification": "invalid",
                        "error": "HTTP 429 Bearer fixture-secret",
                        "exit_code": 1,
                    }
                )
            )
            with TestClient(create_app(b)) as client:
                row = client.get("/api/evaluation").json()["runs"][0]
                self.assertEqual(row["classification"], "invalid")
                self.assertFalse(row["accepted"])
                self.assertEqual(row["error"], "HTTP 429 [redacted]")
                self.assertEqual(row["exit_code"], 1)

    def test_multibatch_registration_and_partial_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batches = []
            for i in range(2):
                b = root / f"batch_{i}"
                b.mkdir()
                batches.append(b)
                (b / "manifest.json").write_text(
                    json.dumps({"model": {"model": "deepseek"}, "jobs": [{"id": "j0", "task": "t0"}]})
                )
            with TestClient(create_app(batches)) as client:
                listed = client.get("/api/batches").json()
                self.assertEqual(len(listed), 2)
                data = client.get("/api/evaluation", params={"batch_id": batch_id(batches[1])}).json()
                self.assertIsNone(data["runs"][0]["metrics"]["total_tokens"])
                self.assertEqual(client.get("/api/evaluation?batch_id=../../etc").status_code, 404)
                self.assertEqual(client.get("/dashboard.js").status_code, 200)
                self.assertEqual(client.get("/api/health").status_code, 200)
                self.assertEqual(client.get("/api/runs").status_code, 200)
                self.assertEqual(client.get("/replay").status_code, 404)
                (batches[0] / "manifest.json").write_text("{")
                self.assertEqual(client.get("/api/evaluation").status_code, 503)

    def test_legacy_js_shims_point_to_static_dashboard_modules(self):
        with tempfile.TemporaryDirectory() as directory:
            b = Path(directory)
            (b / "manifest.json").write_text(json.dumps({"model": {"model": "deepseek"}, "jobs": []}))
            with TestClient(create_app(b)) as client:
                dash = client.get("/dashboard.js")
                self.assertEqual(dash.status_code, 200)
                self.assertIn("javascript", dash.headers.get("content-type", ""))
                self.assertIn('import "/static/dashboard/main.js";', dash.text)
                self.assertIn('export * from "/static/dashboard/main.js";', dash.text)
                self.assertNotIn('from "./', dash.text)
                self.assertNotIn('from "../', dash.text)

                hub = client.get("/hub.js")
                self.assertEqual(hub.status_code, 200)
                self.assertIn("javascript", hub.headers.get("content-type", ""))
                self.assertIn('import "/static/dashboard/hub_views.js";', hub.text)
                self.assertIn('export * from "/static/dashboard/hub_views.js";', hub.text)
                self.assertNotIn('from "./', hub.text)
                self.assertNotIn('from "../', hub.text)

                self.assertEqual(client.get("/static/dashboard/main.js").status_code, 200)
                self.assertEqual(client.get("/static/dashboard/hub_views.js").status_code, 200)



if __name__ == "__main__":
    unittest.main()
