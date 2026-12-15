"""Online watch mode, live scratch streaming, telemetry extraction, and cost/context metrics tests."""

import json
import tempfile
import time
import unittest
from pathlib import Path

from exp_runner.metrics import estimate_cost, infer_context_window, summarize
from exp_runner.utils import batch_id
from fastapi.testclient import TestClient
from viewer.server import create_app


class OnlineModeTests(unittest.TestCase):
    def test_context_window_pricing_and_enriched_summary(self):
        self.assertEqual(infer_context_window("gpt-6.1-sol_reasoning_high"), 1000000)
        self.assertEqual(infer_context_window("deepseek-v41"), 128000)
        self.assertEqual(infer_context_window("qwen3.8-27b"), 262144)
        self.assertEqual(infer_context_window("custom", configured=65536), 65536)

        pricing = {
            "input_per_1m": 2.0,
            "cached_input_per_1m": 0.2,
            "cache_write_per_1m": 2.0,
            "output_per_1m": 10.0,
        }
        rows = [
            dict(
                complete=True,
                elapsed_s=2.0,
                usage={
                    "input_tokens": 1000,
                    "output_tokens": 200,
                    "input_tokens_details": {"cached_tokens": 200},
                    "output_tokens_details": {"reasoning_tokens": 150},
                },
            ),
            dict(
                complete=True,
                elapsed_s=3.0,
                usage={
                    "input_tokens": 4000,
                    "output_tokens": 300,
                    "input_tokens_details": {"cached_tokens": 3600},
                    "output_tokens_details": {"reasoning_tokens": 200},
                },
            ),
        ]
        m = summarize(rows, context_window=200000, pricing=pricing)
        self.assertEqual(m["latest_input_tokens"], 4000)
        self.assertEqual(m["context_peak"], 4000)
        self.assertEqual(m["context_window"], 200000)
        self.assertAlmostEqual(m["context_usage_ratio"], 0.02)
        self.assertEqual(m["uncached_input_tokens"], 800 + 400)
        self.assertEqual(m["visible_output_tokens"], 50 + 100)
        self.assertAlmostEqual(m["cache_hit_ratio"], 3800 / 5000)
        self.assertAlmostEqual(m["recent_cache_hit_ratio"], 3800 / 5000)
        # Cost: uncached 1200 * 2 + cached 3800 * 0.2 + out 500 * 10 = 2400 + 760 + 5000 = 8160 / 1e6
        self.assertAlmostEqual(m["estimated_cost_usd"], 0.00816)
        # Saved: 3800 * (2.0 - 0.2) / 1e6 = 0.00684
        self.assertAlmostEqual(m["cache_saved_usd"], 0.00684)
        c0, s0 = estimate_cost(rows[1]["usage"], pricing)
        self.assertAlmostEqual(c0, (400 * 2.0 + 3600 * 0.2 + 300 * 10.0) / 1e6)
        self.assertAlmostEqual(s0, (3600 * 1.8) / 1e6)

    def test_online_watch_discovers_work_dirs_and_registered_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dirs = root / "work_dirs"
            work_dirs.mkdir()
            custom_out = root / "outputs" / "custom_exp_live"

            app = create_app(watch_roots=[work_dirs])
            with TestClient(app) as client:
                # Starts cleanly even with empty work_dirs
                self.assertEqual(client.get("/api/batches").json(), [])
                waiting = client.get("/api/evaluation").json()
                self.assertEqual(waiting["state"], "waiting")
                self.assertTrue(waiting["online_watch"])

                # 1) Create an archived run under work_dirs/libero/<run>
                archived_run = work_dirs / "libero" / "archived_exp"
                archived_run.mkdir(parents=True)
                (archived_run / "manifest.json").write_text(
                    json.dumps({"model": {"model": "deepseek-v41"}, "jobs": [{"id": "j0", "task": "t0"}]})
                )
                (archived_run / "exit_codes.json").write_text(json.dumps({"worker_0": 0}))

                # 2) Create an actively running experiment outside work_dirs, registered in registered_paths.json
                custom_out.mkdir(parents=True)
                scratch = root / "scratch_live"
                session = scratch / "runs" / "s1"
                session.mkdir(parents=True)
                (custom_out / "manifest.json").write_text(
                    json.dumps(
                        {
                            "model": {
                                "model": "gpt-6.1-sol_reasoning_high",
                                "pricing": {
                                    "input_per_1m": 2.5,
                                    "cached_input_per_1m": 0.25,
                                    "output_per_1m": 10.0,
                                },
                            },
                            "jobs": [{"id": "job0", "task": "libero-spatial-0"}],
                            "tasks": [{"id": "libero-spatial-0", "max_steps": 200}],
                        }
                    )
                )
                attempt = custom_out / "episodes" / "job0" / "attempt_001"
                attempt.mkdir(parents=True)
                (attempt / "status.json").write_text(
                    json.dumps({"state": "running", "archived": False, "scratch": str(scratch), "started_at": time.time() - 5})
                )
                (session / "model_metrics.jsonl").write_text(
                    "".join(
                        json.dumps(ev) + "\n"
                        for ev in [
                            {
                                "event_type": "request_started",
                                "exchange_id": "exchange_0001",
                                "provider_attempt_id": "exchange_0001:1",
                                "request_started": time.time() - 3,
                            },
                            {
                                "event_type": "request_finished",
                                "exchange_id": "exchange_0001",
                                "provider_attempt_id": "exchange_0001:1",
                                "status": "completed",
                                "elapsed_s": 2.5,
                                "raw_usage": {
                                    "input_tokens": 12000,
                                    "output_tokens": 500,
                                    "input_tokens_details": {"cached_tokens": 9000},
                                    "output_tokens_details": {"reasoning_tokens": 350},
                                },
                            },
                            {
                                "event_type": "exchange_finished",
                                "exchange_id": "exchange_0001",
                                "provider_attempt_id": "exchange_0001:0",
                                "complete": True,
                            },
                        ]
                    )
                )
                (session / "trajectory.jsonl").write_text(
                    "".join(
                        json.dumps(ev) + "\n"
                        for ev in [
                            {
                                "type": "ToolCallBatch",
                                "timestamp": time.time() - 2,
                                "exchange_id": "exchange_0001",
                                "batch_id": "exchange_0001",
                                "tool_names": ["locate", "move"],
                                "tool_calls": [
                                    {"call_id": "c1", "name": "move", "arguments": {"x": 0.1}},
                                ],
                            },
                            {
                                "type": "ToolResult",
                                "timestamp": time.time() - 1,
                                "call_id": "c1",
                                "batch_id": "exchange_0001",
                                "tool_name": "move",
                                "success": True,
                                "output": {
                                    "state": {
                                        "native_steps": 14,
                                        "arms": {
                                            "arm": {
                                                "control_pose": {"position": [0.12, -0.04, 0.31]},
                                                "gripper": 0.04,
                                                "gripper_command": "open",
                                            }
                                        },
                                    },
                                    "feedback": {
                                        "position_error_m": 0.004,
                                        "pose_reached": True,
                                        "stop_reason": "reached",
                                    },
                                },
                            },
                        ]
                    )
                )
                (work_dirs / "registered_paths.json").write_text(json.dumps([str(custom_out)]))

                # Wait past 1.5s scan throttle
                time.sleep(1.6)
                batches = client.get("/api/batches").json()
                self.assertEqual(len(batches), 2)
                # Active running batch floats to index 0!
                self.assertEqual(batches[0]["id"], batch_id(custom_out))
                self.assertTrue(batches[0]["live"])
                self.assertEqual(batches[1]["id"], batch_id(archived_run))
                self.assertFalse(batches[1]["live"])

                # Watch status reflects live run
                ws = client.get("/api/watch-status").json()
                self.assertTrue(ws["online_watch"])
                self.assertEqual(ws["batch_count"], 2)
                self.assertEqual(ws["live_count"], 1)

                # Default /api/evaluation opens the live batch & returns backfilled tools + telemetry + cost
                ev = client.get("/api/evaluation").json()
                self.assertEqual(ev["batch_id"], batch_id(custom_out))
                self.assertEqual(ev["context_window"], 1000000)
                run = ev["runs"][0]
                self.assertEqual(run["state"], "running")
                self.assertEqual(run["steps"], 14)
                self.assertEqual(run["requests"][0]["tools"], ["locate", "move"])
                self.assertAlmostEqual(run["requests"][0]["cache_hit_ratio"], 0.75)
                self.assertEqual(run["requests"][0]["uncached_input_tokens"], 3000)
                self.assertGreater(run["metrics"]["estimated_cost_usd"], 0)
                self.assertGreater(run["metrics"]["cache_saved_usd"], 0)
                self.assertEqual(len(run["telemetry"]), 1)
                self.assertEqual(run["telemetry"][0]["eef_pos"], [0.12, -0.04, 0.31])
                self.assertEqual(run["telemetry"][0]["gripper"], 0.04)
                self.assertTrue(run["telemetry"][0]["pose_reached"])

                # Append a live second round to scratch and verify incremental update
                with (session / "model_metrics.jsonl").open("a") as f:
                    f.write(
                        json.dumps(
                            {
                                "event_type": "request_started",
                                "exchange_id": "exchange_0002",
                                "provider_attempt_id": "exchange_0002:1",
                                "request_started": time.time(),
                            }
                        )
                        + "\n"
                    )
                ev2 = client.get("/api/evaluation", params={"batch_id": batch_id(custom_out)}).json()
                self.assertEqual(len(ev2["runs"][0]["requests"]), 2)
                self.assertEqual(ev2["runs"][0]["metrics"]["in_progress_exchanges"], 1)


if __name__ == "__main__":
    unittest.main()
