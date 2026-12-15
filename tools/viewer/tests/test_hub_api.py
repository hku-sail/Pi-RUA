"""Experiments Hub API tests: metadata persistence, config snapshot & diff, safe logs, compare & recipes."""

import json
import tempfile
import unittest
from pathlib import Path

from exp_runner.utils import batch_id
from fastapi.testclient import TestClient
from viewer.server import create_app


class ExperimentsHubApiTests(unittest.TestCase):
    def _make_run(self, root: Path, name: str, *, model: str, protocol: str, t0_ok: bool, t1_ok: bool, secret: str = "sk-supersecret123"):
        run = root / name
        run.mkdir(parents=True)
        (run / "manifest.json").write_text(
            json.dumps(
                {
                    "model": {"model": model, "api_key": secret},
                    "baseline": {"name": protocol},
                    "jobs": [
                        {"id": "j0", "task": "libero-spatial-0", "suite": "libero_spatial"},
                        {"id": "j1", "task": "libero-object-0", "suite": "libero_object"},
                    ],
                    "tasks": [
                        {"id": "libero-spatial-0", "max_steps": 200},
                        {"id": "libero-object-0", "max_steps": 200},
                    ],
                }
            )
        )
        (run / "resolved_config.yaml").write_text(
            f"model:\n  model: {model}\n  api_key: {secret}\nprotocol:\n  name: {protocol}\nexecution_plan:\n  concurrency: 4\n"
        )
        (run / "exit_codes.json").write_text(json.dumps({"worker_0": 0}))
        (run / "background.log").write_text(
            f"INFO starting {name}\nWARNING rate limit 429 Authorization: Bearer {secret}\nINFO completed\n"
        )

        for jid, ok, tokens in (("j0", t0_ok, 12000), ("j1", t1_ok, 8000)):
            att = run / "episodes" / jid / "attempt_001"
            sess = att / "artifacts" / "runs" / "s1"
            sess.mkdir(parents=True)
            (att / "status.json").write_text(
                json.dumps(
                    {
                        "archived": True,
                        "state": "completed",
                        "classification": "success" if ok else "task_failure",
                        "elapsed_s": 42.0,
                        "native_result": {"accepted": True, "task_success": ok},
                    }
                )
            )
            (sess / "native_outcome.json").write_text(json.dumps({"task_success": ok, "native_steps": 80 if ok else 150}))
            (sess / "trajectory.jsonl").write_text("")
            (sess / "model_metrics.jsonl").write_text(
                json.dumps(
                    {
                        "event_type": "request_finished",
                        "exchange_id": "e1",
                        "provider_attempt_id": "e1:1",
                        "status": "completed",
                        "elapsed_s": 2.0,
                        "raw_usage": {
                            "input_tokens": tokens,
                            "output_tokens": 200,
                            "input_tokens_details": {"cached_tokens": int(tokens * 0.8)},
                        },
                    }
                )
                + "\n"
            )
        return run

    def test_hub_metadata_config_logs_compare_and_recipes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            wd = ws / "work_dirs"
            (wd / "libero").mkdir(parents=True)
            ext = ws / "external_outputs"
            ext.mkdir()

            run_a = self._make_run(wd / "libero", "exp_baseline", model="gpt-6.1-sol", protocol="direct_rgb_nohint", t0_ok=True, t1_ok=False)
            run_b = self._make_run(ext, "exp_ablation", model="deepseek-v41", protocol="direct_rgb_noshell", t0_ok=True, t1_ok=True)

            # Actual exp_runner/registry.py dict format: {"paths": [...]}
            (wd / "registered_paths.json").write_text(json.dumps({"paths": [str(run_b)]}))

            # Workspace recipe YAML (primary Architecture v2.2 path: configs/experiments/)
            rec_dir = ws / "configs" / "experiments" / "libero"
            rec_dir.mkdir(parents=True)
            (rec_dir / "sample_recipe.yaml").write_text(
                "name: sample_recipe\ndescription: Demo recipe\nbenchmark: libero\ntaskset: libero/baseline12\nprotocol: direct_rgb_nohint\nmodel: cr_gpt61_sol\nexecution:\n  concurrency: 4\n  repeats: 1\n  gpus: [0]\n"
            )

            app = create_app(workspace=ws)
            with TestClient(app) as client:
                # 1. Both work_dirs run & registered_paths.json dict run discovered
                batches = client.get("/api/batches").json()
                ids = {b["id"] for b in batches}
                self.assertIn(batch_id(run_a), ids)
                self.assertIn(batch_id(run_b), ids)
                self.assertEqual(client.get("/hub.js").status_code, 200)

                # 2. PATCH metadata -> persisted to work_dirs/registry_tags.json
                bid_a = batch_id(run_a)
                bid_b = batch_id(run_b)
                patch_res = client.patch(
                    f"/api/batches/{bid_a}/meta",
                    json={"tag": "baseline", "note": "Main Sol-6.1 run", "pinned": True},
                )
                self.assertEqual(patch_res.status_code, 200)
                reg_file = wd / "registry_tags.json"
                self.assertTrue(reg_file.is_file())
                saved = json.loads(reg_file.read_text())
                self.assertEqual(saved["exp_baseline"]["tag"], "baseline")
                self.assertEqual(saved["exp_baseline"]["note"], "Main Sol-6.1 run")
                self.assertTrue(saved["exp_baseline"]["pinned"])

                # Pinned batch floats to index 0
                batches_after = client.get("/api/batches").json()
                self.assertEqual(batches_after[0]["id"], bid_a)
                self.assertTrue(batches_after[0]["pinned"])

                # 3. Config Snapshot redacts secrets
                cfg = client.get(f"/api/batches/{bid_a}/config").json()
                self.assertEqual(cfg["source"], "resolved_config.yaml")
                self.assertNotIn("sk-supersecret123", cfg["yaml_text"])
                self.assertIn("[redacted]", cfg["yaml_text"])

                # 4. Safe Logs listing, filtering, redaction & path traversal rejection
                logs = client.get(f"/api/batches/{bid_a}/logs").json()
                self.assertEqual(logs["files"][0]["id"], "background.log")
                content = client.get(
                    f"/api/batches/{bid_a}/logs/content",
                    params={"file": "background.log", "q": "429"},
                ).json()
                self.assertEqual(content["returned_lines"], 1)
                self.assertNotIn("sk-supersecret123", content["content"])
                self.assertEqual(
                    client.get(f"/api/batches/{bid_a}/logs/content", params={"file": "../../etc/passwd"}).status_code,
                    404,
                )

                # 5. Cross-run Compare & Config Diff
                cmp_res = client.get("/api/compare", params={"batch_ids": f"{bid_a},{bid_b}"}).json()
                self.assertEqual(len(cmp_res["batches"]), 2)
                self.assertAlmostEqual(cmp_res["batches"][0]["pass_rate"], 0.5)
                self.assertAlmostEqual(cmp_res["batches"][1]["pass_rate"], 1.0)
                splits = [t for t in cmp_res["tasks"] if t["disagreement"]]
                self.assertEqual(len(splits), 1)
                self.assertEqual(splits[0]["task"], "libero-object-0")
                changed_keys = {d["key"] for d in cmp_res["config_diff"] if d["changed"]}
                self.assertIn("model.model", changed_keys)
                self.assertIn("protocol.name", changed_keys)

                # 6. Recipes API
                rcp = client.get("/api/recipes").json()
                self.assertTrue(rcp["available"])
                self.assertEqual(rcp["control_mode"], "metadata_only")
                self.assertEqual(len(rcp["recipes"]), 1)
                self.assertEqual(rcp["recipes"][0]["name"], "sample_recipe")

            # 7. Strict read-only mode rejects metadata edits with 403
            ro_client = TestClient(create_app(workspace=ws, readonly=True))
            self.assertEqual(
                ro_client.patch(f"/api/batches/{batch_id(run_a)}/meta", json={"tag": "x"}).status_code,
                403,
            )

    def test_dynamic_worklist_hub_cards_slot_logs_and_security_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            wd = ws / "work_dirs" / "libero"
            wd.mkdir(parents=True)
            secret_outside = ws / "secret_outside.txt"
            secret_outside.write_text("TOP_SECRET_VALUE\n")

            dyn = wd / "dyn_sol61_run"
            dyn.mkdir(parents=True)
            manifest = {
                "run_id": "run_dyn_1",
                "scheduler": "dynamic_worklist",
                "layout_version": 2,
                "model": {
                    "model": "gpt-6.1-sol_reasoning_high",
                    "pricing": {"input_per_1m": 2.5, "cached_input_per_1m": 0.25, "output_per_1m": 10.0},
                },
                "baseline": {"name": "direct_rgb_compact_v2"},
                "worklist_config": {"concurrency": 2, "max_retries_per_job": 1, "required_archive_outputs": ["raw"]},
                "jobs": [
                    {"id": "j0", "task": "libero-spatial-0", "suite": "libero_spatial", "repeat": 0, "seed": 0},
                    {"id": "j1", "task": "libero-object-0", "suite": "libero_object", "repeat": 0, "seed": 0},
                ],
                "tasks": [
                    {"id": "libero-spatial-0", "max_steps": 200},
                    {"id": "libero-object-0", "max_steps": 200},
                ],
            }
            (dyn / "manifest.json").write_text(json.dumps(manifest))
            (dyn / "experiment.json").write_text(
                json.dumps({"run_id": "run_dyn_1", "scheduler": "dynamic_worklist", "layout_version": 2, "concurrency": 2})
            )
            # exit_codes.json exists on an interrupted dynamic_worklist run -> MUST NOT display as 'finished'!
            (dyn / "exit_codes.json").write_text(json.dumps({"latest_generation": 1}))
            # Slot log + symlink attack log
            (dyn / "slots").mkdir()
            (dyn / "slots" / "slot_00.log").write_text("INFO slot 0 started\n")
            (dyn / "background.log").symlink_to(secret_outside)

            att0 = dyn / "episodes" / "j0" / "attempt_001"
            sess0 = att0 / "artifacts" / "runs" / "s1"
            sess0.mkdir(parents=True)
            (att0 / "status.json").write_text(json.dumps({"state": "finished", "archived": True, "classification": "success", "elapsed_s": 12.0}))
            (att0 / "outcome.json").write_text(json.dumps({"decision": {"classification": "success"}}))
            (att0 / "archive_commit.json").write_text(json.dumps({"outputs": {"raw": {"state": "committed", "artifact_dir": str(att0 / "artifacts")}}}))
            (sess0 / "native_outcome.json").write_text(json.dumps({"task_success": True, "native_steps": 25}))
            (sess0 / "model_metrics.jsonl").write_text(
                json.dumps(
                    {
                        "event_type": "request_finished",
                        "exchange_id": "ex1",
                        "provider_attempt_id": "ex1:1",
                        "status": "completed",
                        "elapsed_s": 1.5,
                        "raw_usage": {"input_tokens": 10000, "output_tokens": 400, "input_tokens_details": {"cached_tokens": 8000}},
                    }
                )
                + "\n"
            )
            (sess0 / "trajectory.jsonl").write_text(
                "".join(
                    json.dumps(ev) + "\n"
                    for ev in [
                        {"type": "ToolCallBatch", "timestamp": 1.0, "batch_id": "ex1", "tool_names": ["move"], "tool_calls": [{"call_id": "c1", "name": "move", "arguments": {}}]},
                        {
                            "type": "ToolResult",
                            "timestamp": 2.0,
                            "call_id": "c1",
                            "batch_id": "ex1",
                            "tool_name": "move",
                            "success": True,
                            "output": {
                                "state": {"native_steps": 25, "arms": {"arm": {"control_pose": {"position": [0.1, 0.2, 0.3]}, "gripper": 0.8}}},
                                "feedback": {"position_error_m": 0.002, "pose_reached": True},
                            },
                        },
                    ]
                )
            )
            (dyn / "live_index.json").write_text(json.dumps({"run_id": "run_dyn_1", "run_generation": 1, "revision": 3}))
            (dyn / "worklist_state.json").write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "run_id": "run_dyn_1",
                        "run_generation": 1,
                        "revision": 3,
                        "run_state": "interrupted",
                        "counts": {
                            "planned_jobs": 2,
                            "valid_jobs": 1,
                            "success_jobs": 1,
                            "task_failure_jobs": 0,
                            "terminal_invalid_jobs": 0,
                            "interrupted_jobs": 1,
                            "running_jobs": 0,
                            "retry_wait_jobs": 0,
                            "archive_pending": 0,
                        },
                        "jobs": {
                            "j0": {"state": "COMPLETED_VALID", "selected_attempt_id": "attempt_001", "reserved_attempts": 1},
                            "j1": {"state": "INTERRUPTED", "selected_attempt_id": None, "reserved_attempts": 1},
                        },
                    }
                )
            )

            app = create_app(workspace=ws)
            with TestClient(app) as client:
                bid = batch_id(dyn)
                batches = client.get("/api/batches").json()
                card = next(b for b in batches if b["id"] == bid)
                self.assertEqual(card["state"], "interrupted")
                self.assertEqual(card["scheduler"], "dynamic_worklist")
                self.assertEqual(card["context_window"], 1000000)
                self.assertEqual(card["valid"], 1)
                self.assertEqual(card["success"], 1)

                ev = client.get("/api/evaluation", params={"batch_id": bid}).json()
                self.assertEqual(ev["context_window"], 1000000)
                self.assertEqual(ev["runs"][0]["requests"][0]["tools"], ["move"])
                self.assertAlmostEqual(ev["runs"][0]["requests"][0]["cache_hit_ratio"], 0.8)
                self.assertEqual(len(ev["runs"][0]["telemetry"]), 1)
                self.assertEqual(ev["runs"][0]["telemetry"][0]["eef_pos"], [0.1, 0.2, 0.3])

                # Slot log discovered; symlinked background.log pointing outside batch is rejected
                logs = client.get(f"/api/batches/{bid}/logs").json()["files"]
                log_ids = [f["id"] for f in logs]
                self.assertIn("slots/slot_00.log", log_ids)
                self.assertNotIn("background.log", log_ids)
                self.assertEqual(
                    client.get(f"/api/batches/{bid}/logs/content", params={"file": "background.log"}).status_code,
                    404,
                )

                # Invalid metadata field types rejected with HTTP 400
                self.assertEqual(client.patch(f"/api/batches/{bid}/meta", json={"tag": 123}).status_code, 400)
                self.assertEqual(client.patch(f"/api/batches/{bid}/meta", json={"pinned": "yes"}).status_code, 400)

    def test_round1_review_regressions_symlink_containment_eval_cache_and_redaction(self):
        import shutil
        import time

        from exp_runner.metrics import summarize

        # P2-11: uncached_input_tokens subtracts cache_write_tokens (consistent with estimate_cost)
        s = summarize(
            [
                {
                    "complete": True,
                    "elapsed_s": 1.0,
                    "usage": {
                        "input_tokens": 1000,
                        "output_tokens": 100,
                        "input_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 150},
                    },
                }
            ]
        )
        self.assertEqual(s["uncached_input_tokens"], 250)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            wd = ws / "work_dirs" / "libero"
            wd.mkdir(parents=True)
            outside = ws / "outside_secret"
            outside.mkdir()
            (outside / "secret.yaml").write_text("secret: TOP_SECRET_OUTSIDE\n")
            (outside / "launcher.log").write_text("TOP_SECRET_LOG_LINE\n")

            # P1-1 & P1-2: Recipe sanitization + symlinked recipe rejection
            rec_dir = ws / "experiments" / "libero"
            rec_dir.mkdir(parents=True)
            (rec_dir / "xss_recipe.yaml").write_text(
                'name: xss_test\nbenchmark: libero\nmodel: cr_gpt61_sol\n'
                'execution:\n  concurrency: "<img src=x>"\n  repeats: true\n  gpus: [0, "<script>alert(1)</script>"]\n'
            )
            (rec_dir / "escape.yaml").symlink_to(outside / "secret.yaml")

            # Batch A: running -> inspect via /api/evaluation -> completes -> /api/batches must NOT return stale eval_cache
            run_a = wd / "live_to_done"
            run_a.mkdir()
            (run_a / "manifest.json").write_text(
                json.dumps(
                    {
                        "model": {"model": "claude-sonnet-4"},
                        "jobs": [{"id": "j0", "task": "t0"}, {"id": "j1", "task": "t1"}],
                    }
                )
            )
            # Symlinked resolved_config.yaml pointing outside -> must NOT read outside file
            (run_a / "resolved_config.yaml").symlink_to(outside / "secret.yaml")
            (run_a / "background.log").write_text(
                "hf_token=hf_abc123456\ngithub_token=ghp_secret999\ncookie: __Host-rua-dash=tokval\nprivate_key=priv123\n"
            )
            # Symlinked attempt artifacts dir + bogus scratch dir without runs/
            att0 = run_a / "episodes" / "j0" / "attempt_001"
            att0.mkdir(parents=True)
            (att0 / "artifacts").symlink_to(outside)
            (att0 / "status.json").write_text(
                json.dumps({"state": "completed", "archived": True, "classification": "success", "native_result": {"accepted": True, "task_success": True}})
            )
            att1 = run_a / "episodes" / "j1" / "attempt_001"
            att1.mkdir(parents=True)
            (att1 / "status.json").write_text(
                json.dumps({"state": "running", "archived": False, "scratch": str(outside)})
            )

            # Batch B: watched batch that will be deleted to verify pruning
            run_b = wd / "ephemeral_run"
            run_b.mkdir()
            (run_b / "manifest.json").write_text(json.dumps({"model": {"model": "deepseek-v41"}, "jobs": []}))

            app = create_app(workspace=ws)
            with TestClient(app) as client:
                bid_a = batch_id(run_a)
                bid_b = batch_id(run_b)

                # Recipes: coerce malicious execution fields & exclude symlink escaping experiments/
                rcp = client.get("/api/recipes").json()["recipes"]
                self.assertEqual([r["name"] for r in rcp], ["xss_test"])
                self.assertEqual(rcp[0]["concurrency"], 1)
                self.assertEqual(rcp[0]["repeats"], 1)
                self.assertEqual(rcp[0]["gpus"], [0])

                # Config: symlinked resolved_config.yaml skipped -> falls back to manifest.json
                cfg = client.get(f"/api/batches/{bid_a}/config").json()
                self.assertEqual(cfg["source"], "manifest.json")
                self.assertNotIn("TOP_SECRET_OUTSIDE", cfg["yaml_text"])

                # Logs: symlinked artifacts/ and bogus scratch without runs/ both rejected; expanded redaction works
                logs = client.get(f"/api/batches/{bid_a}/logs").json()["files"]
                log_ids = [f["id"] for f in logs]
                self.assertEqual(log_ids, ["background.log"])
                log_body = client.get(f"/api/batches/{bid_a}/logs/content", params={"file": "background.log"}).json()["content"]
                for leaked in ("hf_abc123456", "ghp_secret999", "tokval", "priv123"):
                    self.assertNotIn(leaked, log_body)

                # P1-3: Warm eval_cache while running (1/2 valid), then complete j1 + exit_codes.json
                ev1 = client.get("/api/evaluation", params={"batch_id": bid_a}).json()
                self.assertEqual(ev1["runs"][1]["state"], "running")

                (att1 / "status.json").write_text(
                    json.dumps({"state": "completed", "archived": True, "classification": "success", "native_result": {"accepted": True, "task_success": True}})
                )
                (run_a / "exit_codes.json").write_text(json.dumps({"worker_0": 0}))
                # Without calling /api/evaluation again, /api/batches MUST invalidate stale eval_cache
                cards = client.get("/api/batches").json()
                card_a = next(c for c in cards if c["id"] == bid_a)
                self.assertEqual(card_a["state"], "finished")
                self.assertEqual(card_a["valid"], 2)
                self.assertEqual(card_a["success"], 2)

                # P2-10: Deleted watched batch is pruned after scan throttle
                shutil.rmtree(run_b)
                time.sleep(1.6)
                ids_after = {c["id"] for c in client.get("/api/batches").json()}
                self.assertIn(bid_a, ids_after)
                self.assertNotIn(bid_b, ids_after)


if __name__ == "__main__":
    unittest.main()
