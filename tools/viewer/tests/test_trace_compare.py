"""Tests for Trace Viewer environments aggregation, method fingerprints, /api/trace-compare, and /api/batches taskset."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from viewer.server import create_app
from viewer.trace_api import TraceService, _inspect_run_dir


def _make_resolved_harness(
    *,
    name: str = "direct_rgb_compact_v3",
    sdk_tools_mode: str = "mcp_only",
    allow_capabilities: list[str] | None = None,
    context_policy: str = "identity",
    crop_zoom: bool = False,
    image_size: int = 320,
    depth: bool = False,
    oracle: bool = False,
    sha256: str = "abcdef0123456789abcdef0123456789",
) -> dict:
    return {
        "bundle_format_version": 1,
        "harness_sha256": sha256,
        "resolved": {
            "schema_version": 2,
            "name": name,
            "agent": {
                "backend": "codex",
                "interaction_mode": "tool_calling",
                "sdk_tools": {
                    "mode": sdk_tools_mode,
                    "allow_capabilities": list(allow_capabilities or []),
                    "allow_builtins": [],
                },
            },
            "backend_policy": {
                "backend": "codex",
                "sdk_tools_mode": sdk_tools_mode,
            },
            "mcp_tools": {
                "crop_zoom": crop_zoom,
            },
            "sensors": {
                "image_size": image_size,
                "depth": depth,
            },
            "skills": {
                "enabled": True,
                "disclosure_mode": "mcp_unified",
            },
            "presentation": {
                "mode": "compact",
                "short_snapshot_ids": True,
            },
            "execution": {
                "tool_return_mode": "immediate",
                "context_policy": context_policy,
            },
            "guardrails": {
                "oracle_require_native_ended": oracle,
            },
        },
    }


def _create_dynamic_run(
    root: Path,
    name: str,
    *,
    benchmark: str = "libero",
    taskset: str | dict | None = "libero/baseline_12",
    protocol: str | dict | None = "direct_rgb_compact_v3",
    model: str = "deepseek-v41-flash",
    repeats: int = 1,
    concurrency: int = 4,
    episodes: list[dict],
    resolved_harness: dict | None = None,
    run_state: str = "completed",
    started_at: str = "2026-11-26T10:00:00Z",
    write_csv: bool = True,
) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{name}_runid"

    tasks_seen: dict[str, dict] = {}
    jobs: list[dict] = []
    ws_jobs: dict[str, dict] = {}
    csv_rows: list[dict] = []

    valid = 0
    success = 0
    invalid = 0
    running_cnt = 0
    total_tokens_sum = 0
    input_tokens_sum = 0
    cached_tokens_sum = 0

    for ep in episodes:
        task = ep["task"]
        suite = ep.get("suite", "libero_spatial")
        repeat = int(ep.get("repeat", 0))
        seed = int(ep.get("seed", repeat))
        max_steps = int(ep.get("max_steps", 200))
        cls = ep.get("classification")  # "success" | "task_failure" | "invalid" | None
        state = ep.get("state", "completed" if cls is not None else "pending")
        steps = ep.get("steps")
        rounds = ep.get("model_rounds")
        tokens = ep.get("total_tokens")
        in_tok = ep.get("input_tokens")
        cached_tok = ep.get("cached_tokens")
        out_tok = ep.get("output_tokens")
        elapsed_s = ep.get("elapsed_s")
        create_session = ep.get("create_session", cls is not None)

        jid = f"{task}_r{repeat:02d}"
        tasks_seen.setdefault(task, {"id": task, "suite": suite, "max_steps": max_steps})
        jobs.append({"id": jid, "task": task, "suite": suite, "repeat": repeat, "seed": seed})

        if cls == "success":
            valid += 1
            success += 1
            job_state = "COMPLETED_VALID"
            sel_att = "attempt_001"
        elif cls == "task_failure":
            valid += 1
            job_state = "COMPLETED_VALID"
            sel_att = "attempt_001"
        elif cls == "invalid":
            invalid += 1
            job_state = "EXHAUSTED_INVALID"
            sel_att = None
        elif state in ("running", "starting", "reserved"):
            running_cnt += 1
            job_state = "RUNNING"
            sel_att = None
        else:
            job_state = "PENDING"
            sel_att = None

        ws_jobs[jid] = {"state": job_state, "selected_attempt_id": sel_att, "reserved_attempts": 1 if cls or state == "running" else 0}

        if tokens is not None:
            total_tokens_sum += int(tokens)
        if in_tok is not None:
            input_tokens_sum += int(in_tok)
        if cached_tok is not None:
            cached_tokens_sum += int(cached_tok)

        if cls is not None or state == "running":
            att = run_dir / "episodes" / jid / "attempt_001"
            att.mkdir(parents=True, exist_ok=True)
            status_doc: dict = {
                "state": "finished" if cls is not None else state,
                "archived": bool(create_session),
                "classification": cls,
                "elapsed_s": elapsed_s,
            }
            (att / "status.json").write_text(json.dumps(status_doc), encoding="utf-8")
            if cls is not None:
                (att / "outcome.json").write_text(
                    json.dumps({"attempt_state": "finished", "decision": {"classification": cls}, "elapsed_s": elapsed_s}),
                    encoding="utf-8",
                )
            if create_session:
                sess = att / "artifacts" / "runs" / "session_001"
                sess.mkdir(parents=True, exist_ok=True)
                (att / "archive_commit.json").write_text(
                    json.dumps({"outputs": {"raw": {"state": "committed", "artifact_dir": str(att / "artifacts")}}}),
                    encoding="utf-8",
                )
                (sess / "native_outcome.json").write_text(
                    json.dumps({"task_success": cls == "success", "native_steps": steps or 0}),
                    encoding="utf-8",
                )
                (sess / "result.json").write_text(
                    json.dumps(
                        {
                            "task": task,
                            "task_success": cls == "success",
                            "accepted": cls != "invalid",
                            "steps": steps or 0,
                            "elapsed_s": elapsed_s,
                        }
                    ),
                    encoding="utf-8",
                )
                (sess / "trajectory.jsonl").write_text("", encoding="utf-8")
                if in_tok is not None:
                    (sess / "model_metrics.jsonl").write_text(
                        json.dumps(
                            {
                                "event_type": "request_finished",
                                "exchange_id": "ex1",
                                "provider_attempt_id": "ex1:1",
                                "status": "completed",
                                "elapsed_s": elapsed_s or 1.0,
                                "raw_usage": {
                                    "input_tokens": in_tok,
                                    "output_tokens": out_tok or 0,
                                    "input_tokens_details": {"cached_tokens": cached_tok or 0},
                                },
                            }
                        )
                        + "\n",
                        encoding="utf-8",
                    )

        csv_rows.append(
            {
                "task": task,
                "suite": suite,
                "seed": seed,
                "repeat": repeat,
                "state": state,
                "classification": cls or "",
                "steps": "" if steps is None else steps,
                "max_steps": max_steps,
                "http_attempts": "" if rounds is None else rounds,
                "model_rounds": "" if rounds is None else rounds,
                "tool_calls": 4 if cls is not None else "",
                "total_tokens": "" if tokens is None else tokens,
                "input_tokens": "" if in_tok is None else in_tok,
                "cached_tokens": "" if cached_tok is None else cached_tok,
                "output_tokens": "" if out_tok is None else out_tok,
                "reasoning_tokens": "",
                "elapsed_s": "" if elapsed_s is None else elapsed_s,
            }
        )

    exp_doc: dict = {
        "schema_version": 2,
        "layout_version": 2,
        "scheduler": "dynamic_worklist",
        "run_id": run_id,
        "name": name,
        "benchmark": benchmark,
        "concurrency": concurrency,
        "repeats": repeats,
        "created_at_utc": started_at,
        "model": {"model": model},
    }
    if taskset is not None:
        exp_doc["taskset"] = taskset
    if protocol is not None:
        exp_doc["protocol"] = protocol
    (run_dir / "experiment.json").write_text(json.dumps(exp_doc), encoding="utf-8")

    man_doc: dict = {
        "run_id": run_id,
        "layout_version": 2,
        "scheduler": "dynamic_worklist",
        "benchmark": benchmark,
        "created_at_utc": started_at,
        "model": {"model": model},
        "worklist_config": {"concurrency": concurrency, "max_retries_per_job": 1, "required_archive_outputs": ["raw"]},
        "tasks": list(tasks_seen.values()),
        "jobs": jobs,
    }
    if taskset is not None:
        man_doc["taskset"] = taskset
    if protocol is not None:
        man_doc["protocol"] = protocol
    (run_dir / "manifest.json").write_text(json.dumps(man_doc), encoding="utf-8")

    ws_doc = {
        "schema_version": 2,
        "run_id": run_id,
        "run_generation": 1,
        "revision": 5,
        "run_state": run_state,
        "counts": {
            "planned_jobs": len(jobs),
            "valid_jobs": valid,
            "success_jobs": success,
            "task_failure_jobs": valid - success,
            "terminal_invalid_jobs": invalid,
            "running_jobs": running_cnt,
            "pending_jobs": max(0, len(jobs) - valid - invalid - running_cnt),
            "archive_pending": 0,
        },
        "jobs": ws_jobs,
    }
    (run_dir / "worklist_state.json").write_text(json.dumps(ws_doc), encoding="utf-8")
    (run_dir / "live_index.json").write_text(
        json.dumps({"run_id": run_id, "run_generation": 1, "revision": 5}), encoding="utf-8"
    )
    summary_doc = {
        "batch_name": name,
        "batch_state": run_state,
        "run_generation": 1,
        "revision": 5,
        "model": model,
        "concurrency": concurrency,
        "planned": len(jobs),
        "valid": valid,
        "success": success,
        "invalid": invalid,
        "running": running_cnt,
        "usage": {
            "total_tokens": total_tokens_sum if total_tokens_sum > 0 else None,
            "input_tokens": input_tokens_sum if input_tokens_sum > 0 else None,
            "cached_tokens": cached_tokens_sum if input_tokens_sum > 0 else None,
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary_doc), encoding="utf-8")

    if resolved_harness is not None:
        (run_dir / "resolved_harness.json").write_text(json.dumps(resolved_harness), encoding="utf-8")

    if write_csv and run_state == "completed":
        reports_dir = run_dir / "reports"
        reports_dir.mkdir(exist_ok=True)
        fieldnames = [
            "task",
            "suite",
            "seed",
            "repeat",
            "state",
            "classification",
            "steps",
            "max_steps",
            "http_attempts",
            "model_rounds",
            "tool_calls",
            "total_tokens",
            "input_tokens",
            "cached_tokens",
            "output_tokens",
            "reasoning_tokens",
            "elapsed_s",
        ]
        with (reports_dir / "tasks.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    return run_dir


class TraceCompareAndEnvironmentsTests(unittest.TestCase):
    def test_inspect_run_dir_normalization_fingerprint_and_environments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            wd = ws / "work_dirs" / "libero"

            # Dict taskset + dict protocol + allowlist capabilities + complete valid + summary usage
            run_a = _create_dynamic_run(
                wd,
                "exp_dict_taskset",
                taskset={"name": "libero/baseline_12", "version": 2},
                protocol={"name": "direct_rgb_compact_v2_shell"},
                model="org/gpt-6.1-sol",
                started_at="2026-11-26T12:00:00Z",
                resolved_harness=_make_resolved_harness(
                    name="direct_rgb_compact_v2_shell",
                    sdk_tools_mode="allowlist",
                    allow_capabilities=["shell", "image_view"],
                    context_policy="sliding_window",
                    crop_zoom=True,
                    image_size=384,
                    depth=True,
                    oracle=True,
                    sha256="1234567890abcdef999999",
                ),
                episodes=[
                    {
                        "task": "t0",
                        "suite": "libero_spatial",
                        "classification": "success",
                        "steps": 40,
                        "model_rounds": 10,
                        "total_tokens": 10000,
                        "input_tokens": 8000,
                        "cached_tokens": 6000,
                        "output_tokens": 2000,
                        "elapsed_s": 30.0,
                    },
                    {
                        "task": "t1",
                        "suite": "libero_object",
                        "classification": "task_failure",
                        "steps": 120,
                        "model_rounds": 20,
                        "total_tokens": 20000,
                        "input_tokens": 12000,
                        "cached_tokens": 6000,
                        "output_tokens": 8000,
                        "elapsed_s": 50.0,
                    },
                ],
            )
            # Second run on same taskset with higher pass rate
            _create_dynamic_run(
                wd,
                "exp_better_b12",
                taskset="libero/baseline_12",
                protocol="direct_rgb_compact_v3",
                model="deepseek-v41-flash",
                started_at="2026-11-27T12:00:00Z",
                resolved_harness=_make_resolved_harness(sdk_tools_mode="mcp_only", crop_zoom=False),
                episodes=[
                    {"task": "t0", "suite": "libero_spatial", "classification": "success", "steps": 30, "elapsed_s": 20.0},
                    {"task": "t1", "suite": "libero_object", "classification": "success", "steps": 50, "elapsed_s": 25.0},
                ],
            )
            # Untagged run (no taskset)
            _create_dynamic_run(
                wd,
                "exp_untagged",
                taskset=None,
                protocol="direct_rgb_compact_v3",
                model="qwen-vl",
                started_at="2026-11-25T12:00:00Z",
                episodes=[
                    {"task": "t0", "suite": "libero_spatial", "classification": "invalid", "steps": 0, "elapsed_s": 5.0},
                ],
            )

            rec = _inspect_run_dir("exp_dict_taskset", run_a, "libero")
            self.assertEqual(rec["taskset"], "libero/baseline_12")
            self.assertIsInstance(rec["taskset"], str)
            self.assertEqual(rec["env_key"], "libero/baseline_12")
            self.assertEqual(rec["settings"]["taskset"], "libero/baseline_12")
            self.assertEqual(rec["settings"]["protocol"], "direct_rgb_compact_v2_shell")
            self.assertEqual(rec["settings"]["sdk_tools_mode"], "allowlist:shell,image_view")
            self.assertEqual(rec["settings"]["context_policy"], "sliding_window")
            self.assertIs(rec["settings"]["crop_zoom"], True)
            self.assertEqual(rec["settings"]["image_size"], 384)
            self.assertIs(rec["settings"]["depth"], True)
            self.assertEqual(rec["settings"]["harness_sha256"], "1234567890ab")
            self.assertIs(rec["settings"]["oracle_assisted"], True)
            self.assertEqual(rec["settings_summary"], "gpt-6.1-sol · direct_rgb_compact_v2_shell · libero/baseline_12")

            self.assertIs(rec["stats"]["is_complete_valid"], True)
            self.assertEqual(rec["stats"]["total_tokens"], 30000)
            self.assertAlmostEqual(rec["stats"]["cache_hit_ratio"], 12000 / 20000)

            app = create_app(workspace=ws, enable_trace=True)
            with TestClient(app) as client:
                tr = client.get("/api/trace-runs").json()
                envs = tr["environments"]
                self.assertEqual(len(envs), 2)
                # libero/baseline_12 has valid_run_count=2, libero/(untagged) has valid_run_count=0
                self.assertEqual(envs[0]["env_key"], "libero/baseline_12")
                self.assertEqual(envs[0]["benchmark"], "libero")
                self.assertEqual(envs[0]["taskset"], "libero/baseline_12")
                self.assertEqual(envs[0]["run_count"], 2)
                self.assertEqual(envs[0]["valid_run_count"], 2)
                self.assertEqual(envs[0]["complete_run_count"], 2)
                self.assertEqual(envs[0]["running_count"], 0)
                self.assertAlmostEqual(envs[0]["best_pass_rate"], 1.0)
                self.assertEqual(envs[0]["best_run_id"], "exp_better_b12")
                self.assertEqual(envs[0]["models"], ["deepseek-v41-flash", "gpt-6.1-sol"])
                self.assertEqual(envs[0]["protocols"], ["direct_rgb_compact_v2_shell", "direct_rgb_compact_v3"])
                self.assertEqual(envs[0]["latest_started_at"], "2026-11-27T12:00:00Z")

                self.assertEqual(envs[1]["env_key"], "libero/(untagged)")
                self.assertIsNone(envs[1]["taskset"])
                self.assertEqual(envs[1]["valid_run_count"], 0)
                self.assertIsNone(envs[1]["best_pass_rate"])
                self.assertIsNone(envs[1]["best_run_id"])

                # /api/batches also includes normalized taskset (string for dict taskset, None for untagged)
                batches = client.get("/api/batches").json()
                by_name = {b["name"]: b for b in batches}
                self.assertEqual(by_name["exp_dict_taskset"]["taskset"], "libero/baseline_12")
                self.assertEqual(by_name["exp_better_b12"]["taskset"], "libero/baseline_12")
                self.assertIsNone(by_name["exp_untagged"]["taskset"])

                # Archiving one run excludes it from environments; archiving all falls back to all
                client.patch("/api/trace-runs/exp_better_b12/meta", json={"archived_ui": True})
                envs_after = client.get("/api/trace-runs").json()["environments"]
                b12_after = next(e for e in envs_after if e["env_key"] == "libero/baseline_12")
                self.assertEqual(b12_after["run_count"], 1)
                self.assertEqual(b12_after["best_run_id"], "exp_dict_taskset")

    def test_trace_compare_deltas_baseline_switch_multirepeat_and_episode_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            wd = ws / "work_dirs" / "libero"

            # Run A (r1): t0=pass, t1=fail, t2=pass -> pass_rate = 2/3
            _create_dynamic_run(
                wd,
                "run_base_r1",
                taskset="libero/baseline_12",
                protocol="direct_rgb_compact_v3",
                model="deepseek-v41-flash",
                repeats=1,
                resolved_harness=_make_resolved_harness(
                    sdk_tools_mode="mcp_only",
                    crop_zoom=False,
                    sha256="111111111111aaaa",
                ),
                episodes=[
                    {
                        "task": "t0",
                        "suite": "libero_spatial",
                        "repeat": 0,
                        "classification": "success",
                        "steps": 40,
                        "model_rounds": 8,
                        "total_tokens": 10000,
                        "input_tokens": 8000,
                        "cached_tokens": 4000,
                        "output_tokens": 2000,
                        "elapsed_s": 20.0,
                    },
                    {
                        "task": "t1",
                        "suite": "libero_spatial",
                        "repeat": 0,
                        "classification": "task_failure",
                        "steps": 100,
                        "model_rounds": 20,
                        "total_tokens": 20000,
                        "input_tokens": 16000,
                        "cached_tokens": 8000,
                        "output_tokens": 4000,
                        "elapsed_s": 50.0,
                    },
                    {
                        "task": "t2",
                        "suite": "libero_object",
                        "repeat": 0,
                        "classification": "success",
                        "steps": 60,
                        "model_rounds": 12,
                        "total_tokens": 15000,
                        "input_tokens": 12000,
                        "cached_tokens": 6000,
                        "output_tokens": 3000,
                        "elapsed_s": 35.0,
                    },
                ],
            )

            # Run B (r2): t0=[pass, pass] (1.0 tied), t1=[pass, fail] (0.5 improved), t2=[fail, fail] (0.0 regressed)
            # Overall valid=6, success=3 -> pass_rate = 0.5; shared_macro_acc = (1.0 + 0.5 + 0.0)/3 = 0.5
            _create_dynamic_run(
                wd,
                "run_cand_r2",
                taskset="libero/baseline_12",
                protocol="direct_rgb_compact_v3_crop",
                model="gpt-6.1-sol",
                repeats=2,
                resolved_harness=_make_resolved_harness(
                    sdk_tools_mode="allowlist",
                    allow_capabilities=["shell", "image_view"],
                    crop_zoom=True,
                    sha256="222222222222bbbb",
                ),
                episodes=[
                    {"task": "t0", "suite": "libero_spatial", "repeat": 0, "classification": "success", "steps": 30, "model_rounds": 6, "total_tokens": 8000, "elapsed_s": 15.0},
                    {"task": "t0", "suite": "libero_spatial", "repeat": 1, "classification": "success", "steps": 34, "model_rounds": 6, "total_tokens": 8000, "elapsed_s": 17.0},
                    {"task": "t1", "suite": "libero_spatial", "repeat": 0, "classification": "success", "steps": 50, "model_rounds": 10, "total_tokens": 12000, "elapsed_s": 25.0},
                    {"task": "t1", "suite": "libero_spatial", "repeat": 1, "classification": "task_failure", "steps": 90, "model_rounds": 18, "total_tokens": 16000, "elapsed_s": 45.0},
                    {"task": "t2", "suite": "libero_object", "repeat": 0, "classification": "task_failure", "steps": 110, "model_rounds": 22, "total_tokens": 20000, "elapsed_s": 55.0},
                    {"task": "t2", "suite": "libero_object", "repeat": 1, "classification": "task_failure", "steps": 110, "model_rounds": 22, "total_tokens": 20000, "elapsed_s": 55.0},
                ],
            )

            app = create_app(workspace=ws, enable_trace=True)
            with TestClient(app) as client:
                # Error handling: empty runs -> 400, >8 -> 400, unknown -> 404
                self.assertEqual(client.get("/api/trace-compare").status_code, 400)
                self.assertEqual(client.get("/api/trace-compare?runs=a,b,c,d,e,f,g,h,i").status_code, 400)
                self.assertEqual(client.get("/api/trace-compare?runs=does_not_exist").status_code, 404)

                # Default baseline = first run (run_base_r1)
                res = client.get("/api/trace-compare?runs=run_base_r1,run_cand_r2")
                self.assertEqual(res.status_code, 200)
                data = res.json()

                self.assertEqual(data["baseline_id"], "run_base_r1")
                self.assertEqual([r["id"] for r in data["runs"]], ["run_base_r1", "run_cand_r2"])

                r0, r1 = data["runs"]
                self.assertTrue(r0["is_baseline"])
                self.assertFalse(r1["is_baseline"])
                self.assertAlmostEqual(r0["pass_rate"], 2 / 3)
                self.assertAlmostEqual(r1["pass_rate"], 0.5)
                self.assertEqual(r0["delta_pass_rate_pp"], 0.0)
                self.assertAlmostEqual(r1["delta_pass_rate_pp"], round((0.5 - 2 / 3) * 100, 2))
                self.assertEqual(r0["shared_tasks"], 3)
                self.assertAlmostEqual(r0["shared_macro_acc"], 2 / 3)
                self.assertAlmostEqual(r1["shared_macro_acc"], 0.5)
                self.assertEqual(r1["comparable_tasks"], 3)
                self.assertEqual(r1["improved_tasks"], 1)  # t1: 0.0 -> 0.5
                self.assertEqual(r1["regressed_tasks"], 1)  # t2: 1.0 -> 0.0
                self.assertEqual(r1["tied_tasks"], 1)  # t0: 1.0 -> 1.0

                # Warnings: mixed_repeats present (r1 vs r2), no mixed_taskset / incomplete_runs / mixed_oracle
                warn_codes = {w["code"] for w in data["warnings"]}
                self.assertEqual(warn_codes, {"mixed_repeats"})

                # Harness diff detects crop_zoom & sdk_tools_mode differences
                hdiff = {(row["plane"], row["field"]): row for row in data["harness_diff"]}
                self.assertTrue(hdiff[("Resolved", "crop_zoom")]["differs"])
                self.assertEqual(hdiff[("Resolved", "crop_zoom")]["values"], ["false", "true"])
                self.assertTrue(hdiff[("Resolved", "sdk_tools_mode")]["differs"])
                self.assertEqual(hdiff[("Resolved", "sdk_tools_mode")]["values"], ["mcp_only", "allowlist"])

                # Suites breakdown
                suites = {s["suite"]: s["cells"] for s in data["suites"]}
                self.assertAlmostEqual(suites["libero_spatial"][0]["pass_rate"], 0.5)
                self.assertAlmostEqual(suites["libero_spatial"][1]["pass_rate"], 0.75)
                self.assertAlmostEqual(suites["libero_spatial"][1]["delta_pass_rate_pp"], 25.0)

                # Tasks matrix & multi-repeat episodes[] mapping
                tasks = {t["task"]: t for t in data["tasks"]}
                self.assertFalse(tasks["t0"]["disagreement"])
                self.assertTrue(tasks["t1"]["disagreement"])
                self.assertTrue(tasks["t1"]["has_improved"])
                self.assertFalse(tasks["t1"]["has_regressed"])
                self.assertTrue(tasks["t2"]["disagreement"])
                self.assertTrue(tasks["t2"]["has_regressed"])

                t1_r1_cell = tasks["t1"]["cells"][1]
                self.assertEqual(t1_r1_cell["outcome"], "partial")
                self.assertEqual(t1_r1_cell["delta_vs_baseline"], "improved")
                self.assertEqual(len(t1_r1_cell["episodes"]), 2)
                self.assertEqual([e["repeat"] for e in t1_r1_cell["episodes"]], [0, 1])
                self.assertEqual([e["outcome"] for e in t1_r1_cell["episodes"]], ["pass", "fail"])
                self.assertTrue(all(e["has_trace"] for e in t1_r1_cell["episodes"]))

                # Verify episode_id links open cleanly via /api/episodes/<ep_id>
                for ep_item in t1_r1_cell["episodes"]:
                    ep_resp = client.get(f"/api/episodes/{ep_item['episode_id']}")
                    self.assertEqual(ep_resp.status_code, 200, f"failed to open {ep_item['episode_id']}")
                    self.assertEqual(ep_resp.json()["task"], "t1")

                # Switch baseline to run_cand_r2
                res_sw = client.get("/api/trace-compare?runs=run_base_r1,run_cand_r2&baseline=run_cand_r2").json()
                self.assertEqual(res_sw["baseline_id"], "run_cand_r2")
                self.assertFalse(res_sw["runs"][0]["is_baseline"])
                self.assertTrue(res_sw["runs"][1]["is_baseline"])
                self.assertAlmostEqual(res_sw["runs"][0]["delta_pass_rate_pp"], round((2 / 3 - 0.5) * 100, 2))
                self.assertEqual(res_sw["runs"][1]["delta_pass_rate_pp"], 0.0)
                t1_sw = next(t for t in res_sw["tasks"] if t["task"] == "t1")
                self.assertEqual(t1_sw["cells"][0]["delta_vs_baseline"], "regressed")
                self.assertEqual(t1_sw["cells"][1]["delta_vs_baseline"], "baseline")

    def test_trace_compare_all_warnings_and_legacy_multi_attempt_episode_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            wd = ws / "work_dirs" / "libero"

            # Run 1: taskset A, r1, oracle_assisted=True, has invalid episode
            _create_dynamic_run(
                wd,
                "run_oracle_inc",
                taskset="libero/baseline_12",
                repeats=1,
                resolved_harness=_make_resolved_harness(oracle=True),
                episodes=[
                    {"task": "t0", "suite": "libero_spatial", "classification": "success", "steps": 25},
                    {"task": "t1", "suite": "libero_spatial", "classification": "invalid", "steps": 0, "create_session": False},
                ],
            )
            # Run 2: taskset B, r2, oracle_assisted=False, complete
            _create_dynamic_run(
                wd,
                "run_std_pilot",
                taskset="libero/pilot_4",
                repeats=2,
                resolved_harness=_make_resolved_harness(oracle=False),
                episodes=[
                    {"task": "t0", "suite": "libero_spatial", "repeat": 0, "classification": "task_failure", "steps": 90},
                    {"task": "t0", "suite": "libero_spatial", "repeat": 1, "classification": "success", "steps": 50},
                ],
            )

            # Run 3: Legacy single-worker run with 2 attempts for j0 (episode_id should be run_legacy__j0_attempt_002)
            leg = wd / "run_legacy"
            leg.mkdir(parents=True, exist_ok=True)
            (leg / "experiment.json").write_text(
                json.dumps({"name": "run_legacy", "benchmark": "libero", "taskset": "libero/pilot_4", "model": {"model": "claude-sonnet"}}),
                encoding="utf-8",
            )
            (leg / "manifest.json").write_text(
                json.dumps(
                    {
                        "benchmark": "libero",
                        "taskset": "libero/pilot_4",
                        "model": {"model": "claude-sonnet"},
                        "tasks": [{"id": "t0", "suite": "libero_spatial", "max_steps": 150}],
                        "jobs": [{"id": "j0", "task": "t0", "suite": "libero_spatial", "repeat": 0, "seed": 0}],
                    }
                ),
                encoding="utf-8",
            )
            (leg / "exit_codes.json").write_text(json.dumps({"worker_0": 0}), encoding="utf-8")
            for aid, cls in (("attempt_001", "invalid"), ("attempt_002", "success")):
                att = leg / "episodes" / "j0" / aid
                sess = att / "artifacts" / "runs" / "s1"
                sess.mkdir(parents=True)
                (att / "status.json").write_text(
                    json.dumps(
                        {
                            "archived": True,
                            "state": "completed",
                            "classification": cls,
                            "elapsed_s": 10.0,
                            "native_result": {"accepted": cls != "invalid", "task_success": cls == "success"},
                        }
                    ),
                    encoding="utf-8",
                )
                (sess / "native_outcome.json").write_text(json.dumps({"task_success": cls == "success", "native_steps": 33}), encoding="utf-8")
                (sess / "result.json").write_text(json.dumps({"task": "t0", "task_success": cls == "success", "accepted": cls != "invalid", "steps": 33}), encoding="utf-8")
                (sess / "trajectory.jsonl").write_text("", encoding="utf-8")

            app = create_app(workspace=ws, enable_trace=True)
            with TestClient(app) as client:
                data = client.get("/api/trace-compare?runs=run_oracle_inc,run_std_pilot,run_legacy").json()
                codes = {w["code"] for w in data["warnings"]}
                self.assertEqual(codes, {"mixed_taskset", "mixed_repeats", "incomplete_runs", "mixed_oracle"})

                # t1 is invalid in run_oracle_inc (has_trace=False) and missing in run_std_pilot & run_legacy
                t1 = next(t for t in data["tasks"] if t["task"] == "t1")
                self.assertEqual(t1["cells"][0]["outcome"], "invalid")
                self.assertFalse(t1["cells"][0]["episodes"][0]["has_trace"])
                self.assertEqual(t1["cells"][1]["outcome"], "missing")
                self.assertEqual(t1["cells"][2]["outcome"], "missing")

                # Verify legacy multi-attempt episode_id matches /api/episodes/<ep_id>
                t0 = next(t for t in data["tasks"] if t["task"] == "t0")
                leg_ep = t0["cells"][2]["episodes"][0]
                self.assertEqual(leg_ep["episode_id"], "run_legacy__j0_attempt_002")
                self.assertTrue(leg_ep["has_trace"])
                ep_resp = client.get(f"/api/episodes/{leg_ep['episode_id']}")
                self.assertEqual(ep_resp.status_code, 200)
                self.assertEqual(ep_resp.json()["task"], "t0")

                # Legacy run without summary.json must still report valid=1/success=1 in /api/trace-runs
                catalog_runs = client.get("/api/trace-runs").json()["runs"]
                leg_cat = next(r for r in catalog_runs if r["id"] == "run_legacy")
                self.assertEqual(leg_cat["stats"]["planned"], 1)
                self.assertEqual(leg_cat["stats"]["valid"], 1)
                self.assertEqual(leg_cat["stats"]["success"], 1)

    def test_get_study_resolves_dotted_run_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            wd = ws / "work_dirs" / "libero"
            _create_dynamic_run(
                wd,
                "gpt-5.4_dot_run",
                benchmark="libero",
                taskset="libero/baseline_12",
                model="gpt-5.4",
                protocol="direct_rgb_v1",
                episodes=[
                    {"task": "t0", "suite": "libero_spatial", "repeat": 0, "classification": "success", "steps": 40},
                ],
            )
            app = create_app(workspace=ws, enable_trace=True)
            with TestClient(app) as client:
                study_resp = client.get("/api/study?runs=gpt-5.4_dot_run")
                self.assertEqual(study_resp.status_code, 200)
                sel = study_resp.json()["selected_runs"]
                self.assertEqual(len(sel), 1)
                self.assertEqual(sel[0]["name"], "gpt-5.4_dot_run")
                self.assertEqual(sel[0]["id"], "gpt-5_4_dot_run")

    def test_summarize_environments_sort_order(self) -> None:
        runs = [
            {"id": "r1", "benchmark": "libero", "taskset": None, "env_key": "libero/(untagged)", "stats": {"valid": 0, "is_complete_valid": False}, "settings": {}},
            {"id": "r2", "benchmark": "libero", "taskset": "libero/pilot_4", "env_key": "libero/pilot_4", "stats": {"valid": 4, "pass_rate": 0.5, "is_complete_valid": True}, "settings": {}},
            {"id": "r3", "benchmark": "libero", "taskset": "libero/baseline_12", "env_key": "libero/baseline_12", "stats": {"valid": 12, "pass_rate": 0.75, "is_complete_valid": True}, "settings": {}},
            {"id": "r4", "benchmark": "libero", "taskset": "libero/baseline_12", "env_key": "libero/baseline_12", "stats": {"valid": 12, "pass_rate": 0.83, "is_complete_valid": True}, "settings": {}},
            {"id": "r5", "benchmark": "calvin", "taskset": "calvin/abc", "env_key": "calvin/abc", "stats": {"valid": 1, "pass_rate": 1.0, "is_complete_valid": True}, "settings": {}},
        ]
        envs = TraceService.summarize_environments(runs)
        self.assertEqual(
            [e["env_key"] for e in envs],
            ["libero/baseline_12", "calvin/abc", "libero/pilot_4", "libero/(untagged)"],
        )


if __name__ == "__main__":
    unittest.main()
