"""Tests for multi-benchmark YAML config resolution, seed_grid expansion, BatchReader, and fast registry inspection."""

import json
import socket
import tempfile
import unittest
from pathlib import Path

from exp_runner.batch import BatchReader
from exp_runner.config import (
    build_episode_spec,
    compute_output_dir,
    expand_units,
    find_workspace_root,
    read_yaml,
    resolve_experiment,
    resolve_model_credentials,
    resolve_runtime_config_path,
    sanitize_model_config,
)
from exp_runner.orchestrator import (
    _partition_units,
    _write_config_snapshots,
    allocate_free_ports,
    ensure_free_port,
)
from exp_runner.registry import inspect_run
from exp_runner.utils import read_json_optional, read_json_strict


class ExpRunnerTests(unittest.TestCase):
    def setUp(self):
        self.ws = find_workspace_root()

    def test_libero_pinned_taskset_resolution(self):
        res = resolve_experiment("libero/deepseek_all40_identity.yaml", offline=True, root=self.ws)
        self.assertEqual(res.benchmark["name"], "libero")
        self.assertEqual(len(res.units), 40)
        self.assertEqual(res.repeats, 1)
        self.assertEqual(res.concurrency, 10)
        spec = build_episode_spec(
            root=self.ws,
            runtime_cfg=res.runtime,
            benchmark_cfg=res.benchmark,
            protocol_cfg=res.protocol,
            model_cfg=res.model,
            unit=res.units[0],
            gpu=0,
            port=19520,
            output_runs_dir=Path("/tmp/test_runs"),
            harness_bundle_path=Path("/tmp/test_bundle/resolved_harness.json"),
        )
        self.assertEqual(spec.integration, "libero")
        self.assertIsNone(spec.deploy.runtime_profile)
        self.assertEqual(spec.integration_options.get("suite"), "libero_spatial")
        self.assertEqual(spec.integration_options.get("max_steps"), 280)
        self.assertEqual(spec.deploy.runtime_env.get("MUJOCO_GL"), "egl")
        self.assertEqual(spec.deploy.runtime_env.get("PYOPENGL_PLATFORM"), "egl")
        self.assertNotIn("LIBERO_CONFIG_PATH", spec.deploy.runtime_env)

        pinned_ts = read_yaml(self.ws / "configs" / "tasksets" / "libero" / "baseline_12.yaml")
        pinned_units = expand_units(self.ws, pinned_ts, repeats=1)
        self.assertEqual(len(pinned_units), 12)
        pinned_spec = build_episode_spec(
            root=self.ws,
            runtime_cfg=res.runtime,
            benchmark_cfg=res.benchmark,
            protocol_cfg=res.protocol,
            model_cfg=res.model,
            unit=pinned_units[0],
            gpu=0,
            port=19521,
            output_runs_dir=Path("/tmp/test_runs"),
            harness_bundle_path=Path("/tmp/test_bundle/resolved_harness.json"),
        )
        self.assertIn("task_dir", pinned_spec.integration_options)

    def test_maniskill_seed_grid_and_workspace_root_placeholder(self):
        ms_bench = read_yaml(self.ws / "configs" / "benchmarks" / "maniskill_gpu.yaml")
        ms_ts = read_yaml(self.ws / "configs" / "tasksets" / "maniskill" / "core_vision_5.yaml")
        proto_v2 = read_yaml(self.ws / "configs" / "protocols" / "direct_rgb_compact_v3.yaml")
        model_cfg = read_yaml(self.ws / "configs" / "models" / "deepseek_official.yaml")
        runtime_cfg = read_yaml(resolve_runtime_config_path(self.ws))
        units = expand_units(self.ws, ms_ts, repeats=1)
        self.assertEqual(ms_bench["name"], "maniskill_gpu")
        self.assertEqual(len(units), 25)
        buckets = _partition_units(units, 5)
        self.assertEqual(len(buckets), 5)
        self.assertEqual(sum(len(b) for b in buckets), 25)

        spec = build_episode_spec(
            root=self.ws,
            runtime_cfg=runtime_cfg,
            benchmark_cfg=ms_bench,
            protocol_cfg=proto_v2,
            model_cfg={**model_cfg, "provider_url": "http://127.0.0.1:1/v1"},
            unit=units[0],
            gpu=0,
            port=19600,
            output_runs_dir=Path("/tmp/ms_runs"),
            harness_bundle_path=Path("/tmp/ms_bundle/resolved_harness.json"),
        )
        self.assertIsNotNone(spec.deploy.worker_python)
        self.assertEqual(spec.deploy.runtime_profile, "maniskill_gpu")
        # Verify {workspace_root} in VK_ICD_FILENAMES was expanded dynamically
        vk_val = spec.deploy.runtime_env.get("VK_ICD_FILENAMES", "")
        self.assertTrue(vk_val)
        self.assertNotIn("{workspace_root}", vk_val)
        self.assertIn(str(self.ws.resolve()), vk_val)

    def test_robotwin_cli_assembly(self):
        res = resolve_experiment("robotwin/deepseek_robotwin_clean_50_identity.yaml", offline=True, root=self.ws)
        self.assertEqual(res.benchmark["integration"], "robotwin")
        self.assertEqual(len(res.units), 50)
        spec = build_episode_spec(
            root=self.ws,
            runtime_cfg=res.runtime,
            benchmark_cfg=res.benchmark,
            protocol_cfg=res.protocol,
            model_cfg=res.model,
            unit=res.units[0],
            gpu=0,
            port=19650,
            output_runs_dir=Path("/tmp/rt_runs"),
            harness_bundle_path=Path("/tmp/rt_bundle/resolved_harness.json"),
        )
        self.assertIsNotNone(spec.deploy.native_root)
        self.assertEqual(spec.integration_options["task_config"], "demo_clean")
        self.assertEqual(spec.integration_options["instruction_type"], "seen")
        self.assertIn("max_steps", spec.integration_options)
        self.assertEqual(
            spec.deploy.runtime_env.get("ROBOTWIN_VULKAN_DIR"),
            f"{self.ws.resolve()}/.runtime-cache/robotwin-vulkan",
        )

    def test_r2r_ce_deepseek_identity_assembly(self):
        from exp_runner.harness import resolve_experiment_harness

        res = resolve_experiment("vln/deepseek_r2r_ce_open_nav_100_identity.yaml", offline=True, root=self.ws)
        self.assertEqual(res.benchmark["integration"], "habitat")
        self.assertEqual(len(res.units), 100)
        resolved_harness = resolve_experiment_harness(
            benchmark_cfg=res.benchmark,
            protocol_cfg=res.protocol,
            model_cfg=res.model,
            harness_overrides=res.experiment.get("harness_overrides"),
        )
        self.assertEqual(resolved_harness.execution.context_policy, "identity")
        self.assertEqual(sorted(resolved_harness.mcp_tools.enabled_tool_names()), ["observe", "step"])
        spec = build_episode_spec(
            root=self.ws,
            runtime_cfg=res.runtime,
            benchmark_cfg=res.benchmark,
            protocol_cfg=res.protocol,
            model_cfg=res.model,
            unit=res.units[0],
            gpu=1,
            port=19800,
            output_runs_dir=Path("/tmp/r2r_runs"),
            harness_bundle_path=Path("/tmp/r2r_bundle/resolved_harness.json"),
            resolved_harness=resolved_harness,
        )
        self.assertEqual(spec.integration, "habitat")
        self.assertEqual(spec.integration_options["split"], "rand100")
        self.assertEqual(
            spec.deploy.runtime_env.get("EMBODIEDSCORE_SCENE_ROOT"),
            f"{self.ws.resolve()}/.runtime-cache/r2r-ce/mp3d-rebuilt",
        )
        self.assertEqual(
            spec.deploy.runtime_env.get("HABITAT_EGL_DIR"),
            f"{self.ws.resolve()}/.runtime-cache/robotwin-vulkan",
        )

    def test_multi_worker_batch_reader_and_fast_inspect(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "libero" / "sample_run"
            root.mkdir(parents=True)
            workers = []
            for idx in range(2):
                wdir = root / f"worker_{idx:02d}"
                wdir.mkdir()
                (wdir / "manifest.json").write_text(
                    json.dumps(
                        {
                            "tasks": [{"id": f"t{idx}", "max_steps": 100}],
                            "jobs": [{"id": f"t{idx}_repeat00", "task": f"t{idx}", "suite": "s", "repeat": 0}],
                        }
                    )
                )
                att = wdir / f"episodes/t{idx}_repeat00/attempt_001"
                att.mkdir(parents=True)
                (att / "status.json").write_text(
                    json.dumps({"state": "completed", "classification": "success", "native_result": {"accepted": True, "task_success": True}})
                )
                workers.append({"index": idx, "directory": str(wdir)})

            (root / "experiment.json").write_text(
                json.dumps({"concurrency": 2, "model": {"model": "deepseek-flash"}, "workers": workers})
            )
            (root / "exit_codes.json").write_text("[0, 0]")

            state = BatchReader(root).refresh()
            self.assertEqual(state["state"], "finished")
            self.assertEqual(len(state["runs"]), 2)
            self.assertEqual(sum(r["classification"] == "success" for r in state["runs"]), 2)

            # Fast path via summary.json
            (root / "summary.json").write_text(
                json.dumps(
                    {
                        "planned": 2,
                        "valid": 2,
                        "success": 2,
                        "invalid": 0,
                        "running": 0,
                        "model": "deepseek-flash",
                        "baseline": "libero-direct_rgb_nohint",
                        "concurrency": 2,
                        "usage": {"total_tokens": 5000, "cached_tokens": 3000},
                    }
                )
            )
            inspected = inspect_run(root, Path(tmp), {})
            self.assertEqual(inspected["state"], "finished")
            self.assertEqual(inspected["success"], 2)
            self.assertEqual(inspected["total_tokens"], 5000)

    def test_custom_output_dir_resolution_priority(self):
        res = resolve_experiment("libero/deepseek_all40_identity.yaml", offline=True, root=self.ws)
        default_p = compute_output_dir(res, timestamp="20261117T120000Z")
        self.assertTrue(
            str(default_p).endswith("work_dirs/libero/deepseek_all40_identity_20261117T120000Z")
        )

        res.output_dir_template = "custom_runs/{benchmark}/{model}_{name}_{timestamp}"
        yaml_p = compute_output_dir(res, timestamp="20261117T120000Z")
        self.assertTrue(
            str(yaml_p).endswith(
                "custom_runs/libero/deepseek_official_deepseek_all40_identity_20261117T120000Z"
            )
        )

        cli_p = compute_output_dir(res, cli_output=Path("/tmp/my_exp_{timestamp}"), timestamp="20261117T120000Z")
        self.assertEqual(cli_p, Path("/tmp/my_exp_20261117T120000Z").resolve())

    def test_port_collision_fallback_and_config_snapshot(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
            occupied.bind(("127.0.0.1", 0))
            busy_port = occupied.getsockname()[1]
            allocated = allocate_free_ports(busy_port, 2)
            self.assertEqual(len(allocated), 2)
            self.assertNotIn(busy_port, allocated)
            self.assertNotEqual(ensure_free_port(busy_port), busy_port)

        res = resolve_experiment("libero/deepseek_all40_identity.yaml", offline=True, root=self.ws)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run_test"
            out.mkdir()
            _write_config_snapshots(res, out, [19520, 19521], {"harness_version": "0.1.1+libero4"})
            self.assertTrue((out / "resolved_config.yaml").is_file())
            self.assertFalse((out / "recipe.yaml").exists())
            for name in ("experiment.yaml", "runtime.local.yaml", "benchmark.yaml", "taskset.yaml", "protocol.yaml", "model.yaml"):
                self.assertTrue((out / "configs" / name).is_file(), f"Missing copied config {name}")

    def test_public_model_yaml_blocks(self):
        qw_cfg = read_yaml(self.ws / "configs" / "models" / "qwen_token_plan.yaml")
        self.assertEqual(qw_cfg["provider_profile"], "qwen.responses")
        self.assertEqual(qw_cfg["model"], "qwen3.8-flash")
        self.assertTrue(qw_cfg["use_proxy"])
        qw_url, _ = resolve_model_credentials(qw_cfg, offline=True)
        self.assertEqual(qw_url, "https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1")

    def test_zti_sentinel_survives_frozen_manifest_roundtrip(self):
        zti_cfg = {
            "name": "zti_demo",
            "model": "demo-model",
            "provider_profile": "passthrough.responses",
            "provider_retries": 8,
            "provider_retry_backoff_s": 10,
            "provider_url": "https://api.example.com/proxy/test",
            "api_key_env": "DEMO_API_KEY",
            "api_key_default": "ZTI_AUTO",
        }
        spec = build_episode_spec(
            root=self.ws,
            runtime_cfg=read_yaml(resolve_runtime_config_path(self.ws)),
            benchmark_cfg=read_yaml(self.ws / "configs" / "benchmarks" / "libero.yaml"),
            protocol_cfg=read_yaml(self.ws / "configs" / "protocols" / "direct_rgb_compact_v3.yaml"),
            model_cfg=zti_cfg,
            unit={"id": "libero-spatial-0", "seed": 0},
            gpu=0,
            port=19560,
            output_runs_dir=Path("/tmp/cr_cmd_test"),
            harness_bundle_path=Path("/tmp/cr_bundle/resolved_harness.json"),
        )
        self.assertEqual(spec.model.provider_retries, 8)
        self.assertEqual(spec.model.provider_retry_backoff_s, 10)
        safe = sanitize_model_config({**zti_cfg, "secret_api_key": "sk-real-secret-never-save"})
        self.assertEqual(safe.get("api_key_default"), "ZTI_AUTO")
        self.assertNotIn("secret_api_key", safe)
        # Second-stage credential check on frozen experiment.json / manifest.json must succeed without env var
        url, key = resolve_model_credentials(safe, offline=False)
        self.assertEqual(url, "https://api.example.com/proxy/test")
        self.assertEqual(key, "ZTI_AUTO")

        # Real secret in api_key_default must still be stripped
        unsafe_stripped = sanitize_model_config({"api_key_env": "FOO_KEY", "api_key_default": "sk-live-12345"})
        self.assertNotIn("api_key_default", unsafe_stripped)

    def test_json_readers_and_recipe_name_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            self.assertEqual(read_json_optional(missing), {})
            with self.assertRaises(FileNotFoundError):
                read_json_strict(missing)

        for spec in sorted((self.ws / "experiments").rglob("*.yaml")):
            cfg = read_yaml(spec)
            self.assertEqual(cfg["name"], spec.stem, f"Recipe name mismatch in {spec}")

    def test_preflight_isolated_proxy_and_key_do_not_mutate_environ(self):
        import os
        from unittest.mock import patch

        from exp_runner.model_check import _probe_full_one

        before_env = dict(os.environ)
        captured_kwargs: dict = {}

        def fake_preflight(**kwargs):
            captured_kwargs.update(kwargs)
            return {"passed": True, "requests": [{"elapsed_s": 0.5, "first_bytes_s": 0.2, "http_status": 200, "normalized_usage": {"total_tokens": 50, "cached_tokens": 0}}]}

        with patch("exp_runner.model_check.run_preflight", side_effect=fake_preflight):
            res = _probe_full_one(
                "deepseek_official",
                {
                    "model": "deepseek-flash",
                    "provider_profile": "passthrough.responses",
                    "provider_url": "https://api.deepseek.com",
                    "api_key_env": "DEEPSEEK_API_KEY",
                    "api_key_default": "EMPTY",
                    "use_proxy": True,
                },
                {"default_proxy": "http://127.0.0.1:8118"},
                timeout_s=10.0,
            )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(captured_kwargs["proxy"], "http://127.0.0.1:8118")
        self.assertEqual(captured_kwargs["api_key"], "EMPTY")
        self.assertNotIn("HTTPS_PROXY", {k: v for k, v in os.environ.items() if k not in before_env})

    def test_cross_run_comparison_engine_and_yaml_template(self):
        import csv

        import yaml
        from exp_runner.compare import (
            build_comparison,
            load_comparison_spec,
            save_comparison_outputs,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run_a = tmp_p / "work_dirs" / "libero" / "run_model_a_r2"
            run_b = tmp_p / "work_dirs" / "libero" / "run_model_b_r1"
            for rdir, model, proto, rep in (
                (run_a, "deepseek-flash", "direct_rgb_nohint", 2),
                (run_b, "gpt-6.1-sol", "direct_rgbd_nohint", 1),
            ):
                (rdir / "reports").mkdir(parents=True)
                (rdir / "exit_codes.json").write_text("[0]")
                (rdir / "experiment.json").write_text(
                    json.dumps(
                        {
                            "benchmark": "libero",
                            "taskset": "libero/baseline_12",
                            "protocol": proto,
                            "repeats": rep,
                            "concurrency": 2,
                            "model": {"model": model, "provider_profile": "responses"},
                        }
                    )
                )

            fields = [
                "task", "suite", "seed", "repeat", "state", "classification",
                "steps", "max_steps", "http_attempts", "model_rounds",
                "total_tokens", "input_tokens", "cached_tokens", "output_tokens",
                "reasoning_tokens", "unknown_attempts", "elapsed_s",
            ]
            with (run_a / "reports" / "tasks.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerow({"task": "libero-spatial-0", "suite": "libero_spatial", "seed": 0, "repeat": 0, "state": "completed", "classification": "success", "steps": 180, "max_steps": 280, "http_attempts": 80, "model_rounds": 80, "total_tokens": 8000000, "input_tokens": 7900000, "cached_tokens": 7500000, "output_tokens": 100000, "reasoning_tokens": 80000, "unknown_attempts": 0, "elapsed_s": 1200})
                w.writerow({"task": "libero-spatial-0", "suite": "libero_spatial", "seed": 0, "repeat": 1, "state": "completed", "classification": "task_failure", "steps": 280, "max_steps": 280, "http_attempts": 100, "model_rounds": 100, "total_tokens": 10000000, "input_tokens": 9900000, "cached_tokens": 9500000, "output_tokens": 100000, "reasoning_tokens": 80000, "unknown_attempts": 0, "elapsed_s": 1500})
                w.writerow({"task": "libero-goal-0", "suite": "libero_goal", "seed": 0, "repeat": 0, "state": "completed", "classification": "invalid", "steps": 50, "max_steps": 300, "http_attempts": 10, "model_rounds": 10, "total_tokens": 500000, "input_tokens": 490000, "cached_tokens": 400000, "output_tokens": 10000, "reasoning_tokens": 8000, "unknown_attempts": 0, "elapsed_s": 200})

            with (run_b / "reports" / "tasks.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerow({"task": "libero-spatial-0", "suite": "libero_spatial", "seed": 0, "repeat": 0, "state": "completed", "classification": "success", "steps": 140, "max_steps": 280, "http_attempts": 50, "model_rounds": 40, "total_tokens": 2000000, "input_tokens": 1980000, "cached_tokens": 1800000, "output_tokens": 20000, "reasoning_tokens": 10000, "unknown_attempts": 0, "elapsed_s": 600})
                w.writerow({"task": "libero-goal-0", "suite": "libero_goal", "seed": 0, "repeat": 0, "state": "completed", "classification": "success", "steps": 200, "max_steps": 300, "http_attempts": 60, "model_rounds": 50, "total_tokens": 3000000, "input_tokens": 2970000, "cached_tokens": 2700000, "output_tokens": 30000, "reasoning_tokens": 15000, "unknown_attempts": 0, "elapsed_s": 800})

            spec_yaml = tmp_p / "cmp.yaml"
            spec_yaml.write_text(
                yaml.safe_dump(
                    {
                        "title": "Unit Test Comparison",
                        "output": str(tmp_p / "out" / "cmp.md"),
                        "runs": [
                            {"label": "Model A (r2)", "run": str(run_a)},
                            {"label": "Model B (r1)", "run": str(run_b)},
                        ],
                    }
                )
            )

            datasets, cfg = load_comparison_spec(spec_yaml, ws=self.ws)
            self.assertEqual(len(datasets), 2)
            self.assertEqual(datasets[0].harness, "codex/direct_rgb_nohint")
            self.assertEqual(datasets[1].harness, "codex/direct_rgbd_nohint")

            comp = build_comparison(datasets, ws=self.ws, title=cfg["title"])
            # Model A has 1/2 valid on spatial-0, invalid on goal-0 -> overall valid acc 1/2 = 50%, avg tokens on valid = 9M, avg rounds = 90
            self.assertEqual(comp["overall"][0]["valid"], 2)
            self.assertEqual(comp["overall"][0]["invalid"], 1)
            self.assertAlmostEqual(comp["overall"][0]["success_rate"], 0.5)
            self.assertAlmostEqual(comp["overall"][0]["avg_tokens"], 9000000.0)
            self.assertAlmostEqual(comp["overall"][0]["avg_rounds"], 90.0)
            # Shared valid tasks: only libero-spatial-0 is valid in BOTH runs
            self.assertEqual(comp["shared"][0]["shared_tasks"], 1)
            self.assertAlmostEqual(comp["shared"][0]["macro_success_rate"], 0.5)
            self.assertAlmostEqual(comp["shared"][1]["macro_success_rate"], 1.0)

            saved = save_comparison_outputs(comp, Path(cfg["output"]))
            self.assertTrue(Path(saved["markdown"]).is_file())
            self.assertTrue(Path(saved["csv"]).is_file())
            self.assertTrue(Path(saved["json"]).is_file())

    def test_v2_protocol_cropzoom_and_mcp_only_settings(self):
        from exp_runner.harness import resolve_experiment_harness

        res = resolve_experiment("libero/deepseek_all40_identity.yaml", offline=True, root=self.ws)
        resolved_h = resolve_experiment_harness(
            benchmark_cfg=res.benchmark,
            protocol_cfg=res.protocol,
            model_cfg=res.model,
            harness_overrides=res.harness_overrides,
        )
        self.assertTrue(resolved_h.mcp_tools.crop_zoom)
        self.assertFalse(resolved_h.backend_policy.can_execute_shell)
        self.assertTrue(resolved_h.agent.codex.isolated)


if __name__ == "__main__":
    unittest.main()
