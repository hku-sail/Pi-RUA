"""Tests for Phase 1 `./exp env` thin CLI shell, `env_ref` resolution, and declarative `unit_cli_args`."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from exp_runner.cli import main as cli_main
from exp_runner.config import (
    build_episode_command,
    find_workspace_root,
    read_yaml,
    resolve_benchmark_env,
    resolve_experiment,
    resolve_runtime_config_path,
)

from pi_rua.envs.deployment.config import Runtime
from pi_rua.envs.deployment.registry import resolve_env_spec
from pi_rua.envs.deployment.runtime import publish_runtime, runtime_root


class EnvCliAndUnitArgsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ws = find_workspace_root()

    def test_env_cli_is_thin_shell_under_80_lines(self) -> None:
        env_cli_path = self.ws / "tools" / "exp_runner" / "exp_runner" / "env_cli.py"
        lines = env_cli_path.read_text(encoding="utf-8").splitlines()
        self.assertLess(len(lines), 80, f"env_cli.py must remain <80 lines (found {len(lines)})")

    def test_exp_env_cli_list_install_doctor_and_clean_delegation(self) -> None:
        # 1. ./exp env list --json enumerates auto-discovered recipes cleanly
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["env", "list", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        aliases = {e["alias"] for e in payload["envs"]}
        self.assertTrue({"libero", "robocasa", "maniskill_gpu", "robodojo"}.issubset(aliases))

        # 2. ./exp env install delegates cleanly to services.deployment.install_env
        captured_install: dict = {}

        def _fake_install(env_name, **kwargs):
            captured_install["env_name"] = env_name
            captured_install.update(kwargs)
            return {"alias": env_name, "installed": True}

        buf = io.StringIO()
        with (
            patch("pi_rua.envs.deployment.install_env", side_effect=_fake_install),
            contextlib.redirect_stdout(buf),
        ):
            rc = cli_main(["env", "install", "robocasa", "--python", "3.11", "--asset-cache", "/tmp/assets", "--force"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured_install["env_name"], "robocasa")
        self.assertEqual(captured_install["python"], "3.11")
        self.assertEqual(captured_install["local_asset_cache"], Path("/tmp/assets"))
        self.assertTrue(captured_install["force"])

        # 3. ./exp env doctor delegates to services.deployment.run_doctor and reflects pass/fail exit code
        captured_doctor: dict = {}

        def _fake_doctor(env_name, **kwargs):
            captured_doctor["env_name"] = env_name
            captured_doctor.update(kwargs)
            return {"env_name": env_name, "passed": kwargs.get("image_size") != 999}

        buf = io.StringIO()
        with (
            patch("pi_rua.envs.deployment.run_doctor", side_effect=_fake_doctor),
            contextlib.redirect_stdout(buf),
        ):
            rc_ok = cli_main(["env", "doctor", "libero", "--gpu", "0", "--image-size", "320"])
            rc_fail = cli_main(["env", "doctor", "libero", "--image-size", "999"])
        self.assertEqual(rc_ok, 0)
        self.assertEqual(rc_fail, 1)
        self.assertEqual(captured_doctor["env_name"], "libero")

        # 3b. ./exp env doctor honors use_overlays: false even when LATEST exists
        captured_no_ov: dict = {}

        def _fake_doctor_no_ov(env_name, **kwargs):
            captured_no_ov.update(kwargs)
            return {"env_name": env_name, "passed": True}

        buf = io.StringIO()
        with (
            patch("exp_runner.env_cli.read_yaml", return_value={"use_overlays": False, "cache_dir": ".runtime-cache/envs"}),
            patch("exp_runner.env_cli.resolve_latest_overlay", return_value=Path("/tmp/should_not_bind")),
            patch("pi_rua.envs.deployment.run_doctor", side_effect=_fake_doctor_no_ov),
            contextlib.redirect_stdout(buf),
        ):
            rc_no_ov = cli_main(["env", "doctor", "libero"])
        self.assertEqual(rc_no_ov, 0)
        self.assertIsNone(captured_no_ov["overlay_dir"])
        self.assertIsNone(captured_no_ov["overlay_binder"])

        # 4. ./exp env clean --overlays --unused-runtimes --dry-run runs cleanly
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["env", "clean", "--overlays", "--keep", "5", "--unused-runtimes", "--dry-run"])
        self.assertEqual(rc, 0)
        clean_out = json.loads(buf.getvalue())
        self.assertIn("overlays", clean_out)
        self.assertIn("runtimes", clean_out)
        self.assertTrue(clean_out["overlays"]["dry_run"])
        self.assertTrue(clean_out["runtimes"]["dry_run"])

    def test_benchmark_env_ref_resolution_and_backward_compatibility(self) -> None:
        spec = resolve_env_spec("libero")
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cdir = t / "cache"
            rt_cfg = {"planner_python": sys.executable, "cache_dir": str(cdir)}
            bench_ref = {"name": "libero_envref", "env_ref": "libero", "cameras": ["agentview"]}

            # Offline before install: resolves native integration and expected native_python path
            off = resolve_benchmark_env(t, rt_cfg, bench_ref, offline=True)
            self.assertEqual(off["integration"], "libero")
            self.assertNotIn("runtime_profile", off)
            self.assertIn("venv/bin/python", off["native_python"])

            # Online before install: fails loudly with actionable './exp env install' message
            with self.assertRaises(ValueError) as ctx:
                resolve_benchmark_env(t, rt_cfg, bench_ref, offline=False)
            self.assertIn("./exp env install libero", str(ctx.exception))

            # Publish a v2 decoupled runtime -> online resolve populates native_python & native_env
            from types import SimpleNamespace

            rroot = runtime_root(SimpleNamespace(cache_dir=cdir), spec.recipe)
            rt = Runtime(
                name=spec.recipe.name,
                python=sys.executable,
                recipe_digest=spec.recipe.digest,
                package_version="base-venv",
                root=rroot,
                data={"profile": "libero", "base_venv_only": True},
                environment={"MUJOCO_GL": "egl", "ROBOUSE_CACHE_DIR": "/tmp/libero_assets"},
            )
            publish_runtime(rt, {"ok": True})
            on = resolve_benchmark_env(
                t, rt_cfg, {**bench_ref, "native_env": {"MUJOCO_GL": "osmesa"}}, offline=False
            )
            self.assertEqual(on["native_python"], sys.executable)
            # YAML native_env overrides runtime default while preserving non-overridden keys
            self.assertEqual(on["native_env"]["MUJOCO_GL"], "osmesa")
            self.assertEqual(on["native_env"]["ROBOUSE_CACHE_DIR"], "/tmp/libero_assets")

            # Explicit native_python in benchmark.yaml takes precedence for 100% backward compatibility
            compat = resolve_benchmark_env(t, rt_cfg, {**bench_ref, "native_python": "/custom/native/py"}, offline=False)
            self.assertEqual(compat["native_python"], "/custom/native/py")

    def test_declarative_unit_cli_args_replaces_hardcoded_integration_branches(self) -> None:
        # Confirm no hardcoded `benchmark_cfg["integration"] == "robotwin"` remains in exp_runner/config/!
        cfg_dir = self.ws / "tools" / "exp_runner" / "exp_runner" / "config"
        cfg_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted(cfg_dir.glob("*.py")))
        self.assertNotIn('== "robotwin"', cfg_src)

        rt_cfg = {"planner_python": sys.executable, "cache_dir": ".runtime-cache/test"}
        bench_cfg = {
            "name": "custom_bench",
            "integration": "libero_plus",
            "native_python": sys.executable,
            "unit_cli_args": {
                "suite": "--suite",
                "init_state_index": "--init-state-index",
                "settle_steps": "settle-steps",
                "max_steps": "--max-steps",
                "strict_flag": "--strict-mode",
            },
        }
        proto_v2 = read_yaml(self.ws / "configs" / "protocols" / "direct_rgb_compact_v2.yaml")
        model_cfg = {"model": "test-model", "provider_profile": "passthrough.responses", "provider_url": "http://127.0.0.1:1/v1"}
        unit = {
            "id": "task_0",
            "seed": 3,
            "suite": "libero_spatial",
            "init_state_index": 7,
            "settle_steps": 15,
            "max_steps": 300,
            "strict_flag": True,
        }
        from exp_runner.config import build_episode_spec
        from exp_runner.harness import freeze_experiment_harness, resolve_experiment_harness

        from pi_rua.core.spec import EpisodeRunSpec

        # Pure build_episode_spec normalizes unit_cli_args into integration_options without disk I/O
        pure_spec = build_episode_spec(
            root=self.ws,
            runtime_cfg=rt_cfg,
            benchmark_cfg=bench_cfg,
            protocol_cfg=proto_v2,
            model_cfg=model_cfg,
            unit=unit,
            gpu=0,
            port=19700,
            output_runs_dir=Path("/tmp/unit_args_runs"),
            harness_bundle_path=Path("/tmp/fake_bundle/resolved_harness.json"),
        )
        self.assertEqual(pure_spec.integration_options["suite"], "libero_spatial")
        self.assertEqual(pure_spec.integration_options["init_state_index"], 7)
        self.assertEqual(pure_spec.integration_options["settle_steps"], 15)
        self.assertEqual(pure_spec.integration_options["max_steps"], 300)
        self.assertIs(pure_spec.integration_options["strict_mode"], True)

        # Harness v2 build_episode_command persists identical episode_spec.json
        with tempfile.TemporaryDirectory() as tmp:
            rh = resolve_experiment_harness(
                benchmark_cfg={**bench_cfg, "cameras": ["agentview", "robot0_eye_in_hand"]},
                protocol_cfg=proto_v2,
                model_cfg=model_cfg,
            )
            _, bundle_p = freeze_experiment_harness(rh, workspace_root=self.ws, run_dir=Path(tmp) / "run_v2")
            cmd_v2 = build_episode_command(
                root=self.ws,
                runtime_cfg=rt_cfg,
                benchmark_cfg=bench_cfg,
                protocol_cfg=proto_v2,
                model_cfg=model_cfg,
                unit=unit,
                gpu=0,
                port=19701,
                output_runs_dir=Path(tmp) / "unit_args_v2" / "runs",
                harness_bundle_path=bundle_p,
            )
            spec_v2 = EpisodeRunSpec.model_validate_json(Path(cmd_v2[4]).read_text(encoding="utf-8"))
            self.assertEqual(spec_v2.integration_options["suite"], "libero_spatial")
            self.assertEqual(spec_v2.integration_options["init_state_index"], 7)
            self.assertEqual(spec_v2.integration_options["max_steps"], 300)
            self.assertIs(spec_v2.integration_options["strict_mode"], True)

        # Verify explicit YAML null integration/runtime_profile still resolve via env_ref
        with tempfile.TemporaryDirectory() as tmp:
            res_null = resolve_benchmark_env(
                Path(tmp),
                {"planner_python": sys.executable, "cache_dir": str(Path(tmp) / "c")},
                {"name": "libero_nulls", "env_ref": "libero", "integration": None, "runtime_profile": None},
                offline=True,
            )
            self.assertEqual(res_null["integration"], "libero")
            self.assertIsNone(res_null.get("runtime_profile"))

            res_robouse = resolve_benchmark_env(
                Path(tmp),
                {"planner_python": sys.executable, "cache_dir": str(Path(tmp) / "c")},
                {"name": "robouse_mujoco_nulls", "env_ref": "mujoco", "integration": None, "runtime_profile": None},
                offline=True,
            )
            self.assertEqual(res_robouse["integration"], "robouse")
            self.assertEqual(res_robouse["runtime_profile"], "mujoco")
            with self.assertRaises(KeyError):
                resolve_benchmark_env(
                    Path(tmp),
                    {"planner_python": sys.executable, "cache_dir": str(Path(tmp) / "c")},
                    {"name": "legacy_libero_nulls", "env_ref": "robouse_libero", "integration": None, "runtime_profile": None},
                    offline=True,
                )

    def test_existing_benchmarks_libero_maniskill_robotwin_zero_regression(self) -> None:
        from exp_runner.config import build_episode_spec

        proto_v2 = read_yaml(self.ws / "configs" / "protocols" / "direct_rgb_compact_v2.yaml")
        for recipe_rel, check_fn in (
            ("libero/deepseek_all40_identity.yaml", lambda s: bool(s.integration_options.get("suite"))),
            ("robotwin/deepseek_robotwin_clean_50_identity.yaml", lambda s: s.integration_options.get("max_steps") is not None),
        ):
            res = resolve_experiment(recipe_rel, offline=True, root=self.ws)
            spec = build_episode_spec(
                root=self.ws,
                runtime_cfg=res.runtime,
                benchmark_cfg=res.benchmark,
                protocol_cfg=res.protocol,
                model_cfg=res.model,
                unit=res.units[0],
                gpu=0,
                port=19710,
                output_runs_dir=Path("/tmp/reg_runs"),
                harness_bundle_path=Path("/tmp/fake_bundle/resolved_harness.json"),
            )
            self.assertTrue(check_fn(spec), f"Check failed for {recipe_rel}")

        # Verify maniskill benchmark worker_python & runtime_env wiring with v2 protocol
        ms_bench = read_yaml(self.ws / "configs" / "benchmarks" / "maniskill_gpu.yaml")
        ms_spec = build_episode_spec(
            root=self.ws,
            runtime_cfg=read_yaml(resolve_runtime_config_path(self.ws)),
            benchmark_cfg=ms_bench,
            protocol_cfg=proto_v2,
            model_cfg={"model": "m1", "provider_profile": "passthrough.responses", "provider_url": "http://127.0.0.1:1/v1"},
            unit={"id": "peg-insertion-side", "seed": 0},
            gpu=0,
            port=19715,
            output_runs_dir=Path("/tmp/ms_reg_runs"),
            harness_bundle_path=Path("/tmp/fake_bundle/resolved_harness.json"),
        )
        self.assertIsNotNone(ms_spec.deploy.worker_python)

        # Verify leading ~/ expansion for cache_dir & native_root in build_episode_spec
        tilde_spec = build_episode_spec(
            root=self.ws,
            runtime_cfg={"planner_python": sys.executable, "cache_dir": "~/test_cache_dir"},
            benchmark_cfg={"name": "tilde_b", "integration": "libero_plus", "native_python": sys.executable, "native_root": "~/test_native_root"},
            protocol_cfg=proto_v2,
            model_cfg={"model": "m1", "provider_profile": "passthrough.responses", "provider_url": "http://127.0.0.1:1/v1"},
            unit={"id": "0", "seed": 0},
            gpu=0,
            port=19720,
            output_runs_dir=Path("/tmp/tilde_runs"),
            harness_bundle_path=Path("/tmp/fake_bundle/resolved_harness.json"),
        )
        self.assertEqual(tilde_spec.deploy.cache_dir, str(Path("~/test_cache_dir").expanduser()))
        self.assertEqual(tilde_spec.deploy.native_root, str(Path("~/test_native_root").expanduser()))

        # Verify `run-prepared` preserves dashboard_url from dashboard.json after frozen-overlay re-exec
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "run_dash"
            rdir.mkdir()
            (rdir / "dashboard.json").write_text(json.dumps({"url": "http://127.0.0.1:8799"}))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    ["run-prepared", "--run-dir", str(rdir)],
                    run_prepared_fn=lambda *a, **kw: {"valid": 1},
                )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue()).get("dashboard_url"), "http://127.0.0.1:8799")


if __name__ == "__main__":
    unittest.main()
