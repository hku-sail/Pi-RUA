"""Tests for exp_runner Harness v2 integration (resolution, freezing, CLI command, plan)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml
from exp_runner.config import build_episode_command, resolve_experiment
from exp_runner.harness import (
    freeze_experiment_harness,
    is_v2_protocol,
    preview_harness_plan,
    resolve_experiment_harness,
    verify_experiment_harness,
)

from pi_rua.core.spec import EpisodeRunSpec
from pi_rua.interfaces.config import resolve_episode_spec


def _sample_v2_protocol() -> dict:
    return {
        "schema_version": 2,
        "name": "direct_rgb_compact_v2",
        "description": "v2 test protocol",
        "agent": {
            "backend": "auto",
            "interaction_mode": "tool_calling",
            "sdk_tools": {"mode": "mcp_only", "allow_capabilities": [], "allow_builtins": []},
            "image_format": "lossless_webp",
            "codex": {"base_prompt": "robot", "mcp_parallel_dispatch": False},
            "claude_code": {"effort": "inherit", "max_budget_usd": None},
        },
        "prompts": {"system_files": ["prompts/robot_operational_core.md"], "hint": None},
        "skills": {
            "enabled": True,
            "writing": False,
            "root": "skills",
            "disclosure_mode": "mcp_unified",
            "auto_filter_by_capabilities": True,
            "select": ["rgb-grounding"],
        },
        "mcp_tools": {
            "view_env_state": True,
            "capture_scene": True,
            "locate": {"enabled": True, "methods": "auto", "sam3": False},
            "crop_zoom": False,
            "move": {"enabled": True, "max_steps_per_call": 24},
            "grasp": True,
            "release": True,
            "hold": True,
            "finish": True,
        },
        "sensors": {
            "cameras": "inherit",
            "image_size": 320,
            "strict_image_size_check": True,
            "depth": False,
            "calibration": {"intrinsics": True, "extrinsics": True},
        },
        "presentation": {"mode": "compact", "calibration_delta": "off", "short_snapshot_ids": True},
        "execution": {
            "tool_return_mode": "immediate",
            "resource_scheduling": "per-resource",
            "model_parallel_tool_calls": True,
            "max_turns": 0,
            "episode_timeout_s": 10800,
            "context_policy": "identity",
        },
        "guardrails": {
            "require_observation_after_motion": False,
            "oracle_require_native_ended": False,
            "max_stagnant_calls": None,
        },
        "telemetry": {"level": "standard", "save_exchanges": True, "strict_startup_audit": True},
    }


def _seed_ws(ws: Path) -> None:
    (ws / "prompts").mkdir(parents=True, exist_ok=True)
    (ws / "prompts" / "robot_operational_core.md").write_text("# Core\nRule 1\n")
    sk = ws / "skills" / "rgb-grounding"
    sk.mkdir(parents=True, exist_ok=True)
    (sk / "SKILL.md").write_text("---\nname: rgb-grounding\ndescription: RGB grounding.\n---\nBody\n")


class ExpRunnerV2HarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runtime = {
            "planner_python": ".venvs/libero-local/planner/bin/python",
            "cache_dir": ".runtime-cache/libero-local",
        }
        self.benchmark = {
            "name": "libero",
            "integration": "libero",
            "native_python": ".venvs/libero-local/native/bin/python",
            "cameras": ["agentview", "robot0_eye_in_hand"],
        }
        self.unit = {"id": "libero-goal-7", "unit_key": "libero-goal-7", "seed": 0}

    def test_v2_codex_and_claude_share_single_protocol_and_parse_via_real_cli(self) -> None:
        proto = _sample_v2_protocol()
        self.assertTrue(is_v2_protocol(proto))
        self.assertFalse(is_v2_protocol({"name": "legacy_v1"}))

        codex_model = {
            "model": "deepseek-flash",
            "provider_profile": "passthrough.responses",
            "provider_url": "https://api.deepseek.com",
            "reasoning_effort": "high",
        }
        claude_model = {
            "model": "claude-sonnet-4-5",
            "agent_backend": "claude_code",
            "provider_profile": "passthrough.messages",
            "provider_url": "https://api.anthropic.com",
            "claude_effort": "high",
        }

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            _seed_ws(ws)

            # 1. Codex run with crop_zoom override
            r_codex = resolve_experiment_harness(
                benchmark_cfg=self.benchmark,
                protocol_cfg=proto,
                model_cfg=codex_model,
                harness_overrides={"mcp_tools": {"crop_zoom": True}},
            )
            b_codex, p_codex = freeze_experiment_harness(r_codex, workspace_root=ws, run_dir=Path(tmp) / "run_codex")
            plan_codex = preview_harness_plan(r_codex, workspace_root=ws, pre_frozen_bundle=b_codex)
            self.assertEqual(plan_codex["harness_sha256"], b_codex.harness_sha256)
            self.assertEqual(plan_codex["runtime_environment_capabilities"], "pending_runtime_probe")
            self.assertIn("crop_zoom", plan_codex["declared_mcp_tools"])

            cmd_codex = build_episode_command(
                root=ws,
                runtime_cfg=self.runtime,
                benchmark_cfg=self.benchmark,
                protocol_cfg=proto,
                model_cfg=codex_model,
                unit=self.unit,
                gpu=0,
                port=19500,
                output_runs_dir=Path(tmp) / "out_codex" / "runs",
                harness_bundle_path=p_codex,
            )
            self.assertEqual(cmd_codex[1:4], ["-m", "pi_rua.run", "--episode-spec"])
            codex_spec_path = Path(cmd_codex[4])
            self.assertTrue(codex_spec_path.is_file())
            codex_spec = EpisodeRunSpec.model_validate_json(codex_spec_path.read_text(encoding="utf-8"))
            self.assertEqual(codex_spec.harness_bundle_path, str(p_codex.resolve()))
            self.assertEqual(codex_spec.model.reasoning_effort, "high")

            # 2. Claude Code run reusing the EXACT same protocol YAML
            r_claude = resolve_experiment_harness(
                benchmark_cfg=self.benchmark,
                protocol_cfg=proto,
                model_cfg=claude_model,
                harness_overrides={"agent": {"claude_code": {"max_budget_usd": 5.0}}},
            )
            b_claude, p_claude = freeze_experiment_harness(r_claude, workspace_root=ws, run_dir=Path(tmp) / "run_claude")
            self.assertEqual(b_claude.resolved.agent.backend, "claude_code")
            self.assertEqual(b_claude.resolved.agent.claude_code.max_budget_usd, 5.0)
            self.assertEqual(b_claude.resolved.agent.claude_code.effort, "high")

            cmd_claude = build_episode_command(
                root=ws,
                runtime_cfg=self.runtime,
                benchmark_cfg=self.benchmark,
                protocol_cfg=proto,
                model_cfg=claude_model,
                unit=self.unit,
                gpu=0,
                port=19501,
                output_runs_dir=Path(tmp) / "out_claude" / "runs",
                harness_bundle_path=p_claude,
            )
            claude_spec_path = Path(cmd_claude[4])
            claude_spec = EpisodeRunSpec.model_validate_json(claude_spec_path.read_text(encoding="utf-8"))
            self.assertEqual(claude_spec.harness_bundle_path, str(p_claude.resolve()))
            self.assertIsNone(claude_spec.model.reasoning_effort)

            # Parse generated Claude EpisodeRunSpec directly through resolve_episode_spec!
            resolved_cli = resolve_episode_spec(claude_spec)
            self.assertEqual(resolved_cli.agent_backend, "claude_code")
            self.assertEqual(resolved_cli.claude_effort, "high")
            self.assertEqual(resolved_cli.claude_max_budget_usd, 5.0)
            self.assertEqual(resolved_cli._harness_sha256, b_claude.harness_sha256)

            # 3. Verify passes on intact bundle and fails if asset tampered
            self.assertEqual(verify_experiment_harness(p_claude).harness_sha256, b_claude.harness_sha256)
            (p_claude.parent / "frozen_assets" / "prompts" / "00_robot_operational_core.md").write_text("corrupted")
            with self.assertRaises(ValueError):
                verify_experiment_harness(p_claude)

    def test_v1_protocol_is_rejected_and_exp_plan_is_pure_dry_run(self) -> None:
        import contextlib
        import io
        import json

        from exp_runner.cli import cmd_plan

        ws = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            fake_ws = Path(tmp) / "ws"
            for sub in ("configs/benchmarks", "configs/tasksets/libero", "configs/protocols", "configs/models", "src/pi_rua"):
                (fake_ws / sub).mkdir(parents=True, exist_ok=True)
            (fake_ws / "configs" / "runtime.local.yaml").write_text(
                yaml.safe_dump({"planner_python": "py", "cache_dir": "cache"})
            )
            (fake_ws / "configs" / "benchmarks" / "libero.yaml").write_text(
                yaml.safe_dump({"name": "libero", "integration": "robouse", "native_python": "npy", "cameras": ["agentview"]})
            )
            (fake_ws / "configs" / "tasksets" / "libero" / "t1.yaml").write_text(
                yaml.safe_dump({"name": "t1", "benchmark": "libero", "mode": "seed_grid", "seeds": [0], "tasks": [{"id": "t0"}]})
            )
            (fake_ws / "configs" / "protocols" / "legacy_v1.yaml").write_text(
                yaml.safe_dump({"name": "legacy_v1", "agent": "codex"})
            )
            (fake_ws / "configs" / "models" / "m1.yaml").write_text(
                yaml.safe_dump({
                    "name": "m1",
                    "model": "deepseek-flash",
                    "provider_profile": "passthrough.responses",
                    "provider_url": "http://127.0.0.1:1/v1",
                    "api_key_env": "M1_KEY",
                    "api_key_default": "EMPTY",
                })
            )
            recipe = Path(tmp) / "bad_v1.yaml"
            recipe.write_text(
                yaml.safe_dump(
                    {
                        "name": "bad_v1",
                        "benchmark": "libero",
                        "taskset": "libero/t1",
                        "protocol": "legacy_v1",
                        "model": "m1",
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "schema_version: 2"):
                resolve_experiment(recipe, offline=True, root=fake_ws)

            # Pure dry-run: ./exp plan must NOT touch /tmp/PLAN_PREVIEW or leak temp bundle paths
            preview_sentinel = Path("/tmp/PLAN_PREVIEW")
            existed_before = preview_sentinel.exists()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cmd_plan(ws, "libero/deepseek_all40_identity.yaml")
            self.assertEqual(rc, 0)
            if not existed_before:
                self.assertFalse(preview_sentinel.exists())
            plan = json.loads(buf.getvalue())
            self.assertEqual(plan["sample_command"][1:4], ["-m", "pi_rua.run", "--episode-spec"])
            self.assertNotIn("PLAN_PREVIEW", json.dumps(plan))
            self.assertNotIn("exp_plan_cmd_", json.dumps(plan))
            self.assertNotIn("api_key", json.dumps(plan["sample_episode_spec"]))
            spec = EpisodeRunSpec.model_validate(plan["sample_episode_spec"])
            self.assertEqual(spec.integration, "libero")
            self.assertTrue(spec.harness_bundle_path.endswith("resolved_harness.json"))

    def test_compare_renders_harness_diff_and_oracle_badge(self) -> None:
        import json

        from exp_runner.compare import build_comparison, load_run_dataset, render_comparison_markdown

        ws = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Run A: legacy v1 run
            run_v1 = root / "run_v1"
            (run_v1 / "reports").mkdir(parents=True)
            (run_v1 / "exit_codes.json").write_text("{}")
            (run_v1 / "experiment.json").write_text(
                json.dumps({
                    "name": "v1_run",
                    "benchmark": "libero",
                    "taskset": "libero/baseline_12",
                    "protocol": "direct_rgb_nohint",
                    "model": {"model": "deepseek-flash", "provider_profile": "passthrough.responses"},
                    "baseline": {"agent": "codex", "tool_return_mode": "background", "codex_shell_tools": True},
                    "repeats": 1,
                    "concurrency": 1,
                })
            )
            (run_v1 / "reports" / "tasks.csv").write_text(
                "task,suite,seed,repeat,state,classification,steps,max_steps,http_attempts,model_rounds,tool_calls,total_tokens,input_tokens,cached_tokens,output_tokens,reasoning_tokens,elapsed_s\n"
                "libero-goal-7,goal,0,0,completed,success,40,300,20,20,30,100000,90000,85000,10000,5000,60\n"
            )

            # Run B: v2 run with oracle_require_native_ended=True and session effective_harness.json
            run_v2 = root / "run_v2"
            (run_v2 / "reports").mkdir(parents=True)
            (run_v2 / "exit_codes.json").write_text("{}")
            proto_v2 = _sample_v2_protocol()
            r_v2 = resolve_experiment_harness(
                benchmark_cfg=self.benchmark,
                protocol_cfg=proto_v2,
                model_cfg={"model": "deepseek-flash", "provider_profile": "passthrough.responses", "reasoning_effort": "high"},
                harness_overrides={"guardrails": {"oracle_require_native_ended": True}},
            )
            ws_fake = root / "ws_fake"
            _seed_ws(ws_fake)
            freeze_experiment_harness(r_v2, workspace_root=ws_fake, run_dir=run_v2)
            (run_v2 / "experiment.json").write_text(
                json.dumps({
                    "name": "v2_run",
                    "benchmark": "libero",
                    "taskset": "libero/baseline_12",
                    "protocol": "direct_rgb_compact_v2",
                    "baseline": {**proto_v2, "name": "libero-direct_rgb_compact_v2", "repeats": 1},
                    "model": {"model": "deepseek-flash", "provider_profile": "passthrough.responses"},
                    "repeats": 1,
                    "concurrency": 1,
                })
            )
            eff_dir = run_v2 / "worker_00" / "episodes" / "ep1" / "attempt_001" / "artifacts" / "runs" / "s1"
            eff_dir.mkdir(parents=True)
            (eff_dir / "effective_harness.json").write_text(
                json.dumps({
                    "effective_tools_sha256": "deadbeef1234" + "0" * 52,
                    "effective_skills": ["rgb-grounding"],
                    "oracle_assisted": True,
                })
            )
            (run_v2 / "reports" / "tasks.csv").write_text(
                "task,suite,seed,repeat,state,classification,steps,max_steps,http_attempts,model_rounds,tool_calls,total_tokens,input_tokens,cached_tokens,output_tokens,reasoning_tokens,elapsed_s\n"
                "libero-goal-7,goal,0,0,completed,success,35,300,12,12,18,50000,45000,44000,5000,2500,35\n"
            )

            ds1 = load_run_dataset(run_v1, label="v1 baseline")
            ds2 = load_run_dataset(run_v2, label="v2 compact")
            self.assertEqual(ds2.harness, "codex/direct_rgb_compact_v2")
            self.assertFalse(ds1.oracle_assisted)
            self.assertTrue(ds2.oracle_assisted)

            from exp_runner.compare import render_terminal_summary

            comp = build_comparison([ds1, ds2], ws=ws)
            md = render_comparison_markdown(comp)
            self.assertIn("Harness Diff", md)
            self.assertIn("`Resolved`", md)
            self.assertIn("`Effective`", md)
            self.assertIn("**[Oracle-Assisted]**", md)
            self.assertIn("deadbeef1234", md)
            self.assertIn("**DIFF**", md)
            term = render_terminal_summary(comp)
            self.assertIn("codex/direct_rgb_compac", term)

    def test_build_episode_command_forwards_unified_model_context_window_for_all_backends(self) -> None:
        proto_v2 = _sample_v2_protocol()
        unit = {"id": "libero-goal-7", "seed": 0}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_ws(root)
            runtime_cfg = {"planner_python": "planner_py", "cache_dir": "cache"}
            bench = {**self.benchmark, "native_python": "native_py"}

            # Codex model with context_window + auto_compact_token_limit
            codex_model = {
                "model": "deepseek-flash",
                "provider_profile": "passthrough.responses",
                "provider_url": "https://api.deepseek.com",
                "reasoning_effort": "high",
                "context_window": 1048576,
                "auto_compact_token_limit": 900000,
            }
            r_codex = resolve_experiment_harness(
                benchmark_cfg=bench,
                protocol_cfg=proto_v2,
                model_cfg=codex_model,
            )
            _, b_codex = freeze_experiment_harness(r_codex, workspace_root=root, run_dir=root / "run_codex")
            cmd_codex = build_episode_command(
                root=root,
                runtime_cfg=runtime_cfg,
                benchmark_cfg=bench,
                protocol_cfg=proto_v2,
                model_cfg=codex_model,
                unit=unit,
                gpu=0,
                port=19700,
                output_runs_dir=root / "out_codex" / "runs",
                harness_bundle_path=b_codex,
            )
            codex_spec = EpisodeRunSpec.model_validate_json(Path(cmd_codex[4]).read_text(encoding="utf-8"))
            self.assertEqual(codex_spec.model.context_window, 1048576)
            self.assertEqual(codex_spec.model.auto_compact_token_limit, 900000)

            # Verify resolve_episode_spec resolves unified model context window for Codex
            parsed = resolve_episode_spec(codex_spec)
            self.assertEqual(parsed.model_context_window, 1048576)
            self.assertEqual(parsed.model_auto_compact_token_limit, 900000)

            # Claude Code model also receives unified context_window and resolves cleanly
            claude_model = {
                "agent_backend": "claude_code",
                "model": "deepseek-flash",
                "provider_profile": "passthrough.messages",
                "provider_url": "https://api.deepseek.com/anthropic",
                "context_window": 1048576,
            }
            r_claude = resolve_experiment_harness(
                benchmark_cfg=bench,
                protocol_cfg=proto_v2,
                model_cfg=claude_model,
            )
            _, b_claude = freeze_experiment_harness(r_claude, workspace_root=root, run_dir=root / "run_claude")
            cmd_claude = build_episode_command(
                root=root,
                runtime_cfg=runtime_cfg,
                benchmark_cfg=bench,
                protocol_cfg=proto_v2,
                model_cfg=claude_model,
                unit=unit,
                gpu=0,
                port=19701,
                output_runs_dir=root / "out_claude" / "runs",
                harness_bundle_path=b_claude,
            )
            claude_spec = EpisodeRunSpec.model_validate_json(Path(cmd_claude[4]).read_text(encoding="utf-8"))
            self.assertEqual(claude_spec.model.context_window, 1048576)
            self.assertIsNone(claude_spec.model.auto_compact_token_limit)
            c_parsed = resolve_episode_spec(claude_spec)
            self.assertEqual(c_parsed.model_context_window, 1048576)
            self.assertIsNone(c_parsed.model_auto_compact_token_limit)

            # Direct build_episode_spec(resolved_harness=None) resolves backend='auto' properly
            from exp_runner.config import build_episode_spec

            codex_with_effort = dict(codex_model, reasoning_effort="high")
            direct_codex = build_episode_spec(
                root=root,
                runtime_cfg=runtime_cfg,
                benchmark_cfg=bench,
                protocol_cfg=proto_v2,
                model_cfg=codex_with_effort,
                unit=unit,
                gpu=0,
                port=19702,
                output_runs_dir=root / "out_codex_direct" / "runs",
                harness_bundle_path=b_codex,
                resolved_harness=None,
            )
            self.assertEqual(direct_codex.model.reasoning_effort, "high")

            claude_with_effort = dict(claude_model, reasoning_effort="high")
            direct_claude = build_episode_spec(
                root=root,
                runtime_cfg=runtime_cfg,
                benchmark_cfg=bench,
                protocol_cfg=proto_v2,
                model_cfg=claude_with_effort,
                unit=unit,
                gpu=0,
                port=19703,
                output_runs_dir=root / "out_claude_direct" / "runs",
                harness_bundle_path=b_claude,
                resolved_harness=None,
            )
            self.assertIsNone(direct_claude.model.reasoning_effort)


if __name__ == "__main__":
    unittest.main()
