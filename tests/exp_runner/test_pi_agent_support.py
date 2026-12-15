"""End-to-end tests for pi_agent backend and pi_agent_responses trace support in exp_runner."""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for extra_path in (str(ROOT / "src"), str(ROOT / "tools" / "exp_runner"), str(ROOT / "tools" / "traj_store")):
    if extra_path not in sys.path:
        sys.path.insert(0, extra_path)

from exp_runner.compare import _extract_harness_summary, _infer_harness_label, build_comparison, load_run_dataset  # noqa: E402
from exp_runner.config import build_episode_command, build_episode_spec  # noqa: E402
from exp_runner.harness import (  # noqa: E402
    freeze_experiment_harness,
    preview_harness_plan,
    resolve_experiment_harness,
    verify_experiment_harness,
)
from exp_runner.outcome import collect_raw_attempt_observation  # noqa: E402
from exp_runner.reconcile import reconcile  # noqa: E402
from exp_runner.run_store import write_json_durable  # noqa: E402

from pi_rua.core.spec import EpisodeRunSpec  # noqa: E402
from pi_rua.interfaces.config import resolve_episode_spec  # noqa: E402


def _seed_ws(ws: Path) -> None:
    (ws / "prompts").mkdir(parents=True, exist_ok=True)
    (ws / "prompts" / "robot_operational_core.md").write_text("# Core\nRule 1\n", encoding="utf-8")
    sk = ws / "skills" / "rgb-grounding"
    sk.mkdir(parents=True, exist_ok=True)
    (sk / "SKILL.md").write_text("---\nname: rgb-grounding\ndescription: RGB grounding.\n---\nBody\n", encoding="utf-8")


def _sample_v2_protocol(*, backend: str = "auto", pi_agent_opts: dict[str, Any] | None = None) -> dict[str, Any]:
    agent: dict[str, Any] = {
        "backend": backend,
        "interaction_mode": "tool_calling",
        "sdk_tools": {"mode": "mcp_only", "allow_capabilities": [], "allow_builtins": []},
        "image_format": "lossless_webp",
    }
    if pi_agent_opts is not None:
        agent["pi_agent"] = dict(pi_agent_opts)
    return {
        "schema_version": 2,
        "name": "libero_pi_agent_v2",
        "agent": agent,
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


class TestPiAgentExpRunnerSupport(unittest.TestCase):
    def setUp(self) -> None:
        self.runtime = {
            "planner_python": sys.executable,
            "cache_dir": "/tmp/pi_agent_exp_cache",
            "runs_dir": "/tmp/pi_agent_exp_runs",
        }
        self.benchmark = {
            "name": "libero",
            "integration": "libero",
            "native_python": sys.executable,
            "cameras": ["agentview", "robot0_eye_in_hand"],
            "default_sensors": {"image_size": 320, "depth": False},
        }
        self.unit = {"id": "libero-goal-7", "unit_key": "libero-goal-7", "seed": 0}

    def test_pi_agent_harness_resolution_reasoning_effort_and_thinking_level(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            _seed_ws(ws)

            # 1. agent.backend=auto + model.agent_backend=pi_agent + explicit pi_thinking_level + reasoning_effort
            proto_auto = _sample_v2_protocol(backend="auto")
            model_pi = {
                "model": "gpt-5.4",
                "agent_backend": "pi_agent",
                "provider_profile": "passthrough.responses",
                "provider_url": "https://api.example.com/v1",
                "reasoning_effort": "high",
                "pi_thinking_level": "xhigh",
            }
            resolved = resolve_experiment_harness(
                benchmark_cfg=self.benchmark,
                protocol_cfg=proto_auto,
                model_cfg=model_pi,
            )
            self.assertEqual(resolved.agent.backend, "pi_agent")
            self.assertEqual(resolved.agent.pi_agent.thinking_level, "xhigh")
            self.assertEqual(resolved.backend_policy.resolved_pi_thinking_level, "xhigh")

            bundle, bundle_path = freeze_experiment_harness(
                resolved,
                workspace_root=ws,
                run_dir=Path(tmp) / "run_pi_auto",
            )
            self.assertEqual(verify_experiment_harness(bundle_path).harness_sha256, bundle.harness_sha256)
            plan = preview_harness_plan(resolved, workspace_root=ws, pre_frozen_bundle=bundle)
            self.assertEqual(plan["backend"], "pi_agent")

            cmd = build_episode_command(
                root=ws,
                runtime_cfg=self.runtime,
                benchmark_cfg=self.benchmark,
                protocol_cfg=proto_auto,
                model_cfg=model_pi,
                unit=self.unit,
                gpu=0,
                port=19600,
                output_runs_dir=Path(tmp) / "out_pi" / "runs",
                harness_bundle_path=bundle_path,
            )
            spec = EpisodeRunSpec.model_validate_json(Path(cmd[4]).read_text(encoding="utf-8"))
            self.assertEqual(spec.model.reasoning_effort, "high")

            sess_cfg = resolve_episode_spec(spec)
            self.assertEqual(sess_cfg.agent_backend, "pi_agent")
            assert sess_cfg.endpoint is not None
            self.assertEqual(sess_cfg.endpoint.reasoning_effort, "high")
            self.assertEqual(sess_cfg.pi_thinking_level, "xhigh")
            assert sess_cfg.agent_runtime is not None
            assert sess_cfg.agent_runtime.pi_agent is not None
            self.assertEqual(sess_cfg.agent_runtime.pi_agent.thinking_level, "xhigh")

            # 2. Direct build_episode_spec(resolved_harness=None) passes reasoning_effort for pi_agent
            direct_spec = build_episode_spec(
                root=ws,
                runtime_cfg=self.runtime,
                benchmark_cfg=self.benchmark,
                protocol_cfg=proto_auto,
                model_cfg=model_pi,
                unit=self.unit,
                gpu=0,
                port=19601,
                output_runs_dir=Path(tmp) / "out_pi_direct" / "runs",
                harness_bundle_path=bundle_path,
                resolved_harness=None,
            )
            self.assertEqual(direct_spec.model.reasoning_effort, "high")

            # 3. Explicit protocol agent.backend=pi_agent with fallback from reasoning_effort -> thinking_level
            proto_explicit = _sample_v2_protocol(backend="pi_agent")
            model_fallback = {
                "model": "gpt-5.4",
                "provider_profile": "passthrough.responses",
                "reasoning_effort": "medium",
            }
            resolved_explicit = resolve_experiment_harness(
                benchmark_cfg=self.benchmark,
                protocol_cfg=proto_explicit,
                model_cfg=model_fallback,
            )
            self.assertEqual(resolved_explicit.agent.backend, "pi_agent")
            self.assertEqual(resolved_explicit.agent.pi_agent.thinking_level, "medium")

            spec_explicit = build_episode_spec(
                root=ws,
                runtime_cfg=self.runtime,
                benchmark_cfg=self.benchmark,
                protocol_cfg=proto_explicit,
                model_cfg=model_fallback,
                unit=self.unit,
                gpu=0,
                port=19602,
                output_runs_dir=Path(tmp) / "out_pi_explicit" / "runs",
                harness_bundle_path=bundle_path,
                resolved_harness=resolved_explicit,
            )
            self.assertEqual(spec_explicit.model.reasoning_effort, "medium")

            # 4. Protocol override agent.pi_agent.thinking_level wins over model.pi_thinking_level
            proto_override = _sample_v2_protocol(backend="pi_agent", pi_agent_opts={"thinking_level": "low"})
            resolved_override = resolve_experiment_harness(
                benchmark_cfg=self.benchmark,
                protocol_cfg=proto_override,
                model_cfg=model_pi,
            )
            self.assertEqual(resolved_override.agent.pi_agent.thinking_level, "low")

    def test_reconcile_supports_pi_agent_responses_json_sse_and_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "pi_run"
            run_dir.mkdir(parents=True)
            write_json_durable(
                run_dir / "experiment.json",
                {
                    "run_id": "pi_run",
                    "scheduler": "dynamic_worklist",
                    "layout_version": 2,
                    "model": {"model": "gpt-5.4", "agent_backend": "pi_agent"},
                    "protocol": {"name": "libero_v2", "agent": {"backend": "pi_agent"}},
                },
            )
            write_json_durable(
                run_dir / "manifest.json",
                {
                    "run_id": "pi_run",
                    "jobs": [{"id": "u0_repeat00", "task": "u0", "repeat": 0, "seed": 0}],
                },
            )
            adir = run_dir / "episodes" / "u0_repeat00" / "attempt_001"
            sdir = adir / "artifacts" / "runs" / "robouse_pi_agent"
            sdir.mkdir(parents=True)

            json_usage = {"input_tokens": 210, "output_tokens": 45, "total_tokens": 255}
            sse_usage = {"input_tokens": 300, "output_tokens": 60, "total_tokens": 360}
            (sdir / "model_metrics.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "event_type": "request_finished",
                                "exchange_id": "exchange_0001",
                                "provider_attempt_id": "exchange_0001:1",
                                "status": "ok",
                                "http_status": 200,
                                "raw_usage": json_usage,
                            }
                        ),
                        json.dumps(
                            {
                                "event_type": "request_finished",
                                "exchange_id": "exchange_0002",
                                "provider_attempt_id": "exchange_0002:1",
                                "status": "ok",
                                "http_status": 200,
                                "raw_usage": sse_usage,
                            }
                        ),
                        json.dumps(
                            {
                                "event_type": "request_finished",
                                "exchange_id": "exchange_0003",
                                "provider_attempt_id": "exchange_0003:1",
                                "status": "error",
                                "http_status": 500,
                                "raw_usage": None,
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            ex1 = sdir / "pi_agent_responses" / "exchange_0001"
            ex1.mkdir(parents=True)
            with gzip.open(ex1 / "attempt_001.response.gz", "wb") as gz:
                gz.write(json.dumps({"id": "resp_1", "status": "completed", "output": [], "usage": json_usage}).encode())

            ex2 = sdir / "pi_agent_responses" / "exchange_0002"
            ex2.mkdir(parents=True)
            sse_bytes = (
                b'event: response.completed\ndata: {"type":"response.completed","response":'
                + json.dumps({"id": "resp_2", "status": "completed", "output": [], "usage": sse_usage}).encode()
                + b"}\n\n"
            )
            with gzip.open(ex2 / "attempt_001.response.gz", "wb") as gz:
                gz.write(sse_bytes)

            ex3 = sdir / "pi_agent_responses" / "exchange_0003"
            ex3.mkdir(parents=True)
            (ex3 / "attempt_001.response.gz").write_bytes(b"NOT_GZIP")

            write_json_durable(adir / "status.json", {"state": "finished", "archived": True})
            write_json_durable(
                adir / "outcome.json",
                {"decision": {"classification": "success", "retry_permission": "deny"}},
            )
            write_json_durable(
                adir / "archive_commit.json",
                {
                    "all_required_committed": True,
                    "outputs": {"raw": {"state": "committed", "artifact_dir": str(adir / "artifacts")}},
                },
            )

            rec = reconcile(run_dir)
            self.assertEqual(len(rec["checks"]), 3)
            by_id = {c["provider_attempt"]: c for c in rec["checks"]}
            self.assertTrue(by_id["exchange_0001:1"]["raw_present"])
            self.assertTrue(by_id["exchange_0001:1"]["match"])
            self.assertTrue(by_id["exchange_0001:1"]["selected"])
            self.assertTrue(by_id["exchange_0002:1"]["raw_present"])
            self.assertTrue(by_id["exchange_0002:1"]["match"])
            self.assertTrue(by_id["exchange_0003:1"]["raw_corrupt"])
            self.assertFalse(by_id["exchange_0003:1"]["match"])

    def test_outcome_detects_pi_agent_responses_as_execution_activity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "attempt_scratch"
            (root / "runs" / "sess_pi" / "pi_agent_responses").mkdir(parents=True)

            obs = collect_raw_attempt_observation(root)
            self.assertTrue(obs.has_execution_activity)

            empty_root = Path(tmp) / "empty_scratch"
            (empty_root / "runs" / "sess_empty").mkdir(parents=True)
            obs_empty = collect_raw_attempt_observation(empty_root)
            self.assertFalse(obs_empty.has_execution_activity)

    def test_compare_preserves_and_displays_pi_agent_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 1. v2 resolved_harness.json run
            run_v2 = base / "run_pi_v2"
            run_v2.mkdir(parents=True)
            write_json_durable(
                run_v2 / "resolved_harness.json",
                {
                    "harness_sha256": "abcdef1234567890",
                    "resolved": {
                        "agent": {"backend": "pi_agent", "interaction_mode": "tool_calling"},
                        "backend_policy": {"sdk_tools_mode": "mcp_only"},
                        "execution": {"tool_return_mode": "background"},
                        "sensors": {"image_size": 320, "depth": False},
                        "mcp_tools": {"crop_zoom": {"enabled": False}},
                        "skills": {"enabled": True, "disclosure_mode": "progressive"},
                        "presentation": {"mode": "compact", "short_snapshot_ids": True},
                        "guardrails": {"oracle_require_native_ended": False},
                    },
                },
            )
            exp_v2 = {
                "run_id": "run_pi_v2",
                "benchmark": {"name": "libero"},
                "model": {"model": "gpt-5.4", "agent_backend": "pi_agent"},
                "protocol": {"name": "libero_v2", "agent": {"backend": "auto"}},
            }
            write_json_durable(run_v2 / "experiment.json", exp_v2)
            write_json_durable(
                run_v2 / "manifest.json",
                {"jobs": [{"id": "task_0", "task": "task_0", "suite": "spatial", "repeat": 0}]},
            )
            res_dir = run_v2 / "episodes" / "task_0" / "runs" / "sess_0"
            res_dir.mkdir(parents=True)
            write_json_durable(
                res_dir / "result.json",
                {"task": "task_0", "accepted": True, "task_success": True, "steps": 12, "elapsed_s": 5.0},
            )

            summary_v2, _ = _extract_harness_summary(run_v2, exp_v2, {})
            self.assertEqual(summary_v2["resolved"]["backend"], "pi_agent")
            self.assertEqual(
                _infer_harness_label(exp_v2, {}, resolved_backend=summary_v2["resolved"]["backend"]),
                "pi_agent/libero_v2",
            )

            ds = load_run_dataset(run_v2)
            self.assertEqual(ds.harness, "pi_agent/libero_v2")
            self.assertEqual(ds.harness_summary["resolved"]["backend"], "pi_agent")

            # 2. Fallback (no resolved_harness.json) with agent.backend=auto + model.agent_backend=pi_agent
            run_fb = base / "run_pi_fb"
            run_fb.mkdir(parents=True)
            exp_fb = {
                "run_id": "run_pi_fb",
                "benchmark": {"name": "libero"},
                "model": {"model": "gpt-5.4", "agent_backend": "pi_agent"},
                "protocol": {"name": "libero_fb", "agent": {"backend": "auto"}},
            }
            summary_fb, _ = _extract_harness_summary(run_fb, exp_fb, {})
            self.assertEqual(summary_fb["resolved"]["backend"], "pi_agent")
            self.assertEqual(_infer_harness_label(exp_fb, {}), "pi_agent/libero_fb")

            # 3. Comparison preserves pi_agent in rendered payload
            cmp_data = build_comparison([ds], ws=base)
            self.assertEqual(cmp_data["runs_meta"][0]["harness"], "pi_agent/libero_v2")
            self.assertEqual(cmp_data["runs_meta"][0]["harness_summary"]["resolved"]["backend"], "pi_agent")


if __name__ == "__main__":
    unittest.main()
