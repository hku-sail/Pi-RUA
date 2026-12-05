"""Unit tests for ResolvedSessionConfig, SessionConfig fixes, and zero-SimpleNamespace hygiene."""

from __future__ import annotations

import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

from pydantic import ValidationError

from pi_rua.core.env import public_config
from pi_rua.core.episode_spec import EpisodeRunSpec, ModelEndpointSpec
from pi_rua.core.integration_contracts import IntegrationSpec, SensorCapabilitiesSpec
from pi_rua.core.resolver import resolve_harness
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.envs.adapters import load_integration
from pi_rua.interfaces.config import (
    AgentConfig,
    ResolvedSessionConfig,
    SessionConfig,
    _resolve_local_calibration_flags,
    apply_frozen_bundle_to_args,
    resolve_episode_spec,
)
from pi_rua.runtime.artifacts.assets import RESOLVED_HARNESS_FILENAME, freeze_assets


def _make_bundle(
    tmp_root: Path,
    *,
    backend: str = "codex",
    extrinsics: bool = True,
    sam3: bool = False,
    working_state: bool = False,
) -> Path:
    ws = tmp_root / "ws"
    (ws / "context" / "prompts").mkdir(parents=True, exist_ok=True)
    (ws / "context" / "prompts" / "core.md").write_text("# Core\n", encoding="utf-8")
    locate_cfg: object = {"enabled": True, "methods": ["segment"], "sam3": True} if sam3 else False
    raw = {
        "schema_version": 2,
        "name": f"test_{backend}",
        "agent": {
            "backend": backend,
            "sdk_tools": {"mode": "mcp_only"},
        },
        "prompts": {
            "core_file": "context/prompts/core.md",
            "system_files": [],
        },
        "skills": {"enabled": False},
        "mcp_tools": {
            "view_env_state": True,
            "capture_scene": True,
            "locate": locate_cfg,
            "move": True,
            "grasp": True,
            "release": True,
            "hold": True,
            "finish": True,
        },
        "sensors": {
            "cameras": ["agentview"],
            "image_size": 256,
            "depth": False,
            "calibration": {"intrinsics": True, "extrinsics": extrinsics},
        },
        "execution": {
            "working_state": working_state,
        },
    }
    model = (
        {"model": "claude-sonnet-4-5", "provider_profile": "passthrough.messages", "claude_effort": "high"}
        if backend == "claude_code"
        else {"model": "deepseek-flash", "provider_profile": "passthrough.responses"}
    )
    resolved = resolve_harness(
        raw,
        benchmark={"cameras": ["agentview"], "image_size": 256},
        model=model,
        tool_registry=default_tool_config_registry(),
    )
    bundle_dir = tmp_root / f"bundle_{backend}_{extrinsics}_{sam3}_{working_state}"
    freeze_assets(resolved, workspace_root=ws, run_dir=bundle_dir)
    return bundle_dir / RESOLVED_HARNESS_FILENAME


class ResolvedSessionConfigTests(unittest.TestCase):
    def test_session_config_requires_harness_spec_at_construction(self) -> None:
        with self.assertRaises(ValidationError):
            SessionConfig(integration="robouse", env_url="http://127.0.0.1:18780")  # type: ignore[call-arg]

    def test_session_config_agent_none_preserves_disabled_agent_and_immutability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle_path = _make_bundle(root, backend="codex")
            sc = SessionConfig(
                integration="robouse",
                harness_spec=bundle_path,
                env_url="http://127.0.0.1:18780",
                agent=None,
                output_dir=root / "out",
            )
            resolved = sc.resolve()
            self.assertIsInstance(resolved, ResolvedSessionConfig)
            self.assertFalse(resolved.agent_enabled)
            self.assertIsNone(resolved.agent_backend)
            self.assertIsNone(resolved.endpoint)
            self.assertIsNone(resolved.agent_runtime)

            # Strictly immutable: direct mutation raises ValidationError.
            with self.assertRaises(ValidationError):
                resolved.integration = "other"  # type: ignore[misc]

            # Pure copy via with_launch leaves original untouched.
            updated = resolved.with_launch(run_id="run_42", instruction="move arm")
            self.assertIsNone(resolved.run_id)
            self.assertEqual(updated.run_id, "run_42")
            self.assertEqual(updated.instruction, "move arm")

            # Legacy apply_frozen_bundle_to_args(..., agent_enabled=False) also preserves agent_backend=None.
            class _LegacyBag:
                agent_backend: str | None = None
                sam3_url: str | None = None
                deploy: str | None = None

            bag = _LegacyBag()
            apply_frozen_bundle_to_args(resolved.bundle.bundle, bundle_path, bag, agent_enabled=False)
            self.assertIsNone(bag.agent_backend)

    def test_resolve_episode_spec_and_session_config_produce_equivalent_config_and_hide_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle_path = _make_bundle(root, backend="codex")
            out_dir = root / "out"

            ep_spec = EpisodeRunSpec(
                harness_bundle_path=str(bundle_path),
                integration="robouse",
                task="libero-goal-7",
                seed=0,
                output_dir=str(out_dir),
                env_url="http://127.0.0.1:18780",
                model=ModelEndpointSpec(
                    model="deepseek-flash",
                    provider_profile="passthrough.responses",
                    provider_url="https://user:topsecret@api.example.com/v1",
                    reasoning_effort="high",
                ),
            )
            from_ep = resolve_episode_spec(ep_spec, api_key="sk-never-leak-123")

            sc = SessionConfig(
                integration="robouse",
                harness_spec=bundle_path,
                env_url="http://127.0.0.1:18780",
                output_dir=out_dir,
                integration_options={"task": "libero-goal-7"},
                agent=AgentConfig(
                    model="deepseek-flash",
                    provider_profile="passthrough.responses",
                    provider_url="https://user:topsecret@api.example.com/v1",
                    reasoning_effort="high",
                    api_key="sk-never-leak-123",
                ),
            )
            from_sc = sc.resolve()

            self.assertEqual(from_ep.integration, from_sc.integration)
            self.assertEqual(from_ep.bundle.sha256, from_sc.bundle.sha256)
            self.assertEqual(from_ep.endpoint, from_sc.endpoint)
            self.assertEqual(from_ep.agent_runtime, from_sc.agent_runtime)
            self.assertEqual(from_ep.task, from_sc.task)
            # R1 #5: EpisodeRunSpec defaults seed=0, while SessionConfig leaves seed=None when unset!
            self.assertEqual(from_ep.seed, 0)
            self.assertIsNone(from_sc.seed)
            self.assertIsNone(getattr(from_sc.integration_options, "seed", None))

            # Secret API key and URL userinfo never leak in to_public_dict() or public_config().
            pub_json = json.dumps(public_config(from_ep))
            self.assertNotIn("sk-never-leak-123", pub_json)
            self.assertNotIn("topsecret", pub_json)
            self.assertEqual(public_config(from_ep), from_ep.to_public_dict())

    def test_sensor_capabilities_spec_governs_extrinsics_without_hardcoded_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle_path = _make_bundle(root, backend="codex", extrinsics=False)
            resolved_cfg = SessionConfig(
                integration="robouse",
                harness_spec=bundle_path,
                env_url="http://127.0.0.1:18780",
                agent=None,
            ).resolve()
            resolved_harness = resolved_cfg.bundle.resolved

            disallowed_spec = IntegrationSpec(
                name="custom_no_ext",
                create_session=lambda _ctx: None,
                sensor_capabilities=SensorCapabilitiesSpec(supports_extrinsics_toggle=False),
            )
            with self.assertRaisesRegex(ValueError, "custom_no_ext"):
                _resolve_local_calibration_flags(
                    resolved_harness,
                    integration_name="custom_no_ext",
                    integration_spec=disallowed_spec,
                )

            allowed_spec = IntegrationSpec(
                name="custom_ext",
                create_session=lambda _ctx: None,
                sensor_capabilities=SensorCapabilitiesSpec(supports_extrinsics_toggle=True),
            )
            self.assertEqual(
                _resolve_local_calibration_flags(
                    resolved_harness,
                    integration_name="custom_ext",
                    integration_spec=allowed_spec,
                ),
                (None, False),
            )

    def test_interfaces_config_has_no_simplenamespace_or_hardcoded_adapter_tuple(self) -> None:
        config_path = Path(__file__).resolve().parents[3] / "src" / "pi_rua" / "interfaces" / "config.py"
        source = config_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(config_path))

        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "SimpleNamespace":
                self.fail(f"SimpleNamespace reference found at config.py:{node.lineno}")
            if isinstance(node, ast.alias) and node.name == "SimpleNamespace":
                self.fail(f"SimpleNamespace import found at config.py:{node.lineno}")
            if isinstance(node, ast.Tuple):
                elts = [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
                if set(elts) == {"robouse", "libero", "robocasa"}:
                    self.fail(f"Hardcoded adapter tuple found at config.py:{node.lineno}")

    def test_sam3_flags_run_id_seed_working_state_fail_closed_extrinsics_bridge_and_with_launch(self) -> None:
        # R1 #2: ResolvedSessionConfig.model_json_schema() succeeds cleanly.
        self.assertEqual(ResolvedSessionConfig.model_json_schema().get("type"), "object")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle_no_sam3 = _make_bundle(root, backend="codex", sam3=False, working_state=True)
            bundle_sam3 = _make_bundle(root, backend="codex", sam3=True)
            bundle_no_ext = _make_bundle(root, backend="codex", extrinsics=False)

            # R1 #3: PI_RUA_SAM3_URL in env must NOT fail when bundle disables sam3.
            with patch.dict(os.environ, {"PI_RUA_SAM3_URL": "http://127.0.0.1:9999"}):
                cfg_disabled = SessionConfig(
                    integration="robouse",
                    harness_spec=bundle_no_sam3,
                    env_url="http://127.0.0.1:18780",
                    agent=AgentConfig(
                        model="deepseek-flash",
                        provider_profile="passthrough.responses",
                        provider_url="http://127.0.0.1:8000/v1",
                    ),
                ).resolve()
                self.assertIsNone(cfg_disabled.sam3_url)
                self.assertTrue(cfg_disabled.no_sam3)
                # R1 #11: working_state is propagated to ResolvedAgentRuntime!
                assert cfg_disabled.agent_runtime is not None
                self.assertTrue(cfg_disabled.agent_runtime.working_state)

                # Explicit sam3_url still raises ValueError when bundle disables sam3.
                with self.assertRaisesRegex(ValueError, "sam3_url"):
                    SessionConfig(
                        integration="robouse",
                        harness_spec=bundle_no_sam3,
                        env_url="http://127.0.0.1:18780",
                        sam3_url="http://127.0.0.1:9999",
                    ).resolve()

                # When bundle enables sam3, PI_RUA_SAM3_URL is inherited and no_sam3=True is rejected!
                cfg_enabled = SessionConfig(
                    integration="robouse",
                    harness_spec=bundle_sam3,
                    env_url="http://127.0.0.1:18780",
                ).resolve()
                self.assertEqual(cfg_enabled.sam3_url, "http://127.0.0.1:9999")
                self.assertFalse(cfg_enabled.no_sam3)

                with self.assertRaisesRegex(ValueError, "no_sam3"):
                    SessionConfig(
                        integration="robouse",
                        harness_spec=bundle_sam3,
                        env_url="http://127.0.0.1:18780",
                        no_sam3=True,
                    ).resolve()

            # R1 #4 & R1 #5: integration_options run_id & seed are propagated; explicit EpisodeRunSpec seed wins;
            # unset SessionConfig seed stays None even on integrations whose config_model has a seed field.
            cfg_unset_seed = SessionConfig(
                integration="libero",
                harness_spec=bundle_no_sam3,
                env_url="http://127.0.0.1:18780",
            ).resolve()
            self.assertIsNone(cfg_unset_seed.seed)
            self.assertIsNone(getattr(cfg_unset_seed.integration_options, "seed", None))

            cfg_identity = SessionConfig(
                integration="libero",
                harness_spec=bundle_no_sam3,
                env_url="http://127.0.0.1:18780",
                integration_options={"run_id": "ep-expected-99", "task": "pick", "seed": 7},
            ).resolve()
            self.assertEqual(cfg_identity.run_id, "ep-expected-99")
            self.assertEqual(cfg_identity.seed, 7)
            self.assertEqual(cfg_identity.task, "pick")

            ep_explicit_seed = EpisodeRunSpec(
                harness_bundle_path=str(bundle_no_sam3),
                integration="libero",
                task="pick",
                seed=42,
                output_dir=str(root / "out"),
                env_url="http://127.0.0.1:18780",
                integration_options={"seed": 99},
                model=ModelEndpointSpec(
                    model="deepseek-flash",
                    provider_profile="passthrough.responses",
                    provider_url="http://127.0.0.1:8000/v1",
                ),
            )
            self.assertEqual(resolve_episode_spec(ep_explicit_seed).seed, 42)

            # R1 #6: Fail-closed extrinsics toggle; libero/robocasa/robouse opt in, libero_plus/pro/None reject.
            resolved_no_ext = SessionConfig(
                integration="robouse",
                harness_spec=bundle_no_ext,
                env_url="http://127.0.0.1:18780",
            ).resolve().bundle.resolved

            for bad_spec in (
                None,
                IntegrationSpec(name="default_none", create_session=lambda _ctx: None),
                load_integration("libero_plus").get_integration_spec(),
                load_integration("libero_pro").get_integration_spec(),
            ):
                with self.assertRaises(ValueError):
                    _resolve_local_calibration_flags(
                        resolved_no_ext,
                        integration_name=getattr(bad_spec, "name", "unknown"),
                        integration_spec=bad_spec,
                    )

            for supported_name in ("libero", "robocasa", "robouse"):
                int_spec = load_integration(supported_name).get_integration_spec()
                self.assertTrue(int_spec.sensor_capabilities.supports_extrinsics_toggle)
                self.assertEqual(
                    _resolve_local_calibration_flags(
                        resolved_no_ext,
                        integration_name=supported_name,
                        integration_spec=int_spec,
                    ),
                    (None, False),
                )

            # R1 #9 & R1 #24: _MutableRuntimeBridge reflects writes in to_public_dict() & apply_back(),
            # including camera_depth_enabled; with_launch() deeply freezes maps & validates updates.
            base_with_deadline = cfg_identity.with_launch(episode_deadline_monotonic=12345.0)
            bridge = base_with_deadline.to_mutable_bridge()
            bridge._episode_identity = {"episode_id": "ep_1", "tags": ["a", "b"]}
            bridge._deployment = {"host": "127.0.0.1"}
            bridge.camera_depth_enabled = {"front": True}
            bridge.instruction = "updated instruction"

            bridge_pub = bridge.to_public_dict()
            self.assertEqual(bridge_pub["instruction"], "updated instruction")
            self.assertEqual(bridge_pub["launch"]["episode_identity"], {"episode_id": "ep_1", "tags": ["a", "b"]})
            self.assertEqual(bridge_pub["launch"]["camera_depth_enabled"], {"front": True})

            applied = bridge.apply_back()
            self.assertEqual(applied.instruction, "updated instruction")
            self.assertEqual(applied.camera_depth_enabled, {"front": True})
            self.assertEqual(applied.launch.episode_deadline_monotonic, 12345.0)
            self.assertIsInstance(applied.launch.episode_identity, MappingProxyType)
            self.assertIsInstance(applied.launch.camera_depth_enabled, MappingProxyType)
            assert applied.launch.episode_identity is not None
            self.assertIsInstance(applied.launch.episode_identity["tags"], tuple)
            with self.assertRaises(TypeError):
                applied.launch.episode_identity["episode_id"] = "mutated"  # type: ignore[index]

            with self.assertRaises(ValidationError):
                applied.with_launch(unknown_launch_field=123)


if __name__ == "__main__":
    unittest.main()
