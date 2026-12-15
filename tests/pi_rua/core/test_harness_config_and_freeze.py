"""Contract tests for Harness v2 spec, resolver, asset freezing, and CLI/child handoff (M1a-1)."""

from __future__ import annotations

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

from pi_rua.core.resolver import (
    merge_harness_dicts,
    resolve_harness,
    validate_environment,
    validate_resolved_invariants,
)
from pi_rua.core.spec import (
    EffectiveCapabilities,
    EffectiveHarness,
    EpisodeRunSpec,
    LocalDeploySpec,
    ModelEndpointSpec,
    SensorsPolicy,
)
from pi_rua.interfaces.config import (
    apply_frozen_bundle_to_args,
    public_config,
    resolve_episode_spec,
    restore_verified_bundle,
)
from pi_rua.runtime.artifacts.assets import (
    RESOLVED_HARNESS_FILENAME,
    _copy_checked,
    freeze_assets,
    load_and_verify_bundle,
)


def _make_base_protocol(**overrides) -> dict:
    base = {
        "schema_version": 2,
        "name": "direct_rgb_compact_v2",
        "description": "compact rgb protocol",
        "agent": {
            "backend": "auto",
            "interaction_mode": "tool_calling",
            "sdk_tools": {
                "mode": "mcp_only",
                "allow_capabilities": [],
                "allow_builtins": [],
            },
            "image_format": "lossless_webp",
            "codex": {"base_prompt": "robot", "mcp_parallel_dispatch": False},
            "claude_code": {"effort": "inherit", "max_budget_usd": None},
        },
        "prompts": {
            "system_files": ["prompts/robot_operational_core.md"],
            "hint": None,
        },
        "skills": {
            "enabled": True,
            "writing": False,
            "root": "skills",
            "disclosure_mode": "mcp_unified",
            "auto_filter_by_capabilities": True,
            "select": ["rgb-grounding", "grasp-geometry"],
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
        "presentation": {
            "mode": "compact",
            "calibration_delta": "off",
            "short_snapshot_ids": True,
        },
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
        "telemetry": {
            "level": "standard",
            "save_exchanges": True,
            "strict_startup_audit": True,
        },
    }
    return merge_harness_dicts(base, overrides) if overrides else base


def _seed_workspace(root: Path) -> None:
    (root / "prompts").mkdir(parents=True, exist_ok=True)
    (root / "prompts" / "robot_operational_core.md").write_text("# Core\nVerify grasp before lift.\n")

    rgb = root / "skills" / "rgb-grounding"
    rgb.mkdir(parents=True, exist_ok=True)
    (rgb / "SKILL.md").write_text(
        "---\nname: rgb-grounding\ndescription: Triangulate RGB points.\n"
        "metadata:\n  requires: [calibrated_pose]\n---\nUse two views.\n"
    )

    grasp = root / "skills" / "grasp-geometry"
    (grasp / "references").mkdir(parents=True, exist_ok=True)
    (grasp / "SKILL.md").write_text(
        "---\nname: grasp-geometry\ndescription: Grasp geometry guide.\n---\nSee references/shape.md\n"
    )
    (grasp / "references" / "shape.md").write_text("# Shape\nAlign jaws.\n")


class HarnessSpecAndResolverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.benchmark = {"name": "libero", "cameras": ["agentview", "robot0_eye_in_hand"]}
        self.codex_model = {"model": "deepseek-flash", "provider_profile": "passthrough.responses", "reasoning_effort": "high"}
        self.claude_model = {
            "model": "claude-sonnet-4-5",
            "agent_backend": "claude_code",
            "provider_profile": "passthrough.messages",
            "claude_effort": "high",
        }

    def test_epipolar_methods_require_triangulation_in_frozen_bundles(self) -> None:
        resolved = resolve_harness(_make_base_protocol(), benchmark=self.benchmark, model=self.codex_model)
        locate = resolved.mcp_tools.locate
        self.assertNotIn("epipolar", locate.methods)
        for overrides in ({"methods": ("epipolar",)},
                          {"enabled": False, "methods": (), "epipolar_guidance": True}):
            with self.subTest(overrides=overrides):
                tools = resolved.mcp_tools.model_copy(update={"locate": locate.model_copy(update=overrides)})
                with self.assertRaisesRegex(ValueError, "triangulate"):
                    validate_resolved_invariants(resolved.model_copy(update={"mcp_tools": tools}))

    def test_nested_unknown_keys_and_bool_int_coercion_rejected(self) -> None:
        for bad_override in (
            {"agent": {"codex": {"unknown_flag": True}}},
            {"mcp_tools": {"locate": {"bogus": 1}}},
            {"sensors": {"calibration": {"extra_cal": True}}},
            {"presentation": {"legacy_flag": True}},
            {"execution": {"context_options": {"nope": 1}}},
            {"guardrails": {"typo": True}},
            {"telemetry": {"bad_key": 1}},
        ):
            with self.subTest(override=bad_override):
                with self.assertRaises(ValidationError):
                    resolve_harness(
                        _make_base_protocol(**bad_override),
                        benchmark=self.benchmark,
                        model=self.codex_model,
                    )

        # H4: booleans must never coerce to ints
        with self.assertRaises(ValidationError):
            SensorsPolicy(image_size=True)
        with self.assertRaises(ValidationError):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.codex_model,
                harness_overrides={"execution": {"max_turns": True}},
            )
        with self.assertRaises(ValidationError):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.codex_model,
                harness_overrides={"mcp_tools": {"move": {"max_steps_per_call": True}}},
            )

    def test_four_layer_precedence_and_merge_semantics(self) -> None:
        # schema default (max_turns=0) < protocol (10) < harness_overrides (20) < explicit_cli (30)
        proto = _make_base_protocol(
            mcp_tools={"locate": False, "move": False},
            execution={"max_turns": 10},
        )
        r = resolve_harness(
            proto,
            benchmark=self.benchmark,
            model=self.codex_model,
            harness_overrides={
                "mcp_tools": {"locate": {"enabled": True, "sam3": True}},
                "skills": {"select": ["rgb-grounding"]},
                "prompts": {"hint": None},
                "execution": {"max_turns": 20},
            },
            explicit_cli_overrides={"execution": {"max_turns": 30}},
        )
        self.assertEqual(r.execution.max_turns, 30)
        self.assertTrue(r.mcp_tools.locate.enabled)
        self.assertTrue(r.mcp_tools.locate.sam3)
        # M1: locate.methods resolved concretely (no "auto" remains in ResolvedHarness)
        self.assertEqual(r.mcp_tools.locate.methods, ("segment", "triangulate"))
        self.assertEqual(r.skills.select, ("rgb-grounding",))
        self.assertIsNone(r.prompts.hint)

        # Explicit null on non-nullable bool field fails validation
        with self.assertRaises(ValidationError):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.codex_model,
                harness_overrides={"sensors": {"depth": None}},
            )

        # M3: exact duplicate in skills.select fails validation
        with self.assertRaises(ValidationError):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.codex_model,
                harness_overrides={"skills": {"select": ["rgb-grounding", "rgb-grounding"]}},
            )

    def test_auto_and_inherit_resolution_and_missing_contracts(self) -> None:
        # Codex inferred by default
        r_codex = resolve_harness(_make_base_protocol(), benchmark=self.benchmark, model=self.codex_model)
        self.assertEqual(r_codex.agent.backend, "codex")
        self.assertEqual(r_codex.sensors.cameras, ("agentview", "robot0_eye_in_hand"))
        self.assertEqual(r_codex.mcp_tools.locate.methods, ("triangulate",))

        # Claude inferred from provider_profile *.messages even without agent_backend
        r_claude = resolve_harness(
            _make_base_protocol(),
            benchmark=self.benchmark,
            model={"model": "claude-sonnet", "provider_profile": "passthrough.messages", "reasoning_effort": "xhigh"},
        )
        self.assertEqual(r_claude.agent.backend, "claude_code")
        self.assertEqual(r_claude.agent.claude_code.effort, "max")
        self.assertEqual(r_claude.backend_policy.resolved_claude_effort, "max")

        # Missing benchmark cameras fails fast
        with self.assertRaises(ValueError):
            resolve_harness(_make_base_protocol(), benchmark={"name": "libero"}, model=self.codex_model)

        # M1: sensors.image_size='inherit' fails fast if benchmark omits image_size
        with self.assertRaises(ValueError):
            resolve_harness(
                _make_base_protocol(sensors={"image_size": "inherit"}),
                benchmark=self.benchmark,
                model=self.codex_model,
            )

    def test_post_resolution_backend_and_cross_field_invariants(self) -> None:
        # Unsupported backend rejected (even via auto)
        with self.assertRaises(ValueError):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model={"model": "x", "agent_backend": "pi"},
            )

        # Codex cannot fake read-only file_read without shell
        with self.assertRaises(ValueError):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.codex_model,
                harness_overrides={
                    "agent": {"sdk_tools": {"mode": "allowlist", "allow_capabilities": ["file_read"]}}
                },
            )

        # Codex allowlist + shell clears lockdown_native_sandbox; removed code_as_policy is rejected
        r_codex_cap = resolve_harness(
            _make_base_protocol(),
            benchmark=self.benchmark,
            model=self.codex_model,
            harness_overrides={
                "agent": {
                    "sdk_tools": {"mode": "allowlist", "allow_capabilities": ["shell", "image_view"]},
                }
            },
        )
        self.assertTrue(r_codex_cap.backend_policy.can_execute_shell)
        self.assertFalse(r_codex_cap.backend_policy.lockdown_native_sandbox)
        with self.assertRaises(ValidationError):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.codex_model,
                harness_overrides={"agent": {"interaction_mode": "code_as_policy"}},
            )

        # ExecutionPolicy.working_state: omitted when False (zero fingerprint drift), serialized when True
        self.assertNotIn("working_state", r_codex_cap.execution.model_dump(mode="json"))
        r_ws = resolve_harness(
            _make_base_protocol(),
            benchmark=self.benchmark,
            model=self.codex_model,
            harness_overrides={"execution": {"working_state": True}},
        )
        self.assertTrue(r_ws.execution.working_state)
        self.assertIs(r_ws.execution.model_dump(mode="json")["working_state"], True)

        # SkillsPolicy.event_routing: omitted when False, requires enabled + mcp_unified when True
        self.assertNotIn("event_routing", r_codex_cap.skills.model_dump(mode="json"))
        r_routed = resolve_harness(
            _make_base_protocol(),
            benchmark=self.benchmark,
            model=self.codex_model,
            harness_overrides={"skills": {"event_routing": True}},
        )
        self.assertTrue(r_routed.skills.event_routing)
        self.assertIs(r_routed.skills.model_dump(mode="json")["event_routing"], True)
        with self.assertRaisesRegex(ValueError, "skills.enabled"):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.codex_model,
                harness_overrides={"skills": {"enabled": False, "event_routing": True}},
            )
        with self.assertRaisesRegex(ValueError, "mcp_unified"):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.claude_model,
                harness_overrides={
                    "skills": {"disclosure_mode": "native_sdk", "event_routing": True},
                    "agent": {"sdk_tools": {"mode": "allowlist", "allow_capabilities": ["file_read"], "allow_builtins": ["Skill"]}},
                },
            )

        # Claude native_sdk requires BOTH Skill and Read (file_read alone lacks Skill)
        with self.assertRaises(ValueError):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.claude_model,
                harness_overrides={
                    "skills": {"disclosure_mode": "native_sdk"},
                    "agent": {"sdk_tools": {"mode": "allowlist", "allow_capabilities": ["file_read"]}},
                },
            )
        # Valid Claude native_sdk with file_read + allow_builtins=["Skill"]
        r_claude_native = resolve_harness(
            _make_base_protocol(),
            benchmark=self.benchmark,
            model=self.claude_model,
            harness_overrides={
                "skills": {"disclosure_mode": "native_sdk"},
                "agent": {
                    "sdk_tools": {
                        "mode": "allowlist",
                        "allow_capabilities": ["file_read"],
                        "allow_builtins": ["Skill"],
                    }
                },
            },
        )
        self.assertTrue(r_claude_native.backend_policy.can_read_native_skills)

        # M4: cross-backend allow_builtins rejected, non-empty lists on unrestricted rejected
        with self.assertRaises(ValueError):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.claude_model,
                harness_overrides={
                    "agent": {"sdk_tools": {"mode": "allowlist", "allow_builtins": ["exec_command"]}}
                },
            )
        with self.assertRaises(ValueError):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.codex_model,
                harness_overrides={
                    "agent": {"sdk_tools": {"mode": "unrestricted", "allow_capabilities": ["shell"]}}
                },
            )

        # M5: calibration_delta != off rejected in M1a even under identity
        with self.assertRaises(ValueError):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.codex_model,
                harness_overrides={"presentation": {"calibration_delta": "unchanged_marker"}},
            )

        # M2: intrinsics=False, extrinsics=True rejected
        with self.assertRaises(ValueError):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.codex_model,
                harness_overrides={"sensors": {"calibration": {"intrinsics": False, "extrinsics": True}}},
            )

        # Locate method feasibility checks
        for bad_locate in (
            {"mcp_tools": {"locate": {"enabled": True, "methods": []}}},
            {"mcp_tools": {"locate": {"enabled": True, "methods": ["segment"], "sam3": False}}},
            {"mcp_tools": {"locate": {"enabled": True, "methods": ["pixels"]}}},
            {
                "sensors": {"calibration": {"intrinsics": False, "extrinsics": False}},
                "mcp_tools": {"locate": {"enabled": True, "methods": ["triangulate"]}},
            },
            {
                "sensors": {"calibration": {"intrinsics": False, "extrinsics": False}},
                "mcp_tools": {"locate": {"enabled": True, "methods": ["project"]}},
            },
        ):
            with self.subTest(bad_locate=bad_locate):
                with self.assertRaises(ValueError):
                    resolve_harness(
                        _make_base_protocol(),
                        benchmark=self.benchmark,
                        model=self.codex_model,
                        harness_overrides=bad_locate,
                    )

        # Claude + sliding_window rejected; raw + short_snapshot_ids rejected
        with self.assertRaises(ValueError):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.claude_model,
                harness_overrides={
                    "execution": {
                        "context_policy": "sliding_window",
                        "context_options": {"max_input_tokens": 64000, "target_input_tokens": 32000},
                    }
                },
            )
        with self.assertRaises(ValueError):
            resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.codex_model,
                harness_overrides={"presentation": {"mode": "raw", "short_snapshot_ids": True}},
            )

    def test_deep_immutability_of_runtime_models(self) -> None:
        caps = EffectiveCapabilities(
            cameras=("agentview",),
            camera_image_sizes_hw={"agentview": (320, 320)},
            has_calibration=True,
        )
        with self.assertRaises(TypeError):
            caps.camera_image_sizes_hw["agentview"] = (999, 999)  # type: ignore[index]

        eff = EffectiveHarness(
            resolved_harness_sha256="a" * 64,
            effective_tools_sha256="b" * 64,
            effective_prompt_sha256="c" * 64,
            capabilities=caps,
            filtered_out_skills={"handover": "requires bimanual"},
            provenance={"nested": {"k": "v"}},
        )
        with self.assertRaises(TypeError):
            eff.filtered_out_skills["x"] = "y"  # type: ignore[index]
        with self.assertRaises(TypeError):
            eff.provenance["nested"]["k"] = "mutated"  # type: ignore[index]

    def test_validate_environment_strict_size_and_capabilities(self) -> None:
        resolved = resolve_harness(_make_base_protocol(), benchmark=self.benchmark, model=self.codex_model)
        good_caps = EffectiveCapabilities(
            cameras=("agentview", "robot0_eye_in_hand"),
            camera_image_sizes_hw={"agentview": (320, 320), "robot0_eye_in_hand": (320, 320)},
            calibrated_cameras=("agentview", "robot0_eye_in_hand"),
            arm_count=1,
            has_depth=False,
            has_calibration=True,
            has_sam3=False,
        )
        validate_environment(resolved, good_caps)

        for bad_caps in (
            EffectiveCapabilities(
                cameras=("agentview", "robot0_eye_in_hand"),
                camera_image_sizes_hw={"agentview": (256, 256), "robot0_eye_in_hand": (320, 320)},
                has_calibration=True,
            ),
            EffectiveCapabilities(
                cameras=("agentview", "robot0_eye_in_hand"),
                camera_image_sizes_hw={"agentview": (320, 320)},
                has_calibration=True,
            ),
            EffectiveCapabilities(
                cameras=("agentview",),
                camera_image_sizes_hw={"agentview": (320, 320)},
                has_calibration=True,
            ),
        ):
            with self.assertRaises(ValueError):
                validate_environment(resolved, bad_caps)


class FrozenBundleAndParentChildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.benchmark = {"name": "libero", "cameras": ["agentview", "robot0_eye_in_hand"]}
        self.codex_model = {"model": "deepseek-flash", "provider_profile": "passthrough.responses", "reasoning_effort": "high"}
        self.claude_model = {
            "model": "claude-sonnet-4-5",
            "agent_backend": "claude_code",
            "provider_profile": "passthrough.messages",
            "claude_effort": "high",
        }

    def test_freeze_immutability_relocation_drift_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws1 = root / "mount_a" / "robot_gpt"
            ws2 = root / "mount_b" / "copied_workspace"
            _seed_workspace(ws1)
            _seed_workspace(ws2)

            resolved = resolve_harness(_make_base_protocol(), benchmark=self.benchmark, model=self.codex_model)
            run1 = root / "run1"
            run2 = root / "run2"

            b1 = freeze_assets(resolved, workspace_root=ws1, run_dir=run1)
            b2 = freeze_assets(resolved, workspace_root=ws2, run_dir=run2)

            # Moving workspace with identical content yields IDENTICAL semantic harness_sha256
            self.assertEqual(b1.harness_sha256, b2.harness_sha256)

            # skills.select="all" produces same deterministic hash across relocated workspaces
            r_all = resolve_harness(
                _make_base_protocol(skills={"select": "all"}),
                benchmark=self.benchmark,
                model=self.codex_model,
            )
            b_all1 = freeze_assets(r_all, workspace_root=ws1, run_dir=root / "all1")
            b_all2 = freeze_assets(r_all, workspace_root=ws2, run_dir=root / "all2")
            self.assertEqual(b_all1.harness_sha256, b_all2.harness_sha256)

            # Mutating source file after freeze does NOT alter already-frozen bundle
            (ws1 / "skills" / "rgb-grounding" / "SKILL.md").write_text("---\nname: rgb-grounding\ndescription: edited\n---\nChanged!\n")
            self.assertEqual(load_and_verify_bundle(run1 / RESOLVED_HARNESS_FILENAME).harness_sha256, b1.harness_sha256)

            # Re-freezing after source edit DOES change harness_sha256
            b1_edited = freeze_assets(resolved, workspace_root=ws1, run_dir=root / "run1_edited")
            self.assertNotEqual(b1_edited.harness_sha256, b1.harness_sha256)

            # Deleting a frozen asset file fails reload
            frozen_skill = run1 / "frozen_assets" / "skills" / "rgb-grounding" / "SKILL.md"
            frozen_skill.unlink()
            with self.assertRaises(ValueError):
                load_and_verify_bundle(run1 / RESOLVED_HARNESS_FILENAME)

            # Corrupting bundle_format_version fails reload
            bad_json_path = run2 / RESOLVED_HARNESS_FILENAME
            raw = json.loads(bad_json_path.read_text())
            raw["bundle_format_version"] = 999
            bad_json_path.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                load_and_verify_bundle(bad_json_path)

    def test_prompts_and_skills_migration_to_context_preserves_harness_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_old = root / "ws_old"
            ws_new = root / "ws_new"
            _seed_workspace(ws_old)

            # Mirror identical assets under context/{prompts,skills}/
            (ws_new / "context" / "prompts").mkdir(parents=True)
            (ws_new / "context" / "skills").mkdir(parents=True)
            for p in (ws_old / "prompts").rglob("*"):
                if p.is_file():
                    dst = ws_new / "context" / p.relative_to(ws_old)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(p.read_bytes())
            for p in (ws_old / "skills").rglob("*"):
                if p.is_file():
                    dst = ws_new / "context" / p.relative_to(ws_old)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(p.read_bytes())

            r_old = resolve_harness(
                _make_base_protocol(
                    prompts={"system_files": ["prompts/robot_operational_core.md"]},
                    skills={"root": "skills", "select": "all"},
                ),
                benchmark=self.benchmark,
                model=self.codex_model,
            )
            r_new = resolve_harness(
                _make_base_protocol(
                    prompts={"system_files": ["context/prompts/robot_operational_core.md"]},
                    skills={"root": "context/skills", "select": "all"},
                ),
                benchmark=self.benchmark,
                model=self.codex_model,
            )
            b_old = freeze_assets(r_old, workspace_root=ws_old, run_dir=root / "run_old")
            b_new = freeze_assets(r_new, workspace_root=ws_new, run_dir=root / "run_new")
            self.assertEqual(b_old.harness_sha256, b_new.harness_sha256)

    def test_working_state_freeze_hash_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            _seed_workspace(ws)

            r_omitted = resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.codex_model,
            )
            r_false = resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.codex_model,
                harness_overrides={"execution": {"working_state": False}},
            )
            r_true = resolve_harness(
                _make_base_protocol(),
                benchmark=self.benchmark,
                model=self.codex_model,
                harness_overrides={"execution": {"working_state": True}},
            )

            b_omitted = freeze_assets(r_omitted, workspace_root=ws, run_dir=root / "run_omitted")
            b_false = freeze_assets(r_false, workspace_root=ws, run_dir=root / "run_false")
            b_true = freeze_assets(r_true, workspace_root=ws, run_dir=root / "run_true")

            self.assertEqual(b_omitted.harness_sha256, b_false.harness_sha256)
            self.assertNotEqual(b_true.harness_sha256, b_omitted.harness_sha256)

            reloaded_true = load_and_verify_bundle(root / "run_true" / RESOLVED_HARNESS_FILENAME)
            self.assertEqual(reloaded_true.harness_sha256, b_true.harness_sha256)
            self.assertTrue(reloaded_true.resolved.execution.working_state)

    def test_concurrent_source_drift_detected_during_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.md"
            dst = Path(tmp) / "dst.md"
            src.write_text("v1")
            orig_read = Path.read_bytes
            calls = {"n": 0}

            def drifting_read(self_path: Path) -> bytes:
                data = orig_read(self_path)
                if self_path == src:
                    calls["n"] += 1
                    if calls["n"] == 1:
                        src.write_text("v2_drifted_concurrently")
                return data

            with mock.patch.object(Path, "read_bytes", drifting_read):
                with self.assertRaises(RuntimeError):
                    _copy_checked(src, dst)

    def test_symlink_escapes_and_bare_name_containment_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            _seed_workspace(ws)
            outside = root / "outside_skill"
            outside.mkdir()
            (outside / "SKILL.md").write_text("---\nname: evil\ndescription: escape\n---\n")

            # H3a: symlinked skill dir under skills/ rejected in select="all"
            (ws / "skills" / "evil").symlink_to(outside)
            r_all = resolve_harness(
                _make_base_protocol(skills={"select": "all"}),
                benchmark=self.benchmark,
                model=self.codex_model,
            )
            with self.assertRaises(ValueError):
                freeze_assets(r_all, workspace_root=ws, run_dir=root / "run_all_bad")

            # H3b: symlinked skill dir rejected in explicit bare select
            r_explicit = resolve_harness(
                _make_base_protocol(skills={"select": ["evil"]}),
                benchmark=self.benchmark,
                model=self.codex_model,
            )
            with self.assertRaises(ValueError):
                freeze_assets(r_explicit, workspace_root=ws, run_dir=root / "run_exp_bad")

            # H3c: bare skill name missing from skills.root does NOT fall back to workspace_root
            stray = ws / "stray-skill"
            stray.mkdir()
            (stray / "SKILL.md").write_text("---\nname: stray-skill\ndescription: stray\n---\n")
            r_stray = resolve_harness(
                _make_base_protocol(skills={"select": ["stray-skill"]}),
                benchmark=self.benchmark,
                model=self.codex_model,
            )
            with self.assertRaises(FileNotFoundError):
                freeze_assets(r_stray, workspace_root=ws, run_dir=root / "run_stray")

    def test_frozen_bundle_restore_and_tamper_rejection(self) -> None:
        """Frozen bundles survive JSON round-trip and reject tampered payloads or missing paths."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            _seed_workspace(ws)
            resolved = resolve_harness(_make_base_protocol(), benchmark=self.benchmark, model=self.claude_model)
            orig_dir = root / "orig"
            orig_bundle = freeze_assets(resolved, workspace_root=ws, run_dir=orig_dir)
            orig_path = orig_dir / RESOLVED_HARNESS_FILENAME

            args = Namespace(output_dir=str(root / "out"), deploy="local", integration="robouse")
            apply_frozen_bundle_to_args(orig_bundle, orig_path, args)
            self.assertEqual(args.agent_backend, "claude_code")
            self.assertEqual(args.claude_effort, "high")

            # Parent -> JSON -> Child verification + tampered dict rejection
            child_args = Namespace(**json.loads(json.dumps(vars(args), default=str)))
            restored = restore_verified_bundle(child_args)
            self.assertEqual(restored.harness_sha256, orig_bundle.harness_sha256)

            # Tampered _harness_bundle_dict with matching harness_sha256 must fail!
            tampered_args = Namespace(**json.loads(json.dumps(vars(args), default=str)))
            tampered_args._harness_bundle_dict["resolved"]["execution"]["max_turns"] = 999
            with self.assertRaises(ValueError):
                restore_verified_bundle(tampered_args)

            # Missing _harness_bundle_path must fail!
            child_args2 = Namespace(harness_spec=str(orig_path), _harness_bundle_path=None)
            with self.assertRaises(ValueError):
                restore_verified_bundle(child_args2)

    def test_episode_run_spec_validation_secret_isolation_and_subprocess_runner(self) -> None:
        """EpisodeRunSpec enforces strict schema, secret isolation, and zero-artifact validate-config."""
        import os
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            _seed_workspace(ws)
            resolved = resolve_harness(_make_base_protocol(), benchmark=self.benchmark, model=self.claude_model)
            bundle_dir = root / "claude_bundle"
            freeze_assets(resolved, workspace_root=ws, run_dir=bundle_dir)
            bundle_path = bundle_dir / RESOLVED_HARNESS_FILENAME

            out_dir = root / "cli_out"
            spec = EpisodeRunSpec(
                harness_bundle_path=str(bundle_path),
                integration="robouse",
                task="libero-goal-7",
                output_dir=str(out_dir),
                env_url="http://127.0.0.1:18780",
                model=ModelEndpointSpec(
                    model="claude-sonnet-4-5",
                    provider_profile="passthrough.messages",
                    provider_url="http://127.0.0.1:9999",
                ),
            )
            resolved_args = resolve_episode_spec(spec, api_key="sk-secret-never-persist")
            self.assertEqual(resolved_args.agent_backend, "claude_code")
            self.assertEqual(resolved_args.claude_effort, "high")
            self.assertEqual(resolved_args._api_key, "sk-secret-never-persist")
            self.assertNotIn("sk-secret-never-persist", json.dumps(public_config(resolved_args)))
            self.assertFalse(out_dir.exists())

            # EpisodeRunSpec forbids setting both env_url and deploy
            with self.assertRaises(ValidationError):
                EpisodeRunSpec(
                    harness_bundle_path=str(bundle_path),
                    integration="robouse",
                    task="libero-goal-7",
                    output_dir=str(out_dir),
                    env_url="http://127.0.0.1:18780",
                    deploy=LocalDeploySpec(runtime_python=sys.executable),
                    model=ModelEndpointSpec(model="claude-sonnet-4-5"),
                )

            # ModelEndpointSpec forbids api_key field, and LocalDeploySpec forbids secret keys in runtime_env
            with self.assertRaises(ValidationError):
                ModelEndpointSpec(model="claude-sonnet-4-5", api_key="sk-bad")  # type: ignore[call-arg]
            with self.assertRaises(ValidationError):
                LocalDeploySpec(runtime_env={"OPENAI_API_KEY": "sk-bad"})

            # Subprocess smoke: --episode-spec <file> and '-' keep PI_RUA_API_KEY out of files/argv/stdout
            spec_file = root / "episode_spec.json"
            spec_file.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
            self.assertNotIn("sk-secret-never-persist", spec_file.read_text(encoding="utf-8"))
            env = {**os.environ, "PI_RUA_API_KEY": "sk-secret-never-persist"}
            val_proc = subprocess.run(
                [sys.executable, "-m", "pi_rua.run", "--episode-spec", str(spec_file), "--validate-config"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(val_proc.returncode, 0, val_proc.stderr)
            self.assertIn("Configuration valid", val_proc.stdout)
            self.assertNotIn("sk-secret-never-persist", val_proc.stdout)
            self.assertNotIn("sk-secret-never-persist", val_proc.stderr)

            print_proc = subprocess.run(
                [sys.executable, "-m", "pi_rua.run", "--episode-spec", "-", "--print-config"],
                input=spec.model_dump_json(),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(print_proc.returncode, 0, print_proc.stderr)
            printed = json.loads(print_proc.stdout)
            self.assertEqual(printed["agent_backend"], "claude_code")
            self.assertEqual(printed["claude_effort"], "high")
            self.assertNotIn("sk-secret-never-persist", print_proc.stdout)

            # SessionConfig.resolve() with Claude bundle preserves claude_code & frozen effort
            from pi_rua.interfaces.config import AgentConfig, SessionConfig

            sc = SessionConfig(
                integration="robouse",
                harness_spec=bundle_path,
                env_url="http://127.0.0.1:18780",
                output_dir=out_dir,
                agent=AgentConfig(
                    model="claude-sonnet-4-5",
                    provider_url="http://127.0.0.1:9999",
                ),
            )
            resolved_sc = sc.resolve()
            self.assertEqual(resolved_sc.agent_backend, "claude_code")
            self.assertEqual(resolved_sc.claude_effort, "high")

            # sam3_url allowed when frozen bundle enables mcp_tools.locate.sam3, rejected when disabled
            sam3_resolved = resolve_harness(
                _make_base_protocol(mcp_tools={"locate": {"enabled": True, "methods": "auto", "sam3": True}}),
                benchmark=self.benchmark,
                model=self.codex_model,
            )
            sam3_dir = root / "sam3_bundle"
            freeze_assets(sam3_resolved, workspace_root=ws, run_dir=sam3_dir)
            sam3_path = sam3_dir / RESOLVED_HARNESS_FILENAME
            sam3_spec = EpisodeRunSpec(
                harness_bundle_path=str(sam3_path),
                integration="robouse",
                task="libero-goal-7",
                output_dir=str(out_dir),
                env_url="http://127.0.0.1:18780",
                sam3_url="http://127.0.0.1:18888",
                model=ModelEndpointSpec(model="deepseek-flash", provider_url="http://127.0.0.1:9999"),
            )
            sam3_args = resolve_episode_spec(sam3_spec)
            self.assertEqual(sam3_args.sam3_url, "http://127.0.0.1:18888")
            self.assertFalse(sam3_args.no_sam3)

            with self.assertRaisesRegex(ValueError, "sam3_url"):
                resolve_episode_spec(spec.model_copy(update={"sam3_url": "http://127.0.0.1:18888"}))


if __name__ == "__main__":
    unittest.main()
