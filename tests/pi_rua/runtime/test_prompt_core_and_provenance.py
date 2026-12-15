"""Tests for externalized prompts.core_file, prompts.hint, provenance, Habitat SkillTools, and RoboDojo slimming."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml
from exp_runner.harness import preview_harness_plan

from pi_rua.core.resolver import resolve_harness
from pi_rua.core.spec import EpisodeRunSpec, ModelEndpointSpec, PromptsPolicy
from pi_rua.embodied.guidance.skills import SkillTools
from pi_rua.embodied.navigation import NavigationTools
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.envs.adapters.habitat import get_integration_spec as get_habitat_spec
from pi_rua.envs.adapters.habitat.session import _configure_tools as configure_habitat_tools
from pi_rua.interfaces.config import resolve_episode_spec
from pi_rua.runtime.artifacts.assets import RESOLVED_HARNESS_FILENAME, freeze_assets, load_and_verify_bundle
from pi_rua.runtime.audit import _write_effective_audit_artifacts
from pi_rua.runtime.context.prompt import (
    Prompt,
    PromptContext,
    assemble_prompt,
    get_prompt_builder,
    get_prompts_dir,
)

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())


class PromptCoreFreezeAndProvenanceTests(unittest.TestCase):
    def test_prompts_policy_core_file_validation_and_serialization(self) -> None:
        empty = PromptsPolicy()
        dumped = empty.model_dump(mode="json")
        self.assertNotIn("core_file", dumped)

        with self.assertRaises(ValueError):
            PromptsPolicy(core_file="   ")

        p = PromptsPolicy(core_file="  context/prompts/domains/vln_common_core.md  ", hint="  stay concise  ")
        self.assertEqual(p.core_file, "context/prompts/domains/vln_common_core.md")
        self.assertEqual(p.hint, "stay concise")
        self.assertEqual(p.model_dump(mode="json")["core_file"], "context/prompts/domains/vln_common_core.md")

    def test_core_file_inheritance_freeze_relocation_and_tamper_detection(self) -> None:
        proto = yaml.safe_load((REPO_ROOT / "configs/protocols/direct_rgb_compact_v2.yaml").read_text(encoding="utf-8"))
        benchmark = {"name": "libero", "cameras": ["agentview", "robot0_eye_in_hand"]}
        model = {"model": "deepseek-flash", "provider_profile": "passthrough.responses", "reasoning_effort": "high"}

        # Overriding system_files preserves inherited core_file.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws1 = root / "ws1"
            ws2 = root / "ws2"
            for ws in (ws1, ws2):
                (ws / "context/prompts/domains").mkdir(parents=True)
                (ws / "context/prompts/domains/manipulation_common_core.md").write_text(
                    (REPO_ROOT / "context/prompts/domains/manipulation_common_core.md").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                (ws / "context/prompts/extra.md").write_text("# Extra rule\nCheck clearance.\n", encoding="utf-8")

            resolved = resolve_harness(
                proto,
                benchmark=benchmark,
                model=model,
                harness_overrides={
                    "skills": {"enabled": False},
                    "prompts": {"system_files": ["context/prompts/extra.md"]},
                },
                tool_registry=default_tool_config_registry(),
            )
            self.assertEqual(resolved.prompts.core_file, "context/prompts/domains/manipulation_common_core.md")
            self.assertEqual(resolved.prompts.system_files, ("context/prompts/extra.md",))

            b1 = freeze_assets(resolved, workspace_root=ws1, run_dir=root / "run1")
            b2 = freeze_assets(resolved, workspace_root=ws2, run_dir=root / "run2")
            self.assertEqual(b1.harness_sha256, b2.harness_sha256)
            self.assertIsNotNone(b1.assets.core_prompt)
            self.assertEqual(b1.assets.core_prompt.logical_id, "core:manipulation_common_core.md")
            self.assertEqual(len(b1.assets.prompt_files), 1)
            self.assertEqual(b1.assets.prompt_files[0].logical_id, "prompt:0:extra.md")

            plan = preview_harness_plan(resolved, workspace_root=ws1, pre_frozen_bundle=b1)
            self.assertEqual(plan["prompts"]["frozen_core_file"], "core:manipulation_common_core.md")
            self.assertEqual(plan["prompts"]["frozen_system_files"], ["prompt:0:extra.md"])

            # Tampering frozen core prompt must fail verification.
            core_disk = root / "run1" / b1.assets.core_prompt.frozen_relpath
            core_disk.write_text("tampered", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_and_verify_bundle(
                    root / "run1" / RESOLVED_HARNESS_FILENAME,
                    tool_registry=default_tool_config_registry(),
                )

            # Explicit core_file: null clears domain core and changes harness_sha256.
            resolved_nocore = resolve_harness(
                proto,
                benchmark=benchmark,
                model=model,
                harness_overrides={
                    "skills": {"enabled": False},
                    "prompts": {"core_file": None, "system_files": ["context/prompts/extra.md"]},
                },
                tool_registry=default_tool_config_registry(),
            )
            self.assertIsNone(resolved_nocore.prompts.core_file)
            b_nocore = freeze_assets(resolved_nocore, workspace_root=ws1, run_dir=root / "run_nocore")
            self.assertIsNone(b_nocore.assets.core_prompt)
            self.assertNotEqual(b_nocore.harness_sha256, b2.harness_sha256)

    def test_prompts_hint_appends_to_system_and_preserves_episode_instruction(self) -> None:
        proto = yaml.safe_load((REPO_ROOT / "configs/protocols/direct_rgb_compact_v2.yaml").read_text(encoding="utf-8"))
        benchmark = {"name": "libero", "cameras": ["agentview", "robot0_eye_in_hand"]}
        model = {"model": "deepseek-flash", "provider_profile": "passthrough.responses", "reasoning_effort": "high"}
        hint_text = "Always inspect clearance before descending."

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resolved = resolve_harness(
                proto,
                benchmark=benchmark,
                model=model,
                harness_overrides={"prompts": {"hint": hint_text}},
                tool_registry=default_tool_config_registry(),
            )
            bundle = freeze_assets(resolved, workspace_root=REPO_ROOT, run_dir=root / "run")

            # resolve_episode_spec must NOT overwrite args.instruction with prompts.hint.
            spec = EpisodeRunSpec(
                integration="robouse",
                task="libero-goal-7",
                output_dir=str(root / "out"),
                env_url="http://127.0.0.1:9999",
                instruction=None,
                harness_bundle_path=str(root / "run" / RESOLVED_HARNESS_FILENAME),
                model=ModelEndpointSpec(
                    model="deepseek-flash",
                    provider_profile="passthrough.responses",
                    provider_url="http://127.0.0.1:1/v1",
                ),
            )
            args = resolve_episode_spec(spec)
            self.assertIsNone(args.instruction)

            # assemble_prompt appends hint to system prompt after system_files, leaving user untouched.
            session_dir = root / "session"
            session_dir.mkdir()
            frozen_core = root / "run" / bundle.assets.core_prompt.frozen_relpath
            frozen_sys = tuple(root / "run" / e.frozen_relpath for e in bundle.assets.prompt_files)
            assembled = assemble_prompt(
                Prompt(system="Adapter facts.", user="Pick up the mug."),
                PromptContext(
                    integration_name="robouse",
                    task="Pick up the mug.",
                    session_dir=session_dir,
                    tool_return_mode="immediate",
                    frozen_core_file=frozen_core,
                    frozen_system_files=frozen_sys,
                    prompt_hint=resolved.prompts.hint,
                    allow_storage_access=False,
                    tool_names=("capture_scene", "move", "finish"),
                ),
            )
            self.assertEqual(assembled.user, "Pick up the mug.")
            sys_text = assembled.system or ""
            self.assertIn(hint_text, sys_text)
            self.assertGreater(sys_text.index(hint_text), sys_text.index("Robot Operational Baseline"))
            self.assertGreater(
                sys_text.index("Robot Operational Baseline"),
                sys_text.index("Begin from observations and the current instruction."),
            )

            layers = [s.layer for s in assembled.sections]
            self.assertIn("adapter_facts", layers)
            self.assertIn("runtime_mechanics", layers)
            self.assertIn("domain_core", layers)
            self.assertIn("user_system_file", layers)
            self.assertIn("user_hint", layers)

            # Audit writes prompt_sections + generic task_requirements_attached into effective_harness.json.
            fake_session = SimpleNamespace(
                episode=SimpleNamespace(task_requirements="## Extra\n- Step 1"),
                tool_providers=(),
            )
            _write_effective_audit_artifacts(
                harness_bundle=bundle,
                session=fake_session,
                session_dir=session_dir,
                final_schemas=[],
                assembled_prompt=assembled,
                allow_storage_access=False,
            )
            eff = json.loads((session_dir / "effective_harness.json").read_text(encoding="utf-8"))
            self.assertTrue(eff["provenance"]["task_requirements_attached"])
            recorded_layers = [sec["layer"] for sec in eff["provenance"]["prompt_sections"]]
            self.assertEqual(recorded_layers, layers)

    def test_habitat_vln_prompt_has_no_manipulation_pollution(self) -> None:
        get_habitat_spec()
        proto = yaml.safe_load((REPO_ROOT / "configs/protocols/vln_rgb_minimal.yaml").read_text(encoding="utf-8"))
        benchmark = {"name": "r2r_ce", "cameras": ["ego"]}
        model = {"model": "deepseek-flash", "provider_profile": "passthrough.responses", "reasoning_effort": "high"}
        resolved = resolve_harness(
            proto,
            benchmark=benchmark,
            model=model,
            tool_registry=default_tool_config_registry(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = freeze_assets(resolved, workspace_root=REPO_ROOT, run_dir=root / "run")
            self.assertIsNotNone(bundle.assets.core_prompt)
            self.assertEqual(bundle.assets.core_prompt.logical_id, "core:vln_common_core.md")

            session_dir = root / "session"
            session_dir.mkdir()
            ctx = PromptContext(
                integration_name="habitat",
                task="Walk down the hallway and stop by the kitchen island.",
                session_dir=session_dir,
                tool_return_mode="immediate",
                frozen_core_file=root / "run" / bundle.assets.core_prompt.frozen_relpath,
                frozen_system_files=(),
                allow_storage_access=True,
                scratch_snapshot_enabled=True,
                can_execute_shell=True,
                tool_names=("observe", "step"),
            )
            base = get_prompt_builder("habitat")(ctx)
            assembled = assemble_prompt(base, ctx)
            sys_text = assembled.system or ""
            self.assertIn("step(actions=[0])", sys_text)
            for forbidden in (
                "grasp point",
                "attachment",
                "capture_scene",
                'status="success"',
                "locate(",
                "latest_snapshot.json",
                "state.arms[arm].pose",
            ):
                self.assertNotIn(forbidden, sys_text)

    def test_habitat_mounts_skill_tools_and_event_routing_when_enabled(self) -> None:
        from pi_rua.embodied.guidance.skill_router import SkillRouter
        from pi_rua.embodied.navigation import NAVIGATION_SKILL_RULES

        spec = get_habitat_spec()
        self.assertIn("read_skill", spec.tool_policies)
        self.assertIn("step", spec.tool_policies)
        self.assertIn("read_skill", spec.eval_tool_names)

        proto = yaml.safe_load((REPO_ROOT / "configs/protocols/vln_rgb_minimal.yaml").read_text(encoding="utf-8"))
        benchmark = {"name": "r2r_ce", "cameras": ["ego"]}
        model = {"model": "deepseek-flash", "provider_profile": "passthrough.responses", "reasoning_effort": "high"}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            (ws / "context/prompts/domains").mkdir(parents=True)
            (ws / "context/prompts/domains/vln_common_core.md").write_text("# VLN Core\n", encoding="utf-8")
            sk = ws / "context/skills/nav-obstacle-and-doorway-recovery"
            sk.mkdir(parents=True)
            (sk / "SKILL.md").write_text(
                "---\nname: nav-obstacle-and-doorway-recovery\ndescription: Recover from doorway deadlocks.\n---\nTurn cleanly.\n",
                encoding="utf-8",
            )

            def _make_session(bundle, bundle_path: Path):
                episode = SimpleNamespace(
                    latest_snapshot={"cameras": {"ego": {"image_size": [512, 512]}}},
                    description=SimpleNamespace(integration="habitat", metadata={}),
                    invoke=lambda fn, **kw: fn(**kw),
                )
                return SimpleNamespace(
                    episode=episode,
                    args=SimpleNamespace(
                        _verified_harness_bundle=bundle,
                        _harness_bundle_path=str(bundle_path),
                    ),
                    context=SimpleNamespace(session_dir=root / "session"),
                )

            # 1. skills disabled -> NavigationTools only
            r_off = resolve_harness(proto, benchmark=benchmark, model=model, tool_registry=default_tool_config_registry())
            b_off = freeze_assets(r_off, workspace_root=ws, run_dir=root / "run_off")
            p_off = configure_habitat_tools(_make_session(b_off, root / "run_off" / RESOLVED_HARNESS_FILENAME))
            self.assertEqual([type(p) for p in p_off], [NavigationTools])

            # 2. skills enabled (event_routing=False) -> SkillTools + NavigationTools, no router
            r_on = resolve_harness(
                proto,
                benchmark=benchmark,
                model=model,
                harness_overrides={
                    "skills": {
                        "enabled": True,
                        "root": "context/skills",
                        "disclosure_mode": "mcp_unified",
                        "select": ["nav-obstacle-and-doorway-recovery"],
                    }
                },
                tool_registry=default_tool_config_registry(),
            )
            b_on = freeze_assets(r_on, workspace_root=ws, run_dir=root / "run_on")
            sess_on = _make_session(b_on, root / "run_on" / RESOLVED_HARNESS_FILENAME)
            p_on = configure_habitat_tools(sess_on)
            self.assertEqual([type(p) for p in p_on], [SkillTools, NavigationTools])
            skill_tools, nav_tools = p_on
            self.assertIsNone(skill_tools.skill_router)
            self.assertIsNone(nav_tools.skill_router)
            self.assertFalse(hasattr(sess_on.episode, "_skill_router"))
            read_tool = next(t for t in skill_tools.get_tools() if t.name == "read_skill")
            self.assertNotIn("motion-recovery", read_tool.spec["description"])
            self.assertIn("<skill-name>", read_tool.spec["description"])
            self.assertTrue(
                any("<name>nav-obstacle-and-doorway-recovery</name>" in (c.system or "") for c in skill_tools.prompt_contributions)
            )

            # 3. event_routing=True mounts SkillRouter with NAVIGATION_SKILL_RULES and binds episode._skill_router
            r_router = resolve_harness(
                proto,
                benchmark=benchmark,
                model=model,
                harness_overrides={
                    "mcp_tools": {
                        "navigation": {
                            "enabled": True,
                            "observe_after_step": True,
                            "visual_progress": True,
                            "stagnant_mae_threshold": 3.5,
                        }
                    },
                    "skills": {
                        "enabled": True,
                        "root": "context/skills",
                        "disclosure_mode": "mcp_unified",
                        "event_routing": True,
                        "select": ["nav-obstacle-and-doorway-recovery"],
                    },
                },
                tool_registry=default_tool_config_registry(),
            )
            b_router = freeze_assets(r_router, workspace_root=ws, run_dir=root / "run_router")
            sess_router = _make_session(b_router, root / "run_router" / RESOLVED_HARNESS_FILENAME)
            p_router = configure_habitat_tools(sess_router)
            self.assertEqual([type(p) for p in p_router], [SkillTools, NavigationTools])
            routed_skills, routed_nav = p_router
            router = getattr(sess_router.episode, "_skill_router", None)
            self.assertIsInstance(router, SkillRouter)
            self.assertIs(routed_skills.skill_router, router)
            self.assertIs(routed_nav.skill_router, router)
            self.assertEqual(router._rules, NAVIGATION_SKILL_RULES)
            self.assertTrue(routed_nav.observe_after_step)
            self.assertTrue(routed_nav.visual_progress)
            self.assertEqual(routed_nav.stagnant_mae_threshold, 3.5)

    def test_robodojo_package_prompt_is_slim_and_zombie_resources_removed(self) -> None:
        prompts_dir = get_prompts_dir()
        robodojo_sys = (prompts_dir / "robodojo" / "system.md").read_text(encoding="utf-8")
        self.assertLessEqual(len(robodojo_sys.splitlines()), 35)
        self.assertIn("ARX X5", robodojo_sys)
        self.assertIn("gripper_opening_m", robodojo_sys)
        self.assertNotIn("robodojo/gripper/motion-control/SKILL.md", robodojo_sys)
        self.assertNotIn("return-to-start/SKILL.md", robodojo_sys)
        self.assertFalse((prompts_dir / "robodojo" / "task_requirements.json").exists())
        self.assertTrue((REPO_ROOT / "context/prompts/robots/arx_x5_robodojo.md").is_file())


if __name__ == "__main__":
    unittest.main()
