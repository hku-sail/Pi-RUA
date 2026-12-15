"""Contract tests for Skills v2 catalog, top-level workspace assets, and PromptAssembler."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.resolver import resolve_harness
from pi_rua.embodied.guidance.catalog import SkillCatalog
from pi_rua.embodied.guidance.skills import SkillTools
from pi_rua.runtime.artifacts.assets import RESOLVED_HARNESS_FILENAME, freeze_assets, load_and_verify_bundle
from pi_rua.runtime.context.prompt import Prompt, PromptContext, assemble_prompt

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]


class SkillsV2AndWorkspaceAssetsTests(unittest.TestCase):
    def test_real_workspace_protocol_prompts_and_skills_freeze_and_discover(self) -> None:
        proto_path = WORKSPACE_ROOT / "configs" / "protocols" / "direct_rgb_compact_v2.yaml"
        self.assertTrue(proto_path.is_file())
        proto = yaml.safe_load(proto_path.read_text(encoding="utf-8"))

        benchmark = {"name": "libero", "cameras": ["agentview", "robot0_eye_in_hand"]}
        model = {"model": "deepseek-flash", "provider_profile": "passthrough.responses", "reasoning_effort": "high"}
        resolved = resolve_harness(proto, benchmark=benchmark, model=model)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            bundle = freeze_assets(resolved, workspace_root=WORKSPACE_ROOT, run_dir=run_dir)
            verified = load_and_verify_bundle(run_dir / RESOLVED_HARNESS_FILENAME)
            self.assertEqual(verified.harness_sha256, bundle.harness_sha256)
            self.assertEqual(len(verified.assets.prompt_files), 1)
            self.assertEqual(
                verified.assets.selected_skills,
                (
                    "evidence-driven-gripper",
                    "rgb-grounding",
                    "pose-targeting",
                    "grasp-geometry",
                    "held-object-geometry",
                    "placement-and-engagement",
                    "contact-effect",
                    "motion-recovery",
                ),
            )

            # Full calibrated_pose capabilities -> all 8 skills active
            cat_full = SkillCatalog.from_frozen_bundle(
                verified, run_dir, env_capabilities=frozenset({"calibrated_pose"}), auto_filter=True
            )
            self.assertEqual(len(cat_full.entries), 8)
            self.assertEqual(dict(cat_full.filtered_out), {})
            xml = cat_full.render_l1_xml()
            self.assertIn("<available_skills>", xml)
            self.assertNotIn("Do not read skills preemptively", xml)
            self.assertNotIn("Read ONLY when", xml)
            self.assertIn("<name>motion-recovery</name>", xml)
            self.assertIn("<name>pose-targeting</name>", xml)

            # Missing calibrated_pose -> rgb-grounding, pose-targeting & motion-recovery filtered out
            cat_uncal = SkillCatalog.from_frozen_bundle(
                verified, run_dir, env_capabilities=frozenset(), auto_filter=True
            )
            self.assertEqual(
                set(cat_uncal.names),
                {
                    "evidence-driven-gripper",
                    "grasp-geometry",
                    "held-object-geometry",
                    "placement-and-engagement",
                    "contact-effect",
                },
            )
            self.assertIn("rgb-grounding", cat_uncal.filtered_out)
            self.assertIn("pose-targeting", cat_uncal.filtered_out)
            self.assertIn("motion-recovery", cat_uncal.filtered_out)

            # SkillTools in mcp_unified mode: read_skill only, no list_skills, reference allowlist, overlay isolation
            ep = SimpleNamespace(
                description=SimpleNamespace(integration="robouse", metadata={}),
                invoke=lambda fn, **kw: fn(**kw),
            )
            overlay_dir = Path(tmp) / "overlay"
            st = SkillTools(
                ep,
                writing=True,
                catalog=cat_uncal,
                disclosure_mode="mcp_unified",
                overlay_dir=overlay_dir,
            )
            tool_names = [t.name for t in st.get_tools()]
            self.assertEqual(tool_names, ["read_skill", "write_skill"])
            self.assertTrue(st.prompt_contributions)

            # Read by bare name and by reference path
            out_main = st.read_skill("grasp-geometry")
            self.assertEqual(out_main.extra["path"], "grasp-geometry/SKILL.md")
            out_ref = st.read_skill("grasp-geometry/references/shape-based-grasping.md")
            self.assertIn("Cylinders", out_ref.extra["content"])

            # Filtered-out skill & path traversal are hard-rejected
            with self.assertRaises(RequestRejected):
                st.read_skill("motion-recovery")
            with self.assertRaises(RequestRejected):
                st.read_skill("../prompts/00_robot_operational_core.md")

            # Attempt-local overlay write does not mutate frozen base skills
            w_out = st.write_skill("notes/trial.md", "# Trial note\n")
            self.assertEqual(w_out.extra["source"], "attempt_overlay")
            self.assertEqual(w_out.extra["version"], 1)
            r_overlay = st.read_skill("notes/trial.md")
            self.assertEqual(r_overlay.extra["content"], "# Trial note\n")
            self.assertEqual(r_overlay.extra["version"], 1)

            # Native SDK mode hides MCP read_skill & L1, mounts ONLY frozen copies
            st_native = SkillTools(ep, catalog=cat_uncal, disclosure_mode="native_sdk")
            self.assertEqual(st_native.get_tools(), [])
            self.assertEqual(st_native.prompt_contributions, ())
            mount_dir = Path(tmp) / "scratch" / ".claude" / "skills"
            mounted = cat_uncal.materialize_native_mount(mount_dir)
            self.assertEqual(set(mounted), set(cat_uncal.names))
            target_link = (mount_dir / "grasp-geometry" / "SKILL.md").resolve()
            self.assertTrue(target_link.is_relative_to((run_dir / "frozen_assets" / "skills").resolve()))
            self.assertFalse((mount_dir / "grasp-geometry" / "references" / "contact-calculation.md").exists())

            # PromptAssembler: immediate + mcp_unified + no storage access + frozen operational core
            session_dir = Path(tmp) / "session"
            session_dir.mkdir()
            frozen_prompt = run_dir / verified.assets.prompt_files[0].frozen_relpath
            assembled = assemble_prompt(
                Prompt(system="Base.", user="Pick up soup."),
                PromptContext(
                    integration_name="robouse",
                    task="Pick up soup.",
                    session_dir=session_dir,
                    tool_return_mode="immediate",
                    skills_disclosure_mode="mcp_unified",
                    frozen_system_files=(frozen_prompt,),
                    allow_storage_access=False,
                    tool_names=("capture_scene", "move", "read_skill", "finish"),
                ),
            )
            sys_text = assembled.system or ""
            self.assertIn("Robot Operational Baseline", sys_text)
            self.assertNotIn("general/index.md", sys_text)
            self.assertNotIn(str(session_dir / "images"), sys_text)
            self.assertNotIn(str(session_dir / "scratch"), sys_text)

    def test_l1_xml_escaping_and_unknown_capability_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            sk = ws / "skills" / "xml-edge"
            sk.mkdir(parents=True)
            (sk / "SKILL.md").write_text(
                '---\nname: xml-edge\ndescription: "Use when a < b & c > d"\nmetadata:\n  requires: []\n---\nBody\n'
            )
            proto = {
                "schema_version": 2,
                "name": "xml_test",
                "skills": {"enabled": True, "root": "skills", "select": ["xml-edge"]},
                "sensors": {"cameras": ["agentview", "wrist"], "image_size": 320},
                "presentation": {"mode": "compact", "calibration_delta": "off", "short_snapshot_ids": True},
            }
            resolved = resolve_harness(proto, model={"model": "m"})
            run_dir = root / "run"
            bundle = freeze_assets(resolved, workspace_root=ws, run_dir=run_dir)
            cat = SkillCatalog.from_frozen_bundle(bundle, run_dir, env_capabilities=frozenset())
            xml = cat.render_l1_xml()
            self.assertIn("a &lt; b &amp; c &gt; d", xml)

            # Unknown capability tag fails fast
            (sk / "SKILL.md").write_text(
                '---\nname: xml-edge\ndescription: "bad"\nmetadata:\n  requires: [telepathy]\n---\nBody\n'
            )
            run_dir2 = root / "run2"
            bundle2 = freeze_assets(resolved, workspace_root=ws, run_dir=run_dir2)
            with self.assertRaises(ValueError):
                SkillCatalog.from_frozen_bundle(bundle2, run_dir2, env_capabilities=frozenset())


if __name__ == "__main__":
    unittest.main()
