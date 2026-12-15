"""Anti-regression contract tests for prompt/skill/tool-schema consistency and L3 capability gating."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.resolver import resolve_harness
from pi_rua.embodied.guidance.catalog import KNOWN_CAPABILITY_TAGS, SkillCatalog
from pi_rua.embodied.guidance.skills import SkillTools
from pi_rua.embodied.manipulation.provider import tool_specs as gripper_tool_specs
from pi_rua.envs.adapters.gripper import _probe_environment_capabilities
from pi_rua.runtime.artifacts.assets import freeze_assets

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
CONTEXT_PROMPTS_ROOT = REPO_ROOT / "context" / "prompts"
CONTEXT_SKILLS_ROOT = REPO_ROOT / "context" / "skills"
RESOURCE_PROMPTS_ROOT = REPO_ROOT / "src" / "pi_rua" / "resources" / "prompts"
ADAPTERS_ROOT = REPO_ROOT / "src" / "pi_rua" / "envs" / "adapters"

# Robot-specific skill directories permitted to mention robot-specific camera names.
_ROBOT_SPECIFIC_SKILL_DIRS = frozenset({"robotwin"})

_OPENING_MODEL = {
    "kind": "affine_pad_gap_v1",
    "min_opening_m": 0.0,
    "max_opening_m": 0.08,
    "closed_command": 0.0,
    "command_offset_m": 0.0,
    "command_scale_m": 0.08,
}

_TOP_LEVEL_MOVE_GRIPPER_RE = re.compile(r"move\([^)]*\.\.\.[^)]*gripper(?:_opening_m)?\s*=")
_ROBOT_CAMERA_NAMES_RE = re.compile(
    r"\b(head_camera|agentview|robot0_eye_in_hand|left_wrist|right_wrist)\b"
)
_BARE_ACTUAL_OPENING_RE = re.compile(r"\bactual_opening\b")
_ROBOT_CONSTANTS_RE = re.compile(r"0\.182|\bempty_floor\b|y\s*≈\s*-0\.05")
_LEGACY_ROW_COL_RE = re.compile(
    r"\[\s*row\s*,\s*col(?:umn)?\s*\]|\breprojected_pixels_row_col\b",
    re.IGNORECASE,
)
_BARE_IMAGE_SIZE_RE = re.compile(r"\bimage_size\b")


def _iter_required_field_descriptions(schema: dict[str, Any]) -> list[tuple[str, str]]:
    """Recursively collect (field_path, description) pairs for all required JSON schema properties."""
    found: list[tuple[str, str]] = []

    def _walk(node: Any, prefix: str) -> None:
        if not isinstance(node, dict):
            return
        props = node.get("properties")
        required = set(node.get("required") or ())
        if isinstance(props, dict):
            for key, sub in props.items():
                field_path = f"{prefix}.{key}" if prefix else key
                if key in required and isinstance(sub, dict):
                    desc = sub.get("description")
                    if isinstance(desc, str):
                        found.append((field_path, desc))
                _walk(sub, field_path)
        items = node.get("items")
        if isinstance(items, dict):
            _walk(items, f"{prefix}[]" if prefix else "[]")
        for branch_key in ("anyOf", "oneOf", "allOf"):
            branches = node.get(branch_key)
            if isinstance(branches, list):
                for idx, branch in enumerate(branches):
                    _walk(branch, f"{prefix}<{branch_key}[{idx}]>")
        defs = node.get("$defs")
        if isinstance(defs, dict):
            for def_name, def_schema in defs.items():
                _walk(def_schema, f"$defs.{def_name}")

    _walk(schema, "")
    return found


def _iter_generic_prompt_and_skill_files() -> list[Path]:
    """Return L2 generic prompts and L3 generic skills (excluding L4 robot profiles and robot-specific skills)."""
    files: list[Path] = []
    for subdir in ("domains", "general"):
        root = CONTEXT_PROMPTS_ROOT / subdir
        if root.is_dir():
            files.extend(sorted(root.rglob("*.md")))
    if CONTEXT_SKILLS_ROOT.is_dir():
        for path in sorted(CONTEXT_SKILLS_ROOT.rglob("*.md")):
            rel_parts = path.relative_to(CONTEXT_SKILLS_ROOT).parts
            if rel_parts and rel_parts[0] in _ROBOT_SPECIFIC_SKILL_DIRS:
                continue
            files.append(path)
    return files


class ToolDescriptionSchemaConsistencyTests(unittest.TestCase):
    def _build_configs(self) -> list[tuple[str, str, bool, list[Any]]]:
        return [
            (
                "libero_single_arm",
                "gripper",
                False,
                gripper_tool_specs(["robot0"], skill_routing_enabled=True),
            ),
            (
                "robodojo_metric_bimanual",
                "gripper_opening_m",
                False,
                gripper_tool_specs(
                    ["left", "right"],
                    opening_models={"left": _OPENING_MODEL, "right": _OPENING_MODEL},
                    skill_routing_enabled=True,
                ),
            ),
            (
                "translation_only_bimanual",
                "gripper",
                True,
                gripper_tool_specs(["left", "right"], translation_only=True),
            ),
        ]

    def test_gripper_tool_descriptions_match_pydantic_schema_and_hierarchy(self) -> None:
        for label, opening_key, translation_only, specs in self._build_configs():
            by_name = {spec.name: spec for spec in specs}
            for spec in specs:
                with self.subTest(config=label, tool=spec.name):
                    # 1. Forbid misleading top-level move(..., gripper=...) examples.
                    self.assertIsNone(
                        _TOP_LEVEL_MOVE_GRIPPER_RE.search(spec.description),
                        f"{label}/{spec.name} description contains top-level move(..., gripper=...) anti-pattern",
                    )
                    # 2. Required fields must never claim "defaults to ..." in their schema description.
                    for field_path, desc in _iter_required_field_descriptions(spec.input_schema):
                        self.assertNotIn(
                            "defaults to",
                            desc.lower(),
                            f"{label}/{spec.name} required field {field_path!r} claims 'defaults to': {desc!r}",
                        )

            # 3. Verify move explicitly states top-level vs targets[] hierarchy.
            move_desc = by_name["move"].description
            self.assertIn("Top-level fields:", move_desc)
            self.assertIn("Per-target fields inside targets[]:", move_desc)
            self.assertIn(opening_key, move_desc)
            self.assertIn("never put profile or tolerance inside targets[]", move_desc)
            if translation_only:
                self.assertNotIn("orientation_tolerance_rad", move_desc)
            else:
                self.assertIn("orientation_tolerance_rad", move_desc)
                self.assertIn("either pose OR position/rotate", move_desc)

            # 4. Verify grasp & release show nested targets[] reopen example with the active opening key.
            expected_reopen = f'move(targets=[{{"arm": ..., "position": ..., "{opening_key}": ...}}])'
            for grip_name in ("grasp", "release"):
                self.assertIn(expected_reopen, by_name[grip_name].description)


class PromptSkillCrossRobotLeakageTests(unittest.TestCase):
    def test_generic_prompts_and_skills_forbid_cross_robot_leakage(self) -> None:
        generic_files = _iter_generic_prompt_and_skill_files()
        self.assertTrue(generic_files, "Expected generic prompt/skill files under context/")
        violations: list[str] = []

        for path in generic_files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            for match in _ROBOT_CAMERA_NAMES_RE.finditer(text):
                violations.append(f"{rel}: hardcoded single-robot camera name {match.group(0)!r}")
            for match in _ROBOT_CONSTANTS_RE.finditer(text):
                violations.append(f"{rel}: hardcoded single-robot constant {match.group(0)!r}")
            for match in _TOP_LEVEL_MOVE_GRIPPER_RE.finditer(text):
                violations.append(f"{rel}: misleading top-level move(..., gripper=...) call {match.group(0)!r}")

        self.assertEqual(violations, [], "\n".join(violations))

    def test_all_context_prompts_and_skills_use_xy_and_valid_opening_names(self) -> None:
        all_prompt_files = [
            *sorted(CONTEXT_PROMPTS_ROOT.rglob("*.md")),
            *sorted(CONTEXT_SKILLS_ROOT.rglob("*.md")),
            *sorted(RESOURCE_PROMPTS_ROOT.rglob("*.md")),
            *sorted(ADAPTERS_ROOT.rglob("prompt.py")),
        ]
        self.assertTrue(all_prompt_files)
        violations: list[str] = []

        for path in all_prompt_files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            for match in _BARE_ACTUAL_OPENING_RE.finditer(text):
                violations.append(f"{rel}: non-existent feedback field {match.group(0)!r} (use actual_opening_m or state.arms[arm].gripper / actual_gripper)")
            for match in _LEGACY_ROW_COL_RE.finditer(text):
                violations.append(f"{rel}: legacy row/col reference {match.group(0)!r} (must use [x, y] / reprojected_pixels_xy)")
            for match in _BARE_IMAGE_SIZE_RE.finditer(text):
                violations.append(f"{rel}: bare wire image_size reference {match.group(0)!r} (must use image_sizes_wh / image_size_wh)")
            for match in _TOP_LEVEL_MOVE_GRIPPER_RE.finditer(text):
                violations.append(f"{rel}: misleading top-level move(..., gripper=...) call {match.group(0)!r}")

        self.assertEqual(violations, [], "\n".join(violations))


class SkillReferenceCapabilityGatingTests(unittest.TestCase):
    def test_known_capability_tags_match_effective_capabilities(self) -> None:
        from pi_rua.core.spec import EffectiveCapabilities

        full_caps = EffectiveCapabilities(
            cameras=("cam0", "cam1"),
            camera_image_sizes_hw={"cam0": (240, 320), "cam1": (240, 320)},
            depth_cameras=("cam0",),
            calibrated_cameras=("cam0", "cam1"),
            arm_count=2,
            has_depth=True,
            has_calibration=True,
            has_intrinsics=True,
            has_extrinsics=True,
            has_sam3=True,
            has_metric_opening=True,
            has_file_tools=True,
            locate_methods=("triangulate", "epipolar", "project"),
        )
        self.assertEqual(full_caps.capability_tags(), KNOWN_CAPABILITY_TAGS)

    def test_contact_calculation_reference_filtered_by_metric_opening_and_file_tools(self) -> None:
        proto = {
            "schema_version": 2,
            "name": "ref_gating_test",
            "skills": {"enabled": True, "root": "context/skills", "select": ["grasp-geometry"]},
            "sensors": {"cameras": ["agentview", "robot0_eye_in_hand"], "image_size": 320},
            "presentation": {"mode": "compact", "calibration_delta": "off", "short_snapshot_ids": True},
        }
        resolved = resolve_harness(proto, model={"model": "m"})
        contact_ref = "grasp-geometry/references/contact-calculation.md"
        shape_ref = "grasp-geometry/references/shape-based-grasping.md"

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            bundle = freeze_assets(resolved, workspace_root=REPO_ROOT, run_dir=run_dir)
            ep = SimpleNamespace(
                description=SimpleNamespace(integration="robouse", metadata={}),
                invoke=lambda fn, **kw: fn(**kw),
            )

            # 1. mcp_only / uncalibrated (missing both metric_opening and file_tools) -> contact-calculation hidden
            cat_mcp_only = SkillCatalog.from_frozen_bundle(
                bundle, run_dir, env_capabilities=frozenset({"calibrated_pose"}), auto_filter=True
            )
            self.assertEqual(cat_mcp_only.names, ("grasp-geometry",))
            self.assertEqual(dict(cat_mcp_only.filtered_out), {})
            self.assertIn(contact_ref, cat_mcp_only.filtered_out_references)
            entry_mcp = cat_mcp_only.entries[0]
            self.assertIn(shape_ref, entry_mcp.references)
            self.assertNotIn(contact_ref, entry_mcp.references)

            st_mcp = SkillTools(ep, catalog=cat_mcp_only, disclosure_mode="mcp_unified")
            skill_out = st_mcp.read_skill("grasp-geometry")
            self.assertIn("unavailable_references", skill_out.extra)
            self.assertIn(contact_ref, skill_out.extra["unavailable_references"])
            self.assertEqual(skill_out.extra["available_references"], [shape_ref])
            with self.assertRaises(RequestRejected) as ctx:
                st_mcp.read_skill(contact_ref)
            self.assertIn("disabled in this session", str(ctx.exception))

            # 2. Only file_tools (still missing metric_opening) -> still hidden
            cat_no_metric = SkillCatalog.from_frozen_bundle(
                bundle, run_dir, env_capabilities=frozenset({"file_tools"}), auto_filter=True
            )
            self.assertIn(contact_ref, cat_no_metric.filtered_out_references)
            self.assertNotIn(contact_ref, cat_no_metric.entries[0].references)

            # 3. Only metric_opening (still missing file_tools, e.g. mcp_only RoboDojo) -> still hidden
            cat_no_files = SkillCatalog.from_frozen_bundle(
                bundle, run_dir, env_capabilities=frozenset({"metric_opening"}), auto_filter=True
            )
            self.assertIn(contact_ref, cat_no_files.filtered_out_references)
            self.assertNotIn(contact_ref, cat_no_files.entries[0].references)

            # 4. Both metric_opening and file_tools present -> contact-calculation exposed and readable
            cat_full = SkillCatalog.from_frozen_bundle(
                bundle,
                run_dir,
                env_capabilities=frozenset({"metric_opening", "file_tools"}),
                auto_filter=True,
            )
            self.assertEqual(dict(cat_full.filtered_out_references), {})
            self.assertIn(contact_ref, cat_full.entries[0].references)
            st_full = SkillTools(ep, catalog=cat_full, disclosure_mode="mcp_unified")
            ref_out = st_full.read_skill(contact_ref)
            self.assertIn("inspect_candidate", ref_out.extra["content"])
            self.assertIn("[x, y]", ref_out.extra["content"])

    def test_native_mount_excludes_gated_references_and_updates_catalog_sha256(self) -> None:
        proto = {
            "schema_version": 2,
            "name": "native_mount_ref_gating_test",
            "skills": {"enabled": True, "root": "context/skills", "select": ["grasp-geometry"]},
            "sensors": {"cameras": ["agentview", "robot0_eye_in_hand"], "image_size": 320},
            "presentation": {"mode": "compact", "calibration_delta": "off", "short_snapshot_ids": True},
        }
        resolved = resolve_harness(proto, model={"model": "m"})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run"
            bundle = freeze_assets(resolved, workspace_root=REPO_ROOT, run_dir=run_dir)
            frozen_skills = (run_dir / "frozen_assets" / "skills").resolve()

            # 1. file_tools present, metric_opening absent -> contact-calculation.md MUST NOT be mounted
            cat_no_metric = SkillCatalog.from_frozen_bundle(
                bundle, run_dir, env_capabilities=frozenset({"file_tools"}), auto_filter=True
            )
            mount_no_metric = root / "mount_no_metric"
            self.assertEqual(cat_no_metric.materialize_native_mount(mount_no_metric), ("grasp-geometry",))
            skill_dir_no_metric = mount_no_metric / "grasp-geometry"
            self.assertTrue((skill_dir_no_metric / "SKILL.md").resolve().is_relative_to(frozen_skills))
            self.assertTrue(
                (skill_dir_no_metric / "references" / "shape-based-grasping.md")
                .resolve()
                .is_relative_to(frozen_skills)
            )
            self.assertFalse((skill_dir_no_metric / "references" / "contact-calculation.md").exists())
            mounted_rel_files = sorted(
                p.relative_to(skill_dir_no_metric).as_posix()
                for p in skill_dir_no_metric.rglob("*")
                if p.is_file() or p.is_symlink()
            )
            self.assertEqual(mounted_rel_files, ["SKILL.md", "references/shape-based-grasping.md"])

            # 2. Both metric_opening and file_tools present -> contact-calculation.md IS mounted
            cat_full = SkillCatalog.from_frozen_bundle(
                bundle,
                run_dir,
                env_capabilities=frozenset({"metric_opening", "file_tools"}),
                auto_filter=True,
            )
            mount_full = root / "mount_full"
            self.assertEqual(cat_full.materialize_native_mount(mount_full), ("grasp-geometry",))
            contact_mounted = mount_full / "grasp-geometry" / "references" / "contact-calculation.md"
            self.assertTrue(contact_mounted.is_file())
            self.assertTrue(contact_mounted.resolve().is_relative_to(frozen_skills))

            # 3. catalog_sha256 reflects active references, so the two catalogs get distinct digests
            self.assertNotEqual(
                cat_no_metric.audit_record()["catalog_sha256"],
                cat_full.audit_record()["catalog_sha256"],
            )

    def test_probe_environment_capabilities_populates_sizes_hw_and_l3_tags(self) -> None:
        proto = {
            "schema_version": 2,
            "name": "probe_caps_test",
            "agent": {
                "backend": "codex",
                "sdk_tools": {
                    "mode": "allowlist",
                    "allow_capabilities": ["shell", "file_read"],
                },
            },
            "mcp_tools": {
                "locate": {
                    "enabled": True,
                    "methods": ["triangulate", "epipolar", "project"],
                },
            },
            "sensors": {"cameras": ["head", "left_wrist"], "image_size": 320},
            "presentation": {"mode": "compact", "calibration_delta": "off", "short_snapshot_ids": True},
        }
        resolved = resolve_harness(proto, model={"model": "m"})

        env_desc = SimpleNamespace(
            cameras=(
                SimpleNamespace(name="head", has_depth=False, has_calibration=True),
                SimpleNamespace(name="left_wrist", has_depth=True, has_calibration=True),
            ),
            arms=(SimpleNamespace(name="left"), SimpleNamespace(name="right")),
            metadata={"gripper_opening_models": {"left": _OPENING_MODEL, "right": _OPENING_MODEL}},
        )
        # Internal snapshot manifests store camera sizes in explicit [H, W] order.
        runtime = SimpleNamespace(
            description=SimpleNamespace(environment=env_desc),
            latest_snapshot={
                "cameras": {
                    "head": {"image_size": [240, 320]},
                    "left_wrist": {"image_size": [180, 240]},
                }
            },
        )
        caps = _probe_environment_capabilities(runtime, has_sam3=False, resolved=resolved)
        self.assertEqual(dict(caps.camera_image_sizes_hw), {"head": (240, 320), "left_wrist": (180, 240)})
        self.assertTrue(caps.has_metric_opening)
        self.assertTrue(caps.has_file_tools)
        self.assertEqual(caps.locate_methods, ("triangulate", "epipolar", "project"))
        self.assertEqual(
            caps.capability_tags(),
            frozenset({"depth", "calibrated_pose", "bimanual", "metric_opening", "file_tools", "epipolar", "project"}),
        )

    def test_probe_environment_capabilities_resolves_live_locate_methods(self) -> None:
        # (a) Uncalibrated single-camera env with YAML methods=["triangulate", "epipolar", "project"]
        # MUST NOT emit "epipolar" or "project" (or "triangulate") since live calibration is absent.
        uncal_env = SimpleNamespace(
            cameras=(SimpleNamespace(name="head", has_depth=False, has_calibration=False),),
            arms=(SimpleNamespace(name="right"),),
            metadata={},
        )
        uncal_runtime = SimpleNamespace(description=SimpleNamespace(environment=uncal_env), latest_snapshot=None)
        resolved_explicit = SimpleNamespace(
            backend_policy=None,
            mcp_tools=SimpleNamespace(
                config_for=lambda name: SimpleNamespace(
                    enabled=True,
                    methods=("triangulate", "epipolar", "project"),
                )
                if name == "locate"
                else None
            ),
        )
        uncal_caps = _probe_environment_capabilities(uncal_runtime, has_sam3=False, resolved=resolved_explicit)
        self.assertEqual(uncal_caps.locate_methods, ())
        self.assertNotIn("epipolar", uncal_caps.capability_tags())
        self.assertNotIn("project", uncal_caps.capability_tags())

        # (b) Calibrated 2-camera env:
        #   - with methods=None (default auto-selection) resolves live default methods ("triangulate",)
        #     matching resolve_enabled_locate_methods() (epipolar/project remain opt-in);
        #   - with explicit methods=["triangulate", "epipolar", "project"] emits both "epipolar" and "project";
        #   - with locate.enabled=False emits ().
        cal_env = SimpleNamespace(
            cameras=(
                SimpleNamespace(name="head", has_depth=False, has_calibration=True),
                SimpleNamespace(name="wrist", has_depth=False, has_calibration=True),
            ),
            arms=(SimpleNamespace(name="right"),),
            metadata={},
        )
        cal_runtime = SimpleNamespace(description=SimpleNamespace(environment=cal_env), latest_snapshot=None)

        resolved_auto = SimpleNamespace(
            backend_policy=None,
            mcp_tools=SimpleNamespace(
                config_for=lambda name: SimpleNamespace(enabled=True, methods=None) if name == "locate" else None
            ),
        )
        auto_caps = _probe_environment_capabilities(cal_runtime, has_sam3=False, resolved=resolved_auto)
        self.assertEqual(auto_caps.locate_methods, ("triangulate",))
        self.assertNotIn("epipolar", auto_caps.capability_tags())
        self.assertNotIn("project", auto_caps.capability_tags())

        explicit_caps = _probe_environment_capabilities(cal_runtime, has_sam3=False, resolved=resolved_explicit)
        self.assertEqual(explicit_caps.locate_methods, ("triangulate", "epipolar", "project"))
        self.assertIn("epipolar", explicit_caps.capability_tags())
        self.assertIn("project", explicit_caps.capability_tags())

        resolved_disabled = SimpleNamespace(
            backend_policy=None,
            mcp_tools=SimpleNamespace(
                config_for=lambda name: SimpleNamespace(
                    enabled=False,
                    methods=("triangulate", "epipolar", "project"),
                )
                if name == "locate"
                else None
            ),
        )
        disabled_caps = _probe_environment_capabilities(cal_runtime, has_sam3=False, resolved=resolved_disabled)
        self.assertEqual(disabled_caps.locate_methods, ())


if __name__ == "__main__":
    unittest.main()
