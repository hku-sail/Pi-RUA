"""Automated Prompt-vs-ToolSpec contract tests preventing prompt/tool schema drift."""
from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import Any

from pi_rua.core.tool_contracts import ToolSpec
from pi_rua.embodied.episode import EpisodeTools
from pi_rua.embodied.guidance.skills import SkillTools
from pi_rua.embodied.manipulation.provider import tool_specs as gripper_tool_specs
from pi_rua.embodied.navigation.provider import NavigationTools
from pi_rua.embodied.perception.methods.schemas import METHOD_ARG_MODELS
from pi_rua.embodied.perception.provider import tool_specs as scene_tool_specs
from pi_rua.runtime.tools.jobs import tool_specs as job_tool_specs
from pi_rua.runtime.tools.workspace import tool_specs as workspace_tool_specs

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
PROMPTS_ROOT = REPO_ROOT / "src" / "pi_rua" / "resources" / "prompts"

FORBIDDEN_LEGACY_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "gripper_openings_m",
        "gripper_targets",
        "list_skills",
        "reviewer_pose",
        "reviewer_preview",
    }
)

_CALL_PATTERN = re.compile(r"`([a-z][a-z0-9_]*)\(([^`]*)\)`")
_KWARG_PATTERN = re.compile(r"(?:^|[,\s])([a-zA-Z_][a-zA-Z0-9_]*)\s*=")


def _collect_live_tool_specs() -> dict[str, ToolSpec]:
    """Assemble live ToolSpecs across all embodied and runtime tool families."""
    specs: dict[str, ToolSpec] = {}
    opening_model = {
        "kind": "affine_pad_gap_v1",
        "min_opening_m": 0.0,
        "max_opening_m": 0.08,
        "closed_command": 0.0,
        "command_offset_m": 0.0,
        "command_scale_m": 0.08,
    }
    for spec in gripper_tool_specs(
        ["left", "right"],
        opening_models={"left": opening_model, "right": opening_model},
        skill_routing_enabled=True,
    ):
        specs[spec.name] = spec

    for spec in scene_tool_specs(
        ["head", "left_wrist", "right_wrist"],
        depth_cameras=["head"],
        calibrated_cameras=["head", "left_wrist", "right_wrist"],
        segmentation_enabled=True,
        scene_geometry=True,
        ground_target_enabled=True,
    ):
        specs[spec.name] = spec

    for provider_cls in (EpisodeTools, SkillTools, NavigationTools):
        for spec in provider_cls.declared_tool_specs_static():
            specs[spec.name] = spec

    for spec in (*job_tool_specs(), *workspace_tool_specs()):
        specs[spec.name] = spec

    return specs


def _allowed_parameter_names(spec: ToolSpec) -> set[str]:
    """Return all top-level (and nested target/union) parameter names declared on a ToolSpec."""
    params: set[str] = set()
    schema: dict[str, Any] = spec.input_schema
    props = schema.get("properties")
    if isinstance(props, dict):
        params.update(props.keys())
        targets_schema = props.get("targets")
        if isinstance(targets_schema, dict):
            item_schema = targets_schema.get("items")
            if isinstance(item_schema, dict) and isinstance(item_schema.get("properties"), dict):
                params.update(item_schema["properties"].keys())
    if spec.name == "locate":
        for model_cls in METHOD_ARG_MODELS.values():
            params.update(model_cls.model_fields.keys())
    return params


class PromptToolContractTests(unittest.TestCase):
    def test_prompts_contain_no_legacy_removed_identifiers(self) -> None:
        prompt_files = sorted(PROMPTS_ROOT.rglob("*.md"))
        self.assertTrue(prompt_files, f"No prompt files found under {PROMPTS_ROOT}")
        violations: list[str] = []
        for path in prompt_files:
            text = path.read_text(encoding="utf-8")
            rel = path.relative_to(PROMPTS_ROOT).as_posix()
            for ident in sorted(FORBIDDEN_LEGACY_IDENTIFIERS):
                if ident in text:
                    violations.append(f"{rel}: contains forbidden legacy identifier {ident!r}")
            if "skill listing" in text.lower():
                violations.append(f"{rel}: references removed 'skill listing' tool")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_prompt_referenced_tool_calls_match_live_tool_specs(self) -> None:
        live_specs = _collect_live_tool_specs()
        self.assertTrue(live_specs)
        violations: list[str] = []
        found_calls = 0

        for path in sorted(PROMPTS_ROOT.rglob("*.md")):
            text = path.read_text(encoding="utf-8")
            rel = path.relative_to(PROMPTS_ROOT).as_posix()
            for match in _CALL_PATTERN.finditer(text):
                tool_name, raw_args = match.group(1), match.group(2)
                found_calls += 1
                spec = live_specs.get(tool_name)
                if spec is None:
                    violations.append(f"{rel}: unknown tool call `{tool_name}({raw_args})`")
                    continue
                allowed = _allowed_parameter_names(spec)
                for kw_match in _KWARG_PATTERN.finditer(raw_args):
                    arg_name = kw_match.group(1)
                    if arg_name not in allowed:
                        violations.append(
                            f"{rel}: `{tool_name}` references unknown parameter {arg_name!r} "
                            f"(allowed={sorted(allowed)})"
                        )

        self.assertGreater(found_calls, 0, "Expected at least one backticked tool call in prompts")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_meta_skill_prompt_matches_skill_tools_surface(self) -> None:
        skill_tool_names = {spec.name for spec in SkillTools.declared_tool_specs_static()}
        self.assertEqual(skill_tool_names, {"read_skill", "write_skill"})

        meta_skill = (PROMPTS_ROOT / "guides" / "meta_skill.md").read_text(encoding="utf-8")
        self.assertIn("read_skill(path=...)", meta_skill)
        self.assertIn("write_skill(path=..., content=...)", meta_skill)
        self.assertIn("<available_skills>", meta_skill)
        self.assertNotIn("{{skill_namespace}}", meta_skill)
        self.assertNotIn("List, read and write", meta_skill)
        self.assertNotIn("general/", meta_skill)

        storage_access = (PROMPTS_ROOT / "runtime" / "storage_access.md").read_text(encoding="utf-8")
        self.assertIn("<available_skills>", storage_access)
        self.assertIn("`read_skill`", storage_access)
        self.assertIn("`write_skill`", storage_access)
        self.assertNotIn("skill listing", storage_access.lower())
        self.assertNotIn("list_skills", storage_access)

    def test_robodojo_system_prompt_matches_move_and_calibration_contract(self) -> None:
        robodojo_sys = (PROMPTS_ROOT / "robodojo" / "system.md").read_text(encoding="utf-8")
        for expected in (
            "ARX X5",
            "position=[x, y, z]",
            "rotate={axis, angle_rad, frame}",
            "pose=[x, y, z, roll, pitch, yaw]",
            "gripper_opening_m",
            "opening_m",
            "capture_scene",
            'calibration.status == "unavailable"',
        ):
            self.assertIn(expected, robodojo_sys)
        for forbidden in ("reviewer", "actor overrides", "gripper_openings_m"):
            self.assertNotIn(forbidden, robodojo_sys.lower())


if __name__ == "__main__":
    unittest.main()
