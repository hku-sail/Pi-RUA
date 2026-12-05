"""Tests for Architecture v2.2 Step 1a pre-move dependency decoupling."""

from __future__ import annotations

import ast
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import pi_rua
from pi_rua.core import constants as core_constants
from pi_rua.core import env as core_env
from pi_rua.core import integration_contracts as core_integration_contracts
from pi_rua.core import tool_contracts as core_tool_contracts
from pi_rua.core import version as core_version
from pi_rua.envs.adapters import base as integrations_base
from pi_rua.envs.adapters.robodojo import prompt as robodojo_prompt
from pi_rua.envs.deployment import manager as deployment_manager
from pi_rua.interfaces import config as cfg_mod
from pi_rua.interfaces import episode_entry
from pi_rua.runtime.context.prompt import get_prompts_dir
from pi_rua.runtime.tools import toolkit as tools_toolkit


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


class Step1aDecouplingTests(unittest.TestCase):
    def test_core_modules_have_no_forbidden_imports_and_preserve_reexport_identity(self) -> None:
        core_dir = Path(core_version.__file__).resolve().parent
        forbidden_external = {"numpy", "PIL", "fastapi", "openai", "anthropic", "claude_agent_sdk"}
        forbidden_internal = {
            "agents",
            "artifacts",
            "config",
            "context",
            "events",
            "execution",
            "integrations",
            "observation",
            "provider",
            "runtime",
            "services",
            "session",
            "skills",
            "telemetry",
            "tools",
        }
        for py_file in sorted(core_dir.glob("*.py")):
            imports = _imported_modules(py_file)
            for mod in imports:
                top = mod.split(".")[0]
                self.assertNotIn(top, forbidden_external, f"{py_file.name} imports forbidden {mod}")
                if mod.startswith("pi_rua."):
                    sub = mod.split(".")[1]
                    self.assertNotIn(sub, forbidden_internal, f"{py_file.name} imports upper layer {mod}")

        # Verify constants values for pi_rua cutover with legacy image ref fallback
        self.assertEqual(core_constants.MCP_SERVER_NAME, "pi_rua")
        self.assertEqual(core_constants.MCP_TOOL_PREFIX, "mcp__pi_rua__")
        self.assertEqual(core_constants.MCP_CALL_ID_META_KEY, "pi_rua/call_id")
        self.assertEqual(core_constants.CLAUDE_CALL_ID_FIELD, "_pi_rua_tool_use_id")
        self.assertEqual(core_constants.IMAGE_REF_KEY, "$pi_rua_image")
        self.assertEqual(core_constants.LEGACY_IMAGE_REF_KEY, "$uni_robot_agent_image")
        self.assertEqual(core_constants.IMAGE_REF_KEYS, ("$pi_rua_image", "$uni_robot_agent_image"))

        # Re-export identity checks
        self.assertEqual(pi_rua.__version__, core_version.__version__)
        self.assertIs(cfg_mod.runtime_env, core_env.runtime_env)
        self.assertIs(cfg_mod.public_config, core_env.public_config)
        self.assertIs(cfg_mod._positive, core_env._positive)
        self.assertIs(cfg_mod._nonnegative, core_env._nonnegative)

        for name in (
            "ToolDef",
            "ImageAttachment",
            "ToolOutput",
            "ToolProvider",
            "ToolSpec",
            "schema",
            "constraint_summary",
        ):
            self.assertIs(getattr(tools_toolkit, name), getattr(core_tool_contracts, name))

        for name in (
            "IntegrationOptions",
            "IntegrationSpec",
            "IntegrationContext",
            "NON_ACCEPTED_FAILURE_CATEGORIES",
            "EpisodeOutcome",
            "IntegrationSession",
        ):
            self.assertIs(
                getattr(integrations_base, name),
                getattr(core_integration_contracts, name),
            )

        # core/events.py no longer imports runtime.tools.toolkit even under TYPE_CHECKING
        events_core_path = Path(pi_rua.__file__).resolve().parent / "core" / "events.py"
        events_imports = _imported_modules(events_core_path)
        self.assertNotIn("pi_rua.runtime.tools.toolkit", events_imports)
        self.assertIn("pi_rua.core.tool_contracts", events_imports)

    def test_prompt_resources_avoid_parents_depth_and_robodojo_upward_import(self) -> None:
        prompts_dir = get_prompts_dir()
        self.assertTrue(prompts_dir.is_dir())
        self.assertTrue((prompts_dir / "runtime" / "tool_calling.md").is_file())
        self.assertFalse((prompts_dir / "runtime" / "common_core.md").exists())
        self.assertFalse((prompts_dir / "runtime" / "common.md").exists())
        self.assertTrue(robodojo_prompt.REQUIREMENTS_PATH.is_file())
        self.assertEqual(robodojo_prompt.load_task_requirements("make_kong"), "")

        pkg_root = Path(pi_rua.__file__).resolve().parent
        for rel in ("runtime/context/prompt.py", "envs/adapters/robodojo/prompt.py"):
            src = (pkg_root / rel).read_text(encoding="utf-8")
            self.assertNotIn("parents[", src, f"{rel} should not hardcode Path(__file__).parents[N]")

        # Fresh subprocess: context.prompt does NOT eagerly import integrations.robodojo.prompt;
        # load_integration("robodojo") registers the RoboDojo prompt builder on demand.
        code = (
            "import sys; "
            "from pi_rua.runtime.context.prompt import get_prompt_builder, list_prompt_builders; "
            "default_builder = get_prompt_builder('*'); "
            "assert get_prompt_builder('robodojo') is default_builder; "
            "assert 'pi_rua.envs.adapters.robodojo.prompt' not in sys.modules; "
            "assert 'robodojo' not in list_prompt_builders(); "
            "from pi_rua.envs.adapters import load_integration; "
            "load_integration('robodojo'); "
            "assert 'robodojo' in list_prompt_builders(); "
            "assert get_prompt_builder('robodojo') is not default_builder"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"Prompt decoupling check failed:\n{proc.stderr}")

    def test_deployment_manager_decoupled_from_config_and_session(self) -> None:
        mgr_path = Path(deployment_manager.__file__).resolve()
        mgr_imports = _imported_modules(mgr_path)
        for forbidden in (
            "pi_rua.interfaces.config",
            "pi_rua.session",
            "pi_rua.interfaces.session",
            "pi_rua.interfaces.episode_entry",
        ):
            self.assertNotIn(forbidden, mgr_imports)
        self.assertFalse(hasattr(deployment_manager, "evaluator_entry"))
        self.assertTrue(callable(episode_entry.evaluator_entry))

        with self.assertRaises(ValueError):
            deployment_manager.run_local(SimpleNamespace(_episode_run_spec=object()))


if __name__ == "__main__":
    unittest.main()
