"""Tests for Phase 2b: session.py -> runtime/* modular split (B1) and A4 removals."""

from __future__ import annotations

import unittest
from importlib.util import find_spec

from pydantic import ValidationError

import pi_rua
import pi_rua.runtime as runtime_pkg
from pi_rua.interfaces import assembly
from pi_rua.interfaces import session as interfaces_session
from pi_rua.interfaces.config import AgentConfig, SessionConfig, _base_runtime_defaults
from pi_rua.runtime import audit, runner
from pi_rua.runtime.agents import get_agent_backend, list_agent_backends
from pi_rua.runtime.context.prompt import Prompt, PromptContext, assemble_prompt


class RuntimeSplitAndA4Tests(unittest.TestCase):
    def test_layered_session_exports_preserve_identity(self) -> None:
        self.assertIs(pi_rua.Session, interfaces_session.Session)
        self.assertIs(pi_rua.run, interfaces_session.run_session)
        self.assertIs(runtime_pkg.close_resource, runner.close_resource)
        self.assertIs(runtime_pkg.finish_artifacts, runner.finish_artifacts)
        self.assertTrue(callable(assembly.assemble_session))
        self.assertTrue(callable(audit._write_effective_audit_artifacts))
        self.assertIsNone(find_spec("pi_rua.session"))

    def test_removed_backends_and_code_as_policy_are_absent_and_rejected(self) -> None:
        self.assertEqual(list_agent_backends(), ("claude_code", "codex", "pi_agent"))
        for removed_backend in ("gemini_cli", "opencode"):
            with self.assertRaises(ValueError):
                get_agent_backend(removed_backend)

        for removed_mod in (
            "pi_rua.runtime.agents.gemini_cli",
            "pi_rua.runtime.agents.opencode",
            "pi_rua.runtime.execution.code_as_policy",
            "pi_rua.runtime.context.code_as_policy",
        ):
            self.assertIsNone(find_spec(removed_mod), f"{removed_mod} should be deleted")

        defaults = _base_runtime_defaults()
        for key in defaults:
            self.assertFalse(key.startswith(("opencode_", "gemini_")), f"stale default key: {key}")

        with self.assertRaises(ValidationError):
            AgentConfig(model="m", opencode_binary="opencode")  # type: ignore[call-arg]
        with self.assertRaises(ValidationError):
            AgentConfig(model="m", gemini_binary="gemini")  # type: ignore[call-arg]
        with self.assertRaises(ValidationError):
            SessionConfig(integration="robouse", env_url="http://127.0.0.1:18760", interaction_mode="code_as_policy")  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            assemble_prompt(
                Prompt(user="u", system="s"),
                PromptContext(integration_name="robouse", task="t", interaction_mode="code_as_policy"),
            )

        with self.assertRaises(ValueError):
            runner._run_agent(
                None,
                model_config=None,
                context_config={},
                interaction_mode="code_as_policy",
            )


if __name__ == "__main__":
    unittest.main()
