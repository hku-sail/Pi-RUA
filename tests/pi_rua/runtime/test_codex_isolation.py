"""Validate native-skill isolation without a model or simulator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pi_rua.runtime.agents.codex.isolation import disable_native_skills, isolated_overrides


class IsolationTests(unittest.TestCase):
    def test_disables_all_discovered_skills_before_thread(self) -> None:
        calls: list[tuple[str, dict]] = []
        enabled = True

        def request(method: str, params: dict) -> dict:
            nonlocal enabled
            calls.append((method, params))
            if method == "skills/config/write":
                self.assertEqual(params, {"path": "/host/extra/SKILL.md", "enabled": False})
                enabled = False
                return {}
            return {"data": [{"skills": [{"name": "extra", "path": "/host/extra/SKILL.md", "enabled": enabled}]}]}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / ".codex"
            home.mkdir()
            disable_native_skills(SimpleNamespace(_client=SimpleNamespace(_request_raw=request)), str(root), home)
            self.assertEqual(json.loads((root / "codex_isolation.json").read_text())["active_native_skills"], 0)
        self.assertEqual([c[0] for c in calls], ["skills/list", "skills/config/write", "skills/list"])

    def test_failed_disabling_stops_before_model_thread(self) -> None:
        def request(method: str, params: dict) -> dict:
            return {"data": [{"skills": [{"path": "/extra/SKILL.md", "enabled": True}]}]}

        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            disable_native_skills(
                SimpleNamespace(_client=SimpleNamespace(_request_raw=request)), tmp, Path(tmp) / ".codex"
            )

    def test_bundled_and_automatic_instructions_disabled(self) -> None:
        overrides = isolated_overrides()
        self.assertIn("skills.bundled.enabled=false", overrides)
        self.assertIn("skills.include_instructions=false", overrides)
        self.assertIn("features.skill_search=false", overrides)

    def test_missing_discovery_is_not_treated_as_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            disable_native_skills(
                SimpleNamespace(_client=SimpleNamespace(_request_raw=lambda *args: {})), tmp, Path(tmp) / ".codex"
            )

    def test_sdk_worker_disables_skills_before_thread_start(self) -> None:
        from pi_rua.runtime.agents.codex.agent import CodexAgent

        calls: list[str] = []

        class FakeCodex:
            def __init__(self, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def thread_start(self, **kwargs):
                calls.append("thread")
                raise RuntimeError("fixture stops before generation")

        config = SimpleNamespace(cwd="/fixture/scratch", env={"CODEX_HOME": "/fixture/.codex"})
        with patch(
            "pi_rua.runtime.agents.codex.isolation.disable_native_skills",
            side_effect=lambda *args: calls.append("disable"),
        ):
            CodexAgent._run_sdk_session(SimpleNamespace(Codex=FakeCodex), config, {}, "test", 1, {}, None, isolated=True)
        self.assertEqual(calls, ["disable", "thread"])


if __name__ == "__main__":
    unittest.main()
