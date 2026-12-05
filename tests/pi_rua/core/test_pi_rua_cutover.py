"""Unit tests for Architecture v2.2 Step 2b (uni_robot_agent -> pi_rua cutover & fallbacks)."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pi_rua.core import constants as core_constants
from pi_rua.core.env import runtime_env
from pi_rua.core.resolver import resolve_harness
from pi_rua.core.version import __version__
from pi_rua.envs.deployment import runtime as dep_runtime
from pi_rua.envs.deployment.setup import validate_runtime_wheel
from pi_rua.runtime.audit import _write_effective_audit_artifacts
from pi_rua.runtime.context.history import DEFAULT_IMAGE_TOKENS, _is_image_dict, estimate_tokens
from pi_rua.runtime.context.memory.evidence import _image_hash
from pi_rua.runtime.context.prompt import Prompt
from pi_rua.runtime.telemetry.logging import get_logger


class PiRuaCutoverTests(unittest.TestCase):
    def test_runtime_env_prefers_pi_rua_and_falls_back_to_uni_robot_agent(self) -> None:
        with patch.dict(
            os.environ,
            {
                "PI_RUA_TEST_KEY": "new-val",
                "UNI_ROBOT_AGENT_TEST_KEY": "old-val",
            },
            clear=False,
        ):
            self.assertEqual(runtime_env("TEST_KEY"), "new-val")

        env_only_legacy = dict(os.environ)
        env_only_legacy.pop("PI_RUA_TEST_KEY", None)
        env_only_legacy["UNI_ROBOT_AGENT_TEST_KEY"] = "old-val"
        with patch.dict(os.environ, env_only_legacy, clear=True):
            self.assertEqual(runtime_env("TEST_KEY"), "old-val")

        env_none = dict(os.environ)
        env_none.pop("PI_RUA_TEST_KEY", None)
        env_none.pop("UNI_ROBOT_AGENT_TEST_KEY", None)
        with patch.dict(os.environ, env_none, clear=True):
            self.assertEqual(runtime_env("TEST_KEY", "fallback"), "fallback")
            self.assertIsNone(runtime_env("TEST_KEY"))

    def test_cache_root_legacy_fallback_and_precedence(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"PI_RUA_CACHE_DIR", "UNI_ROBOT_AGENT_CACHE_DIR"}
        }
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            legacy_dir = fake_home / ".cache" / "uni-robot-agent"
            new_dir = fake_home / ".cache" / "pi-rua"
            legacy_dir.mkdir(parents=True)

            with (
                patch.dict(os.environ, clean_env, clear=True),
                patch.object(Path, "home", return_value=fake_home),
                patch.object(dep_runtime, "_LEGACY_CACHE_HINT_LOGGED", False),
            ):
                with self.assertLogs("pi_rua.deployment", level=logging.INFO) as logs:
                    resolved_first = dep_runtime.cache_root(SimpleNamespace(cache_dir=None))
                self.assertEqual(resolved_first, legacy_dir.resolve())
                self.assertEqual(len(logs.output), 1)
                self.assertIn("uni-robot-agent", logs.output[0])
                self.assertIn("pi-rua", logs.output[0])

                # Second call logs nothing (one-time hint).
                resolved_second = dep_runtime.cache_root(SimpleNamespace(cache_dir=None))
                self.assertEqual(resolved_second, legacy_dir.resolve())

                # Once ~/.cache/pi-rua exists, it takes precedence over ~/.cache/uni-robot-agent.
                new_dir.mkdir(parents=True)
                self.assertEqual(dep_runtime.cache_root(SimpleNamespace(cache_dir=None)), new_dir.resolve())

                # Explicit env vars override default/legacy directories (PI_RUA_CACHE_DIR > UNI_ROBOT_AGENT_CACHE_DIR).
                with patch.dict(os.environ, {"UNI_ROBOT_AGENT_CACHE_DIR": str(Path(tmp) / "env_old")}):
                    self.assertEqual(
                        dep_runtime.cache_root(SimpleNamespace(cache_dir=None)),
                        (Path(tmp) / "env_old").resolve(),
                    )
                    with patch.dict(os.environ, {"PI_RUA_CACHE_DIR": str(Path(tmp) / "env_new")}):
                        self.assertEqual(
                            dep_runtime.cache_root(SimpleNamespace(cache_dir=None)),
                            (Path(tmp) / "env_new").resolve(),
                        )

                # Explicit cache_dir beats env vars.
                explicit = Path(tmp) / "explicit_cache"
                self.assertEqual(dep_runtime.cache_root(SimpleNamespace(cache_dir=explicit)), explicit.resolve())

    def test_history_and_evidence_dual_read_pi_rua_and_legacy_image_refs(self) -> None:
        self.assertEqual(core_constants.IMAGE_REF_KEY, "$pi_rua_image")
        self.assertEqual(core_constants.LEGACY_IMAGE_REF_KEY, "$uni_robot_agent_image")
        self.assertEqual(
            core_constants.IMAGE_REF_KEYS,
            ("$pi_rua_image", "$uni_robot_agent_image"),
        )

        for key in ("$pi_rua_image", "$uni_robot_agent_image"):
            with self.subTest(image_ref_key=key):
                direct_ref = {key: "images/frame_deadbeef.png", "media_type": "image/png", "size": 1234}
                self.assertTrue(_is_image_dict(direct_ref))
                self.assertEqual(estimate_tokens(direct_ref), DEFAULT_IMAGE_TOKENS)

                nested_gemini = {
                    "mimeType": "image/png",
                    "image_url": direct_ref,
                }
                self.assertTrue(_is_image_dict(nested_gemini))
                self.assertEqual(estimate_tokens(nested_gemini), DEFAULT_IMAGE_TOKENS)

                evidence_part = {"type": "input_image", "image_url": direct_ref}
                self.assertEqual(_image_hash(evidence_part), "frame_deadbeef")

                wrapped_part = {"type": "input_image", "image_url": {"url": direct_ref}}
                self.assertEqual(_image_hash(wrapped_part), "frame_deadbeef")

    def test_audit_writes_pi_rua_version_in_effective_harness_provenance(self) -> None:
        resolved = resolve_harness(
            {
                "schema_version": 2,
                "name": "audit_provenance_test",
                "skills": {"enabled": False},
                "sensors": {"cameras": ["agentview", "robot0_eye_in_hand"], "image_size": 320},
            },
            model={"provider_profile": "passthrough.responses"},
        )
        bundle = SimpleNamespace(resolved=resolved, harness_sha256="sha-test")
        schemas = [{"name": n} for n in resolved.mcp_tools.enabled_tool_names()]
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "sess"
            (sdir / "scratch").mkdir(parents=True)
            _write_effective_audit_artifacts(
                harness_bundle=bundle,
                session=SimpleNamespace(episode=None),
                session_dir=sdir,
                final_schemas=schemas,
                assembled_prompt=Prompt(user="u", system="clean"),
                allow_storage_access=False,
            )
            effective = json.loads((sdir / "effective_harness.json").read_text(encoding="utf-8"))
            self.assertEqual(effective["provenance"]["pi_rua_version"], __version__)
            self.assertNotIn("uni_robot_agent_version", effective["provenance"])

    def test_logger_namespace_and_runtime_wheel_validation(self) -> None:
        log = get_logger("cutover_check")
        self.assertEqual(log.name, "pi_rua.cutover_check")

        with tempfile.TemporaryDirectory() as tmp:
            good_whl = Path(tmp) / "pi_rua_runtime-0.0.0-py3-none-any.whl"
            with zipfile.ZipFile(good_whl, "w") as zf:
                zf.writestr(
                    "pi_rua_runtime-0.0.0.dist-info/METADATA",
                    f"Name: pi-rua-runtime\nVersion: {__version__}\n",
                )
            validate_runtime_wheel(good_whl)

            legacy_whl = Path(tmp) / "uni_robot_agent_runtime-0.0.0-py3-none-any.whl"
            with zipfile.ZipFile(legacy_whl, "w") as zf:
                zf.writestr(
                    "uni_robot_agent_runtime-0.0.0.dist-info/METADATA",
                    f"Name: uni-robot-agent-runtime\nVersion: {__version__}\n",
                )
            with self.assertRaisesRegex(ValueError, "pi-rua-runtime"):
                validate_runtime_wheel(legacy_whl)


if __name__ == "__main__":
    unittest.main()
