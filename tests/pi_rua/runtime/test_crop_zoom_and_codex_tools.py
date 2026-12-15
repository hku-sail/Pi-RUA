"""Tests for native crop_zoom ROI tool and Codex shell/view_image disabling."""

from __future__ import annotations

import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from pi_rua.core.contracts import RequestRejected
from pi_rua.embodied.perception.perception import crop_zoom
from pi_rua.embodied.perception.provider import SceneTools
from pi_rua.runtime.agents.codex.agent import _sdk_config_overrides
from pi_rua.runtime.artifacts.store import ArtifactStore
from pi_rua.runtime.context.prompt import Prompt, PromptContext, assemble_prompt


class _FakeMirror:
    def __init__(self, store: ArtifactStore, rgb_bytes: bytes):
        self.store = store
        self.ref = store.put_bytes(rgb_bytes, "image/png")

    def mirror_ref(self, item):
        return self.ref

    def local_path(self, item):
        return Path("/tmp/fake.png")


class _FakeEnv:
    def __init__(self, manifest: dict):
        self._manifest = manifest

    def snapshot(self, snapshot_id: str):
        if snapshot_id != self._manifest["snapshot_id"]:
            raise RequestRejected("Unknown snapshot")
        return self._manifest


class CropZoomAndCodexTests(unittest.TestCase):
    def _make_episode(self, tmp_dir: Path, *, width: int = 320, height: int = 320):
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[40:120, 60:140] = [20, 120, 220]
        buf = BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        rgb_bytes = buf.getvalue()

        artifacts = ArtifactStore(tmp_dir)
        mirror = _FakeMirror(artifacts, rgb_bytes)
        manifest = {
            "snapshot_id": "snap_001",
            "state_version": 7,
            "captured_at": 1.0,
            "state": {},
            "cameras": {
                "agentview": {
                    "image_size": [height, width],
                    "rgb": mirror.ref,
                    "calibration": {"status": "valid"},
                }
            },
        }
        cam_desc = SimpleNamespace(name="agentview", has_depth=False, has_calibration=True)
        desc = SimpleNamespace(
            protocol_version="v1",
            environment=SimpleNamespace(cameras=[cam_desc], metadata={}),
        )
        return SimpleNamespace(
            description=desc,
            env=_FakeEnv(manifest),
            artifacts=artifacts,
            artifact_mirror=mirror,
            invoke=lambda fn, **kw: fn(**kw),
        )

    def test_crop_zoom_magnifies_roi_and_validates_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep = self._make_episode(Path(tmp))
            try:
                out = crop_zoom(
                    ep,
                    snapshot_id="snap_001",
                    camera="agentview",
                    box_xyxy=[60, 40, 140, 120],
                    draw_grid=True,
                )
                self.assertEqual(len(out.images), 1)
                self.assertEqual(out.images[0].name, "crop_zoom_agentview")
                self.assertEqual(out.extra["crop_box_xyxy"], [60, 40, 140, 120])
                self.assertEqual(out.extra["source_image_size_wh"], [320, 320])
                self.assertEqual(out.extra["zoomed_image_size_wh"], [320, 320])
                self.assertTrue(out.extra["draw_grid"])
                with Image.open(BytesIO(out.images[0].data)) as im:
                    self.assertEqual(im.size, (320, 320))

                # Aspect-ratio preservation for rectangular box (100x50 -> 320x160 [W, H])
                rect = crop_zoom(
                    ep,
                    snapshot_id="snap_001",
                    camera="agentview",
                    box_xyxy=[0, 0, 100, 50],
                    draw_grid=False,
                )
                self.assertEqual(rect.extra["zoomed_image_size_wh"], [320, 160])

                with self.assertRaises(RequestRejected):
                    crop_zoom(ep, snapshot_id="snap_001", camera="agentview", box_xyxy=[0, 0, 4, 4])
                with self.assertRaises(RequestRejected):
                    crop_zoom(ep, snapshot_id="snap_001", camera="agentview", box_xyxy=[300, 0, 340, 40])
            finally:
                ep.artifacts.close()

    def test_crop_zoom_batch_boxes_multi_camera_and_atomic_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep = self._make_episode(Path(tmp))
            try:
                # Add a second camera to the manifest and description
                ep.env._manifest["cameras"]["wrist"] = dict(ep.env._manifest["cameras"]["agentview"])
                ep.description.environment.cameras.append(
                    SimpleNamespace(name="wrist", has_depth=False, has_calibration=True)
                )

                # Batch via Python helper: mixed dict + bare box with default camera/draw_grid
                out = crop_zoom(
                    ep,
                    snapshot_id="snap_001",
                    camera="agentview",
                    draw_grid=True,
                    boxes=[
                        {"box_xyxy": [0, 0, 100, 100]},
                        {"camera": "wrist", "box_xyxy": [40, 40, 160, 120], "draw_grid": False},
                        [100, 100, 220, 220],
                    ],
                )
                self.assertEqual(len(out.images), 3)
                self.assertEqual(
                    out.extra["image_cameras"],
                    ["crop_zoom_1_agentview", "crop_zoom_2_wrist", "crop_zoom_3_agentview"],
                )
                self.assertEqual(len(out.extra["crops"]), 3)
                self.assertEqual(out.extra["crops"][0]["camera"], "agentview")
                self.assertTrue(out.extra["crops"][0]["draw_grid"])
                self.assertEqual(out.extra["crops"][1]["camera"], "wrist")
                self.assertFalse(out.extra["crops"][1]["draw_grid"])
                self.assertEqual(out.extra["crops"][2]["crop_box_xyxy"], [100, 100, 220, 220])
                with Image.open(BytesIO(out.images[1].data)) as im:
                    self.assertEqual(im.size, (320, 213))

                # Atomic validation: 2nd box invalid must not persist artifact for 1st box
                put_calls: list[int] = []
                orig_put = ep.artifacts.put_bytes

                def _counting_put(*a, **kw):
                    put_calls.append(1)
                    return orig_put(*a, **kw)

                ep.artifacts.put_bytes = _counting_put
                with self.assertRaises(RequestRejected):
                    crop_zoom(
                        ep,
                        snapshot_id="snap_001",
                        camera="agentview",
                        boxes=[
                            {"box_xyxy": [0, 0, 100, 100]},
                            {"box_xyxy": [300, 0, 340, 40]},
                        ],
                    )
                self.assertEqual(len(put_calls), 0)

                # Invalid combinations & batch limits
                with self.assertRaises(RequestRejected):
                    crop_zoom(ep, snapshot_id="snap_001", camera="agentview")
                with self.assertRaises(RequestRejected):
                    crop_zoom(
                        ep,
                        snapshot_id="snap_001",
                        camera="agentview",
                        box_xyxy=[0, 0, 80, 80],
                        boxes=[[0, 0, 80, 80]],
                    )
                with self.assertRaises(RequestRejected):
                    crop_zoom(
                        ep,
                        snapshot_id="snap_001",
                        camera="agentview",
                        boxes=[[0, 0, 40, 40]] * 5,
                    )

                # Default SceneTools hides `boxes` from schema & description and rejects batch calls
                import json

                from pydantic import ValidationError

                scene_default = SceneTools(ep, crop_zoom_enabled=True)
                crop_default = next(t for t in scene_default.get_tools() if t.name == "crop_zoom")
                default_props = crop_default.spec["input_schema"]["properties"]
                self.assertNotIn("boxes", default_props)
                self.assertIn("box_xyxy", default_props)
                self.assertIn("camera", crop_default.spec["input_schema"]["required"])
                self.assertIn("box_xyxy", crop_default.spec["input_schema"]["required"])
                self.assertNotIn("boxes", crop_default.spec["description"])
                with self.assertRaises(ValidationError):
                    crop_default.args_model(
                        snapshot_id="snap_001",
                        camera="agentview",
                        boxes=[[10, 10, 90, 90]],
                    )
                with self.assertRaises(RequestRejected):
                    scene_default.crop_zoom(
                        snapshot_id="snap_001",
                        camera="agentview",
                        boxes=[[10, 10, 90, 90]],
                    )

                # Explicit opt-in exposes `boxes` with flat JSON schema (zero anyOf/$defs)
                scene = SceneTools(ep, crop_zoom_enabled=True, crop_zoom_batch_boxes=True)
                crop_tool = next(t for t in scene.get_tools() if t.name == "crop_zoom")
                schema_json = json.dumps(crop_tool.spec["input_schema"])
                self.assertIn("boxes", crop_tool.spec["input_schema"]["properties"])
                self.assertIn("boxes", crop_tool.spec["description"])
                self.assertNotIn('"anyOf"', schema_json)
                self.assertNotIn('"$defs"', schema_json)
                self.assertNotIn('"$ref"', schema_json)

                parsed_batch = crop_tool.args_model(
                    snapshot_id="snap_001",
                    boxes=[
                        {"camera": "agentview", "box_xyxy": [10, 10, 90, 90], "draw_grid": True},
                        {"camera": "wrist", "box_xyxy": [20, 20, 100, 100]},
                    ],
                )
                tool_out = scene.crop_zoom(**parsed_batch.__dict__)
                self.assertEqual(len(tool_out.images), 2)
                self.assertEqual(tool_out.extra["crops"][1]["camera"], "wrist")

                # Bare box shorthand accepted via before-validator while keeping schema flat
                parsed_bare = crop_tool.args_model(
                    snapshot_id="snap_001",
                    camera="agentview",
                    boxes=[[10, 10, 90, 90], [20, 20, 100, 100]],
                )
                bare_out = scene.crop_zoom(**parsed_bare.__dict__)
                self.assertEqual(len(bare_out.images), 2)

                # Harness config opt-in & fingerprint-preserving bool serialization
                from pi_rua.core.spec import CropZoomToolConfig, McpToolsPolicy

                mcp_default = McpToolsPolicy.model_validate({"crop_zoom": True})
                self.assertTrue(bool(mcp_default.crop_zoom))
                self.assertFalse(mcp_default.crop_zoom.batch_boxes)
                self.assertIs(mcp_default.model_dump(mode="json")["crop_zoom"], True)

                mcp_disabled = McpToolsPolicy.model_validate({"crop_zoom": False})
                self.assertFalse(bool(mcp_disabled.crop_zoom))
                self.assertIs(mcp_disabled.model_dump(mode="json")["crop_zoom"], False)

                mcp_batch = McpToolsPolicy.model_validate(
                    {"crop_zoom": {"enabled": True, "batch_boxes": True}}
                )
                self.assertTrue(bool(mcp_batch.crop_zoom))
                self.assertTrue(mcp_batch.crop_zoom.batch_boxes)
                self.assertEqual(
                    mcp_batch.model_dump(mode="json")["crop_zoom"],
                    {"enabled": True, "batch_boxes": True},
                )
                scene_from_cfg = SceneTools(ep, mcp_tools=mcp_batch)
                self.assertTrue(scene_from_cfg.crop_zoom_batch_boxes)
                self.assertIn(
                    "boxes",
                    next(t for t in scene_from_cfg.get_tools() if t.name == "crop_zoom").spec["input_schema"]["properties"],
                )
                scene_default_from_cfg = SceneTools(ep, mcp_tools=mcp_default)
                self.assertFalse(scene_default_from_cfg.crop_zoom_batch_boxes)
                self.assertNotIn(
                    "boxes",
                    next(t for t in scene_default_from_cfg.get_tools() if t.name == "crop_zoom").spec["input_schema"]["properties"],
                )
                with self.assertRaises(ValidationError):
                    CropZoomToolConfig.model_validate({"enabled": False, "batch_boxes": True})

                with self.assertRaises(RequestRejected):
                    crop_zoom(ep, snapshot_id="snap_001", camera="agentview", box_xyxy=[0, 0, float("inf"), 40])

                with self.assertRaises(ValueError):
                    crop_tool.args_model(snapshot_id="snap_001", boxes=[{"box_xyxy": [10, 10, 90, 90]}])
                with self.assertRaises(ValueError):
                    crop_tool.args_model(snapshot_id="snap_001", box_xyxy=[10, 10, 90, 90])
                with self.assertRaises(ValueError):
                    crop_tool.args_model(
                        snapshot_id="snap_001",
                        camera="agentview",
                        box_xyxy=[10, 10, 90, 90],
                        boxes=[[10, 10, 90, 90]],
                    )
            finally:
                ep.artifacts.close()

    def test_scene_tools_visibility_toggle(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep = self._make_episode(Path(tmp))
            try:
                off = SceneTools(ep, crop_zoom_enabled=False)
                on = SceneTools(ep, crop_zoom_enabled=True)
                self.assertNotIn("crop_zoom", [t.name for t in off.get_tools()])
                self.assertIn("crop_zoom", [t.name for t in on.get_tools()])
            finally:
                ep.artifacts.close()

    def test_codex_overrides_and_prompt_omits_storage_access_when_shell_disabled(self):
        overrides = _sdk_config_overrides(
            "http://127.0.0.1:9999/mcp/",
            "high",
            10800,
            shell_tools=False,
        )
        self.assertIn("features.shell_tool=false", overrides)
        self.assertIn("features.unified_exec=false", overrides)
        self.assertIn("features.view_image=false", overrides)
        self.assertFalse(any(o.startswith("model_context_window=") for o in overrides))
        self.assertFalse(any(o.startswith("model_auto_compact_token_limit=") for o in overrides))

        ctx_overrides = _sdk_config_overrides(
            "http://127.0.0.1:9999/mcp/",
            "high",
            10800,
            context_window=1048576,
            auto_compact_token_limit=943718,
        )
        self.assertIn("model_context_window=1048576", ctx_overrides)
        self.assertIn("model_auto_compact_token_limit=943718", ctx_overrides)
        with self.assertRaises(ValueError):
            _sdk_config_overrides("http://127.0.0.1:9999/mcp/", "high", context_window=0)
        with self.assertRaises(ValueError):
            _sdk_config_overrides("http://127.0.0.1:9999/mcp/", "high", context_window=True)
        with self.assertRaises(ValueError):
            _sdk_config_overrides("http://127.0.0.1:9999/mcp/", "high", auto_compact_token_limit=-1)

        from pi_rua.runtime.agents.codex.config import CodexConfig
        opts = CodexConfig.config_options(
            SimpleNamespace(
                codex_isolated=True,
                reasoning_effort="high",
                _api_key=None,
                mcp_timeout_s=10800,
                mcp_parallel_dispatch=False,
                codex_base_prompt="robot",
                codex_web_search="disabled",
                codex_shell_tools=False,
                agent_python=None,
                codex_context_window=1048576,
                codex_auto_compact_token_limit=943718,
            )
        )
        self.assertEqual(opts["context_window"], 1048576)
        self.assertEqual(opts["auto_compact_token_limit"], 943718)

        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp)
            p_no_shell = assemble_prompt(
                Prompt(user="Task: test", system="Base"),
                PromptContext(integration_name="robouse", task="test", session_dir=sdir, codex_shell_tools=False),
            )
            self.assertNotIn("/scratch", p_no_shell.system)
            self.assertTrue((sdir / "effective_prompt.md").is_file())

            p_with_shell = assemble_prompt(
                Prompt(user="Task: test", system="Base"),
                PromptContext(integration_name="robouse", task="test", session_dir=sdir, codex_shell_tools=True),
            )
            self.assertIn("/scratch", p_with_shell.system)

    def test_codex_model_catalog_json_sets_real_1m_context_window(self) -> None:
        import json

        from pi_rua.runtime.agents.codex.agent import _write_model_catalog_json

        with tempfile.TemporaryDirectory() as tmp:
            p = _write_model_catalog_json(
                Path(tmp) / "codex_model_catalog.json",
                model="deepseek-flash",
                context_window=1048576,
                auto_compact_token_limit=None,
                default_reasoning_effort="high",
            )
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(len(data["models"]), 1)
            entry = data["models"][0]
            self.assertEqual(entry["slug"], "deepseek-flash")
            self.assertEqual(entry["context_window"], 1048576)
            self.assertEqual(entry["max_context_window"], 1048576)
            self.assertEqual(entry["auto_compact_token_limit"], 943718)
            self.assertEqual(entry["default_reasoning_level"], "high")

    def test_unified_model_context_spec_translates_per_agent_backend(self) -> None:
        from pi_rua.runtime.agents.claude_code.config import ClaudeConfig
        from pi_rua.runtime.agents.claude_code.sdk_compat import context_env
        from pi_rua.runtime.agents.runtime import ModelContextSpec, resolve_model_context_spec

        # 1. Unified resolution + legacy fallback + conflict rejection
        spec_u = resolve_model_context_spec(SimpleNamespace(model_context_window=1048576, model_auto_compact_token_limit=None))
        self.assertEqual(spec_u.context_window, 1048576)
        self.assertEqual(spec_u.resolved_auto_compact_limit(), 943718)

        spec_legacy = resolve_model_context_spec(SimpleNamespace(codex_context_window=512000, codex_auto_compact_token_limit=400000))
        self.assertEqual(spec_legacy, ModelContextSpec(context_window=512000, auto_compact_token_limit=400000))

        with self.assertRaises(ValueError):
            resolve_model_context_spec(SimpleNamespace(model_context_window=1048576, codex_context_window=272000))
        with self.assertRaises(ValueError):
            ModelContextSpec(context_window=100000, auto_compact_token_limit=200000)
        with self.assertRaises(ValueError):
            resolve_model_context_spec(SimpleNamespace(agent_backend="claude_code", codex_context_window=1048576))
        self.assertEqual(ModelContextSpec(context_window=1).resolved_auto_compact_limit(), 1)

        # 2. Claude Code adapter translation
        c_opts = ClaudeConfig.config_options(
            SimpleNamespace(
                _api_key="k",
                claude_max_budget_usd=None,
                claude_effort="high",
                model_context_window=1048576,
                model_auto_compact_token_limit=None,
            )
        )
        self.assertEqual(c_opts["context_window"], 1048576)
        c_env = context_env(
            context_window=c_opts["context_window"],
            auto_compact_token_limit=c_opts["auto_compact_token_limit"],
        )
        self.assertEqual(c_env["CLAUDE_CODE_TOTAL_TOKENS_REMINDER"], "off")
        self.assertEqual(c_env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "1048576")
        self.assertEqual(c_env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"], "943718")


if __name__ == "__main__":
    unittest.main()
