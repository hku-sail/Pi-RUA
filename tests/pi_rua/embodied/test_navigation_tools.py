"""Unit tests for NavigationToolConfig, NavigationTools post-step RGB/visual progress, and NAVIGATION_SKILL_RULES."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import yaml
from PIL import Image
from pydantic import ValidationError

from pi_rua.core.contracts import ProtocolError
from pi_rua.core.resolver import resolve_harness
from pi_rua.embodied.guidance.skill_router import SkillRouter
from pi_rua.embodied.guidance.skills import SkillTools
from pi_rua.embodied.navigation import (
    NAVIGATION_SKILL_RULES,
    NavigationToolConfig,
    NavigationTools,
)
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.envs.adapters.prepared_episode import Episode
from pi_rua.envs.services.environment.client import EnvironmentRequestError
from pi_rua.runtime.artifacts.assets import RESOLVED_HARNESS_FILENAME, freeze_assets, load_and_verify_bundle
from pi_rua.runtime.tools.toolkit import Toolkit, ToolOutput

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
VLN_MINIMAL_EXPECTED_SHA256 = "f846b2de009d3b40ebfd76a906c5cec98df92df04669502b91eeb463be471b5c"


def _write_solid_png(path: Path, rgb: tuple[int, int, int], *, size: tuple[int, int] = (16, 16)) -> str:
    arr = np.full((size[1], size[0], 3), rgb, dtype=np.uint8)
    Image.fromarray(arr).save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_snapshot(state_version: int, image_path: Path, sha256: str) -> dict:
    return {
        "snapshot_id": f"snap-{state_version}",
        "state_version": state_version,
        "cameras": {
            "ego": {
                "rgb": {"sha256": sha256, "path": str(image_path)},
                "image_size": [16, 16],
            }
        },
    }


class _FakeState:
    def __init__(self, *, native_steps: int = 0, state_version: int = 0, ended: bool = False, stop_reason: str = ""):
        self.native_steps = native_steps
        self.state_version = state_version
        self.ended = ended
        self.metadata = {"stop_reason": stop_reason} if stop_reason else {}

    def model_copy(self, deep: bool = False):
        return _FakeState(
            native_steps=self.native_steps,
            state_version=self.state_version,
            ended=self.ended,
            stop_reason=self.metadata.get("stop_reason", ""),
        )

    def model_dump(self, mode: str = "json") -> dict:
        return {
            "native_steps": self.native_steps,
            "state_version": self.state_version,
            "ended": self.ended,
            "metadata": dict(self.metadata),
        }


class _FakeNavEnv:
    """Deterministic scripted navigation env returning configurable RGB frames per step."""

    def __init__(
        self,
        tmp_dir: Path,
        *,
        initial_rgb: tuple[int, int, int] = (50, 50, 50),
        max_steps: int = 200,
    ) -> None:
        self.tmp_dir = tmp_dir
        self.max_steps = max_steps
        self.uncertain = False
        self.step_calls: list[int] = []
        self.capture_calls: int = 0
        self.finish_calls: list[dict] = []
        self._native_steps = 0
        self._state_version = 0
        self._frame_seq = 0
        self.step_script: list[dict] = []
        self.capture_error: Exception | None = None
        self.capture_rgb: tuple[int, int, int] = initial_rgb
        self.current_rgb: tuple[int, int, int] = initial_rgb
        self._initial_snap = self._build_snapshot(0, initial_rgb)

    def _build_snapshot(
        self,
        state_version: int,
        rgb: tuple[int, int, int],
        *,
        size: tuple[int, int] = (16, 16),
        override_sha: str | None = None,
        missing_file: bool = False,
    ) -> dict:
        self._frame_seq += 1
        path = self.tmp_dir / f"ego_{self._frame_seq}.png"
        if missing_file:
            sha = override_sha or f"missing-{self._frame_seq}"
        else:
            sha = _write_solid_png(path, rgb, size=size)
            if override_sha is not None:
                sha = override_sha
        return _make_snapshot(state_version, path, sha)

    def step(self, req):
        action = int(req.command.values[0])
        self.step_calls.append(action)
        self._native_steps += 1
        self._state_version += 1
        script = self.step_script.pop(0) if self.step_script else {}

        ended = bool(script.get("ended", False))
        stop_reason = script.get("stop_reason", "")
        if action == 0:
            ended = True
            stop_reason = stop_reason or "stop_action"
        elif self._native_steps >= self.max_steps:
            ended = True
            stop_reason = stop_reason or "budget_exhausted"

        if "rgb" in script:
            self.current_rgb = script["rgb"]
            self.capture_rgb = self.current_rgb

        if script.get("omit_snapshot"):
            snap = None
        else:
            snap = self._build_snapshot(
                self._state_version,
                self.current_rgb,
                size=script.get("size", (16, 16)),
                override_sha=script.get("override_sha"),
                missing_file=bool(script.get("missing_file", False)),
            )

        return SimpleNamespace(
            state_after=_FakeState(
                native_steps=self._native_steps,
                state_version=self._state_version,
                ended=ended,
                stop_reason=stop_reason,
            ),
            feedback={},
            snapshot=snap,
            artifact_error=script.get("artifact_error"),
        )

    def capture(self, req):
        self.capture_calls += 1
        if self.capture_error is not None:
            raise self.capture_error
        return self._build_snapshot(self._state_version, self.capture_rgb)

    def finish(self, req):
        self.finish_calls.append({"reason": req.reason, "status": req.status})
        return {"outcome": {"task_success": True}}


def _make_fake_episode(env: _FakeNavEnv) -> Episode:
    ep = object.__new__(Episode)
    ep.env = env
    ep.description = SimpleNamespace(
        integration="habitat",
        metadata={},
        environment=SimpleNamespace(max_episode_steps=env.max_steps),
    )
    ep.output = env.tmp_dir
    ep.latest_snapshot = env._initial_snap
    ep.state = _FakeState(native_steps=0, state_version=0, ended=False)
    ep.latest_feedback = None
    ep.recent_observations = []
    ep.finished = False
    ep.outcome = None
    ep.finish_request = None
    ep.storage_errors = {}
    ep.instruction = "Walk forward."
    ep.image_paths = lambda manifest: {  # type: ignore[method-assign]
        cam: str(item["rgb"]["path"]) for cam, item in manifest["cameras"].items()
    }
    return ep


class NavigationToolConfigTests(unittest.TestCase):
    def test_validation_immutability_and_serialization(self) -> None:
        cfg_default = NavigationToolConfig()
        self.assertFalse(cfg_default.enabled)
        self.assertFalse(cfg_default.observe_after_step)
        self.assertFalse(cfg_default.visual_progress)
        self.assertEqual(cfg_default.stagnant_mae_threshold, 2.5)
        self.assertIs(cfg_default.model_dump(mode="json"), False)
        self.assertIs(NavigationToolConfig(enabled=True).model_dump(mode="json"), True)

        # Frozen + extra=forbid
        with self.assertRaises(ValidationError):
            cfg_default.enabled = True  # type: ignore[misc]
        with self.assertRaises(ValidationError):
            NavigationToolConfig(enabled=True, unknown_key=1)  # type: ignore[call-arg]

        # Reject bools, NaN, Inf, and out-of-range values for stagnant_mae_threshold
        for bad in (True, False, -0.1, 50.1, float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_threshold=bad):
                with self.assertRaises(ValidationError):
                    NavigationToolConfig(enabled=True, stagnant_mae_threshold=bad)  # type: ignore[arg-type]

        # Boundary values accepted
        self.assertEqual(NavigationToolConfig(enabled=True, stagnant_mae_threshold=0.0).stagnant_mae_threshold, 0.0)
        self.assertEqual(NavigationToolConfig(enabled=True, stagnant_mae_threshold=50.0).stagnant_mae_threshold, 50.0)

        # Non-default options always serialize full 4-key dict (including stagnant_mae_threshold=2.5)
        dumped_obs = NavigationToolConfig(enabled=True, observe_after_step=True).model_dump(mode="json")
        self.assertEqual(
            dumped_obs,
            {
                "enabled": True,
                "observe_after_step": True,
                "visual_progress": False,
                "stagnant_mae_threshold": 2.5,
            },
        )
        dumped_vp = NavigationToolConfig(enabled=True, visual_progress=True).model_dump(mode="json")
        self.assertEqual(
            dumped_vp,
            {
                "enabled": True,
                "observe_after_step": False,
                "visual_progress": True,
                "stagnant_mae_threshold": 2.5,
            },
        )
        dumped_thresh = NavigationToolConfig(enabled=True, stagnant_mae_threshold=3.0).model_dump(mode="json")
        self.assertEqual(
            dumped_thresh,
            {
                "enabled": True,
                "observe_after_step": False,
                "visual_progress": False,
                "stagnant_mae_threshold": 3.0,
            },
        )

    def test_vln_rgb_minimal_hash_preserved_and_non_default_roundtrip(self) -> None:
        reg = default_tool_config_registry()
        proto = yaml.safe_load((REPO_ROOT / "configs/protocols/vln_rgb_minimal.yaml").read_text(encoding="utf-8"))
        libero_bm = yaml.safe_load((REPO_ROOT / "configs/benchmarks/libero.yaml").read_text(encoding="utf-8"))

        r_min = resolve_harness(proto, benchmark=libero_bm, tool_registry=reg)
        self.assertIsInstance(r_min.mcp_tools.config_for("navigation"), NavigationToolConfig)
        self.assertIs(r_min.model_dump(mode="json")["mcp_tools"]["navigation"], True)
        with tempfile.TemporaryDirectory() as tmp:
            b_min = freeze_assets(r_min, workspace_root=REPO_ROOT, run_dir=Path(tmp) / "min")
            self.assertEqual(b_min.harness_sha256, VLN_MINIMAL_EXPECTED_SHA256)
            reloaded_min = load_and_verify_bundle(Path(tmp) / "min" / RESOLVED_HARNESS_FILENAME, tool_registry=reg)
            self.assertEqual(reloaded_min.harness_sha256, VLN_MINIMAL_EXPECTED_SHA256)
            self.assertIsInstance(reloaded_min.resolved.mcp_tools.config_for("navigation"), NavigationToolConfig)

            # Overriding navigation options on top of shorthand `navigation: true` preserves enabled=True
            r_v2 = resolve_harness(
                proto,
                benchmark=libero_bm,
                harness_overrides={
                    "mcp_tools": {
                        "navigation": {
                            "observe_after_step": True,
                            "visual_progress": True,
                        }
                    }
                },
                tool_registry=reg,
            )
            nav_cfg = r_v2.mcp_tools.config_for("navigation")
            self.assertTrue(nav_cfg.enabled)
            self.assertTrue(nav_cfg.observe_after_step)
            self.assertTrue(nav_cfg.visual_progress)
            self.assertEqual(nav_cfg.stagnant_mae_threshold, 2.5)
            b_v2 = freeze_assets(r_v2, workspace_root=REPO_ROOT, run_dir=Path(tmp) / "v2")
            self.assertNotEqual(b_v2.harness_sha256, VLN_MINIMAL_EXPECTED_SHA256)
            raw_json = json.loads((Path(tmp) / "v2" / RESOLVED_HARNESS_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(
                raw_json["resolved"]["mcp_tools"]["navigation"],
                {
                    "enabled": True,
                    "observe_after_step": True,
                    "visual_progress": True,
                    "stagnant_mae_threshold": 2.5,
                },
            )
            reloaded_v2 = load_and_verify_bundle(Path(tmp) / "v2" / RESOLVED_HARNESS_FILENAME, tool_registry=reg)
            self.assertEqual(reloaded_v2.harness_sha256, b_v2.harness_sha256)
            self.assertTrue(reloaded_v2.resolved.mcp_tools.config_for("navigation").observe_after_step)


class NavigationToolsBehaviorTests(unittest.TestCase):
    def test_dynamic_step_description_via_prepare(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = _FakeNavEnv(Path(tmp))
            ep = _make_fake_episode(env)
            base_tools = NavigationTools(ep, observe_after_step=False).get_tools()
            base_step = next(t for t in base_tools if t.name == "step")
            self.assertIn("Observe again to see the new view.", base_step.spec["description"])
            self.assertIn("consumes 1 step from remaining_steps", base_step.spec["description"])
            self.assertIn("len(actions) <= remaining_steps", base_step.spec["description"])
            self.assertNotIn("do not call observe() redundantly", base_step.spec["description"])

            obs_tools = NavigationTools(ep, observe_after_step=True).get_tools()
            obs_step = next(t for t in obs_tools if t.name == "step")
            self.assertIn("consumes 1 step from remaining_steps", obs_step.spec["description"])
            self.assertIn("Automatically returns the updated forward-facing RGB view", obs_step.spec["description"])
            self.assertIn("do not call observe() redundantly after step()", obs_step.spec["description"])

    def test_observe_after_step_reuses_snapshot_falls_back_and_skips_on_done(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = _FakeNavEnv(Path(tmp), initial_rgb=(10, 20, 30))
            ep = _make_fake_episode(env)
            nav = NavigationTools(ep, observe_after_step=True, visual_progress=False)

            # 1. Normal step reuses episode.latest_snapshot with ZERO env.capture() calls
            env.step_script = [{"rgb": (100, 110, 120)}, {"rgb": (120, 130, 140)}]
            out = nav.step([1, 1])
            self.assertTrue(out.success)
            self.assertEqual(env.capture_calls, 0)
            self.assertEqual(len(out.images), 1)
            self.assertEqual(out.images[0].name, "ego")
            self.assertEqual(out.images[0].mime_type, "image/png")
            self.assertNotIn("visual_progress", out.extra)
            self.assertNotIn("turn_oscillation", out.extra)

            # 2. Stale/missing snapshot triggers fallback capture() and updates latest_snapshot
            env.step_script = [{"omit_snapshot": True, "rgb": (200, 200, 200)}]
            out2 = nav.step([1])
            self.assertTrue(out2.success)
            self.assertEqual(env.capture_calls, 1)
            self.assertEqual(len(out2.images), 1)
            self.assertEqual(ep.latest_snapshot["state_version"], ep.state.state_version)

            # 3. STOP (done=True) skips capture and omits image attachment
            env.step_script = [{"omit_snapshot": True}]
            out_stop = nav.step([0])
            self.assertTrue(out_stop.success)
            self.assertTrue(out_stop.extra["done"])
            self.assertEqual(env.capture_calls, 1)  # unchanged
            self.assertEqual(out_stop.images, [])

    def test_post_step_observation_exception_never_misreports_no_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Case A: fallback capture raises EnvironmentRequestError(execution_status="not_started")
            env = _FakeNavEnv(Path(tmp))
            ep = _make_fake_episode(env)
            env.step_script = [{"omit_snapshot": True}, {"omit_snapshot": True}]
            env.capture_error = EnvironmentRequestError(
                ProtocolError(code="capture_failed", message="timeout", execution_status="not_started")
            )
            nav = NavigationTools(ep, observe_after_step=True, visual_progress=True)
            tk = Toolkit()
            tk.register_tools(nav.get_tools())

            res = tk.execute_tool("step", {"actions": [1, 1]})
            self.assertTrue(res.success)
            self.assertEqual(res.extra["steps_executed"], 2)
            self.assertNotIn("no_execution", res.extra)
            self.assertEqual(res.images, [])
            self.assertIn("observation_error", res.extra)
            self.assertIn("EnvironmentRequestError", res.extra["observation_error"])
            self.assertIn("navigation_obs_2", ep.storage_errors)

            # Case B: ego image file missing on disk -> caught cleanly
            env2 = _FakeNavEnv(Path(tmp))
            ep2 = _make_fake_episode(env2)
            env2.step_script = [{"missing_file": True}]
            nav2 = NavigationTools(ep2, observe_after_step=True, visual_progress=False)
            tk2 = Toolkit()
            tk2.register_tools(nav2.get_tools())
            res2 = tk2.execute_tool("step", {"actions": [1]})
            self.assertTrue(res2.success)
            self.assertEqual(res2.extra["steps_executed"], 1)
            self.assertNotIn("no_execution", res2.extra)
            self.assertIn("FileNotFoundError", res2.extra["observation_error"])
            self.assertIn("navigation_obs_1", ep2.storage_errors)

    def test_visual_progress_sha256_fast_path_mae_and_mixed_batches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = _FakeNavEnv(Path(tmp), initial_rgb=(50, 50, 50))
            ep = _make_fake_episode(env)
            # Decoupled: visual_progress=True works even with observe_after_step=False
            nav = NavigationTools(ep, observe_after_step=False, visual_progress=True, stagnant_mae_threshold=2.5)

            # 1. Identical sha256 uses O(1) fast path without decoding PNG via PIL
            env.step_script = [{"rgb": (50, 50, 50)}, {"rgb": (50, 50, 50)}]
            with mock.patch("PIL.Image.open", side_effect=AssertionError("PIL should not open on sha256 match")):
                out1 = nav.step([1, 1])
            self.assertEqual(out1.images, [])
            self.assertEqual(out1.extra["visual_progress"], "stagnant")
            self.assertEqual(out1.extra["stagnant_streak"], 1)

            # 2. Interleaved pure turn does NOT emit visual_progress and does NOT reset stagnant_streak
            env.step_script = [{"rgb": (100, 100, 100)}]
            out_turn = nav.step([2])
            self.assertNotIn("visual_progress", out_turn.extra)
            self.assertNotIn("stagnant_streak", out_turn.extra)

            # 3. Different sha256 with tiny MAE (1.0 < 2.5) continues stagnant streak to 2
            env.step_script = [{"rgb": (101, 101, 101)}]
            out2 = nav.step([1])
            self.assertEqual(out2.extra["visual_progress"], "stagnant")
            self.assertEqual(out2.extra["stagnant_streak"], 2)

            # 4. Mixed batch [2, 2, 1, 1]: turns change scene hugely, but trailing [1, 1] is blocked
            env.step_script = [
                {"rgb": (150, 150, 150)},  # turn 2
                {"rgb": (200, 200, 200)},  # turn 2 -> snap_before_trailing_fwd
                {"rgb": (200, 200, 200)},  # fwd 1 (blocked)
                {"rgb": (201, 201, 201)},  # fwd 1 (MAE=1.0 vs post-turn frame)
            ]
            out_mixed_blocked = nav.step([2, 2, 1, 1])
            self.assertEqual(out_mixed_blocked.extra["visual_progress"], "stagnant")
            self.assertEqual(out_mixed_blocked.extra["stagnant_streak"], 3)

            # 5. Mixed batch [3, 1, 1] where trailing forward actually moves (MAE=30 >= 2.5) -> moved & resets streak
            env.step_script = [
                {"rgb": (10, 10, 10)},  # turn 3 -> snap_before_trailing_fwd
                {"rgb": (25, 25, 25)},  # fwd 1
                {"rgb": (40, 40, 40)},  # fwd 1 (MAE=30.0 vs post-turn frame)
            ]
            out_mixed_moved = nav.step([3, 1, 1])
            self.assertEqual(out_mixed_moved.extra["visual_progress"], "moved")
            self.assertNotIn("stagnant_streak", out_mixed_moved.extra)
            self.assertEqual(nav._stagnant_streak, 0)

            # 6. Forward followed by turn [1, 2] has trailing_fwd_count == 0 -> no visual_progress
            env.step_script = [{"rgb": (40, 40, 40)}, {"rgb": (80, 80, 80)}]
            out_fwd_turn = nav.step([1, 2])
            self.assertNotIn("visual_progress", out_fwd_turn.extra)
            self.assertNotIn("turn_oscillation", out_fwd_turn.extra)

            # 7. Shape mismatch between pre and post images safely skips visual_progress
            env.step_script = [{"rgb": (120, 120, 120), "size": (32, 32)}]
            out_mismatch = nav.step([1])
            self.assertTrue(out_mismatch.success)
            self.assertNotIn("visual_progress", out_mismatch.extra)

    def test_turn_oscillation_gating_cancellation_and_anti_sticky_scan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Strictly gated on visual_progress=True
            env_off = _FakeNavEnv(Path(tmp))
            ep_off = _make_fake_episode(env_off)
            nav_off = NavigationTools(ep_off, observe_after_step=True, visual_progress=False)
            for acts in ([2, 2], [3, 3], [2, 2], [2, 3]):
                out = nav_off.step(acts)
                self.assertNotIn("turn_oscillation", out.extra)

            # 2. L -> R -> L triggers turn_oscillation once; subsequent 90° scans do NOT stick True
            env = _FakeNavEnv(Path(tmp), initial_rgb=(20, 20, 20))
            ep = _make_fake_episode(env)
            nav = NavigationTools(ep, observe_after_step=False, visual_progress=True)

            self.assertNotIn("turn_oscillation", nav.step([2, 2]).extra)
            self.assertNotIn("turn_oscillation", nav.step([3, 3]).extra)
            osc = nav.step([2, 2])
            self.assertTrue(osc.extra.get("turn_oscillation"))

            # Legitimate 90° right scans after trim must never sticky-fire
            for _ in range(3):
                scan = nav.step([3] * 6)
                self.assertNotIn("turn_oscillation", scan.extra)

            # 3. Exact in-batch cancellation [2, 3] triggers immediately and clears history
            cancel = nav.step([2, 3])
            self.assertTrue(cancel.extra.get("turn_oscillation"))
            self.assertEqual(nav._turn_history, [])

            # 4. In-batch L-R-L zig-zag [2, 3, 2] triggers immediately
            zigzag = nav.step([2, 3, 2])
            self.assertTrue(zigzag.extra.get("turn_oscillation"))

            # 5. Forward movement clears turn history so subsequent L -> R does not immediately fire
            nav2 = NavigationTools(_make_fake_episode(_FakeNavEnv(Path(tmp), initial_rgb=(10, 10, 10))), visual_progress=True)
            nav2.step([2, 2])
            nav2.step([3, 3])
            nav2.episode.env.step_script = [{"rgb": (90, 90, 90)}]
            moved = nav2.step([1])
            self.assertEqual(moved.extra["visual_progress"], "moved")
            self.assertNotIn("turn_oscillation", nav2.step([2, 2]).extra)

    def test_navigation_skill_rules_streak_one_shot_and_read_suppression(self) -> None:
        nav_skills = (
            "nav-obstacle-and-doorway-recovery",
            "nav-disorientation-reset",
            "nav-staircase-navigation",
            "nav-stop-check",
        )
        # Rule N1: streak=2, pure turns ignored, moved resets, one-shot
        router = SkillRouter(nav_skills, rules=NAVIGATION_SKILL_RULES)
        self.assertIsNone(router.evaluate("step", {"visual_progress": "stagnant", "done": False}))
        # Pure turn (no visual_progress) and done/no_execution are ignored -> streak stays 1
        self.assertIsNone(router.evaluate("step", {"done": False}))
        self.assertIsNone(router.evaluate("step", {"visual_progress": "moved", "done": True}))
        self.assertIsNone(router.evaluate("step", {"visual_progress": "moved", "no_execution": True}))
        # 2nd stagnant triggers N1
        self.assertEqual(
            router.evaluate("step", {"visual_progress": "stagnant", "done": False}),
            "nav-obstacle-and-doorway-recovery",
        )
        # One-shot: 3rd stagnant returns None
        self.assertIsNone(router.evaluate("step", {"visual_progress": "stagnant", "done": False}))

        # Moved resets N1 streak before threshold
        router_reset = SkillRouter(nav_skills, rules=NAVIGATION_SKILL_RULES)
        self.assertIsNone(router_reset.evaluate("step", {"visual_progress": "stagnant"}))
        self.assertIsNone(router_reset.evaluate("step", {"visual_progress": "moved"}))
        self.assertIsNone(router_reset.evaluate("step", {"visual_progress": "stagnant"}))
        self.assertEqual(
            router_reset.evaluate("step", {"visual_progress": "stagnant"}),
            "nav-obstacle-and-doorway-recovery",
        )

        # Rule N2: turn_oscillation triggers immediately (min_streak=1), ignores done/no_execution
        router_osc = SkillRouter(nav_skills, rules=NAVIGATION_SKILL_RULES)
        self.assertIsNone(router_osc.evaluate("step", {"turn_oscillation": True, "done": True}))
        self.assertIsNone(router_osc.evaluate("step", {"turn_oscillation": True, "no_execution": True}))
        self.assertEqual(
            router_osc.evaluate("step", {"turn_oscillation": True, "done": False}),
            "nav-disorientation-reset",
        )
        self.assertIsNone(router_osc.evaluate("step", {"turn_oscillation": True, "done": False}))

        # End-to-end with NavigationTools + SkillTools read listener suppression
        with tempfile.TemporaryDirectory() as tmp:
            env = _FakeNavEnv(Path(tmp), initial_rgb=(50, 50, 50))
            ep = _make_fake_episode(env)
            ep_router = SkillRouter(nav_skills, rules=NAVIGATION_SKILL_RULES)
            nav = NavigationTools(ep, observe_after_step=False, visual_progress=True, skill_router=ep_router)

            # Pre-read nav-disorientation-reset via SkillTools listener -> suppressed
            listener = SkillTools(ep, skill_router=ep_router).lifecycle_listeners(ep)[0]
            listener.on_tool_event(
                SimpleNamespace(
                    phase="finished",
                    tool_name="read_skill",
                    tags=frozenset({"skill_read"}),
                    error=None,
                    output=ToolOutput(success=True, extra={"path": "nav-disorientation-reset/SKILL.md"}),
                )
            )
            osc_out = nav.step([2, 3])
            self.assertTrue(osc_out.extra.get("turn_oscillation"))
            self.assertNotIn("suggested_skill", osc_out.extra)

            # Two stagnant forward steps trigger suggested_skill on the 2nd call
            env.step_script = [{"rgb": (50, 50, 50)}, {"rgb": (50, 50, 50)}]
            first_stag = nav.step([1])
            self.assertNotIn("suggested_skill", first_stag.extra)
            second_stag = nav.step([1])
            self.assertEqual(second_stag.extra.get("suggested_skill"), "nav-obstacle-and-doorway-recovery")
            # 3rd stagnant call does not re-suggest (one-shot)
            env.step_script = [{"rgb": (50, 50, 50)}]
            third_stag = nav.step([1])
            self.assertNotIn("suggested_skill", third_stag.extra)

    def test_turn_oscillation_survives_post_step_observation_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = _FakeNavEnv(Path(tmp), initial_rgb=(50, 50, 50))
            ep = _make_fake_episode(env)
            env.step_script = [{"omit_snapshot": True}, {"omit_snapshot": True}]
            env.capture_error = EnvironmentRequestError(
                ProtocolError(code="capture_failed", message="timeout", execution_status="not_started")
            )
            ep_router = SkillRouter(("nav-disorientation-reset",), rules=NAVIGATION_SKILL_RULES)
            nav = NavigationTools(ep, observe_after_step=True, visual_progress=True, skill_router=ep_router)
            out = nav.step([2, 3])
            self.assertTrue(out.success)
            self.assertIn("observation_error", out.extra)
            self.assertTrue(out.extra.get("turn_oscillation"))
            self.assertEqual(out.extra.get("suggested_skill"), "nav-disorientation-reset")

    def test_mixed_batch_missing_turn_snapshot_and_missing_initial_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Second turn omits snapshot -> MAE must NOT be computed across the turn
            env = _FakeNavEnv(Path(tmp), initial_rgb=(10, 10, 10))
            ep = _make_fake_episode(env)
            nav = NavigationTools(ep, observe_after_step=True, visual_progress=True)
            env.step_script = [
                {"rgb": (40, 40, 40)},
                {"omit_snapshot": True, "rgb": (90, 90, 90)},
                {"rgb": (90, 90, 90)},
                {"rgb": (90, 90, 90)},
            ]
            out = nav.step([2, 2, 1, 1])
            self.assertTrue(out.success)
            self.assertNotIn("visual_progress", out.extra)
            self.assertEqual(len(out.images), 1)

            # 2. Missing / stale initial snapshot before first step([1]) -> graceful skip
            env2 = _FakeNavEnv(Path(tmp), initial_rgb=(10, 10, 10))
            ep2 = _make_fake_episode(env2)
            ep2.latest_snapshot = None
            nav2 = NavigationTools(ep2, observe_after_step=False, visual_progress=True)
            env2.step_script = [{"rgb": (10, 10, 10)}]
            out2 = nav2.step([1])
            self.assertTrue(out2.success)
            self.assertNotIn("visual_progress", out2.extra)
            self.assertNotIn("observation_error", out2.extra)

    def test_mid_batch_budget_exhaustion_and_forward_then_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Mid-batch budget exhaustion
            env = _FakeNavEnv(Path(tmp), max_steps=2)
            ep = _make_fake_episode(env)
            ep_router = SkillRouter(("nav-obstacle-and-doorway-recovery",), rules=NAVIGATION_SKILL_RULES)
            nav = NavigationTools(ep, observe_after_step=True, visual_progress=True, skill_router=ep_router)
            env.step_script = [{"omit_snapshot": True}, {"omit_snapshot": True}]
            out = nav.step([1, 1, 1])
            self.assertTrue(out.success)
            self.assertTrue(out.extra["done"])
            self.assertEqual(out.extra["steps_executed"], 2)
            self.assertEqual(out.images, [])
            self.assertEqual(env.capture_calls, 0)
            self.assertNotIn("visual_progress", out.extra)
            self.assertNotIn("suggested_skill", out.extra)

            # 2. Forward then STOP ([1, 0]) at exact remaining_steps == 2 terminates via stop_action
            env2 = _FakeNavEnv(Path(tmp), max_steps=2)
            ep2 = _make_fake_episode(env2)
            nav2 = NavigationTools(ep2, observe_after_step=True, visual_progress=True)
            env2.step_script = [{"omit_snapshot": True}, {"omit_snapshot": True}]
            out2 = nav2.step([1, 0])
            self.assertTrue(out2.success)
            self.assertTrue(out2.extra["done"])
            self.assertEqual(out2.extra["steps_executed"], 2)
            self.assertEqual(out2.extra["remaining_steps"], 0)
            self.assertEqual(env2.finish_calls[-1]["reason"], "stop_action")
            self.assertEqual(out2.images, [])
            self.assertEqual(env2.capture_calls, 0)
            self.assertNotIn("visual_progress", out2.extra)

            # 3. [1, 0] at remaining_steps == 1 exhausts budget on `1` before `0` runs; [0] alone stops cleanly
            env3 = _FakeNavEnv(Path(tmp), max_steps=1)
            ep3 = _make_fake_episode(env3)
            out3 = NavigationTools(ep3, observe_after_step=True, visual_progress=True).step([1, 0])
            self.assertTrue(out3.extra["done"])
            self.assertEqual(out3.extra["steps_executed"], 1)
            self.assertEqual(env3.finish_calls[-1]["reason"], "budget_exhausted")

            env4 = _FakeNavEnv(Path(tmp), max_steps=1)
            ep4 = _make_fake_episode(env4)
            out4 = NavigationTools(ep4, observe_after_step=True, visual_progress=True).step([0])
            self.assertTrue(out4.extra["done"])
            self.assertEqual(out4.extra["steps_executed"], 1)
            self.assertEqual(env4.finish_calls[-1]["reason"], "stop_action")

    def test_vln_rgb_guided_v2_end_to_end_freeze_mount_prompt_and_taskset(self) -> None:
        from pi_rua.envs.adapters.habitat import get_integration_spec as get_habitat_spec
        from pi_rua.envs.adapters.habitat.session import _configure_tools as configure_habitat_tools
        from pi_rua.runtime.context.prompt import PromptContext, assemble_prompt, get_prompt_builder

        reg = default_tool_config_registry()
        proto = yaml.safe_load((REPO_ROOT / "configs/protocols/vln_rgb_guided_v2.yaml").read_text(encoding="utf-8"))
        bench = yaml.safe_load((REPO_ROOT / "configs/benchmarks/r2r_ce.yaml").read_text(encoding="utf-8"))
        model = yaml.safe_load((REPO_ROOT / "configs/models/deepseek_official.yaml").read_text(encoding="utf-8"))

        resolved = resolve_harness(proto, benchmark=bench, model=model, tool_registry=reg)
        nav_cfg = resolved.mcp_tools.config_for("navigation")
        self.assertIsInstance(nav_cfg, NavigationToolConfig)
        self.assertTrue(nav_cfg.enabled)
        self.assertTrue(nav_cfg.observe_after_step)
        self.assertTrue(nav_cfg.visual_progress)
        self.assertEqual(nav_cfg.stagnant_mae_threshold, 2.5)

        # Disabling dict navigation via shorthand boolean override works cleanly
        r_disabled = resolve_harness(
            proto,
            benchmark=bench,
            model=model,
            harness_overrides={"mcp_tools": {"navigation": False}},
            tool_registry=reg,
        )
        self.assertFalse(r_disabled.mcp_tools.is_enabled("navigation"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = freeze_assets(resolved, workspace_root=REPO_ROOT, run_dir=root / "run")
            verified = load_and_verify_bundle(root / "run" / RESOLVED_HARNESS_FILENAME, tool_registry=reg)
            self.assertEqual(verified.harness_sha256, bundle.harness_sha256)
            self.assertEqual(
                set(verified.assets.selected_skills),
                {
                    "nav-obstacle-and-doorway-recovery",
                    "nav-staircase-navigation",
                    "nav-disorientation-reset",
                    "nav-stop-check",
                },
            )

            get_habitat_spec()
            episode = SimpleNamespace(
                latest_snapshot={"cameras": {"ego": {"image_size": [512, 512]}}},
                description=SimpleNamespace(integration="habitat", metadata={}),
                invoke=lambda fn, **kw: fn(**kw),
            )
            session = SimpleNamespace(
                episode=episode,
                args=SimpleNamespace(
                    _verified_harness_bundle=verified,
                    _harness_bundle_path=str(root / "run" / RESOLVED_HARNESS_FILENAME),
                ),
                context=SimpleNamespace(session_dir=root / "session"),
            )
            providers = configure_habitat_tools(session)
            self.assertEqual([type(p) for p in providers], [SkillTools, NavigationTools])
            self.assertEqual(dict(episode._skill_catalog.filtered_out), {})
            self.assertIsNotNone(episode._skill_router)
            nav_provider = providers[1]
            self.assertTrue(nav_provider.observe_after_step)
            self.assertTrue(nav_provider.visual_progress)
            step_tool = next(t for t in nav_provider.get_tools() if t.name == "step")
            self.assertIn("do not call observe() redundantly", step_tool.spec["description"])

            session_dir = root / "session"
            session_dir.mkdir(parents=True, exist_ok=True)
            ctx = PromptContext(
                integration_name="habitat",
                task="Walk down the hall and enter the kitchen.",
                episode=episode,
                session_dir=session_dir,
                tool_return_mode="immediate",
                frozen_core_file=root / "run" / verified.assets.core_prompt.frozen_relpath,
                frozen_system_files=tuple(root / "run" / e.frozen_relpath for e in verified.assets.prompt_files),
                tool_names=("observe", "read_skill", "step"),
            )
            base = get_prompt_builder("habitat")(ctx)
            for prov in providers:
                for contrib in prov.prompt_contributions:
                    base = base.append(
                        system=contrib.system,
                        user=contrib.user,
                        source=contrib.source,
                        layer="tool_contract",
                    )
            assembled = assemble_prompt(base, ctx)
            sys_text = assembled.system or ""
            self.assertIn("Quick Failure Dispatch", sys_text)
            self.assertIn("<name>nav-obstacle-and-doorway-recovery</name>", sys_text)
            for forbidden in ("grasp point", "capture_scene", 'status="success"'):
                self.assertNotIn(forbidden, sys_text)

        # Verify ds_diag_20.yaml has 20 unique IDs all in open_nav_100.yaml
        diag20 = yaml.safe_load((REPO_ROOT / "configs/tasksets/r2r_ce/ds_diag_20.yaml").read_text(encoding="utf-8"))
        open100 = yaml.safe_load((REPO_ROOT / "configs/tasksets/r2r_ce/open_nav_100.yaml").read_text(encoding="utf-8"))
        diag_ids = [str(item["id"]) for item in diag20["tasks"]]
        open_ids = {str(item["id"]) for item in open100["tasks"]}
        self.assertEqual(len(diag_ids), 20)
        self.assertEqual(len(set(diag_ids)), 20)
        self.assertTrue(set(diag_ids).issubset(open_ids))


if __name__ == "__main__":
    unittest.main()
