"""Tests for general v3 harness upgrades: projective diagnostics, epipolar ticks,
high-contrast crop_zoom grid, OSC physical hand axes, symmetric gripper/max_steps
feedback, and direct_rgb_compact_v3 protocol resolution.
"""

from __future__ import annotations

import importlib.util
import json
import math
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import yaml
from PIL import Image

from pi_rua.core.contracts import (
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    EnvironmentDescription,
    EnvironmentState,
    Pose,
    StepReceipt,
)
from pi_rua.core.resolver import resolve_harness
from pi_rua.core.spec import PresentationPolicy
from pi_rua.embodied.manipulation.contracts import GripperRequest, MoveRequest, MoveTarget
from pi_rua.embodied.manipulation.motion import MotionExecutor
from pi_rua.embodied.perception.epipolar import correspondence_guide, sample_segment
from pi_rua.embodied.perception.perception import crop_zoom
from pi_rua.embodied.perception.provider import SceneTools
from pi_rua.embodied.perception.triangulation import triangulate
from pi_rua.embodied.presentation import (
    compact_embodied_tool_payload as compact_tool_payload,
)
from pi_rua.embodied.presentation import (
    compact_state_for_model,
)
from pi_rua.embodied.registry import default_embodied_tool_metadata
from pi_rua.envs.adapters.robouse.environment import adapter as robouse_adapter
from pi_rua.envs.services.environment.snapshots import CameraFrame
from pi_rua.runtime.artifacts.store import ArtifactStore
from pi_rua.runtime.context.history import ContextRequest, create_context_policy
from pi_rua.runtime.context.projection import ModelPayloadProjector

REPO_ROOT = Path(__file__).resolve().parents[3]


class _FakeGripperEnv:
    def __init__(self, curves: dict[str, list[float]], *, fixed_arms: set[str] | None = None):
        self.curves = {k: list(v) for k, v in curves.items()}
        self.fixed_arms = set(fixed_arms or ())
        self.idx = 0
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=name,
                    control_frame="world",
                    grasp_site_description="test",
                    rotation_radius_m=0.15,
                    control=ArmControlCapabilities(
                        commands=["pose"],
                        gripper="fixed" if name in self.fixed_arms else "continuous",
                    ),
                )
                for name in curves
            ],
            control_frequency_hz=20.0,
            max_episode_steps=100,
        )

    def _build_state(self) -> EnvironmentState:
        arms = {}
        for name, curve in self.curves.items():
            val = curve[min(self.idx, len(curve) - 1)]
            arms[name] = ArmState(
                control_pose=Pose(position=(0.0, 0.0, 1.0), quaternion=(1.0, 0.0, 0.0, 0.0)),
                gripper=val,
                gripper_command=val,
            )
        return EnvironmentState(arms=arms, state_version=self.idx, native_steps=self.idx)

    def read_state(self) -> EnvironmentState:
        return self._build_state()

    def step_pose(self, command) -> StepReceipt:
        self.idx += 1
        return StepReceipt(accepted=True, state=self._build_state(), diagnostics={"executed_steps": 1})


class _FakeMoveEnv:
    def __init__(self, arm_names: tuple[str, ...] = ("arm",), step_dx: float = 0.01):
        self.arm_names = arm_names
        self.step_dx = step_dx
        self.pos = {name: np.array([0.0, 0.0, 1.0]) for name in arm_names}
        self.idx = 0
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=name,
                    control_frame="world",
                    grasp_site_description="test",
                    rotation_radius_m=0.15,
                    control=ArmControlCapabilities(commands=["pose"]),
                )
                for name in arm_names
            ],
            control_frequency_hz=20.0,
            max_episode_steps=100,
        )

    def read_state(self) -> EnvironmentState:
        return EnvironmentState(
            arms={
                name: ArmState(
                    control_pose=Pose(position=tuple(self.pos[name].tolist()), quaternion=(1.0, 0.0, 0.0, 0.0)),
                    gripper=1.0,
                    gripper_command=1.0,
                )
                for name in self.arm_names
            },
            state_version=self.idx,
            native_steps=self.idx,
        )

    def step_pose(self, command) -> StepReceipt:
        self.idx += 1
        for name, arm_cmd in command.arms.items():
            target = np.asarray(arm_cmd.pose.position, dtype=float)
            diff = target - self.pos[name]
            dist = float(np.linalg.norm(diff))
            if dist > 1e-9:
                self.pos[name] = self.pos[name] + diff * min(1.0, self.step_dx / dist)
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})


class GeneralPerceptionKinematicsV3Tests(unittest.TestCase):
    def test_triangulate_projective_diagnostics_exact_and_skew(self):
        k = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 160.0], [0.0, 0.0, 1.0]])
        t0 = np.eye(4)
        t1 = np.eye(4)
        t1[:3, 3] = [0.4, 0.0, 0.0]
        frames = [
            CameraFrame(np.zeros((320, 320, 3), np.uint8), intrinsic_K=k, T_world_from_optical=t0),
            CameraFrame(np.zeros((320, 320, 3), np.uint8), intrinsic_K=k, T_world_from_optical=t1),
        ]
        # Exact 3D point (0.2, 0.1, 1.0):
        # cam0 -> u=160 + 200*0.2 = 200, v=160 + 200*0.1 = 180 => [180, 200]
        # cam1 -> u=160 + 200*(-0.2) = 120, v=180 => [180, 120]
        exact = triangulate(frames, [[180, 200], [180, 120]])
        self.assertTrue(exact["valid"])
        self.assertAlmostEqual(exact["ray_closest_distance_m"], 0.0, places=6)
        self.assertEqual(len(exact["reprojected_pixels_row_col"]), 2)
        self.assertAlmostEqual(exact["reprojected_pixels_row_col"][0][0], 180.0, places=4)
        self.assertAlmostEqual(exact["reprojected_pixels_row_col"][0][1], 200.0, places=4)
        self.assertAlmostEqual(exact["reprojected_pixels_row_col"][1][0], 180.0, places=4)
        self.assertAlmostEqual(exact["reprojected_pixels_row_col"][1][1], 120.0, places=4)

        # Vertical mismatch by 20 px on cam1 -> skew rays (inconsistent_reprojection)
        skew = triangulate(frames, [[180, 200], [200, 120]])
        self.assertFalse(skew["valid"])
        self.assertIn("inconsistent_reprojection", skew["reasons"])
        self.assertGreater(skew["ray_closest_distance_m"], 0.05)
        # Reprojected row should sit between 180 and 200 (~190)
        self.assertGreater(skew["reprojected_pixels_row_col"][0][0], 180.0)
        self.assertLess(skew["reprojected_pixels_row_col"][1][0], 200.0)

    def test_epipolar_samples_and_numbered_ticks_on_full_image(self):
        self.assertEqual(sample_segment(None), [])
        samples = sample_segment([[160, 20], [160, 260]], max_samples=7)
        self.assertGreaterEqual(len(samples), 5)
        self.assertEqual(samples[0], {"id": 1, "pixel": [160, 20]})
        self.assertEqual(samples[-1]["pixel"], [160, 260])

        k = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 160.0], [0.0, 0.0, 1.0]])
        poses = [np.eye(4), np.eye(4)]
        poses[1][0, 3] = 0.3
        raw = BytesIO()
        Image.new("RGB", (320, 320), color=(255, 255, 255)).save(raw, format="PNG")
        mirror = Mock()
        mirror.store.read_bytes.return_value = raw.getvalue()
        mirror.mirror_ref.side_effect = lambda ref: {"artifact_id": ref}
        cameras = [SimpleNamespace(name=n, has_calibration=True) for n in ("a", "b")]
        episode = SimpleNamespace(
            env=Mock(),
            artifact_mirror=mirror,
            artifacts=Mock(),
            resolve_snapshot_id=lambda token: "snap1",
            description=SimpleNamespace(environment=SimpleNamespace(cameras=cameras, metadata={})),
        )
        episode.artifacts.put_bytes.return_value = {"artifact_id": "ov"}
        episode.env.snapshot.return_value = {
            "state_version": 3,
            "cameras": {
                n: {"rgb": n, "intrinsic_K": k, "T_world_from_optical": pose}
                for n, pose in zip(("a", "b"), poses, strict=True)
            },
        }
        tools = SceneTools(episode, allowed_locate_methods=["triangulate", "epipolar"], epipolar_guidance=True)

        preview = tools.locate(method="epipolar", snapshot_id="s1", camera="a", point=[180, 200], target_camera="b")
        self.assertIn("samples", preview.extra)
        self.assertGreaterEqual(len(preview.extra["samples"]), 2)
        # Compact wire projection preserves samples
        wire = ModelPayloadProjector(
            PresentationPolicy(), tool_metadata=default_embodied_tool_metadata()
        ).project("c1", "locate", preview).payload
        self.assertEqual(wire["samples"], preview.extra["samples"])
        # Rendered 320x320 white target image contains both cyan line and dark outline stroke for ticks/numbers
        with Image.open(BytesIO(preview.images[1].data)) as im:
            arr = np.asarray(im)
            self.assertTrue(np.any((arr[:, :, 0] == 0) & (arr[:, :, 1] == 255) & (arr[:, :, 2] == 255)))
            self.assertTrue(np.any((arr[:, :, 0] == 0) & (arr[:, :, 1] == 0) & (arr[:, :, 2] == 0)))

        # Failed triangulate with epipolar_guidance=True includes samples + projective diagnostics
        bad = tools.locate(
            method="triangulate",
            snapshot_id="s1",
            observations=[{"camera": "a", "pixel": [180, 200]}, {"camera": "b", "pixel": [210, 120]}],
        )
        geom = bad.extra["geometry"]
        self.assertFalse(geom["valid"])
        self.assertIn("samples", geom["epipolar_guide"])
        self.assertIn("reprojected_pixels_row_col", geom)
        self.assertIn("ray_closest_distance_m", geom)

    def test_crop_zoom_grid_draws_high_contrast_labels_on_white(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = BytesIO()
            Image.new("RGB", (320, 320), color=(255, 255, 255)).save(raw, format="PNG")
            artifacts = ArtifactStore(Path(tmp))
            try:
                ref = artifacts.put_bytes(raw.getvalue(), "image/png")
                mirror = SimpleNamespace(store=artifacts, mirror_ref=lambda _: ref, local_path=lambda _: Path("/tmp/x.png"))
                manifest = {
                    "snapshot_id": "s1",
                    "state_version": 1,
                    "captured_at": 1.0,
                    "state": {},
                    "cameras": {"agentview": {"image_size": [320, 320], "rgb": ref, "calibration": {"status": "valid"}}},
                }
                ep = SimpleNamespace(
                    description=SimpleNamespace(
                        protocol_version="4",
                        environment=SimpleNamespace(
                            cameras=[SimpleNamespace(name="agentview", has_depth=False, has_calibration=True)],
                            metadata={},
                        ),
                    ),
                    env=SimpleNamespace(snapshot=lambda sid: manifest),
                    artifacts=artifacts,
                    artifact_mirror=mirror,
                )
                out = crop_zoom(ep, snapshot_id="s1", camera="agentview", box_xyxy=[40, 40, 120, 120], draw_grid=True)
                with Image.open(BytesIO(out.images[0].data)) as im:
                    arr = np.asarray(im)
                    # Black stroke around yellow coordinate text ensures contrast on white background
                    self.assertTrue(np.any((arr[:, :, 0] == 0) & (arr[:, :, 1] == 0) & (arr[:, :, 2] == 0)))
            finally:
                artifacts.close()

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "requires the native OSC runtime")
    def test_osc_exposes_physical_closing_axis_and_metric_opening(self):
        from pi_rua.envs.adapters.robouse.environment.backends.osc import OSC

        class PandaGripper:
            important_geoms = {"left_fingerpad": ["lpad"], "right_fingerpad": ["rpad"]}
            current_action = np.array([1.0])
            speed = 0.2

        geom_ids = {"lpad": 0, "rpad": 1}
        model = SimpleNamespace(geom=lambda n: SimpleNamespace(id=geom_ids[n]))
        # Start with grasp site rotated +90 deg about Z: local Y points along world -X
        rot_z90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        data = SimpleNamespace(
            geom_xpos=np.array([[0.03, 0.0, 1.0], [-0.03, 0.0, 1.0]], dtype=float),
            site_xmat={0: rot_z90.reshape(-1)},
            qpos=np.array([0.03, -0.03], dtype=float),
        )
        robot = SimpleNamespace(
            gripper=PandaGripper(),
            controller=SimpleNamespace(name="OSC_POSE", input_ref_frame="world"),
            eef_site_id=0,
            _ref_gripper_joint_pos_indexes=[0, 1],
            action_dim=7,
        )
        backend = SimpleNamespace(
            mj_model_data=lambda: (model, data),
            env=SimpleNamespace(robots=[robot]),
            action_spec=SimpleNamespace(dim=7),
        )
        osc = OSC(backend, "libero")
        self.assertIn("arm", osc.hand_geometry)
        np.testing.assert_allclose(osc.hand_geometry["arm"]["closing_axis_local"], [0.0, 1.0, 0.0], atol=1e-5)

        st = osc.read({"arm": 1.0})["arm"]
        self.assertAlmostEqual(st.metadata["gripper_opening_m"], 0.06, places=6)
        np.testing.assert_allclose(st.metadata["closing_axis_world"], [-1.0, 0.0, 0.0], atol=1e-5)

        # Even if pads coincide (dist=0), cached local axis still rotates with site_xmat
        data.geom_xpos = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=float)
        data.site_xmat[0] = np.eye(3).reshape(-1)
        st_closed = osc.read({"arm": 0.0})["arm"]
        np.testing.assert_allclose(st_closed.metadata["closing_axis_world"], [0.0, 1.0, 0.0], atol=1e-5)

        compact = compact_state_for_model(
            EnvironmentState(arms={"arm": st_closed}, state_version=1, native_steps=1).model_dump(mode="json")
        )
        self.assertEqual(compact["arms"]["arm"]["metadata"]["closing_axis_world"], [0.0, 1.0, 0.0])

    def test_normalized_gripper_opening_status_and_max_steps_stop_evidence_symmetry(self):
        # 1. Empty close (g=0.029 <= 0.05 tol) -> opening_status="reached", opening_reached=True
        env_empty = _FakeGripperEnv({"arm": [1.0, 0.5, 0.1, 0.03, 0.029, 0.029, 0.029]})
        fb_empty = MotionExecutor(env_empty).gripper(GripperRequest(arms=["arm"], action="grasp"))
        self.assertEqual(fb_empty["stop_reason"], "gripper_settled")
        self.assertTrue(fb_empty["arms"]["arm"]["settled"])
        self.assertIs(fb_empty["arms"]["arm"]["opening_reached"], True)
        self.assertEqual(fb_empty["arms"]["arm"]["opening_status"], "reached")

        # 2. Clamped object (g=0.14 > 0.05 tol) -> opening_status="stalled", opening_reached=False
        env_obj = _FakeGripperEnv({"arm": [1.0, 0.6, 0.25, 0.14, 0.14, 0.14, 0.14]})
        fb_obj = MotionExecutor(env_obj).gripper(GripperRequest(arms=["arm"], action="grasp"))
        self.assertEqual(fb_obj["stop_reason"], "gripper_settled")
        self.assertTrue(fb_obj["arms"]["arm"]["settled"])
        self.assertIs(fb_obj["arms"]["arm"]["opening_reached"], False)
        self.assertEqual(fb_obj["arms"]["arm"]["opening_status"], "stalled")

        # 3. Unsettled (budget exhausted mid-motion) -> opening_status="pending"
        env_pending = _FakeGripperEnv({"arm": [1.0, 0.85, 0.70, 0.55, 0.40]})
        fb_pending = MotionExecutor(env_pending).gripper(GripperRequest(arms=["arm"], action="grasp", steps=3))
        self.assertEqual(fb_pending["stop_reason"], "requested_step_budget")
        self.assertFalse(fb_pending["arms"]["arm"]["settled"])
        self.assertIs(fb_pending["arms"]["arm"]["opening_reached"], False)
        self.assertEqual(fb_pending["arms"]["arm"]["opening_status"], "pending")

        # 4. Fixed gripper -> unavailable
        env_fixed = _FakeGripperEnv({"arm": [0.5, 0.5, 0.5, 0.5]}, fixed_arms={"arm"})
        fb_fixed = MotionExecutor(env_fixed).gripper(GripperRequest(arms=["arm"], action="grasp", steps=3))
        self.assertIsNone(fb_fixed["arms"]["arm"]["opening_reached"])
        self.assertEqual(fb_fixed["arms"]["arm"]["opening_status"], "unavailable")

        # 5. Single-arm max_steps exposes top-level symmetric stop_evidence AND preserves arms[arm]
        env_move = _FakeMoveEnv(("arm",), step_dx=0.01)
        fb_max = MotionExecutor(env_move).move(
            MoveRequest(
                targets=[MoveTarget(arm="arm", position=(0.20, 0.0, 1.0))],
                profile="standard",
                max_steps=3,
            )
        )
        self.assertEqual(fb_max["stop_reason"], "max_steps")
        ev = fb_max["stop_evidence"]
        self.assertEqual(ev["arm"], "arm")
        self.assertIn("total_translation_m", ev)
        self.assertIn("remaining_delta_xyz", ev)
        self.assertIn("arms", ev)
        self.assertIn("arm", ev["arms"])
        compact = compact_tool_payload("move", {"call_ok": True, "feedback": fb_max})
        compact_ev = compact["feedback"]["stop_evidence"]
        self.assertEqual(compact_ev["arm"], "arm")
        self.assertNotIn("arms", compact_ev)
        self.assertIn("remaining_delta_xyz", compact_ev)

        # 6. Dual-arm max_steps keeps arms wrapper intact without flattening
        env_dual = _FakeMoveEnv(("left", "right"), step_dx=0.01)
        fb_dual = MotionExecutor(env_dual).move(
            MoveRequest(
                targets=[
                    MoveTarget(arm="left", position=(0.20, 0.0, 1.0)),
                    MoveTarget(arm="right", position=(0.20, 0.0, 1.0)),
                ],
                profile="standard",
                max_steps=3,
            )
        )
        self.assertEqual(set(fb_dual["stop_evidence"]["arms"].keys()), {"left", "right"})
        self.assertNotIn("arm", fb_dual["stop_evidence"])

    def test_direct_rgb_compact_v3_protocol_resolves_for_ds_and_qwen(self):
        proto = yaml.safe_load((REPO_ROOT / "configs/protocols/direct_rgb_compact_v3.yaml").read_text())
        bench = yaml.safe_load((REPO_ROOT / "configs/benchmarks/libero.yaml").read_text())
        for model_file in ("deepseek_official.yaml", "qwen_payg.yaml"):
            model = yaml.safe_load((REPO_ROOT / "configs/models" / model_file).read_text())
            resolved = resolve_harness(proto, benchmark=bench, model=model)
            self.assertEqual(resolved.agent.sdk_tools.mode, "mcp_only")
            self.assertFalse(resolved.backend_policy.can_execute_shell)
            self.assertEqual(resolved.mcp_tools.locate.methods, ("triangulate", "epipolar"))
            self.assertTrue(resolved.mcp_tools.locate.epipolar_guidance)
            self.assertTrue(resolved.mcp_tools.crop_zoom)
            # Default v3 protocol uses full linear history (identity) so tools+reasoning API contracts are preserved.
            self.assertEqual(resolved.execution.context_policy, "identity")
            # Explicit harness_overrides cleanly opt into image-only or image+reasoning sliding_window ablations.
            resolved_sw = resolve_harness(
                proto,
                benchmark=bench,
                model=model,
                harness_overrides={
                    "execution": {
                        "context_policy": "sliding_window",
                        "context_options": {
                            "max_input_tokens": 600000,
                            "target_input_tokens": 480000,
                            "keep_recent_blocks": 6,
                            "keep_observation_blocks": 2,
                            "min_recent_tool_images": 10,
                            "image_eviction_batch_size": 20,
                        },
                    }
                },
            )
            self.assertEqual(resolved_sw.execution.context_policy, "sliding_window")
            opts = resolved_sw.execution.context_options
            policy = create_context_policy(
                "sliding_window",
                max_estimated_input_tokens=opts.max_input_tokens,
                target_estimated_input_tokens=opts.target_input_tokens,
                keep_recent_blocks=opts.keep_recent_blocks,
                keep_observation_blocks=opts.keep_observation_blocks,
                min_recent_tool_images=opts.min_recent_tool_images,
                image_eviction_batch_size=opts.image_eviction_batch_size,
                min_recent_reasoning_items=opts.min_recent_reasoning_items,
                reasoning_eviction_batch_size=opts.reasoning_eviction_batch_size,
            )
            self.assertEqual(policy.name, "sliding_window")
            self.assertEqual(opts.min_recent_tool_images, 10)
            self.assertEqual(opts.image_eviction_batch_size, 20)
            self.assertIsNone(opts.min_recent_reasoning_items)

    def test_compact_stop_evidence_preserves_planning_rejected_arm_diagnostics(self):
        rejection_fb = {
            "pose_reached": False,
            "stop_reason": "planning_rejected",
            "stop_evidence": {
                "arm": "arm",
                "reason": "joint_jump_rejected",
                "arms": {
                    "arm": {
                        "ik_status": "joint_jump_rejected",
                        "max_joint_delta_rad": 1.42,
                        "joint_delta_limit_rad": 0.5,
                        "exceeded_joint_indices": [3, 5],
                    }
                },
            },
            "steps_executed": 0,
        }
        compact = compact_tool_payload("move", {"call_ok": True, "feedback": rejection_fb})
        ev = compact["feedback"]["stop_evidence"]
        self.assertIn("arms", ev)
        self.assertEqual(ev["arms"]["arm"]["ik_status"], "joint_jump_rejected")
        self.assertEqual(ev["arms"]["arm"]["exceeded_joint_indices"], [3, 5])

    def test_normalized_opening_feedback_short_steps_and_release_cases(self):
        # Already at closed target in < 4 steps -> opening_reached=True, opening_status="reached"
        env_short = _FakeGripperEnv({"arm": [0.02, 0.02, 0.02]})
        fb_short = MotionExecutor(env_short).gripper(GripperRequest(arms=["arm"], action="grasp", steps=2))
        self.assertFalse(fb_short["arms"]["arm"]["settled"])
        self.assertIs(fb_short["arms"]["arm"]["opening_reached"], True)
        self.assertEqual(fb_short["arms"]["arm"]["opening_status"], "reached")

        # Release reaches target -> reached; obstructed release -> pending
        env_rel_ok = _FakeGripperEnv({"arm": [0.2, 0.6, 0.9, 0.99, 1.0, 1.0, 1.0]})
        fb_rel_ok = MotionExecutor(env_rel_ok).gripper(GripperRequest(arms=["arm"], action="release"))
        self.assertIs(fb_rel_ok["arms"]["arm"]["opening_reached"], True)
        self.assertEqual(fb_rel_ok["arms"]["arm"]["opening_status"], "reached")

        env_rel_blk = _FakeGripperEnv({"arm": [0.2, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78]})
        fb_rel_blk = MotionExecutor(env_rel_blk).gripper(GripperRequest(arms=["arm"], action="release", steps=6))
        self.assertIs(fb_rel_blk["arms"]["arm"]["opening_reached"], False)
        self.assertEqual(fb_rel_blk["arms"]["arm"]["opening_status"], "pending")

    def test_triangulate_behind_camera_and_parallel_3view_ray_separation(self):
        k = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 160.0], [0.0, 0.0, 1.0]])
        # Two diverging rays intersect behind the cameras (z < 0)
        t0, t1 = np.eye(4), np.eye(4)
        t1[:3, 3] = [0.4, 0.0, 0.0]
        f0 = CameraFrame(np.zeros((320, 320, 3), np.uint8), intrinsic_K=k, T_world_from_optical=t0)
        f1 = CameraFrame(np.zeros((320, 320, 3), np.uint8), intrinsic_K=k, T_world_from_optical=t1)
        behind = triangulate([f0, f1], [[160, 120], [160, 200]])
        self.assertFalse(behind["valid"])
        self.assertIn("not_in_front_of_all_cameras", behind["reasons"])
        self.assertEqual(behind["reprojected_pixels_row_col"], [None, None])
        compact = compact_tool_payload("locate", {"method": "triangulate", "geometry": behind})
        self.assertEqual(compact["geometry"]["reprojected_pixels_row_col"], [None, None])

        # 3-view with two parallel separated rays (baseline 0.4m) + 3rd angled ray -> skew >= 0.4m
        t2 = np.eye(4)
        t2[:3, 3] = [0.2, 0.0, 0.0]
        f2 = CameraFrame(np.zeros((320, 320, 3), np.uint8), intrinsic_K=k, T_world_from_optical=t2)
        three = triangulate([f0, f1, f2], [[160, 160], [160, 160], [160, 220]])
        self.assertGreaterEqual(three["ray_closest_distance_m"], 0.39)

    def test_epipolar_small_image_consistency_and_tiny_crop_zoom_grid(self):
        # sample_segment guards max_samples=1 and spacing_px<=0
        self.assertEqual(len(sample_segment([[10, 10], [50, 50]], max_samples=1)), 1)
        self.assertGreaterEqual(len(sample_segment([[10, 10], [50, 50]], spacing_px=0.0)), 2)

        # Small 84x84 image omits samples so payload & image agree
        k = np.array([[60.0, 0.0, 42.0], [0.0, 60.0, 42.0], [0.0, 0.0, 1.0]])
        t0, t1 = np.eye(4), np.eye(4)
        t1[:3, 3] = [0.2, 0.0, 0.0]
        frames = [
            CameraFrame(np.zeros((84, 84, 3), np.uint8), intrinsic_K=k, T_world_from_optical=t0),
            CameraFrame(np.zeros((84, 84, 3), np.uint8), intrinsic_K=k, T_world_from_optical=t1),
        ]
        obs = [{"camera": "a", "pixel": [42, 42]}, {"camera": "b", "pixel": [62, 30]}]
        bad = triangulate(frames, [o["pixel"] for o in obs])
        guide = correspondence_guide(frames, obs, bad)
        self.assertIsNotNone(guide)
        self.assertNotIn("samples", guide)
        self.assertNotIn("numbered", guide["hint"])

        # 8x8 crop box [41, 41, 49, 49] still draws grid lines (step=4 hits 44 and 48)
        with tempfile.TemporaryDirectory() as tmp:
            raw = BytesIO()
            Image.new("RGB", (320, 320), color=(255, 255, 255)).save(raw, format="PNG")
            artifacts = ArtifactStore(Path(tmp))
            try:
                ref = artifacts.put_bytes(raw.getvalue(), "image/png")
                mirror = SimpleNamespace(store=artifacts, mirror_ref=lambda _: ref, local_path=lambda _: Path("/tmp/x.png"))
                manifest = {
                    "snapshot_id": "s1",
                    "state_version": 1,
                    "captured_at": 1.0,
                    "state": {},
                    "cameras": {"agentview": {"image_size": [320, 320], "rgb": ref, "calibration": {"status": "valid"}}},
                }
                ep = SimpleNamespace(
                    description=SimpleNamespace(
                        protocol_version="4",
                        environment=SimpleNamespace(
                            cameras=[SimpleNamespace(name="agentview", has_depth=False, has_calibration=True)],
                            metadata={},
                        ),
                    ),
                    env=SimpleNamespace(snapshot=lambda sid: manifest),
                    artifacts=artifacts,
                    artifact_mirror=mirror,
                )
                out = crop_zoom(ep, snapshot_id="s1", camera="agentview", box_xyxy=[41, 41, 49, 49], draw_grid=True)
                with Image.open(BytesIO(out.images[0].data)) as im:
                    arr = np.asarray(im)
                    # Yellow grid lines present even on 8x8 crop
                    self.assertTrue(np.any((arr[:, :, 0] == 255) & (arr[:, :, 1] == 230) & (arr[:, :, 2] == 0)))
            finally:
                artifacts.close()

    def test_robouse_adapter_propagates_hand_geometry(self):
        episode = SimpleNamespace(spec={"backend": "libero"}, max_steps=280, backend=SimpleNamespace(yaw_enabled=True))
        st = SimpleNamespace(gripper=1.0, control_pose=SimpleNamespace(quaternion=(1.0, 0.0, 0.0, 0.0)))
        hg = {"arm": {"closing_axis_local": [0.0, 1.0, 0.0], "max_opening_m": 0.08}}
        binding = SimpleNamespace(
            names=("arm",),
            actor_control=ArmControlCapabilities(commands=["pose"]),
            read=Mock(return_value={"arm": st}),
            hz=20.0,
            model=None,
            data=None,
            constraint="Test",
            hand_geometry=hg,
        )
        with patch.object(robouse_adapter, "create", return_value=binding), patch.object(
            robouse_adapter, "resolve_cameras"
        ), patch.object(robouse_adapter, "CameraCapture"):
            env = robouse_adapter.RoboUseAdapter(episode, episode_id="test", cameras=["agentview"], depth_enabled=False)
        self.assertEqual(env.description.metadata["hand_geometry"], hg)

    def test_v3_sliding_window_evicts_images_without_dropping_high_reasoning_turns(self):
        policy = create_context_policy(
            "sliding_window",
            max_estimated_input_tokens=95000,
            target_estimated_input_tokens=68000,
            keep_recent_blocks=6,
            keep_observation_blocks=2,
            min_recent_tool_images=6,
            image_eviction_batch_size=12,
            min_recent_reasoning_items=3,
            reasoning_eviction_batch_size=6,
        )
        items = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]}]
        # 16 tool turns * 2 images = 32 images + 16 reasoning items
        for i in range(16):
            cid = f"call_{i}"
            items.append({"type": "reasoning", "summary": [{"type": "summary_text", "text": "r" * 4000}]})
            items.append({"type": "function_call", "call_id": cid, "name": "move", "arguments": "{}"})
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": cid,
                    "output": [
                        {"type": "input_text", "text": '{"call_ok": true}'},
                        {"type": "input_image", "image_url": "data:image/webp;base64," + "A" * 2000},
                        {"type": "input_image", "image_url": "data:image/webp;base64," + "B" * 2000},
                    ],
                }
            )
        req = ContextRequest(body={"model": "deepseek-flash", "input": items}, wire_format="responses")
        decision = policy.select(req)
        self.assertEqual(decision.reason, "image_window+reasoning_window")
        # 16 reasoning items with keep_n=3, batch_size=6 -> (16-3)//6*6 = 12 evicted, keeps 4
        self.assertEqual(len(decision.dropped_item_ids), 12)
        remaining_calls = [it for it in decision.request.items if it.get("type") == "function_call"]
        remaining_reasoning = [it for it in decision.request.items if it.get("type") == "reasoning"]
        self.assertEqual(len(remaining_calls), 16)
        self.assertEqual(len(remaining_reasoning), 4)
        # 32 images with keep_n=6, batch_size=12 -> (32-6)//12*12 = 24 evicted, keeps 8
        remaining_imgs = sum(
            1
            for item in decision.request.items
            if isinstance(item.get("output"), list)
            for part in item["output"]
            if isinstance(part, dict) and part.get("type") == "input_image"
        )
        self.assertEqual(remaining_imgs, 8)

    # ------------------------------------------------------------------
    # Iteration 2: Premature turn-end continuation, tolerance-aware
    # divergence scoring, epipolar sample point_xyz, joint_limit_margin_rad
    # ------------------------------------------------------------------

    def test_codex_premature_turn_continuation_and_stopping_guards(self):
        import threading
        import time

        from pi_rua.runtime.agents.codex.agent import CodexAgent, _tool_item_reports_episode_ended

        def _make_fake_sdk(turn_events_list):
            turn_inputs = []

            class _FakeTurn:
                def __init__(self, events):
                    self._events = events

                def stream(self):
                    return iter(self._events)

                def interrupt(self):
                    pass

            class _FakeThread:
                id = "th_iter2"

                def turn(self, text, **_kw):
                    turn_inputs.append(text)
                    idx = len(turn_inputs) - 1
                    return _FakeTurn(turn_events_list[idx])

            class _FakeCodexCtx:
                def __init__(self, config):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

                def thread_start(self, **_kw):
                    return _FakeThread()

            return SimpleNamespace(Codex=_FakeCodexCtx, __version__="0.0.1"), turn_inputs

        def _ev_msg(text):
            return {
                "method": "item/completed",
                "payload": {"item": {"type": "agentMessage", "text": text}},
            }

        def _ev_tool(tool, args=None, content_items=None):
            return {
                "method": "item/completed",
                "payload": {
                    "item": {
                        "type": "mcpToolCall",
                        "tool": tool,
                        "arguments": args or {},
                        "result": {"content": content_items or []},
                    }
                },
            }

        ev_done = {"method": "turn/completed", "payload": {}}

        # 1. Premature mid-word EOS recovers on the same thread and finishes cleanly
        sdk, inputs = _make_fake_sdk(
            [
                [_ev_msg("The bow"), ev_done],
                [
                    _ev_tool("mcp__pi_rua__finish", {"status": "success"}),
                    _ev_msg("Done."),
                    ev_done,
                ],
            ]
        )
        state = {}
        CodexAgent._run_sdk_session(
            sdk, SimpleNamespace(cwd=".", env={}), {}, "initial task", 0, state, None, max_continuations=3
        )
        self.assertEqual(len(inputs), 2)
        self.assertEqual(state["continuations"], 1)
        self.assertEqual(state["finish_request"], {"status": "success"})

        # 2. Active tool result reporting state.ended=True inside nested text dict blocks continuation
        ended_item = {
            "result": {
                "content": [
                    {"type": "text", "text": json.dumps({"call_ok": True, "state": {"ended": True}, "remaining_steps": 5})}
                ]
            }
        }
        self.assertTrue(_tool_item_reports_episode_ended(ended_item))
        sdk2, inputs2 = _make_fake_sdk(
            [
                [
                    _ev_tool(
                        "mcp__pi_rua__move",
                        {},
                        [{"type": "text", "text": json.dumps({"call_ok": True, "state": {"ended": True}})}],
                    ),
                    _ev_msg("Episode ended naturally."),
                    ev_done,
                ]
            ]
        )
        state2 = {}
        CodexAgent._run_sdk_session(
            sdk2, SimpleNamespace(cwd=".", env={}), {}, "initial task", 0, state2, None, max_continuations=3
        )
        self.assertEqual(len(inputs2), 1)
        self.assertTrue(state2["episode_ended"])
        self.assertEqual(state2["continuations"], 0)

        # 3. Remaining steps == 0 or native_end also blocks continuation
        self.assertTrue(
            _tool_item_reports_episode_ended(
                {"result": {"content": [{"type": "text", "text": json.dumps({"call_ok": True, "remaining_steps": 0})}]}}
            )
        )
        self.assertTrue(
            _tool_item_reports_episode_ended(
                {
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps({"call_ok": True, "feedback": {"stop_reason": "native_end"}})}
                        ]
                    }
                }
            )
        )
        # Failed call (call_ok=False) does not mark episode ended
        self.assertFalse(
            _tool_item_reports_episode_ended(
                {"result": {"content": [{"type": "text", "text": json.dumps({"call_ok": False, "remaining_steps": 0})}]}}
            )
        )

        # 4. Stubborn non-tool-calling agent exits after 1 confirmation nudge (zero-tool circuit breaker)
        sdk3, inputs3 = _make_fake_sdk([[_ev_msg(f"text {i}"), ev_done] for i in range(5)])
        state3 = {}
        CodexAgent._run_sdk_session(
            sdk3, SimpleNamespace(cwd=".", env={}), {}, "initial task", 0, state3, None, max_continuations=2
        )
        self.assertEqual(len(inputs3), 2)
        self.assertEqual(state3["continuations"], 1)
        self.assertIsNone(state3["finish_request"])
        self.assertIn("do not call finish if the task is incomplete", inputs3[1])

        # 4b. Agent that resumes tool calls after a nudge retains up to max_continuations separate recoveries
        sdk3b, inputs3b = _make_fake_sdk(
            [
                [_ev_msg("mid-thought stall 1"), ev_done],
                [_ev_tool("mcp__pi_rua__capture_scene", {}, [{"type": "text", "text": json.dumps({"call_ok": True})}]), ev_done],
                [_ev_tool("mcp__pi_rua__finish", {"status": "success"}, [{"type": "text", "text": json.dumps({"call_ok": True})}]), ev_done],
            ]
        )
        state3b = {}
        CodexAgent._run_sdk_session(
            sdk3b, SimpleNamespace(cwd=".", env={}), {}, "initial task", 0, state3b, None, max_continuations=2
        )
        self.assertEqual(len(inputs3b), 3)
        self.assertEqual(state3b["continuations"], 2)
        self.assertEqual(state3b["finish_request"], {"status": "success"})

        # 4c. Tool calls in attempt 0 followed by 0 new tool calls in attempt 1 still trips the circuit breaker
        sdk3c, inputs3c = _make_fake_sdk(
            [
                [
                    _ev_tool("mcp__pi_rua__capture_scene", {}, [{"type": "text", "text": json.dumps({"call_ok": True})}]),
                    _ev_msg("Cannot complete within remaining steps."),
                    ev_done,
                ],
                [_ev_msg("Confirmed, ending without calling finish."), ev_done],
                [_ev_msg("should never run"), ev_done],
            ]
        )
        state3c = {}
        CodexAgent._run_sdk_session(
            sdk3c, SimpleNamespace(cwd=".", env={}), {}, "initial task", 0, state3c, None, max_continuations=3
        )
        self.assertEqual(len(inputs3c), 2)
        self.assertEqual(state3c["continuations"], 1)
        self.assertEqual(state3c["tool_calls"], 1)
        self.assertIsNone(state3c["finish_request"])

        # 4d. Reasoning-only EOS on attempt 1 does NOT trip the text-confirmation circuit breaker
        ev_reason = {
            "method": "item/completed",
            "payload": {"item": {"type": "reasoning", "summary": ["thinking..."]}},
        }
        sdk3d, inputs3d = _make_fake_sdk(
            [
                [_ev_msg("partial"), ev_done],
                [ev_reason, ev_done],
                [_ev_tool("mcp__pi_rua__finish", {"status": "success"}, [{"type": "text", "text": json.dumps({"call_ok": True})}]), ev_done],
            ]
        )
        state3d = {}
        CodexAgent._run_sdk_session(
            sdk3d, SimpleNamespace(cwd=".", env={}), {}, "initial task", 0, state3d, None, max_continuations=2
        )
        self.assertEqual(len(inputs3d), 3)
        self.assertEqual(state3d["finish_request"], {"status": "success"})

        # 4e. Valid finish followed by closing agentMessage at turns == max_turns must NOT set stop_reason='max_turns'
        sdk_fin_max, inputs_fin_max = _make_fake_sdk(
            [
                [
                    _ev_msg("step 1"),
                    _ev_tool("mcp__pi_rua__finish", {"status": "success", "summary": "done"}, [{"type": "text", "text": json.dumps({"call_ok": True})}]),
                    _ev_msg("All requirements verified."),
                    ev_done,
                ]
            ]
        )
        state_fin_max = {}
        CodexAgent._run_sdk_session(
            sdk_fin_max, SimpleNamespace(cwd=".", env={}), {}, "initial task", 1, state_fin_max, None, max_continuations=3
        )
        self.assertEqual(len(inputs_fin_max), 1)
        self.assertEqual(state_fin_max["finish_request"], {"status": "success", "summary": "done"})
        self.assertIsNone(state_fin_max.get("stop_reason"))

        # 4f. collabAgentToolCall increments tool_calls so it does not falsely trip the 0-tool breaker
        ev_collab = {
            "method": "item/completed",
            "payload": {"item": {"type": "collabAgentToolCall", "tool": "spawn_agent"}},
        }
        sdk_collab, inputs_collab = _make_fake_sdk(
            [
                [_ev_msg("initial"), ev_done],
                [ev_collab, ev_done],
                [_ev_tool("mcp__pi_rua__finish", {"status": "success"}, [{"type": "text", "text": json.dumps({"call_ok": True})}]), ev_done],
            ]
        )
        state_collab = {}
        CodexAgent._run_sdk_session(
            sdk_collab, SimpleNamespace(cwd=".", env={}), {}, "initial task", 0, state_collab, None, max_continuations=2
        )
        self.assertEqual(len(inputs_collab), 3)
        self.assertEqual(state_collab["tool_calls"], 2)
        self.assertEqual(state_collab["finish_request"], {"status": "success"})

        # 5. Cancel event / expired deadline / max_turns prevent continuation
        cancel_ev = threading.Event()
        cancel_ev.set()
        sdk4, inputs4 = _make_fake_sdk([[_ev_msg("hi"), ev_done]])
        state4 = {}
        CodexAgent._run_sdk_session(
            sdk4,
            SimpleNamespace(cwd=".", env={}),
            {},
            "initial task",
            0,
            state4,
            None,
            max_continuations=3,
            cancel_event=cancel_ev,
        )
        self.assertEqual(len(inputs4), 0)

        sdk5, inputs5 = _make_fake_sdk([[_ev_msg("hi"), ev_done], [_ev_msg("never"), ev_done]])
        state5 = {}
        CodexAgent._run_sdk_session(
            sdk5,
            SimpleNamespace(cwd=".", env={}),
            {},
            "initial task",
            1,
            state5,
            None,
            max_continuations=3,
        )
        self.assertEqual(len(inputs5), 1)
        self.assertEqual(state5["stop_reason"], "max_turns")

        # 5b. Paired progress notes alongside tool calls inside one turn must NOT trip max_turns > 0
        sdk_paired, inputs_paired = _make_fake_sdk(
            [
                [
                    _ev_msg("Note 1: locating bowl"),
                    _ev_tool("mcp__pi_rua__locate", {}, [{"type": "text", "text": json.dumps({"call_ok": True})}]),
                    _ev_msg("Note 2: moving above bowl"),
                    _ev_tool("mcp__pi_rua__move", {}, [{"type": "text", "text": json.dumps({"call_ok": True})}]),
                    _ev_msg("Note 3: grasping bowl"),
                    _ev_tool("mcp__pi_rua__grasp", {}, [{"type": "text", "text": json.dumps({"call_ok": True})}]),
                    _ev_msg("Note 4: finishing"),
                    _ev_tool("mcp__pi_rua__finish", {"status": "success"}, [{"type": "text", "text": json.dumps({"call_ok": True})}]),
                    _ev_msg("Task verified complete."),
                    ev_done,
                ]
            ]
        )
        state_paired = {}
        CodexAgent._run_sdk_session(
            sdk_paired,
            SimpleNamespace(cwd=".", env={}),
            {},
            "initial task",
            2,
            state_paired,
            None,
            max_continuations=3,
        )
        self.assertEqual(len(inputs_paired), 1)
        self.assertEqual(state_paired["finish_request"], {"status": "success"})
        self.assertIsNone(state_paired.get("stop_reason"))
        self.assertEqual(state_paired["turns"], 1)

        sdk6, inputs6 = _make_fake_sdk([[_ev_msg("hi"), ev_done]])
        state6 = {}
        CodexAgent._run_sdk_session(
            sdk6,
            SimpleNamespace(cwd=".", env={}),
            {},
            "initial task",
            0,
            state6,
            None,
            max_continuations=3,
            deadline=time.monotonic() - 1.0,
        )
        self.assertEqual(len(inputs6), 0)
        self.assertEqual(state6["stop_reason"], "wall_time_limit")

        # 6. Failed or interrupted turn/completed MUST NOT trigger continuation
        sdk_fail, inputs_fail = _make_fake_sdk(
            [
                [
                    {
                        "method": "turn/completed",
                        "payload": {"turn": {"status": "failed", "error": {"message": "502 bad gateway"}}},
                    }
                ],
                [_ev_msg("should never run"), ev_done],
            ]
        )
        state_fail = {}
        CodexAgent._run_sdk_session(
            sdk_fail, SimpleNamespace(cwd=".", env={}), {}, "initial task", 0, state_fail, None, max_continuations=3
        )
        self.assertEqual(len(inputs_fail), 1)
        self.assertFalse(state_fail["completed"])
        self.assertEqual(state_fail["continuations"], 0)
        self.assertIn("502 bad gateway", state_fail["error"])

        sdk_int, inputs_int = _make_fake_sdk(
            [[{"method": "turn/completed", "payload": {"turn": {"status": "interrupted"}}}]]
        )
        state_int = {}
        CodexAgent._run_sdk_session(
            sdk_int, SimpleNamespace(cwd=".", env={}), {}, "initial task", 0, state_int, None, max_continuations=3
        )
        self.assertEqual(len(inputs_int), 1)
        self.assertFalse(state_int["completed"])
        self.assertEqual(state_int["continuations"], 0)

        # 7. Rejected finish (call_ok=False / isError=True) does NOT set finish_request and allows continuation
        sdk_rej, inputs_rej = _make_fake_sdk(
            [
                [
                    _ev_tool(
                        "mcp__pi_rua__finish",
                        {"status": "success"},
                        [{"type": "text", "text": json.dumps({"call_ok": False, "error": "observe first"})}],
                    ),
                    _ev_msg("Oops, let me check."),
                    ev_done,
                ],
                [
                    _ev_tool(
                        "mcp__pi_rua__finish",
                        {"status": "success"},
                        [{"type": "text", "text": json.dumps({"call_ok": True})}],
                    ),
                    ev_done,
                ],
            ]
        )
        state_rej = {}
        CodexAgent._run_sdk_session(
            sdk_rej, SimpleNamespace(cwd=".", env={}), {}, "initial task", 0, state_rej, None, max_continuations=3
        )
        self.assertEqual(len(inputs_rej), 2)
        self.assertEqual(state_rej["continuations"], 1)
        self.assertEqual(state_rej["finish_request"], {"status": "success"})
        self.assertNotIn("cannot be completed", inputs_rej[1])

        # 7b. Native-ended motion followed by rejected finish ends cleanly with finish_request=None
        sdk_end_rej, inputs_end_rej = _make_fake_sdk(
            [
                [
                    _ev_tool(
                        "mcp__pi_rua__move",
                        {},
                        [{"type": "text", "text": json.dumps({"call_ok": True, "state": {"ended": True}, "remaining_steps": 0})}],
                    ),
                    _ev_tool(
                        "mcp__pi_rua__finish",
                        {"status": "success"},
                        [{"type": "text", "text": json.dumps({"call_ok": False, "error": "Episode has already ended natively"})}],
                    ),
                    _ev_msg("Episode ended."),
                    ev_done,
                ],
                [_ev_msg("should never run"), ev_done],
            ]
        )
        state_end_rej = {}
        CodexAgent._run_sdk_session(
            sdk_end_rej, SimpleNamespace(cwd=".", env={}), {}, "initial task", 0, state_end_rej, None, max_continuations=3
        )
        self.assertEqual(len(inputs_end_rej), 1)
        self.assertTrue(state_end_rej["episode_ended"])
        self.assertIsNone(state_end_rej["finish_request"])

        # 8. Non-terminal submit_subtask continues with submit_subtask-specific prompt
        sdk_sub, inputs_sub = _make_fake_sdk(
            [
                [
                    _ev_tool(
                        "mcp__pi_rua__submit_subtask",
                        {},
                        [{"type": "text", "text": json.dumps({"call_ok": True, "ended": False})}],
                    ),
                    ev_done,
                ],
                [
                    _ev_tool(
                        "mcp__pi_rua__submit_subtask",
                        {"summary": "all done"},
                        [{"type": "text", "text": json.dumps({"call_ok": True, "ended": True})}],
                    ),
                    ev_done,
                ],
            ]
        )
        state_sub = {}
        CodexAgent._run_sdk_session(
            sdk_sub,
            SimpleNamespace(cwd=".", env={}),
            {},
            "initial task",
            0,
            state_sub,
            None,
            max_continuations=3,
            completion_tool="submit_subtask",
        )
        self.assertEqual(len(inputs_sub), 2)
        self.assertIn("submit_subtask", inputs_sub[1])
        self.assertEqual(state_sub["finish_request"], {"summary": "all done"})

        # 9. wait_for_tools nested results[*].output and camelCase contentItems detect episode_ended
        wait_item = {
            "result": {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "call_ok": True,
                                "results": [
                                    {"job_id": "j1", "output": {"call_ok": True, "state": {"ended": True}}}
                                ],
                            }
                        ),
                    }
                ]
            }
        }
        self.assertTrue(_tool_item_reports_episode_ended(wait_item))
        camel_item = SimpleNamespace(
            status="completed",
            contentItems=[SimpleNamespace(text=json.dumps({"call_ok": True, "remaining_steps": 0}))],
        )
        self.assertTrue(_tool_item_reports_episode_ended(camel_item))
        # MCP isError=True blocks episode_ended
        self.assertFalse(
            _tool_item_reports_episode_ended(
                {"result": {"isError": True, "content": [{"type": "text", "text": json.dumps({"ended": True})}]}}
            )
        )

        # 10. Mid-session cancel_event stops before attempt 1 and suppresses unwinding error
        mid_cancel = threading.Event()
        turn_count = [0]

        class _MidCancelTurn:
            def stream(self):
                turn_count[0] += 1
                yield _ev_msg("partial")
                mid_cancel.set()
                yield ev_done

            def interrupt(self):
                pass

        class _MidCancelCodex:
            def __init__(self, config):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def thread_start(self, **_kw):
                return SimpleNamespace(id="th_mid", turn=lambda text, **_k: _MidCancelTurn())

        state_mid = {}
        CodexAgent._run_sdk_session(
            SimpleNamespace(Codex=_MidCancelCodex, __version__="0.0.1"),
            SimpleNamespace(cwd=".", env={}),
            {},
            "initial task",
            0,
            state_mid,
            None,
            max_continuations=3,
            cancel_event=mid_cancel,
        )
        self.assertEqual(turn_count[0], 1)
        self.assertEqual(state_mid["continuations"], 0)
        self.assertNotIn("error", state_mid)

        # 11. _completion_tool_name supports Toolkit.get_tool_names() fallback
        from pi_rua.runtime.agents.codex.agent import _completion_tool_name

        self.assertEqual(
            _completion_tool_name(SimpleNamespace(get_tool_names=lambda: ["move", "finish"]), None),
            "finish",
        )
        self.assertEqual(
            _completion_tool_name(SimpleNamespace(get_tool_names=lambda: ["move", "submit_subtask"]), None),
            "submit_subtask",
        )
        self.assertIsNone(
            _completion_tool_name(SimpleNamespace(get_tool_names=lambda: ["move", "grasp"]), None)
        )

    def test_codex_consume_main_turn_flushes_pending_msg_on_failed_interrupted_and_eof(self):
        from pi_rua.runtime.agents.codex.agent import _consume_main_turn
        from pi_rua.runtime.agents.codex.events import CodexAgentEventAdapter
        from pi_rua.runtime.events import AssistantText, EventBus

        def _make_state():
            return {
                "texts": [],
                "turns": 0,
                "tool_calls": 0,
                "steps": 0,
                "finish_request": None,
                "episode_ended": False,
                "continuations": 0,
                "pending_reasoning": False,
                "completed": False,
            }

        def _ev_msg(text):
            return {
                "method": "item/completed",
                "payload": {"item": {"type": "agentMessage", "text": text}},
            }

        def _ev_tool(tool="mcp__pi_rua__move"):
            return {
                "method": "item/completed",
                "payload": {
                    "item": {
                        "type": "mcpToolCall",
                        "tool": tool,
                        "arguments": {},
                        "result": {"content": [{"type": "text", "text": json.dumps({"call_ok": True})}]},
                    }
                },
            }

        # 1. Standalone agentMessage + turn/completed(failed / interrupted / non-None error)
        for label, turn_payload in (
            ("failed", {"status": "failed", "error": {"message": "502 bad gateway"}}),
            ("interrupted", {"status": "interrupted"}),
            ("error_only", {"status": "completed", "error": {"message": "upstream reset"}}),
        ):
            with self.subTest(case=label):
                state = _make_state()
                bus = EventBus()
                sdk_events = CodexAgentEventAdapter()
                turn = SimpleNamespace(
                    stream=lambda tp=turn_payload: iter(
                        [_ev_msg("standalone before abort"), {"method": "turn/completed", "payload": {"turn": tp}}]
                    ),
                    interrupt=lambda: None,
                )
                _consume_main_turn(turn, state, state["texts"], max_turns=0, bus=bus, sdk_events=sdk_events)
                emitted = [e for e in bus.replay() if isinstance(e, AssistantText)]
                self.assertEqual(len(emitted), 1)
                self.assertEqual(emitted[0].turn, 1)
                self.assertEqual(state["turns"], emitted[0].turn)
                self.assertFalse(state["completed"])

        # 2. Paired agentMessage + tool call + turn/completed(failed) keeps turns == 0
        state_paired = _make_state()
        bus_paired = EventBus()
        turn_paired = SimpleNamespace(
            stream=lambda: iter(
                [
                    _ev_msg("paired commentary before tool"),
                    _ev_tool(),
                    {"method": "turn/completed", "payload": {"turn": {"status": "failed"}}},
                ]
            ),
            interrupt=lambda: None,
        )
        _consume_main_turn(
            turn_paired,
            state_paired,
            state_paired["texts"],
            max_turns=0,
            bus=bus_paired,
            sdk_events=CodexAgentEventAdapter(),
        )
        self.assertEqual(state_paired["turns"], 0)
        self.assertEqual(state_paired["tool_calls"], 1)
        self.assertFalse(state_paired["completed"])

        # 3. Truncated stream EOF without turn/completed still flushes pending standalone message
        state_eof = _make_state()
        bus_eof = EventBus()
        turn_eof = SimpleNamespace(
            stream=lambda: iter([_ev_msg("standalone before eof")]),
            interrupt=lambda: None,
        )
        _consume_main_turn(
            turn_eof,
            state_eof,
            state_eof["texts"],
            max_turns=0,
            bus=bus_eof,
            sdk_events=CodexAgentEventAdapter(),
        )
        emitted_eof = [e for e in bus_eof.replay() if isinstance(e, AssistantText)]
        self.assertEqual(len(emitted_eof), 1)
        self.assertEqual(state_eof["turns"], emitted_eof[0].turn)
        self.assertFalse(state_eof["completed"])

        # 4. Mid-stream exception after standalone agentMessage also flushes state["turns"]
        def _raising_stream():
            yield _ev_msg("standalone before stream error")
            raise RuntimeError("transport dropped")

        state_exc = _make_state()
        bus_exc = EventBus()
        turn_exc = SimpleNamespace(stream=_raising_stream, interrupt=lambda: None)
        with self.assertRaises(RuntimeError):
            _consume_main_turn(
                turn_exc,
                state_exc,
                state_exc["texts"],
                max_turns=0,
                bus=bus_exc,
                sdk_events=CodexAgentEventAdapter(),
            )
        emitted_exc = [e for e in bus_exc.replay() if isinstance(e, AssistantText)]
        self.assertEqual(len(emitted_exc), 1)
        self.assertEqual(state_exc["turns"], emitted_exc[0].turn)
        self.assertFalse(state_exc["completed"])

    def test_pose_tracker_tolerance_aware_divergence_allows_in_tolerance_rotation_drift(self):
        from pi_rua.embodied.manipulation.contracts import MOTION_PROFILES
        from pi_rua.embodied.manipulation.pose import relative_rotation
        from pi_rua.embodied.manipulation.tracker import PoseTracker

        q0 = (1.0, 0.0, 0.0, 0.0)
        q_target = tuple(float(x) for x in relative_rotation(q0, [0.0, 1.0, 0.0], -0.90, "world"))
        q_step1 = tuple(float(x) for x in relative_rotation(q0, [0.0, 1.0, 0.0], -0.016, "world"))
        q_step2 = tuple(float(x) for x in relative_rotation(q0, [0.0, 1.0, 0.0], -0.032, "world"))
        q_step3 = tuple(float(x) for x in relative_rotation(q0, [0.0, 1.0, 0.0], -0.050, "world"))

        # Pure rotation with 1.4cm -> 2.65cm -> 2.8cm transient drift (all <= 0.03m standard tolerance)
        # while orientation improves must NOT falsely trigger diverging!
        tracker = PoseTracker(
            initial_pose=[0.0, 0.0, 1.0, *q0],
            target_xyz=[0.0, 0.0, 1.0],
            target_quaternion=q_target,
            gripper=0.0,
            rotation_radius_m=0.15,
            profile=MOTION_PROFILES["standard"],
        )
        self.assertIsNone(tracker.update([0.014, 0.0, 1.0, *q_step1]))
        self.assertIsNone(tracker.update([0.0265, 0.0, 1.0, *q_step2]))
        self.assertIsNone(tracker.update([0.028, 0.0, 1.0, *q_step3]))

        # Genuine escape beyond position tolerance STILL triggers diverging
        self.assertIsNone(tracker.update([0.050, 0.0, 1.0, *q_step3]))
        div = tracker.update([0.075, 0.0, 1.0, *q_step3])
        self.assertIsNotNone(div)
        self.assertEqual(div[0], "diverging")
        self.assertFalse(div[1]["position_reached"])

        # Genuine orientation divergence while position stays at zero ALSO triggers diverging
        q_bad1 = tuple(float(x) for x in relative_rotation(q0, [0.0, 1.0, 0.0], +0.15, "world"))
        q_bad2 = tuple(float(x) for x in relative_rotation(q0, [0.0, 1.0, 0.0], +0.30, "world"))
        tracker_ori = PoseTracker(
            initial_pose=[0.0, 0.0, 1.0, *q0],
            target_xyz=[0.0, 0.0, 1.0],
            target_quaternion=q_target,
            gripper=0.0,
            rotation_radius_m=0.15,
            profile=MOTION_PROFILES["standard"],
        )
        self.assertIsNone(tracker_ori.update([0.0, 0.0, 1.0, *q_bad1]))
        div_ori = tracker_ori.update([0.0, 0.0, 1.0, *q_bad2])
        self.assertIsNotNone(div_ori)
        self.assertEqual(div_ori[0], "diverging")
        self.assertTrue(div_ori[1]["position_reached"])
        self.assertFalse(div_ori[1]["orientation_reached"])

        # Slow cumulative sawtooth drift outside tolerance (> 5cm above best_score) while rotating is still caught
        tracker_slow = PoseTracker(
            initial_pose=[0.0, 0.0, 1.0, *q0],
            target_xyz=[0.0, 0.0, 1.0],
            target_quaternion=q_target,
            gripper=0.0,
            rotation_radius_m=0.15,
            profile=MOTION_PROFILES["standard"],
        )
        # Orientation improves slightly each step (evading stall) while position sawtooth-escapes beyond best_score + 0.05
        div_saw = None
        for step_idx, dx in enumerate((0.045, 0.042, 0.060, 0.057, 0.075, 0.072, 0.095, 0.120), start=1):
            q_prog = tuple(float(x) for x in relative_rotation(q0, [0.0, 1.0, 0.0], -0.02 * step_idx, "world"))
            res = tracker_slow.update([dx, 0.0, 1.0, *q_prog])
            if res is not None:
                div_saw = res
                break
        self.assertIsNotNone(div_saw)
        self.assertEqual(div_saw[0], "diverging")

    def test_epipolar_samples_attach_calibrated_3d_point_xyz(self):
        k = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 160.0], [0.0, 0.0, 1.0]])
        poses = [np.eye(4), np.eye(4)]
        poses[1][0, 3] = 0.4
        raw = BytesIO()
        Image.new("RGB", (320, 320), color=(255, 255, 255)).save(raw, format="PNG")
        mirror = Mock()
        mirror.store.read_bytes.return_value = raw.getvalue()
        mirror.mirror_ref.side_effect = lambda ref: {"artifact_id": ref}
        cameras = [SimpleNamespace(name=n, has_calibration=True) for n in ("a", "b")]
        episode = SimpleNamespace(
            env=Mock(),
            artifact_mirror=mirror,
            artifacts=Mock(),
            resolve_snapshot_id=lambda token: "snap1",
            description=SimpleNamespace(environment=SimpleNamespace(cameras=cameras, metadata={})),
        )
        episode.artifacts.put_bytes.return_value = {"artifact_id": "ov"}
        episode.env.snapshot.return_value = {
            "state_version": 3,
            "cameras": {
                n: {"rgb": n, "intrinsic_K": k, "T_world_from_optical": pose}
                for n, pose in zip(("a", "b"), poses, strict=True)
            },
        }
        tools = SceneTools(episode, allowed_locate_methods=["triangulate", "epipolar"], epipolar_guidance=True)

        # Anchor cam a at [180, 200] -> ray through (0.2*z, 0.1*z, z)
        # In cam b (shifted +0.4m along X): at z=1.0 -> X_b=-0.2 -> col=120, row=180
        preview = tools.locate(method="epipolar", snapshot_id="s1", camera="a", point=[180, 200], target_camera="b")
        samples = preview.extra["samples"]
        valid_samples = [s for s in samples if "point_xyz" in s]
        self.assertGreaterEqual(len(valid_samples), 2)
        for s in valid_samples:
            pt = np.asarray(s["point_xyz"], dtype=float)
            self.assertEqual(pt.shape, (3,))
            # Verify point lies on cam a ray and projects accurately to sample pixel in cam b
            self.assertGreater(pt[2], 0.0)
            col_b = 160.0 + 200.0 * ((pt[0] - 0.4) / pt[2])
            row_b = 160.0 + 200.0 * (pt[1] / pt[2])
            self.assertLess(float(np.hypot(row_b - s["pixel"][0], col_b - s["pixel"][1])), 1.5)

        # Production raw_outputs=True + compact wire projection rounds samples[].point_xyz to <= 5 decimals
        tools_raw = SceneTools(
            episode, allowed_locate_methods=["triangulate", "epipolar"], epipolar_guidance=True, raw_outputs=True
        )
        preview_raw = tools_raw.locate(
            method="epipolar", snapshot_id="s1", camera="a", point=[181, 201], target_camera="b"
        )
        wire = ModelPayloadProjector(
            PresentationPolicy(mode="compact"), tool_metadata=default_embodied_tool_metadata()
        ).project("c1", "locate", preview_raw).payload
        wire_valid = [s for s in wire["samples"] if "point_xyz" in s]
        self.assertGreaterEqual(len(wire_valid), 2)
        for s in wire_valid:
            for coord in s["point_xyz"]:
                self.assertAlmostEqual(coord, round(coord, 5), places=12)

        # Invalid / behind-camera / parallel sample pixels gracefully omit point_xyz
        from pi_rua.embodied.perception.epipolar import annotate_sample_points

        fa = CameraFrame(np.zeros((320, 320, 3), np.uint8), intrinsic_K=k, T_world_from_optical=poses[0])
        fb = CameraFrame(np.zeros((320, 320, 3), np.uint8), intrinsic_K=k, T_world_from_optical=poses[1])
        annotated = annotate_sample_points(
            fa,
            fb,
            [180, 200],
            [
                {"id": 1, "pixel": [180, 120]},  # exact point (0.2, 0.1, 1.0)
                {"id": 2, "pixel": [180, 220]},  # diverging / behind camera -> invalid
                {"id": 3, "pixel": [180, 200]},  # parallel ray -> invalid
            ],
        )
        self.assertIn("point_xyz", annotated[0])
        np.testing.assert_allclose(annotated[0]["point_xyz"], [0.2, 0.1, 1.0], atol=1e-4)
        self.assertNotIn("point_xyz", annotated[1])
        self.assertNotIn("point_xyz", annotated[2])

        # Failed triangulate epipolar_guide also carries calibrated point_xyz on valid samples
        bad = tools.locate(
            method="triangulate",
            snapshot_id="s1",
            observations=[{"camera": "a", "pixel": [180, 200]}, {"camera": "b", "pixel": [210, 120]}],
        )
        guide = bad.extra["geometry"]["epipolar_guide"]
        self.assertTrue(any("point_xyz" in s for s in guide["samples"]))

    def test_osc_joint_limit_margin_and_presentation_rounding(self):
        # Presentation rounding + compact_state_for_model preserve 0.0, round joint_limit_margin_rad
        # and joint_limit_tightest.margin_rad while keeping int indices untouched
        from pi_rua.embodied.presentation import state_for_model

        formatted = state_for_model(
            {
                "arms": {
                    "arm": {
                        "control_pose": {"position": [0.0, 0.0, 1.0], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                        "metadata": {
                            "joint_limit_margin_rad": 0.123456789,
                            "joint_limit_tightest": {
                                "joint": "robot0_joint4",
                                "index": 4,
                                "total_joints": 7,
                                "bound": "lower",
                                "margin_rad": 0.0123456,
                                "escape_rotation_axis_world": [-0.3941234, 0.9190001, 0.0300001],
                            },
                        },
                    }
                }
            }
        )
        self.assertEqual(formatted["arms"]["arm"]["metadata"]["joint_limit_margin_rad"], 0.12346)
        self.assertEqual(
            formatted["arms"]["arm"]["metadata"]["joint_limit_tightest"],
            {
                "joint": "robot0_joint4",
                "index": 4,
                "total_joints": 7,
                "bound": "lower",
                "margin_rad": 0.0123,
                "escape_rotation_axis_world": [-0.394, 0.919, 0.03],
            },
        )
        compact_zero = compact_state_for_model(
            {
                "arms": {
                    "arm": {
                        "control_pose": {"position": [0.0, 0.0, 1.0], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                        "metadata": {"joint_limit_margin_rad": 0.0},
                    }
                }
            }
        )
        self.assertEqual(compact_zero["arms"]["arm"]["metadata"]["joint_limit_margin_rad"], 0.0)

        if importlib.util.find_spec("scipy") is None:
            return
        from pi_rua.envs.adapters.robouse.environment.backends.osc import OSC

        class _FakeJoint:
            def __init__(self, jid):
                self.id = jid

        class _FakeModelWithLimits:
            def __init__(self):
                # Include hinge (3), unlimited hinge (3), slide (2, metres - must skip!), free (0 - must skip!)
                self._joints = {"j_free": 0, "j_slide": 1, "j0": 2, "j1": 3, "j2_unlimited": 4, "j_other_arm": 5}
                self.jnt_type = np.array([0, 2, 3, 3, 3, 3], dtype=int)
                self.jnt_limited = np.array([0, 1, 1, 1, 0, 1], dtype=int)
                self.jnt_qposadr = np.array([0, 7, 8, 9, 10, 11], dtype=int)
                self.jnt_range = np.array(
                    [
                        [0.0, 0.0],
                        [-0.05, 0.05],  # slide joint at 0.049 -> 0.001 m margin, MUST be ignored!
                        [-2.0, 2.0],
                        [-1.0, 1.0],
                        [0.0, 0.0],
                        [-1.0, 1.0],  # other arm at 0.99 -> 0.01 rad, excluded by controller.qpos_index!
                    ],
                    dtype=float,
                )

            def joint(self, name):
                return _FakeJoint(self._joints[name])

        osc_obj = object.__new__(OSC)
        osc_obj.model = _FakeModelWithLimits()
        qpos = np.zeros(12, dtype=float)
        qpos[7] = 0.049
        qpos[8] = 0.2
        qpos[9] = 0.87654321
        qpos[10] = 99.0
        qpos[11] = 0.99
        osc_obj.data = SimpleNamespace(qpos=qpos)
        # NumPy array robot_joints + length mismatch with _ref_joint_pos_indexes still works via jnt_qposadr
        robot = SimpleNamespace(
            robot_joints=np.array(["j_free", "j_slide", "j0", "j1", "j2_unlimited", "j_other_arm"]),
            _ref_joint_pos_indexes={"right": [8, 9, 10]},
            arms=["right"],
        )
        ctrl = SimpleNamespace(qpos_index=np.array([8, 9, 10]))
        margin, tightest = osc_obj._joint_limit_info(robot, controller=ctrl)
        self.assertIsNotNone(margin)
        # j_slide (0.001 m), j_free, j2_unlimited, and j_other_arm (0.01 rad) are excluded -> min is j1 margin
        self.assertAlmostEqual(margin, 1.0 - 0.87654321, places=7)
        self.assertEqual(osc_obj._joint_limit_margin(robot, controller=ctrl), margin)
        # j2_unlimited still counts in kinematic chain ordinal (j0=1, j1=2, j2_unlimited=3)
        self.assertEqual(
            tightest,
            {
                "joint": "j1",
                "index": 2,
                "total_joints": 3,
                "bound": "upper",
                "margin_rad": round(1.0 - 0.87654321, 4),
            },
        )

        # Free joints (>= 0.15 rad margin) omit tightest to keep normal metadata lean
        qpos_free = qpos.copy()
        qpos_free[9] = 0.0
        osc_obj.data = SimpleNamespace(qpos=qpos_free)
        margin_free, tightest_free = osc_obj._joint_limit_info(robot, controller=ctrl)
        self.assertAlmostEqual(margin_free, 1.0, places=7)
        self.assertIsNone(tightest_free)

        # Missing attributes gracefully return (None, None)
        self.assertEqual(osc_obj._joint_limit_info(SimpleNamespace()), (None, None))
        self.assertIsNone(osc_obj._joint_limit_margin(SimpleNamespace()))

        # Soft-constraint overshoot (q slightly beyond upper/lower range) clamps cleanly to 0.0
        qpos_over = qpos.copy()
        qpos_over[9] = 1.00015
        osc_obj.data = SimpleNamespace(qpos=qpos_over)
        clamped, tightest_over = osc_obj._joint_limit_info(robot, controller=ctrl)
        self.assertEqual(clamped, 0.0)
        self.assertEqual(tightest_over["bound"], "upper")
        self.assertEqual(tightest_over["margin_rad"], 0.0)

        qpos_under = qpos.copy()
        qpos_under[8] = -2.02
        qpos_under[9] = 0.0
        osc_obj.data = SimpleNamespace(qpos=qpos_under)
        clamped_lo, tightest_lo = osc_obj._joint_limit_info(robot, controller=ctrl)
        self.assertEqual(clamped_lo, 0.0)
        self.assertEqual(tightest_lo, {"joint": "j0", "index": 1, "total_joints": 3, "bound": "lower", "margin_rad": 0.0})

        # Without controller.qpos_index, falls back to robot._ref_joint_pos_indexes (still excluding j_other_arm)
        osc_obj.data = SimpleNamespace(qpos=qpos)
        margin_fallback = osc_obj._joint_limit_margin(robot, controller=None)
        self.assertIsNotNone(margin_fallback)
        self.assertAlmostEqual(margin_fallback, 1.0 - 0.87654321, places=7)

        # Iter-6: escape_rotation_axis_world sign & normalization from data.xaxis[jid]
        # jid=2 is j0, jid=3 is j1
        xaxis = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [-0.0, 2.0, -1e-6],  # j0 non-unit +Y (with -0.0) -> lower bound => +[0, 1, 0]
                [0.6, -0.8, 0.0],    # j1 unit -> upper bound => -xaxis = [-0.6, 0.8, 0.0]
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        osc_obj.data = SimpleNamespace(qpos=qpos, xaxis=xaxis)
        _, tightest_upper_esc = osc_obj._joint_limit_info(robot, controller=ctrl)
        self.assertEqual(tightest_upper_esc["bound"], "upper")
        self.assertEqual(tightest_upper_esc["escape_rotation_axis_world"], [-0.6, 0.8, 0.0])

        osc_obj.data = SimpleNamespace(qpos=qpos_under, xaxis=xaxis)
        _, tightest_lower_esc = osc_obj._joint_limit_info(robot, controller=ctrl)
        self.assertEqual(tightest_lower_esc["bound"], "lower")
        self.assertEqual(tightest_lower_esc["escape_rotation_axis_world"], [0.0, 1.0, 0.0])
        # Verify positive-zero canonicalization (no -0.0 in escape_rotation_axis_world)
        for v in tightest_lower_esc["escape_rotation_axis_world"]:
            self.assertFalse(math.copysign(1.0, v) < 0.0 and v == 0.0)

        # End-to-end sign verification: OSC._joint_limit_info -> relative_rotation(frame="world") -> OSC.encode rotvec
        from scipy.spatial.transform import Rotation as _ScipyRot

        from pi_rua.embodied.manipulation.pose import relative_rotation

        q_curr = np.array([0.85, -0.25, 0.35, -0.30], dtype=float)
        q_curr /= np.linalg.norm(q_curr)
        r_curr = _ScipyRot.from_quat([q_curr[1], q_curr[2], q_curr[3], q_curr[0]])
        for tightest_case, raw_xaxis, expected_sign in (
            (tightest_lower_esc, xaxis[2], +1.0),
            (tightest_upper_esc, xaxis[3], -1.0),
        ):
            q_tgt = relative_rotation(q_curr, tightest_case["escape_rotation_axis_world"], 0.5, "world")
            r_tgt = _ScipyRot.from_quat([q_tgt[1], q_tgt[2], q_tgt[3], q_tgt[0]])
            rotvec = (r_tgt * r_curr.inv()).as_rotvec()
            proj = float(np.dot(rotvec, raw_xaxis / np.linalg.norm(raw_xaxis)))
            self.assertAlmostEqual(proj, expected_sign * 0.5, places=2)

        # Rounding boundary at 0.14999 -> rounds to 0.15 -> tightest is omitted cleanly
        qpos_warn_edge = qpos.copy()
        qpos_warn_edge[9] = 1.0 - 0.14999
        osc_obj.data = SimpleNamespace(qpos=qpos_warn_edge, xaxis=xaxis)
        _, tightest_warn_edge = osc_obj._joint_limit_info(robot, controller=ctrl)
        self.assertIsNone(tightest_warn_edge)

        # Zero / NaN / truncated xaxis gracefully omits escape_rotation_axis_world without failing
        for bad_xaxis in (
            np.zeros((6, 3), dtype=float),
            np.full((6, 3), np.nan, dtype=float),
            np.ones((2, 3), dtype=float),
        ):
            osc_obj.data = SimpleNamespace(qpos=qpos, xaxis=bad_xaxis)
            _, tightest_bad = osc_obj._joint_limit_info(robot, controller=ctrl)
            self.assertIsNotNone(tightest_bad)
            self.assertNotIn("escape_rotation_axis_world", tightest_bad)

    # ------------------------------------------------------------------
    # Iteration 3: Physical hand footprint (mesh + analytic primitives),
    # approach_axis_local / approach_axis_world, and presentation rounding
    # ------------------------------------------------------------------

    def test_osc_hand_footprint_mesh_and_primitives_and_approach_axis(self):
        from pi_rua.embodied.presentation import state_for_model

        raw_state = {
            "arms": {
                "arm": {
                    "control_pose": {"position": [0.0, 0.0, 1.0], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                    "metadata": {
                        "approach_axis_world": [-0.0000001, 0.1234567, -0.9923456],
                    },
                }
            }
        }
        formatted = state_for_model(raw_state)
        appr_fmt = formatted["arms"]["arm"]["metadata"]["approach_axis_world"]
        self.assertEqual(appr_fmt, [0.0, 0.12346, -0.99235])
        self.assertEqual(str(appr_fmt[0]), "0.0")
        compacted = compact_state_for_model(raw_state)
        self.assertEqual(compacted["arms"]["arm"]["metadata"]["approach_axis_world"], [0.0, 0.12346, -0.99235])

        if importlib.util.find_spec("scipy") is None:
            return
        from scipy.spatial.transform import Rotation

        from pi_rua.envs.adapters.robouse.environment.backends.osc import OSC

        # Use an ASYMMETRIC rotation matrix (R != R.T) so any transpose bug would fail!
        rot_site = Rotation.from_euler("xyz", [0.4, -0.7, 1.1]).as_matrix()
        self.assertFalse(np.allclose(rot_site, rot_site.T))
        rot_box_extra = Rotation.from_euler("xyz", [-0.5, 0.8, 0.3]).as_matrix()
        centre_w = np.array([0.2, -0.1, 0.9], dtype=float)

        # In site-local frame:
        # - lpad at [-0.03, 0, 0], rpad at [+0.03, 0, 0] -> closing_local = [1, 0, 0]
        # - root_body at [0, 0, -0.10] -> approach_local = [0, 0, 1]
        # - perp_local = cross([0,0,1], [1,0,0]) = [0, 1, 0]
        # - hand_mesh (mid=1, vadr=2!) centered at local [0, 0, -0.07] with asymmetric verts:
        #   x in [-0.09, +0.11] (span 0.20), y in [-0.025, +0.035] (span 0.06), z in [-0.04, +0.02] -> back = 0.11m
        # - lpad/rpad boxes at local [±0.03, 0, 0] with half-extents [0.005, 0.008, 0.015] -> forward = 0.015m
        geom_ids = {
            "lpad": 0,
            "rpad": 1,
            "hand_mesh": 2,
            "cap_sensor": 3,
            "sphere_bump": 4,
            "cyl_pin": 5,
            "ellip_bumper": 6,
            "tilted_box": 7,
        }
        # Prefix 2 dummy vertices so mid=1 uses non-zero vadr=2!
        dummy_verts = np.array([[99.0, 99.0, 99.0], [-99.0, -99.0, -99.0]], dtype=float)
        mesh_verts = np.array(
            [
                [-0.09, -0.025, -0.04],
                [+0.11, +0.035, +0.02],
                [-0.09, +0.035, -0.04],
                [+0.11, -0.025, +0.02],
            ],
            dtype=float,
        )
        all_mesh_verts = np.vstack([dummy_verts, mesh_verts])
        geom_type = np.array([6, 6, 7, 3, 2, 5, 4, 6], dtype=int)
        geom_dataid = np.array([-1, -1, 1, -1, -1, -1, -1, -1], dtype=int)
        geom_size = np.array(
            [
                [0.005, 0.008, 0.015],
                [0.005, 0.008, 0.015],
                [0.0, 0.0, 0.0],
                [0.01, 0.02, 0.0],       # capsule: r=0.01, half_len=0.02
                [0.015, 0.0, 0.0],       # sphere: r=0.015
                [0.012, 0.018, 0.0],     # cylinder: r=0.012, half_len=0.018
                [0.02, 0.01, 0.015],     # ellipsoid: rx=0.02, ry=0.01, rz=0.015
                [0.01, 0.02, 0.005],     # tilted box
            ],
            dtype=float,
        )
        local_centers = np.array(
            [
                [-0.03, 0.0, 0.0],
                [+0.03, 0.0, 0.0],
                [0.0, 0.0, -0.07],
                [0.0, 0.0, -0.05],
                [0.0, 0.0, -0.06],
                [0.0, 0.0, -0.05],
                [0.0, 0.0, -0.05],
                [0.01, -0.01, -0.04],
            ],
            dtype=float,
        )
        geom_xpos = centre_w + (local_centers @ rot_site.T)
        geom_xmats = [rot_site.reshape(-1) for _ in range(7)] + [rot_box_extra.reshape(-1)]
        geom_xmat = np.vstack(geom_xmats)
        root_world = centre_w + rot_site @ np.array([0.0, 0.0, -0.10])

        class PandaGripper:
            important_geoms = {"left_fingerpad": ["lpad"], "right_fingerpad": ["rpad"]}
            contact_geoms = ["lpad", "rpad", "hand_mesh", "hand_mesh"]  # includes duplicate to test deduplication
            root_body = "hand_root"
            current_action = np.array([1.0])
            speed = 0.2

        model = SimpleNamespace(
            geom=lambda n: SimpleNamespace(id=geom_ids.get(n, -1)),
            body=lambda n: SimpleNamespace(id=0 if n == "hand_root" else -1),
            geom_type=geom_type,
            geom_dataid=geom_dataid,
            geom_size=geom_size,
            mesh_vertadr=np.array([0, 2], dtype=int),
            mesh_vertnum=np.array([2, len(mesh_verts)], dtype=int),
            mesh_vert=all_mesh_verts,
        )
        data = SimpleNamespace(
            geom_xpos=geom_xpos,
            geom_xmat=geom_xmat,
            site_xmat={0: rot_site.reshape(-1)},
            xpos=np.array([root_world], dtype=float),
            qpos=np.array([0.03, -0.03], dtype=float),
        )
        robot = SimpleNamespace(
            gripper=PandaGripper(),
            controller=SimpleNamespace(name="OSC_POSE", input_ref_frame="world"),
            eef_site_id=0,
            _ref_gripper_joint_pos_indexes=[0, 1],
            action_dim=7,
        )
        backend = SimpleNamespace(
            mj_model_data=lambda: (model, data),
            env=SimpleNamespace(robots=[robot]),
            action_spec=SimpleNamespace(dim=7),
        )

        osc = OSC(backend, "libero")
        hg = osc.hand_geometry["arm"]
        np.testing.assert_allclose(hg["closing_axis_local"], [1.0, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(hg["approach_axis_local"], [0.0, 0.0, 1.0], atol=1e-5)
        self.assertEqual(hg["housing_closing_span_m"], 0.2)
        self.assertEqual(hg["housing_perp_span_m"], 0.06)
        self.assertEqual(hg["housing_back_m"], 0.11)
        self.assertEqual(hg["fingertip_forward_m"], 0.015)
        for val in hg["closing_axis_local"] + hg["approach_axis_local"]:
            self.assertNotEqual(str(val), "-0.0")

        # Exact support-function verification along a tilted NON-UNIT world axis (scale 3.5 tests normalization!)
        u_raw = np.array([1.2, -0.8, 2.1], dtype=float) * 3.5
        u_unit = u_raw / np.linalg.norm(u_raw)
        u_in_site = rot_site.T @ u_unit
        # 1. Sphere (gid=4): exact half-width = r = 0.015
        lo_s, hi_s = osc._geom_axis_bounds(4, centre_w, u_raw)
        c_s = float(np.dot(geom_xpos[4] - centre_w, u_unit))
        self.assertAlmostEqual(lo_s, c_s - 0.015, places=6)
        self.assertAlmostEqual(hi_s, c_s + 0.015, places=6)
        # 2. Capsule (gid=3): exact half-width = h * |u_local_z| + r
        lo_cap, hi_cap = osc._geom_axis_bounds(3, centre_w, u_raw)
        c_cap = float(np.dot(geom_xpos[3] - centre_w, u_unit))
        h_cap = 0.02 * abs(u_in_site[2]) + 0.01
        self.assertAlmostEqual(lo_cap, c_cap - h_cap, places=6)
        self.assertAlmostEqual(hi_cap, c_cap + h_cap, places=6)
        # 3. Cylinder (gid=5): exact half-width = h * |u_local_z| + r * hypot(u_x, u_y)
        lo_cyl, hi_cyl = osc._geom_axis_bounds(5, centre_w, u_raw)
        c_cyl = float(np.dot(geom_xpos[5] - centre_w, u_unit))
        h_cyl = 0.018 * abs(u_in_site[2]) + 0.012 * np.hypot(u_in_site[0], u_in_site[1])
        self.assertAlmostEqual(lo_cyl, c_cyl - h_cyl, places=6)
        self.assertAlmostEqual(hi_cyl, c_cyl + h_cyl, places=6)
        # 4. Ellipsoid (gid=6): exact half-width = norm(radii * u_local)
        lo_ell, hi_ell = osc._geom_axis_bounds(6, centre_w, u_raw)
        c_ell = float(np.dot(geom_xpos[6] - centre_w, u_unit))
        h_ell = float(np.linalg.norm(np.array([0.02, 0.01, 0.015]) * u_in_site))
        self.assertAlmostEqual(lo_ell, c_ell - h_ell, places=6)
        self.assertAlmostEqual(hi_ell, c_ell + h_ell, places=6)
        # 5. Differently rotated box (gid=7): exact half-width = sum(|size * (rot_box_extra.T @ u_unit)|)
        lo_box, hi_box = osc._geom_axis_bounds(7, centre_w, u_raw)
        c_box = float(np.dot(geom_xpos[7] - centre_w, u_unit))
        h_box = float(np.sum(np.abs(np.array([0.01, 0.02, 0.005]) * (rot_box_extra.T @ u_unit))))
        self.assertAlmostEqual(lo_box, c_box - h_box, places=6)
        self.assertAlmostEqual(hi_box, c_box + h_box, places=6)
        # 6. Mesh (gid=2, mid=1, vadr=2): exact min/max of transformed mesh vertices
        lo_m, hi_m = osc._geom_axis_bounds(2, centre_w, u_raw)
        w_verts = geom_xpos[2] + (mesh_verts @ rot_site.T)
        proj_m = (w_verts - centre_w) @ u_unit
        self.assertAlmostEqual(lo_m, float(proj_m.min()), places=6)
        self.assertAlmostEqual(hi_m, float(proj_m.max()), places=6)

        # Invalid _geom_axis_bounds inputs cleanly return None
        self.assertIsNone(osc._geom_axis_bounds(-1, centre_w, u_unit))
        self.assertIsNone(osc._geom_axis_bounds(4, centre_w, np.zeros(3)))
        self.assertIsNone(osc._geom_axis_bounds(4, centre_w, np.array([np.nan, 0.0, 1.0])))

        # Live read() transforms approach_axis_local -> approach_axis_world dynamically under site rotation
        st0 = osc.read({"arm": 1.0})["arm"]
        np.testing.assert_allclose(st0.metadata["approach_axis_world"], rot_site[:, 2], atol=1e-5)

        rot_side = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=float)
        data.site_xmat[0] = rot_side.reshape(-1)
        st1 = osc.read({"arm": 1.0})["arm"]
        np.testing.assert_allclose(st1.metadata["approach_axis_world"], [1.0, 0.0, 0.0], atol=1e-5)
        for val in st1.metadata["approach_axis_world"]:
            self.assertNotEqual(str(val), "-0.0")

        # Partial geom failure (e.g. unsupported SDF type=8 housing alongside valid box pads) MUST NOT emit pad-only spans!
        data.site_xmat[0] = rot_site.reshape(-1)
        model_sdf = SimpleNamespace(**vars(model))
        sdf_types = geom_type.copy()
        sdf_types[2] = 8  # mjGEOM_SDF
        model_sdf.geom_type = sdf_types
        osc_sdf = OSC(
            SimpleNamespace(
                mj_model_data=lambda: (model_sdf, data),
                env=SimpleNamespace(robots=[robot]),
                action_spec=SimpleNamespace(dim=7),
            ),
            "libero",
        )
        self.assertIn("approach_axis_local", osc_sdf.hand_geometry["arm"])
        self.assertNotIn("housing_closing_span_m", osc_sdf.hand_geometry["arm"])
        self.assertNotIn("housing_back_m", osc_sdf.hand_geometry["arm"])

        # Missing geom name (id=-1) also blocks pad-only underestimation
        g_missing = PandaGripper()
        g_missing.contact_geoms = ["lpad", "rpad", "missing_housing"]
        r_missing = SimpleNamespace(**vars(robot))
        r_missing.gripper = g_missing
        osc_missing = OSC(
            SimpleNamespace(
                mj_model_data=lambda: (model, data),
                env=SimpleNamespace(robots=[r_missing]),
                action_spec=SimpleNamespace(dim=7),
            ),
            "libero",
        )
        self.assertNotIn("housing_closing_span_m", osc_missing.hand_geometry["arm"])

        # TCP-coincident root_body + data.body_xpos fallback (no data.xpos) + unknown root_body (id=-1) all fall back cleanly
        data_tcp = SimpleNamespace(
            geom_xpos=geom_xpos,
            geom_xmat=geom_xmat,
            site_xmat={0: rot_site.reshape(-1)},
            body_xpos=np.array([centre_w], dtype=float),  # root_body coincides with centre -> triggers fallback!
            qpos=np.array([0.03, -0.03], dtype=float),
        )
        osc_tcp = OSC(
            SimpleNamespace(
                mj_model_data=lambda: (model, data_tcp),
                env=SimpleNamespace(robots=[robot]),
                action_spec=SimpleNamespace(dim=7),
            ),
            "libero",
        )
        np.testing.assert_allclose(osc_tcp.hand_geometry["arm"]["approach_axis_local"], [0.0, 0.0, 1.0], atol=1e-5)
        self.assertEqual(osc_tcp.hand_geometry["arm"]["housing_closing_span_m"], 0.2)

        g_unknown_root = PandaGripper()
        g_unknown_root.root_body = "nonexistent_body"  # returns id=-1 -> must NOT index xpos[-1]!
        r_unknown_root = SimpleNamespace(**vars(robot))
        r_unknown_root.gripper = g_unknown_root
        osc_unknown_root = OSC(
            SimpleNamespace(
                mj_model_data=lambda: (model, data),
                env=SimpleNamespace(robots=[r_unknown_root]),
                action_spec=SimpleNamespace(dim=7),
            ),
            "libero",
        )
        np.testing.assert_allclose(osc_unknown_root.hand_geometry["arm"]["approach_axis_local"], [0.0, 0.0, 1.0], atol=1e-5)

        # Multi-arm robosuite initialization (arm0, arm1) populates hand_geometry & approach_axis_world for both arms
        def _make_rs_robot():
            g = PandaGripper()
            return SimpleNamespace(
                arms=["right"],
                gripper={"right": g},
                part_controllers={"right": SimpleNamespace(name="OSC_POSE", input_ref_frame="world")},
                eef_site_id={"right": 0},
                _action_split_indexes={"right": (0, 6), "right_gripper": (6, 7)},
                _ref_gripper_joint_pos_indexes={"right": [0, 1]},
                action_dim=7,
            )

        osc_multi = OSC(
            SimpleNamespace(
                mj_model_data=lambda: (model, data),
                env=SimpleNamespace(robots=[_make_rs_robot(), _make_rs_robot()]),
                action_spec=SimpleNamespace(dim=14),
            ),
            "robosuite",
        )
        self.assertEqual(osc_multi.names, ("arm0", "arm1"))
        for arm_name in ("arm0", "arm1"):
            self.assertEqual(osc_multi.hand_geometry[arm_name]["housing_closing_span_m"], 0.2)
        st_multi = osc_multi.read({"arm0": 1.0, "arm1": 1.0})
        for arm_name in ("arm0", "arm1"):
            np.testing.assert_allclose(st_multi[arm_name].metadata["approach_axis_world"], rot_site[:, 2], atol=1e-5)

    # ------------------------------------------------------------------
    # Iteration 4: Batched reasoning eviction + self-kinematic stall diagnostics
    # ------------------------------------------------------------------

    def test_sliding_window_reasoning_eviction_batches_preserve_history_and_token_budget_ids(self):
        import argparse

        from pi_rua.interfaces.config import apply_frozen_bundle_to_args, resolve_context_config
        from pi_rua.runtime.agents.runtime import add_model_arguments

        def _make_turns(n_turns: int, *, reasoning_chars: int = 200, output_chars: int = 40, with_img: bool = False):
            items = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]}]
            for i in range(n_turns):
                cid = f"c{i}"
                items.append({"type": "reasoning", "summary": [{"type": "summary_text", "text": f"r{i}_" + "x" * reasoning_chars}]})
                items.append({"type": "function_call", "call_id": cid, "name": "move", "arguments": "{}"})
                out: list[dict] = [{"type": "input_text", "text": f"o{i}_" + "y" * output_chars}]
                if with_img:
                    out.append({"type": "input_image", "image_url": "data:image/webp;base64," + "A" * 100})
                items.append({"type": "function_call_output", "call_id": cid, "output": out})
            return items

        # Default (None) preserves all reasoning items and omits reasoning keys from options
        p_default = create_context_policy(
            "sliding_window",
            max_estimated_input_tokens=500000,
            target_estimated_input_tokens=400000,
        )
        self.assertNotIn("reasoning_keep_n", p_default.options)
        d_def = p_default.select(ContextRequest(body={"input": _make_turns(10)}, wire_format="responses"))
        self.assertEqual(d_def.reason, "under_budget")
        self.assertEqual(len(d_def.dropped_item_ids), 0)

        # Validation rejects invalid reasoning/image parameters (negative, bool, float)
        for bad_kwargs in (
            {"min_recent_reasoning_items": -1},
            {"min_recent_reasoning_items": True},
            {"min_recent_reasoning_items": 2.5},
            {"min_recent_reasoning_items": 2, "reasoning_eviction_batch_size": 0},
            {"min_recent_reasoning_items": 2, "reasoning_eviction_batch_size": True},
            {"min_recent_reasoning_items": 2, "reasoning_eviction_batch_size": 1.5},
            {"min_recent_tool_images": True},
            {"image_eviction_batch_size": 2.5},
        ):
            with self.assertRaises(ValueError):
                create_context_policy(
                    "sliding_window",
                    max_estimated_input_tokens=10000,
                    target_estimated_input_tokens=8000,
                    **bad_kwargs,
                )

        # min_recent_reasoning_items=0 (falsy zero) evicts full batches down to 0
        p_zero = create_context_policy(
            "sliding_window",
            max_estimated_input_tokens=500000,
            target_estimated_input_tokens=400000,
            min_recent_reasoning_items=0,
            reasoning_eviction_batch_size=4,
        )
        self.assertEqual(p_zero.options["reasoning_keep_n"], 0)
        d_zero = p_zero.select(ContextRequest(body={"input": _make_turns(4)}, wire_format="responses"))
        self.assertEqual(d_zero.reason, "reasoning_window")
        self.assertEqual(len(d_zero.dropped_item_ids), 4)
        self.assertEqual([it for it in d_zero.request.items if it.get("type") == "reasoning"], [])

        # OpenAI/Azure Responses pairing: dropping rs_... strips server id on assistant message
        # & function_call from evicted turns while keeping ids intact on retained turns + chat conversion works
        from pi_rua.runtime.provider.conversions import responses_chat

        paired_items: list[dict] = [
            {"type": "message", "id": "msg_user", "role": "user", "content": [{"type": "input_text", "text": "task"}]}
        ]
        for i in range(6):
            cid = f"call_{i}"
            paired_items.append(
                {
                    "type": "reasoning",
                    "id": f"rs_{i}",
                    "encrypted_content": f"enc_{i}",
                    "summary": [{"type": "summary_text", "text": f"think {i}"}],
                }
            )
            paired_items.append(
                {
                    "type": "message",
                    "id": f"msg_asst_{i}",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": f"step {i}"}],
                }
            )
            paired_items.append(
                {
                    "type": "function_call",
                    "id": f"fc_{i}",
                    "call_id": cid,
                    "name": "move",
                    "arguments": "{}",
                }
            )
            paired_items.append(
                {
                    "type": "function_call_output",
                    "id": f"fco_{i}",
                    "call_id": cid,
                    "output": [{"type": "input_text", "text": '{"call_ok": true}'}],
                }
            )
        p_pair = create_context_policy(
            "sliding_window",
            max_estimated_input_tokens=500000,
            target_estimated_input_tokens=400000,
            min_recent_reasoning_items=2,
            reasoning_eviction_batch_size=4,
        )
        d_pair = p_pair.select(ContextRequest(body={"model": "gpt-6.1", "input": paired_items}, wire_format="responses"))
        self.assertEqual(len(d_pair.dropped_item_ids), 4)
        by_call = {it["call_id"]: it for it in d_pair.request.items if it.get("type") == "function_call"}
        asst_msgs = [it for it in d_pair.request.items if it.get("type") == "message" and it.get("role") == "assistant"]
        # Evicted turns (0..3) have fc_/msg_ server id stripped; retained turns (4..5) preserve id!
        for i in range(4):
            self.assertNotIn("id", by_call[f"call_{i}"])
            self.assertNotIn("id", asst_msgs[i])
        for i in (4, 5):
            self.assertEqual(by_call[f"call_{i}"]["id"], f"fc_{i}")
            self.assertEqual(asst_msgs[i]["id"], f"msg_asst_{i}")
        # User message id and tool output ids untouched
        self.assertEqual(d_pair.request.items[0]["id"], "msg_user")
        encoded_chat = responses_chat.encode_request(d_pair.request.body)
        self.assertIn("messages", encoded_chat.body)

        # Batched stateless eviction: keep_n=2, batch_size=6
        p = create_context_policy(
            "sliding_window",
            max_estimated_input_tokens=500000,
            target_estimated_input_tokens=400000,
            min_recent_reasoning_items=2,
            reasoning_eviction_batch_size=6,
        )
        self.assertEqual(p.options["reasoning_keep_n"], 2)
        self.assertEqual(p.options["reasoning_eviction_batch"], 6)

        # 7 turns -> (7-2)//6*6 == 0 evicted
        d7 = p.select(ContextRequest(body={"input": _make_turns(7)}, wire_format="responses"))
        self.assertEqual(d7.reason, "under_budget")
        self.assertEqual(len(d7.dropped_item_ids), 0)

        # 8..13 turns -> exact same 6 oldest reasoning items evicted (prefix-cache stability)
        d8 = p.select(ContextRequest(body={"input": _make_turns(8)}, wire_format="responses"))
        d11 = p.select(ContextRequest(body={"input": _make_turns(11)}, wire_format="responses"))
        expected_first6 = tuple(f"item_{1 + 3 * i:04d}" for i in range(6))
        self.assertEqual(d8.reason, "reasoning_window")
        self.assertTrue(d8.truncated)
        self.assertEqual(d8.dropped_item_ids, expected_first6)
        self.assertEqual(d11.dropped_item_ids, expected_first6)
        # Kept reasoning items are the newest ones (r6, r7 for d8)
        kept_r8 = [it["summary"][0]["text"][:2] for it in d8.request.items if it.get("type") == "reasoning"]
        self.assertEqual(kept_r8, ["r6", "r7"])

        # 14 turns -> 12 oldest reasoning items evicted, keeps r12, r13
        d14 = p.select(ContextRequest(body={"input": _make_turns(14)}, wire_format="responses"))
        self.assertEqual(len(d14.dropped_item_ids), 12)
        kept_r14 = [it["summary"][0]["text"][:3] for it in d14.request.items if it.get("type") == "reasoning"]
        self.assertEqual(kept_r14, ["r12", "r13"])

        # preserve_history=True with BOTH images and reasoning eligible evicts images ONLY
        items_both_pres = _make_turns(14, with_img=True)
        p_pres = create_context_policy(
            "sliding_window",
            max_estimated_input_tokens=500000,
            target_estimated_input_tokens=400000,
            min_recent_tool_images=2,
            image_eviction_batch_size=4,
            min_recent_reasoning_items=2,
            reasoning_eviction_batch_size=6,
        )
        d_pres = p_pres.select(ContextRequest(body={"input": items_both_pres}, preserve_history=True, wire_format="responses"))
        self.assertEqual(d_pres.reason, "preserve_history")
        self.assertTrue(d_pres.truncated)  # image eviction ran
        self.assertEqual(d_pres.dropped_item_ids, ())
        self.assertEqual(len(d_pres.kept_item_ids), len(items_both_pres))
        self.assertEqual(sum(1 for it in d_pres.request.items if it.get("type") == "reasoning"), 14)

        # Gemini wire format ignores Responses reasoning eviction cleanly
        g_items = [
            {"role": "user", "parts": [{"text": "task"}]},
            {"role": "model", "parts": [{"text": "done"}]},
        ]
        d_gem = p.select(ContextRequest(body={"contents": g_items}, wire_format="gemini"))
        self.assertEqual(d_gem.reason, "under_budget")
        self.assertEqual(d_gem.dropped_item_ids, ())

        # Unbatched reasoning/image slack flush inside token_budget prevents false ContextBudgetExceeded
        from pi_rua.runtime.context.policies.sliding_window import ContextBudgetExceeded

        # 7 turns * 4000-char reasoning (~1000 tok each) with keep_n=2, batch_size=6 -> 0 evicted in batched pass!
        # Target sits between (2 reasoning + 2 images ~ 2.9k) and (2 reasoning + 7 images ~ 4.5k),
        # so unbatched fallback must flush BOTH reasoning slack (down to 2) and image slack (down to 2).
        items_slack = _make_turns(7, reasoning_chars=4000, output_chars=40, with_img=True)
        p_slack = create_context_policy(
            "sliding_window",
            max_estimated_input_tokens=6000,
            target_estimated_input_tokens=3600,
            keep_recent_blocks=6,
            keep_observation_blocks=2,
            min_recent_tool_images=2,
            image_eviction_batch_size=12,
            min_recent_reasoning_items=2,
            reasoning_eviction_batch_size=6,
        )
        d_slack = p_slack.select(ContextRequest(body={"input": items_slack}, wire_format="responses"))
        self.assertIn("image_window", d_slack.reason)
        self.assertIn("reasoning_window", d_slack.reason)
        self.assertIn("token_budget", d_slack.reason)
        self.assertLessEqual(d_slack.estimated_tokens_after, 3600)
        self.assertEqual(sum(1 for it in d_slack.request.items if it.get("type") == "reasoning"), 2)
        slack_imgs = sum(
            1
            for it in d_slack.request.items
            if isinstance(it.get("output"), list)
            for part in it["output"]
            if isinstance(part, dict) and part.get("type") == "input_image"
        )
        self.assertEqual(slack_imgs, 2)
        all_slack_ids = tuple(f"item_{idx:04d}" for idx in range(len(items_slack)))
        self.assertEqual(set(d_slack.kept_item_ids) | set(d_slack.dropped_item_ids), set(all_slack_ids))
        self.assertEqual(set(d_slack.kept_item_ids) & set(d_slack.dropped_item_ids), set())

        # Genuinely over-budget pinned user text STILL raises ContextBudgetExceeded
        huge_user = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "u" * 40000}]}]
        with self.assertRaises(ContextBudgetExceeded):
            p_slack.select(ContextRequest(body={"input": huge_user}, wire_format="responses"))

        # Combined image_window + reasoning_window + token_budget keeps EXACT original item_ids
        items_combo = _make_turns(10, reasoning_chars=400, output_chars=1200, with_img=True)
        p_combo = create_context_policy(
            "sliding_window",
            max_estimated_input_tokens=3800,
            target_estimated_input_tokens=2600,
            keep_recent_blocks=2,
            keep_observation_blocks=1,
            min_recent_tool_images=2,
            image_eviction_batch_size=4,
            min_recent_reasoning_items=2,
            reasoning_eviction_batch_size=4,
        )
        d_combo = p_combo.select(ContextRequest(body={"input": items_combo}, wire_format="responses"))
        self.assertEqual(d_combo.reason, "image_window+reasoning_window+token_budget")
        all_orig_ids = tuple(f"item_{idx:04d}" for idx in range(len(items_combo)))
        self.assertEqual(len(d_combo.kept_item_ids) + len(d_combo.dropped_item_ids), len(all_orig_ids))
        self.assertEqual(set(d_combo.kept_item_ids) | set(d_combo.dropped_item_ids), set(all_orig_ids))
        self.assertEqual(set(d_combo.kept_item_ids) & set(d_combo.dropped_item_ids), set())
        # Verify each kept_item_id maps to the exact original item (non-image text matches!)
        for item_id, item in zip(d_combo.kept_item_ids, d_combo.request.items, strict=True):
            orig_idx = int(item_id.split("_")[1])
            self.assertEqual(item.get("type"), items_combo[orig_idx].get("type"))
            if item.get("type") in {"function_call", "function_call_output"}:
                self.assertEqual(item.get("call_id"), items_combo[orig_idx].get("call_id"))

        # Real freeze/verify + apply_frozen_bundle_to_args + pre-Iter-4 backwards compat + identity rejection
        from pi_rua.runtime.artifacts.assets import compute_harness_sha256, freeze_assets, load_and_verify_bundle

        parser = argparse.ArgumentParser()
        add_model_arguments(parser)
        parsed = parser.parse_args([
            "--context-policy", "sliding_window",
            "--context-max-input-tokens", "95000",
            "--context-target-input-tokens", "68000",
            "--context-min-recent-reasoning-items", "3",
            "--context-reasoning-eviction-batch-size", "6",
        ])
        ctx = resolve_context_config(parsed)
        self.assertEqual(ctx["context_options"]["min_recent_reasoning_items"], 3)
        self.assertEqual(ctx["context_options"]["reasoning_eviction_batch_size"], 6)
        # --context-min-recent-reasoning-items none explicitly disables reasoning eviction
        parsed_none = parser.parse_args(["--context-min-recent-reasoning-items", "none"])
        self.assertIsNone(parsed_none.context_min_recent_reasoning_items)

        # Real freeze -> load_and_verify_bundle -> apply_frozen_bundle_to_args
        proto = yaml.safe_load((REPO_ROOT / "configs/protocols/direct_rgb_compact_v3.yaml").read_text())
        bench = yaml.safe_load((REPO_ROOT / "configs/benchmarks/libero.yaml").read_text())
        model = yaml.safe_load((REPO_ROOT / "configs/models/deepseek_official.yaml").read_text())
        # Reject context_options when context_policy == identity
        with self.assertRaises(ValueError):
            resolve_harness(
                proto,
                benchmark=bench,
                model=model,
                harness_overrides={
                    "execution": {
                        "context_policy": "identity",
                        "context_options": {"min_recent_reasoning_items": 2},
                    }
                },
            )
        resolved = resolve_harness(
            proto,
            benchmark=bench,
            model=model,
            harness_overrides={
                "execution": {
                    "context_policy": "sliding_window",
                    "context_options": {
                        "max_input_tokens": 95000,
                        "target_input_tokens": 68000,
                        "keep_recent_blocks": 6,
                        "keep_observation_blocks": 2,
                        "min_recent_tool_images": 6,
                        "image_eviction_batch_size": 12,
                        "min_recent_reasoning_items": 3,
                        "reasoning_eviction_batch_size": 6,
                    },
                }
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            bundle = freeze_assets(resolved, workspace_root=REPO_ROOT, run_dir=Path(tmp))
            bundle_path = Path(tmp) / "resolved_harness.json"
            verified = load_and_verify_bundle(bundle_path)
            self.assertEqual(verified.harness_sha256, bundle.harness_sha256)
            target_args = parser.parse_args([])
            apply_frozen_bundle_to_args(verified, bundle_path, target_args)
            self.assertEqual(target_args.context_min_recent_reasoning_items, 3)
            self.assertEqual(target_args.context_reasoning_eviction_batch_size, 6)

        # Backwards compatibility: pre-Iter-4 frozen bundle (without reasoning keys) verifies identically
        resolved_legacy = resolve_harness(
            proto,
            benchmark=bench,
            model=model,
            harness_overrides={
                "execution": {
                    "context_policy": "sliding_window",
                    "context_options": {
                        "max_input_tokens": 600000,
                        "target_input_tokens": 480000,
                        "keep_recent_blocks": 6,
                        "keep_observation_blocks": 2,
                        "min_recent_tool_images": 10,
                        "image_eviction_batch_size": 20,
                    },
                }
            },
        )
        dumped_opts = resolved_legacy.execution.context_options.model_dump(mode="json")
        self.assertNotIn("min_recent_reasoning_items", dumped_opts)
        self.assertNotIn("reasoning_eviction_batch_size", dumped_opts)
        with tempfile.TemporaryDirectory() as tmp:
            b_leg = freeze_assets(resolved_legacy, workspace_root=REPO_ROOT, run_dir=Path(tmp))
            p_leg = Path(tmp) / "resolved_harness.json"
            raw_json = json.loads(p_leg.read_text(encoding="utf-8"))
            self.assertNotIn("min_recent_reasoning_items", raw_json["resolved"]["execution"]["context_options"])
            self.assertNotIn("reasoning_eviction_batch_size", raw_json["resolved"]["execution"]["context_options"])
            self.assertEqual(load_and_verify_bundle(p_leg).harness_sha256, compute_harness_sha256(b_leg.resolved, b_leg.assets))

    def test_stall_kinematic_diagnostics_and_compact_stop_evidence(self):
        panda_hg = {
            "housing_closing_span_m": 0.2044,
            "housing_perp_span_m": 0.0634,
            "housing_back_m": 0.1193,
            "fingertip_forward_m": 0.0128,
        }
        arm_wide = SimpleNamespace(
            metadata={
                "joint_limit_margin_rad": 0.92412,
                "closing_axis_world": [0.0, 1.0, 0.0],
                "approach_axis_world": [0.0, 0.0, -1.0],
            }
        )
        # 1. Blocked along wide closing_axis_world (+Y) -> 0.1022 vs 0.0317 after 90° yaw
        diag_wide = MotionExecutor._stall_kinematic_diagnostics(arm_wide, panda_hg, [0.0, 0.08, 0.0])
        self.assertEqual(diag_wide["joint_limit_margin_rad"], 0.9241)
        self.assertEqual(diag_wide["hand_extent_along_remaining_m"], 0.1022)
        self.assertEqual(diag_wide["hand_min_extent_after_yaw_m"], 0.0317)

        # 2. Rotated 90° (closing_axis_world along X) -> already narrowest along +Y
        arm_narrow = SimpleNamespace(
            metadata={
                "joint_limit_margin_rad": 0.85,
                "closing_axis_world": [1.0, 0.0, 0.0],
                "approach_axis_world": [0.0, 0.0, -1.0],
            }
        )
        diag_narrow = MotionExecutor._stall_kinematic_diagnostics(arm_narrow, panda_hg, [0.0, 0.08, 0.0])
        self.assertEqual(diag_narrow["hand_extent_along_remaining_m"], 0.0317)
        self.assertEqual(diag_narrow["hand_min_extent_after_yaw_m"], 0.0317)

        # 3. 45° diagonal motion -> box corner protrusion exceeds minimum yaw extent
        diag_diag = MotionExecutor._stall_kinematic_diagnostics(arm_wide, panda_hg, [0.05, 0.05, 0.0])
        self.assertAlmostEqual(diag_diag["hand_extent_along_remaining_m"], round((0.1022 + 0.0317) / math.sqrt(2), 4), places=4)
        self.assertEqual(diag_diag["hand_min_extent_after_yaw_m"], 0.0317)

        # 4. Vertical upward (-approach) and downward (+approach) stalls:
        # yaw cannot reduce axial extent along d, so axial lateral cross-section overhang is exposed!
        diag_up = MotionExecutor._stall_kinematic_diagnostics(arm_wide, panda_hg, [0.0, 0.0, 0.05])
        self.assertEqual(diag_up["hand_extent_along_remaining_m"], 0.1193)
        self.assertEqual(diag_up["hand_min_extent_after_yaw_m"], 0.1193)
        self.assertEqual(diag_up["housing_wide_axis_world"], [0.0, 1.0, 0.0])
        self.assertEqual(diag_up["housing_lateral_half_extents_m"], [0.1022, 0.0317])
        diag_down = MotionExecutor._stall_kinematic_diagnostics(arm_wide, panda_hg, [0.0, 0.0, -0.05])
        self.assertEqual(diag_down["hand_extent_along_remaining_m"], 0.0128)
        self.assertEqual(diag_down["hand_min_extent_after_yaw_m"], 0.0128)
        self.assertEqual(diag_down["housing_wide_axis_world"], [0.0, 1.0, 0.0])
        self.assertEqual(diag_down["housing_lateral_half_extents_m"], [0.1022, 0.0317])
        self.assertEqual(diag_wide["cause_hint"], "external_collision_check_housing_overhang")
        self.assertEqual(diag_narrow["cause_hint"], "lateral_contact_check_stop_or_wrist_clearance")
        self.assertEqual(diag_narrow["wrist_clearance_tilt_axis_world"], [1.0, 0.0, 0.0])
        self.assertEqual(diag_diag["cause_hint"], "external_collision_check_housing_overhang")
        self.assertEqual(diag_up["cause_hint"], "axial_contact_tip_or_housing")
        self.assertEqual(diag_down["cause_hint"], "axial_contact_tip_or_housing")
        self.assertNotIn("wrist_clearance_tilt_axis_world", diag_wide)
        self.assertNotIn("wrist_clearance_tilt_axis_world", diag_up)
        self.assertNotIn("wrist_clearance_tilt_axis_world", diag_down)
        # Asymmetric housing metadata is exposed across non-pinned directional stalls
        self.assertEqual(diag_wide["housing_wide_axis_world"], [0.0, 1.0, 0.0])
        # Symmetric hand housing omits housing_wide_axis_world even on vertical stall
        sym_hg = {**panda_hg, "housing_closing_span_m": 0.08, "housing_perp_span_m": 0.07}
        diag_sym_down = MotionExecutor._stall_kinematic_diagnostics(arm_wide, sym_hg, [0.0, 0.0, -0.05])
        self.assertNotIn("housing_wide_axis_world", diag_sym_down)
        self.assertEqual(diag_sym_down["cause_hint"], "axial_contact_tip_or_housing")

        # 5. Pure orientation stall (zero translation OR realistic in-tolerance drift with position_reached=True)
        # omits hand_extent but keeps jlm + external_collision_joints_free when jlm > 0.20
        diag_ori = MotionExecutor._stall_kinematic_diagnostics(arm_wide, panda_hg, [0.0, 0.0, 0.0])
        self.assertEqual(
            diag_ori,
            {"joint_limit_margin_rad": 0.9241, "cause_hint": "external_collision_joints_free"},
        )
        diag_ori_drift = MotionExecutor._stall_kinematic_diagnostics(
            arm_wide, panda_hg, [0.0, 0.006, 0.0], position_reached=True
        )
        self.assertEqual(
            diag_ori_drift,
            {"joint_limit_margin_rad": 0.9241, "cause_hint": "external_collision_joints_free"},
        )

        # 5b. Combined 3D diagonal with tilted approach axis + inverted geometry (w_perp > w_close)
        # + NumPy inputs + custom Mapping (free joints -> exposes both OBB extent and wide_axis = p_u)
        from types import MappingProxyType

        inv_hg = MappingProxyType(
            {
                "housing_closing_span_m": np.float64(0.06),
                "housing_perp_span_m": np.float64(0.20),
                "housing_back_m": np.float64(0.10),
                "fingertip_forward_m": np.float64(0.02),
            }
        )
        # Tilted 45° in XZ: a = [1/sqrt(2), 0, -1/sqrt(2)], c = [0, 1, 0], p = a x c = [1/sqrt(2), 0, 1/sqrt(2)]
        inv_s2 = 1.0 / math.sqrt(2.0)
        arm_tilted = SimpleNamespace(
            metadata=MappingProxyType(
                {
                    "joint_limit_margin_rad": np.float64(0.65),
                    "closing_axis_world": np.array([0.0, 1.0, 0.0]),
                    "approach_axis_world": np.array([inv_s2, 0.0, -inv_s2]),
                }
            )
        )
        # d = 0.6*p + 0.8*a (so d_c=0, d_p=0.6, d_a=0.8 >= 0.70 axial, d_lat=0.6):
        # current_extent = 0.6 * 0.10 + 0.8 * 0.02 = 0.076; min_yaw = 0.6 * 0.03 + 0.8 * 0.02 = 0.034
        d_3d = 0.6 * np.array([inv_s2, 0.0, inv_s2]) + 0.8 * np.array([inv_s2, 0.0, -inv_s2])
        diag_3d = MotionExecutor._stall_kinematic_diagnostics(arm_tilted, inv_hg, d_3d)
        self.assertEqual(diag_3d["joint_limit_margin_rad"], 0.65)
        self.assertEqual(diag_3d["hand_extent_along_remaining_m"], 0.076)
        self.assertEqual(diag_3d["hand_min_extent_after_yaw_m"], 0.034)
        self.assertEqual(diag_3d["housing_wide_axis_world"], [0.707, 0.0, 0.707])
        self.assertEqual(diag_3d["housing_lateral_half_extents_m"], [0.1, 0.03])
        self.assertEqual(diag_3d["cause_hint"], "axial_contact_tip_or_housing")

        # 5c. Joint-limit stall (jlm < 0.08 rad, including negative overshoot clamped to 0.0)
        # suppresses ALL housing-yaw fields, sets cause_hint="joint_limit_pinned",
        # and preserves validated joint_limit_tightest + escape_rotation_axis_world!
        arm_pinned = SimpleNamespace(
            metadata=MappingProxyType(
                {
                    "joint_limit_margin_rad": np.float64(-0.03),
                    "joint_limit_tightest": {
                        "joint": "robot0_joint4",
                        "index": np.int64(4),
                        "total_joints": np.int64(7),
                        "bound": "lower",
                        "margin_rad": np.float64(-0.03),
                        "escape_rotation_axis_world": np.array([-0.6, 0.8, 0.0]),
                    },
                    "closing_axis_world": np.array([0.0, 1.0, 0.0]),
                    "approach_axis_world": np.array([0.0, 0.0, -1.0]),
                }
            )
        )
        diag_pinned = MotionExecutor._stall_kinematic_diagnostics(arm_pinned, panda_hg, [0.0, 0.08, -0.05])
        self.assertEqual(
            diag_pinned,
            {
                "joint_limit_margin_rad": 0.0,
                "joint_limit_tightest": {
                    "joint": "robot0_joint4",
                    "index": 4,
                    "total_joints": 7,
                    "bound": "lower",
                    "margin_rad": 0.0,
                    "escape_rotation_axis_world": [-0.6, 0.8, 0.0],
                },
                "cause_hint": "joint_limit_pinned",
            },
        )
        # Ambiguous jlm in [0.08, 0.20] AND rounding boundary 0.07999 -> 0.08 omit cause_hint
        # while staying consistent with housing diagnostics (never pinned + housing simultaneously!)
        for boundary_jlm in (0.07999, 0.08, 0.12, 0.20, 0.20004):
            arm_mid = SimpleNamespace(
                metadata={
                    "joint_limit_margin_rad": boundary_jlm,
                    "closing_axis_world": [0.0, 1.0, 0.0],
                    "approach_axis_world": [0.0, 0.0, -1.0],
                }
            )
            diag_mid = MotionExecutor._stall_kinematic_diagnostics(arm_mid, panda_hg, [0.0, 0.08, 0.0])
            self.assertNotIn("cause_hint", diag_mid)
            self.assertIn("hand_extent_along_remaining_m", diag_mid)

        # Just below rounded 0.08 (0.07994 -> 0.0799) IS pinned and suppresses housing fields consistently
        arm_just_pinned = SimpleNamespace(
            metadata={
                "joint_limit_margin_rad": 0.07994,
                "closing_axis_world": [0.0, 1.0, 0.0],
                "approach_axis_world": [0.0, 0.0, -1.0],
            }
        )
        diag_just_pinned = MotionExecutor._stall_kinematic_diagnostics(arm_just_pinned, panda_hg, [0.0, 0.08, 0.0])
        self.assertEqual(diag_just_pinned, {"joint_limit_margin_rad": 0.0799, "cause_hint": "joint_limit_pinned"})

        # Pure-orientation stall with pinned (<0.08) vs ambiguous ([0.08, 0.20]) jlm
        self.assertEqual(
            MotionExecutor._stall_kinematic_diagnostics(arm_just_pinned, panda_hg, [0.0, 0.005, 0.0], position_reached=True),
            {"joint_limit_margin_rad": 0.0799, "cause_hint": "joint_limit_pinned"},
        )
        arm_ori_mid = SimpleNamespace(metadata={"joint_limit_margin_rad": 0.12})
        self.assertEqual(
            MotionExecutor._stall_kinematic_diagnostics(arm_ori_mid, panda_hg, [0.0, 0.005, 0.0], position_reached=True),
            {"joint_limit_margin_rad": 0.12},
        )

        # Missing jlm (None) with valid hand_geometry still emits hand extents while omitting cause_hint
        arm_no_jlm = SimpleNamespace(
            metadata={"closing_axis_world": [0.0, 1.0, 0.0], "approach_axis_world": [0.0, 0.0, -1.0]}
        )
        diag_no_jlm = MotionExecutor._stall_kinematic_diagnostics(arm_no_jlm, panda_hg, [0.0, 0.08, 0.0])
        self.assertEqual(diag_no_jlm["hand_extent_along_remaining_m"], 0.1022)
        self.assertNotIn("cause_hint", diag_no_jlm)

        # IEEE-754 exact 0.04 m span difference (0.30 - 0.26 = 0.03999999999999998) still exposes housing_wide_axis_world
        fp_edge_hg = {**panda_hg, "housing_closing_span_m": 0.30, "housing_perp_span_m": 0.26}
        diag_fp_edge = MotionExecutor._stall_kinematic_diagnostics(arm_wide, fp_edge_hg, [0.0, 0.0, -0.05])
        self.assertIn("housing_wide_axis_world", diag_fp_edge)
        self.assertEqual(diag_fp_edge["cause_hint"], "axial_contact_tip_or_housing")

        # Non-unit escape_rotation_axis_world is normalized cleanly; malformed variants are dropped cleanly
        sanitized_norm_esc = MotionExecutor._sanitize_joint_limit_tightest(
            {
                "joint": "robot0_joint4",
                "index": 4,
                "total_joints": 7,
                "bound": "upper",
                "margin_rad": 0.02,
                "escape_rotation_axis_world": [0.0, -3.0, 4.0],
            }
        )
        self.assertEqual(sanitized_norm_esc["escape_rotation_axis_world"], [0.0, -0.6, 0.8])
        for bad_esc in (
            [0.0, 0.0, 0.0],
            [float("nan"), 1.0, 0.0],
            [float("inf"), 0.0, 0.0],
            [True, 0.0, 0.0],
            [1.0, 0.0],
        ):
            sanitized_bad_esc = MotionExecutor._sanitize_joint_limit_tightest(
                {
                    "joint": "robot0_joint4",
                    "index": 4,
                    "total_joints": 7,
                    "bound": "upper",
                    "margin_rad": 0.02,
                    "escape_rotation_axis_world": bad_esc,
                }
            )
            self.assertEqual(
                sanitized_bad_esc,
                {"joint": "robot0_joint4", "index": 4, "total_joints": 7, "bound": "upper", "margin_rad": 0.02},
            )

        # Malformed joint_limit_tightest is ignored cleanly without crashing
        for bad_tight in (
            {"joint": "", "index": 1, "total_joints": 7, "bound": "lower", "margin_rad": 0.0},
            {"joint": "j1", "index": True, "total_joints": 7, "bound": "lower", "margin_rad": 0.0},
            {"joint": "j1", "index": 8, "total_joints": 7, "bound": "lower", "margin_rad": 0.0},
            {"joint": "j1", "index": 1, "total_joints": 7, "bound": "side", "margin_rad": 0.0},
            {"joint": "j1", "index": 1, "total_joints": 7, "bound": "upper", "margin_rad": float("nan")},
        ):
            self.assertIsNone(MotionExecutor._sanitize_joint_limit_tightest(bad_tight))

        # 5d. Sign canonicalization of housing_wide_axis_world: [-0.0001, -1.0, 0.0] -> [0.0, 1.0, 0.0]
        arm_neg_y = SimpleNamespace(
            metadata={
                "joint_limit_margin_rad": 0.8,
                "closing_axis_world": [-1e-4, -1.0, 0.0],
                "approach_axis_world": [0.0, 0.0, -1.0],
            }
        )
        diag_neg_y = MotionExecutor._stall_kinematic_diagnostics(arm_neg_y, panda_hg, [0.0, 0.0, -0.1])
        self.assertEqual(diag_neg_y["housing_wide_axis_world"], [0.0, 1.0, 0.0])

        # 6. Missing/partial hand_geometry, invalid types/NaN/inf/negative/bool, or non-orthogonal closing axis
        # omit hand extents while Stage 2 (approach_axis_world) still classifies lateral clearance + tilt axis!
        expected_lat_no_hg = {
            "joint_limit_margin_rad": 0.9241,
            "cause_hint": "lateral_contact_check_stop_or_wrist_clearance",
            "wrist_clearance_tilt_axis_world": [1.0, 0.0, 0.0],
        }
        self.assertEqual(
            MotionExecutor._stall_kinematic_diagnostics(arm_wide, {"housing_closing_span_m": 0.2}, [0.0, 0.1, 0.0]),
            expected_lat_no_hg,
        )
        for bad_hg in (
            {**panda_hg, "housing_closing_span_m": -0.1},
            {**panda_hg, "housing_perp_span_m": True},
            {**panda_hg, "housing_back_m": float("nan")},
            {**panda_hg, "fingertip_forward_m": float("inf")},
        ):
            self.assertEqual(
                MotionExecutor._stall_kinematic_diagnostics(arm_wide, bad_hg, [0.0, 0.1, 0.0]),
                expected_lat_no_hg,
            )
        self.assertEqual(
            MotionExecutor._stall_kinematic_diagnostics(
                SimpleNamespace(metadata={"joint_limit_margin_rad": True, "closing_axis_world": [0.0, 0.0, 0.0], "approach_axis_world": [0.0, 0.0, -1.0]}),
                panda_hg,
                [0.0, float("nan"), 0.0],
            ),
            {},
        )
        arm_skew = SimpleNamespace(
            metadata={
                "joint_limit_margin_rad": 0.5,
                "closing_axis_world": [0.0, 0.7071, -0.7071],
                "approach_axis_world": [0.0, 0.0, -1.0],
            }
        )
        self.assertEqual(
            MotionExecutor._stall_kinematic_diagnostics(arm_skew, panda_hg, [0.0, 0.1, 0.0]),
            {
                "joint_limit_margin_rad": 0.5,
                "cause_hint": "lateral_contact_check_stop_or_wrist_clearance",
                "wrist_clearance_tilt_axis_world": [1.0, 0.0, 0.0],
            },
        )
        # Missing approach_axis_world falls back cleanly to external_collision_joints_free
        arm_no_approach = SimpleNamespace(metadata={"joint_limit_margin_rad": 0.5})
        self.assertEqual(
            MotionExecutor._stall_kinematic_diagnostics(arm_no_approach, panda_hg, [0.0, 0.1, 0.0]),
            {"joint_limit_margin_rad": 0.5, "cause_hint": "external_collision_joints_free"},
        )

        # 7. End-to-end MotionExecutor.move() single-arm stall + compact_tool_payload flattening
        class _StallEnv:
            def __init__(self, arms_meta: dict[str, dict], hg: dict[str, dict]):
                self.description = EnvironmentDescription(
                    control_frequency_hz=20.0,
                    max_episode_steps=100,
                    arms=[
                        ArmDescription(
                            name=n,
                            control_frame=f"{n}_ee",
                            grasp_site_description="pad center",
                            rotation_radius_m=0.1,
                        )
                        for n in arms_meta
                    ],
                    metadata={"hand_geometry": hg},
                )
                self._v = 0
                self._arms_meta = arms_meta

            def read_state(self):
                return EnvironmentState(
                    state_version=self._v,
                    native_steps=self._v,
                    arms={
                        n: ArmState(
                            control_pose=Pose(position=(0.0, 0.0, 1.0), quaternion=(1.0, 0.0, 0.0, 0.0)),
                            gripper=1.0,
                            gripper_command=1.0,
                            metadata=m,
                        )
                        for n, m in self._arms_meta.items()
                    },
                )

            def step_pose(self, command):
                self._v += 1
                return StepReceipt(accepted=True, state=self.read_state())

        single_env = _StallEnv(
            {
                "arm": {
                    "joint_limit_margin_rad": 0.924,
                    "closing_axis_world": [0.0, 1.0, 0.0],
                    "approach_axis_world": [0.0, 0.0, -1.0],
                }
            },
            {"arm": panda_hg},
        )
        fb = MotionExecutor(single_env).move(
            MoveRequest(
                targets=[MoveTarget(arm="arm", position=(0.0, 0.10, 1.0))],
                profile="standard",
                max_steps=10,
            )
        )
        self.assertEqual(fb["stop_reason"], "stalled")
        ev = fb["stop_evidence"]
        self.assertEqual(ev["joint_limit_margin_rad"], 0.924)
        self.assertEqual(ev["hand_extent_along_remaining_m"], 0.1022)
        self.assertEqual(ev["hand_min_extent_after_yaw_m"], 0.0317)
        self.assertEqual(ev["cause_hint"], "external_collision_check_housing_overhang")
        compact = compact_tool_payload("move", {"call_ok": True, "feedback": fb})
        cev = compact["feedback"]["stop_evidence"]
        self.assertNotIn("failures", cev)
        self.assertEqual(cev["joint_limit_margin_rad"], 0.924)
        self.assertEqual(cev["hand_extent_along_remaining_m"], 0.1022)
        self.assertEqual(cev["hand_min_extent_after_yaw_m"], 0.0317)
        self.assertEqual(cev["cause_hint"], "external_collision_check_housing_overhang")

        # 8. Dual-arm stall keeps distinct per-arm diagnostics under failures:
        # left arm is free (reports housing extents); right arm is pinned at joint limit
        # (jlm=0.04 < 0.08 -> suppresses housing extents and reports joint_limit_tightest).
        dual_env = _StallEnv(
            {
                "left": {
                    "joint_limit_margin_rad": 0.92,
                    "closing_axis_world": [0.0, 1.0, 0.0],
                    "approach_axis_world": [0.0, 0.0, -1.0],
                },
                "right": {
                    "joint_limit_margin_rad": 0.04,
                    "joint_limit_tightest": {
                        "joint": "right_joint7",
                        "index": 7,
                        "total_joints": 7,
                        "bound": "upper",
                        "margin_rad": 0.04,
                    },
                    "closing_axis_world": [1.0, 0.0, 0.0],
                    "approach_axis_world": [0.0, 0.0, -1.0],
                },
            },
            {"left": panda_hg, "right": panda_hg},
        )
        fb_dual = MotionExecutor(dual_env).move(
            MoveRequest(
                targets=[
                    MoveTarget(arm="left", position=(0.0, 0.10, 1.0)),
                    MoveTarget(arm="right", position=(0.0, 0.10, 1.0)),
                ],
                profile="standard",
                max_steps=10,
            )
        )
        self.assertEqual(fb_dual["stop_reason"], "stalled")
        f_dual = fb_dual["stop_evidence"]["failures"]
        self.assertEqual(f_dual["left"]["hand_extent_along_remaining_m"], 0.1022)
        self.assertEqual(f_dual["left"]["cause_hint"], "external_collision_check_housing_overhang")
        self.assertNotIn("hand_extent_along_remaining_m", f_dual["right"])
        self.assertNotIn("hand_min_extent_after_yaw_m", f_dual["right"])
        self.assertNotIn("housing_wide_axis_world", f_dual["right"])
        self.assertEqual(f_dual["right"]["joint_limit_margin_rad"], 0.04)
        self.assertEqual(f_dual["right"]["cause_hint"], "joint_limit_pinned")
        self.assertEqual(
            f_dual["right"]["joint_limit_tightest"],
            {"joint": "right_joint7", "index": 7, "total_joints": 7, "bound": "upper", "margin_rad": 0.04},
        )
        compact_dual = compact_tool_payload("move", {"call_ok": True, "feedback": fb_dual})
        self.assertIn("failures", compact_dual["feedback"]["stop_evidence"])
        self.assertEqual(set(compact_dual["feedback"]["stop_evidence"]["failures"].keys()), {"left", "right"})

        # 9. End-to-end diverging stop, non-OSC backend (no hand_geometry), and pure-orientation stall with drift
        class _CustomMotionEnv(_StallEnv):
            def __init__(self, arms_meta, hg, pos_fn):
                super().__init__(arms_meta, hg)
                self._pos_fn = pos_fn
                if hg is None:
                    self.description = EnvironmentDescription(
                        control_frequency_hz=20.0,
                        max_episode_steps=100,
                        arms=self.description.arms,
                        metadata={},
                    )

            def read_state(self):
                return EnvironmentState(
                    state_version=self._v,
                    native_steps=self._v,
                    arms={
                        n: ArmState(
                            control_pose=Pose(position=self._pos_fn(n, self._v), quaternion=(1.0, 0.0, 0.0, 0.0)),
                            gripper=1.0,
                            gripper_command=1.0,
                            metadata=m,
                        )
                        for n, m in self._arms_meta.items()
                    },
                )

        # 9a. Diverging arm (+Y target, pushed backward -Y by 3 cm/step) populates stall kinematics
        div_env = _CustomMotionEnv(
            {"arm": {"joint_limit_margin_rad": 0.77, "closing_axis_world": [0.0, 1.0, 0.0], "approach_axis_world": [0.0, 0.0, -1.0]}},
            {"arm": panda_hg},
            lambda _n, v: (0.0, -0.03 * v, 1.0),
        )
        fb_div = MotionExecutor(div_env).move(
            MoveRequest(targets=[MoveTarget(arm="arm", position=(0.0, 0.10, 1.0))], profile="standard", max_steps=10)
        )
        self.assertEqual(fb_div["stop_reason"], "diverging")
        self.assertEqual(fb_div["stop_evidence"]["joint_limit_margin_rad"], 0.77)
        self.assertEqual(fb_div["stop_evidence"]["hand_extent_along_remaining_m"], 0.1022)
        self.assertEqual(fb_div["stop_evidence"]["hand_min_extent_after_yaw_m"], 0.0317)
        self.assertEqual(fb_div["stop_evidence"]["cause_hint"], "external_collision_check_housing_overhang")

        # 9b. Pure orientation stall with realistic 5 mm in-tolerance drift suppresses bogus hand_extent_*
        # Use free joints (0.8 rad) so suppression exercises the position_reached=True branch end-to-end.
        ori_env = _CustomMotionEnv(
            {"arm": {"joint_limit_margin_rad": 0.8, "closing_axis_world": [0.0, 1.0, 0.0], "approach_axis_world": [0.0, 0.0, -1.0]}},
            {"arm": panda_hg},
            lambda _n, v: (0.0, 0.005 if v > 0 else 0.0, 1.0),
        )
        fb_ori = MotionExecutor(ori_env).move(
            MoveRequest(
                targets=[MoveTarget(arm="arm", rotate={"axis": (0.0, 0.0, 1.0), "angle_rad": 1.2, "frame": "world"})],
                profile="standard",
                max_steps=10,
            )
        )
        self.assertEqual(fb_ori["stop_reason"], "stalled")
        self.assertTrue(fb_ori["stop_evidence"]["position_reached"])
        self.assertEqual(fb_ori["stop_evidence"]["joint_limit_margin_rad"], 0.8)
        self.assertEqual(fb_ori["stop_evidence"]["cause_hint"], "external_collision_joints_free")
        self.assertNotIn("hand_extent_along_remaining_m", fb_ori["stop_evidence"])
        self.assertNotIn("hand_min_extent_after_yaw_m", fb_ori["stop_evidence"])

        # 9c. Non-OSC backend with no hand_geometry and empty metadata stalls cleanly
        plain_env = _CustomMotionEnv({"arm": {}}, None, lambda _n, _v: (0.0, 0.0, 1.0))
        fb_plain = MotionExecutor(plain_env).move(
            MoveRequest(targets=[MoveTarget(arm="arm", position=(0.0, 0.10, 1.0))], profile="standard", max_steps=10)
        )
        self.assertEqual(fb_plain["stop_reason"], "stalled")
        self.assertNotIn("joint_limit_margin_rad", fb_plain["stop_evidence"])
        self.assertNotIn("hand_extent_along_remaining_m", fb_plain["stop_evidence"])
        self.assertNotIn("cause_hint", fb_plain["stop_evidence"])

        # 9d. Dual-arm move where ONLY left stalls flattens single-arm failure cleanly
        one_stall_env = _CustomMotionEnv(
            {
                "left": {"joint_limit_margin_rad": 0.9, "closing_axis_world": [0.0, 1.0, 0.0], "approach_axis_world": [0.0, 0.0, -1.0]},
                "right": {"joint_limit_margin_rad": 0.8, "closing_axis_world": [1.0, 0.0, 0.0], "approach_axis_world": [0.0, 0.0, -1.0]},
            },
            {"left": panda_hg, "right": panda_hg},
            lambda n, v: (0.0, 0.0, 1.0) if n == "left" else (0.0, min(0.10, 0.04 * v), 1.0),
        )
        fb_one = MotionExecutor(one_stall_env).move(
            MoveRequest(
                targets=[
                    MoveTarget(arm="left", position=(0.0, 0.10, 1.0)),
                    MoveTarget(arm="right", position=(0.0, 0.10, 1.0)),
                ],
                profile="standard",
                max_steps=10,
            )
        )
        self.assertEqual(fb_one["stop_reason"], "stalled")
        self.assertEqual(fb_one["stop_evidence"]["arm"], "left")
        compact_one = compact_tool_payload("move", {"call_ok": True, "feedback": fb_one})
        self.assertNotIn("failures", compact_one["feedback"]["stop_evidence"])
        self.assertEqual(compact_one["feedback"]["stop_evidence"]["hand_extent_along_remaining_m"], 0.1022)

        # 9e. max_steps stop enriches unreached arms with joint_limit diagnostics ONLY when jlm < 0.15 rad
        max_steps_tight_env = _CustomMotionEnv(
            {
                "arm": {
                    "joint_limit_margin_rad": 0.05,
                    "joint_limit_tightest": {
                        "joint": "robot0_joint6",
                        "index": 6,
                        "total_joints": 7,
                        "bound": "lower",
                        "margin_rad": 0.05,
                    },
                    "closing_axis_world": [0.0, 1.0, 0.0],
                    "approach_axis_world": [0.0, 0.0, -1.0],
                }
            },
            {"arm": panda_hg},
            lambda _n, v: (0.0, 0.02 * v, 1.0),
        )
        fb_ms_tight = MotionExecutor(max_steps_tight_env).move(
            MoveRequest(targets=[MoveTarget(arm="arm", position=(0.0, 0.25, 1.0))], profile="standard", max_steps=3)
        )
        self.assertEqual(fb_ms_tight["stop_reason"], "max_steps")
        self.assertEqual(fb_ms_tight["stop_evidence"]["joint_limit_margin_rad"], 0.05)
        self.assertEqual(fb_ms_tight["stop_evidence"]["cause_hint"], "joint_limit_pinned")
        self.assertEqual(
            fb_ms_tight["stop_evidence"]["joint_limit_tightest"],
            {"joint": "robot0_joint6", "index": 6, "total_joints": 7, "bound": "lower", "margin_rad": 0.05},
        )
        self.assertNotIn("hand_extent_along_remaining_m", fb_ms_tight["stop_evidence"])
        compact_ms = compact_tool_payload("move", {"call_ok": True, "feedback": fb_ms_tight})
        self.assertNotIn("arms", compact_ms["feedback"]["stop_evidence"])
        self.assertEqual(compact_ms["feedback"]["stop_evidence"]["cause_hint"], "joint_limit_pinned")
        self.assertEqual(
            compact_ms["feedback"]["stop_evidence"]["joint_limit_tightest"],
            {"joint": "robot0_joint6", "index": 6, "total_joints": 7, "bound": "lower", "margin_rad": 0.05},
        )

        # max_steps in tight-warning zone (0.08 <= jlm < 0.15) reports joint_limit_tightest WITHOUT cause_hint
        max_steps_warn_env = _CustomMotionEnv(
            {
                "arm": {
                    "joint_limit_margin_rad": 0.12,
                    "joint_limit_tightest": {
                        "joint": "robot0_joint6",
                        "index": 6,
                        "total_joints": 7,
                        "bound": "lower",
                        "margin_rad": 0.12,
                        "escape_rotation_axis_world": [0.0, 1.0, 0.0],
                    },
                }
            },
            {"arm": panda_hg},
            lambda _n, v: (0.0, 0.02 * v, 1.0),
        )
        fb_ms_warn = MotionExecutor(max_steps_warn_env).move(
            MoveRequest(targets=[MoveTarget(arm="arm", position=(0.0, 0.25, 1.0))], profile="standard", max_steps=3)
        )
        self.assertEqual(fb_ms_warn["stop_reason"], "max_steps")
        self.assertEqual(fb_ms_warn["stop_evidence"]["joint_limit_margin_rad"], 0.12)
        self.assertEqual(
            fb_ms_warn["stop_evidence"]["joint_limit_tightest"]["escape_rotation_axis_world"],
            [0.0, 1.0, 0.0],
        )
        self.assertNotIn("cause_hint", fb_ms_warn["stop_evidence"])

        max_steps_free_env = _CustomMotionEnv(
            {"arm": {"joint_limit_margin_rad": 0.75, "closing_axis_world": [0.0, 1.0, 0.0], "approach_axis_world": [0.0, 0.0, -1.0]}},
            {"arm": panda_hg},
            lambda _n, v: (0.0, 0.02 * v, 1.0),
        )
        fb_ms_free = MotionExecutor(max_steps_free_env).move(
            MoveRequest(targets=[MoveTarget(arm="arm", position=(0.0, 0.25, 1.0))], profile="standard", max_steps=3)
        )
        self.assertEqual(fb_ms_free["stop_reason"], "max_steps")
        self.assertNotIn("joint_limit_margin_rad", fb_ms_free["stop_evidence"])
        self.assertNotIn("joint_limit_tightest", fb_ms_free["stop_evidence"])
        self.assertNotIn("cause_hint", fb_ms_free["stop_evidence"])

        # 9f. Dual-arm max_steps with mixed pinned (<0.08) + free (>=0.15) arms preserves per-arm cause_hint
        dual_ms_env = _CustomMotionEnv(
            {
                "left": {
                    "joint_limit_margin_rad": 0.04,
                    "joint_limit_tightest": {
                        "joint": "left_joint4",
                        "index": 4,
                        "total_joints": 7,
                        "bound": "upper",
                        "margin_rad": 0.04,
                        "escape_rotation_axis_world": [-0.394, 0.919, 0.03],
                    },
                },
                "right": {"joint_limit_margin_rad": 0.85},
            },
            {"left": panda_hg, "right": panda_hg},
            lambda _n, v: (0.0, 0.02 * v, 1.0),
        )
        fb_dual_ms = MotionExecutor(dual_ms_env).move(
            MoveRequest(
                targets=[
                    MoveTarget(arm="left", position=(0.0, 0.25, 1.0)),
                    MoveTarget(arm="right", position=(0.0, 0.25, 1.0)),
                ],
                profile="standard",
                max_steps=3,
            )
        )
        self.assertEqual(fb_dual_ms["stop_reason"], "max_steps")
        arms_ms = fb_dual_ms["stop_evidence"]["arms"]
        self.assertEqual(arms_ms["left"]["cause_hint"], "joint_limit_pinned")
        self.assertEqual(arms_ms["left"]["joint_limit_tightest"]["escape_rotation_axis_world"], [-0.394, 0.919, 0.03])
        self.assertNotIn("cause_hint", arms_ms["right"])
        self.assertNotIn("joint_limit_margin_rad", arms_ms["right"])
        compact_dual_ms = compact_tool_payload("move", {"call_ok": True, "feedback": fb_dual_ms})
        self.assertEqual(compact_dual_ms["feedback"]["stop_evidence"]["arms"]["left"]["cause_hint"], "joint_limit_pinned")
        self.assertNotIn("cause_hint", compact_dual_ms["feedback"]["stop_evidence"]["arms"]["right"])


if __name__ == "__main__":
    unittest.main()
