"""Regression and unit tests for Fix r3 (adaptive rotation, Turn-0 pose, scratch snapshot)."""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pi_rua.core.contracts import (
    ArmDescription,
    ArmState,
    EnvironmentDescription,
    EnvironmentState,
    Pose,
)
from pi_rua.core.spec import MoveToolConfig, PresentationPolicy
from pi_rua.embodied.manipulation.contracts import MOTION_PROFILES
from pi_rua.embodied.manipulation.pose import (
    pose_waypoint,
    quaternion_distance,
    quaternion_to_rpy,
    rpy_to_quaternion,
)
from pi_rua.embodied.manipulation.tracker import PoseTracker
from pi_rua.embodied.presentation import (
    initial_state_json_for_prompt,
    quaternion_wxyz_to_rpy,
    state_for_model,
)
from pi_rua.embodied.registry import default_embodied_tool_metadata
from pi_rua.runtime.context.projection import (
    SCRATCH_LATEST_SNAPSHOT_RELPATH,
    ModelPayloadProjector,
)
from pi_rua.runtime.context.prompt import Prompt, PromptContext, assemble_prompt
from pi_rua.runtime.tools.toolkit import ToolOutput

REPO_ROOT = Path(__file__).resolve().parents[3]


class TestPoseWaypointAndProfiles(unittest.TestCase):
    def test_pure_rotation_unlocks_full_step_budget_capped_by_max_rotation(self) -> None:
        start_q = rpy_to_quaternion([-math.pi, 0.0, math.pi / 2])
        goal_q = rpy_to_quaternion([-math.pi, 0.0, 0.0])
        current = np.concatenate(([0.0, 0.0, 1.0], start_q))
        wp = pose_waypoint(
            current,
            [0.0, 0.0, 1.0],
            goal_q,
            max_step_m=0.05,
            rotation_radius_m=0.15,
            max_rotation_rad=0.35,
        )
        rot = quaternion_distance(wp[3:], start_q)
        expected = 2 * math.asin(0.05 / (2 * 0.15))
        self.assertAlmostEqual(rot, expected, places=6)
        self.assertLessEqual(rot, 0.35 + 1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(wp[:3] - current[:3])), 0.0, places=9)

    def test_combined_move_preserves_half_budget_for_translation(self) -> None:
        start_q = rpy_to_quaternion([-math.pi, 0.0, math.pi / 2])
        goal_q = rpy_to_quaternion([-math.pi, 0.0, 0.0])
        current = np.concatenate(([0.0, 0.0, 1.0], start_q))
        wp = pose_waypoint(
            current,
            [0.30, 0.0, 1.0],
            goal_q,
            max_step_m=0.05,
            rotation_radius_m=0.15,
            max_rotation_rad=0.35,
        )
        rot = quaternion_distance(wp[3:], start_q)
        expected_rot = 2 * math.asin(0.05 / (4 * 0.15))
        self.assertAlmostEqual(rot, expected_rot, places=6)
        trans = float(np.linalg.norm(wp[:3] - current[:3]))
        self.assertAlmostEqual(trans, 0.025, places=6)

    def test_near_pure_rotation_finishes_small_translation_and_gives_rest_to_rotation(self) -> None:
        start_q = rpy_to_quaternion([-math.pi, 0.0, math.pi / 2])
        goal_q = rpy_to_quaternion([-math.pi, 0.0, 0.0])
        current = np.concatenate(([0.0, 0.0, 1.0], start_q))
        wp = pose_waypoint(
            current,
            [0.01, 0.0, 1.0],
            goal_q,
            max_step_m=0.05,
            rotation_radius_m=0.15,
            max_rotation_rad=0.35,
        )
        trans = float(np.linalg.norm(wp[:3] - current[:3]))
        rot = quaternion_distance(wp[3:], start_q)
        rot_motion = 2 * 0.15 * math.sin(rot / 2)
        self.assertAlmostEqual(trans, 0.01, places=6)
        self.assertAlmostEqual(rot_motion, 0.04, places=6)

    def test_randomized_combined_budget_invariant_and_bounds(self) -> None:
        rng = random.Random(42)
        for _ in range(200):
            max_step_m = rng.uniform(0.005, 0.08)
            radius = rng.uniform(0.05, 0.30)
            max_rot = rng.uniform(0.05, 0.60)
            q0 = rpy_to_quaternion([rng.uniform(-3, 3), rng.uniform(-1.4, 1.4), rng.uniform(-3, 3)])
            q1 = rpy_to_quaternion([rng.uniform(-3, 3), rng.uniform(-1.4, 1.4), rng.uniform(-3, 3)])
            p0 = np.array([rng.uniform(-1, 1) for _ in range(3)])
            dist = rng.choice([0.0, rng.uniform(0.0, max_step_m), rng.uniform(max_step_m, 0.5)])
            direction = np.array([rng.gauss(0, 1) for _ in range(3)])
            direction /= max(float(np.linalg.norm(direction)), 1e-12)
            p1 = p0 + dist * direction
            wp = pose_waypoint(
                np.concatenate((p0, q0)),
                p1,
                q1,
                max_step_m=max_step_m,
                rotation_radius_m=radius,
                max_rotation_rad=max_rot,
            )
            rot = quaternion_distance(wp[3:], q0)
            rot_motion = 2 * radius * math.sin(rot / 2)
            trans_motion = float(np.linalg.norm(wp[:3] - p0))
            self.assertLessEqual(rot, max_rot + 1e-12)
            self.assertLessEqual(rot_motion + trans_motion, max_step_m + 1e-12)

    def test_negative_limits_rejected_and_zero_boundaries(self) -> None:
        q = rpy_to_quaternion([0.0, 0.0, 0.0])
        q_rot = rpy_to_quaternion([0.0, 0.0, 0.5])
        cur = np.concatenate(([0.0, 0.0, 1.0], q))
        with self.assertRaises(ValueError):
            pose_waypoint(cur, [0.1, 0.0, 1.0], q, max_step_m=-0.01, rotation_radius_m=0.15)
        with self.assertRaises(ValueError):
            pose_waypoint(cur, [0.1, 0.0, 1.0], q, max_step_m=0.05, rotation_radius_m=0.15, max_rotation_rad=-0.1)
        with self.assertRaises(ValueError):
            pose_waypoint(cur, [0.1, 0.0, 1.0], q, max_step_m=0.05, rotation_radius_m=-0.05)

        # Zero max_step_m produces zero translation and zero rotation
        wp_zero = pose_waypoint(cur, [0.1, 0.0, 1.0], q_rot, max_step_m=0.0, rotation_radius_m=0.15)
        self.assertAlmostEqual(float(np.linalg.norm(wp_zero[:3] - cur[:3])), 0.0, places=12)
        self.assertAlmostEqual(quaternion_distance(wp_zero[3:], q), 0.0, places=12)

        # Zero rotation_radius_m uses max_rotation_rad directly without dividing by zero
        wp_r0 = pose_waypoint(cur, [0.0, 0.0, 1.0], q_rot, max_step_m=0.05, rotation_radius_m=0.0, max_rotation_rad=0.2)
        self.assertAlmostEqual(quaternion_distance(wp_r0[3:], q), 0.2, places=6)

    def test_motion_profiles_and_tracker_pass_per_profile_max_rotation(self) -> None:
        self.assertEqual(set(MOTION_PROFILES.keys()), {"standard", "approach", "precision"})
        std = MOTION_PROFILES["standard"]
        app = MOTION_PROFILES["approach"]
        pre = MOTION_PROFILES["precision"]
        self.assertLess(pre.max_step_m, app.max_step_m)
        self.assertLess(app.max_step_m, std.max_step_m)
        self.assertEqual(std.max_step_m, 0.05)
        self.assertEqual(std.position_tolerance_m, 0.03)
        self.assertEqual(std.orientation_tolerance_rad, 0.1)
        self.assertEqual(std.max_rotation_rad, 0.35)
        self.assertEqual(app.max_rotation_rad, 0.20)
        self.assertEqual(pre.max_rotation_rad, 0.10)

        # Verify PoseTracker enforces approach.max_rotation_rad=0.20 even when radius*step allows more
        start_q = rpy_to_quaternion([-math.pi, 0.0, 1.57])
        goal_q = rpy_to_quaternion([-math.pi, 0.0, 0.0])
        initial_pose = np.concatenate(([0.0, 0.0, 1.0], start_q))
        tracker = PoseTracker(
            initial_pose=initial_pose,
            target_xyz=[0.0, 0.0, 1.0],
            target_quaternion=goal_q,
            gripper=1.0,
            rotation_radius_m=0.15,
            profile=app,
        )
        wp = tracker.waypoint()
        rot = quaternion_distance(wp[3:], start_q)
        self.assertAlmostEqual(rot, 0.20, places=6)

        # Verify RoboDojo-like small radius binds tightly at standard.max_rotation_rad=0.35
        tracker_std = PoseTracker(
            initial_pose=initial_pose,
            target_xyz=[0.0, 0.0, 1.0],
            target_quaternion=goal_q,
            gripper=1.0,
            rotation_radius_m=0.10,
            profile=std,
        )
        wp_std = tracker_std.waypoint()
        self.assertAlmostEqual(quaternion_distance(wp_std[3:], start_q), 0.35, places=6)


class TestStatePoseAndTurn0Formatting(unittest.TestCase):
    def test_quaternion_wxyz_to_rpy_analytical_roundtrip_and_gimbal_lock(self) -> None:
        # Known non-singular fixed-axis XYZ angles (within principal branch |pitch| < pi/2)
        analytical_cases = [
            (0.0, 0.0, 0.0),
            (-3.085, 0.0, 1.571),
            (1.5708, -0.45, -2.1),
            (0.25, 0.6, -1.2),
            (-math.pi / 2, 0.3, math.pi / 4),
        ]
        for r, p, y in analytical_cases:
            q = rpy_to_quaternion([r, p, y])
            got = quaternion_wxyz_to_rpy(q.tolist())
            self.assertAlmostEqual(got[0], r, places=10)
            self.assertAlmostEqual(got[1], p, places=10)
            self.assertAlmostEqual(got[2], y, places=10)
            # Independent quaternion round-trip verification & parity with pose.quaternion_to_rpy
            self.assertLess(quaternion_distance(rpy_to_quaternion(got), q), 1e-12)
            for a, b in zip(got, quaternion_to_rpy(q).tolist(), strict=True):
                self.assertAlmostEqual(a, b, places=12)

        # Gimbal lock (+pi/2 and -pi/2 pitch): must return yaw == 0 and exact rotation round-trip
        for pitch_sign in (1.0, -1.0):
            q = rpy_to_quaternion([0.3, pitch_sign * math.pi / 2, 0.7])
            got = quaternion_wxyz_to_rpy(q.tolist())
            self.assertAlmostEqual(got[1], pitch_sign * math.pi / 2, places=10)
            self.assertEqual(got[2], 0.0)
            self.assertLess(quaternion_distance(rpy_to_quaternion(got), q), 1e-12)

    def test_state_for_model_adds_pose_without_mutating_input_and_guards_malformed(self) -> None:
        q = rpy_to_quaternion([-3.0846, 0.0123, 1.5708]).tolist()
        raw = {
            "kind": "arms",
            "state_version": 0,
            "arms": {
                "arm": {
                    "control_pose": {"position": [-0.201234, 0.005678, 1.198765], "quaternion": q},
                    "gripper": 1.0,
                },
                "bad_bool": {
                    "control_pose": {"position": [True, 0.0, 1.0], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                },
                "bad_zero_quat": {
                    "control_pose": {"position": [0.0, 0.0, 1.0], "quaternion": [0.0, 0.0, 0.0, 0.0]},
                },
                "bad_nan": {
                    "control_pose": {"position": [0.0, float("nan"), 1.0], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                },
            },
        }
        formatted = state_for_model(raw)
        self.assertNotIn("pose", raw["arms"]["arm"])
        pose = formatted["arms"]["arm"]["pose"]
        self.assertEqual(len(pose), 6)
        self.assertAlmostEqual(pose[0], -0.20123, places=5)
        self.assertAlmostEqual(pose[3], -3.0846, places=4)
        self.assertAlmostEqual(pose[4], 0.0123, places=4)
        self.assertAlmostEqual(pose[5], 1.5708, places=4)
        self.assertNotIn("pose", formatted["arms"]["bad_bool"])
        self.assertNotIn("pose", formatted["arms"]["bad_zero_quat"])
        self.assertNotIn("pose", formatted["arms"]["bad_nan"])

    def test_presentation_imports_pure_stdlib_without_circular_gripper_import(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, pi_rua.embodied.presentation as p; "
                    "assert 'pi_rua.embodied.manipulation' not in sys.modules; "
                    "assert 'numpy' not in sys.modules; "
                    "rpy = p.quaternion_wxyz_to_rpy([1.0, 0.0, 0.0, 0.0]); "
                    "assert rpy == (0.0, 0.0, 0.0)"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_initial_state_json_for_prompt_compact_vs_raw(self) -> None:
        q = tuple(float(v) for v in rpy_to_quaternion([-3.085, 0.0, 1.571]))
        state = EnvironmentState(
            state_version=0,
            native_steps=0,
            arms={
                "robot0": ArmState(
                    control_pose=Pose(position=(-0.2, 0.0, 1.2), quaternion=q),
                    gripper=1.0,
                    gripper_command=1.0,
                ),
            },
        )
        compact_text = initial_state_json_for_prompt(state, presentation_mode="compact")
        self.assertNotIn(": ", compact_text)
        self.assertNotIn(", ", compact_text)
        compact_obj = json.loads(compact_text)
        self.assertIn("pose", compact_obj["arms"]["robot0"])
        self.assertAlmostEqual(compact_obj["arms"]["robot0"]["pose"][5], 1.571, places=3)

        raw_text = initial_state_json_for_prompt(state, presentation_mode="raw")
        self.assertNotIn(": ", raw_text)
        self.assertNotIn(", ", raw_text)
        raw_obj = json.loads(raw_text)
        self.assertNotIn("pose", raw_obj["arms"]["robot0"])

        raw_dict_text = initial_state_json_for_prompt(state.model_dump(mode="json"), presentation_mode="raw")
        self.assertNotIn(": ", raw_dict_text)
        self.assertNotIn(", ", raw_dict_text)

    def test_turn0_prompt_builders_include_pose_in_compact_and_omit_in_raw(self) -> None:
        import pi_rua.envs.adapters.robodojo.prompt  # noqa: F401
        import pi_rua.envs.adapters.robolab.prompt  # noqa: F401
        import pi_rua.envs.adapters.robouse.prompt  # noqa: F401
        from pi_rua.envs.adapters.simulation import direct_spec
        from pi_rua.runtime.context.prompt import _PROMPT_REGISTRY, get_prompt_builder

        direct_spec("_test_fix_r3_sim")
        self.addCleanup(_PROMPT_REGISTRY.pop, "_test_fix_r3_sim", None)

        q = tuple(float(v) for v in rpy_to_quaternion([-3.085, 0.0, 1.571]))
        env_desc = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name="arm",
                    control_frame="world",
                    grasp_site_description="midpoint between pads",
                    rotation_radius_m=0.15,
                )
            ],
            control_frequency_hz=20.0,
            max_episode_steps=280,
        )
        ep = SimpleNamespace(
            instruction="test task",
            remaining_steps=280,
            task_requirements="",
            description=SimpleNamespace(task="test_task", environment=env_desc),
            state=EnvironmentState(
                state_version=0,
                native_steps=0,
                arms={
                    "arm": ArmState(
                        control_pose=Pose(position=(0.1, 0.2, 0.3), quaternion=q),
                        gripper=1.0,
                        gripper_command=1.0,
                    )
                },
            ),
        )
        for integ in ("robouse", "robolab", "robodojo", "_test_fix_r3_sim"):
            builder = get_prompt_builder(integ)
            p_compact = builder(PromptContext(integration_name=integ, task="t", episode=ep, presentation_mode="compact"))
            self.assertIn('"pose":', p_compact.user, msg=integ)
            p_raw = builder(PromptContext(integration_name=integ, task="t", episode=ep, presentation_mode="raw"))
            self.assertNotIn('"pose":', p_raw.user, msg=integ)
            if integ in ("robouse", "robolab", "_test_fix_r3_sim"):
                self.assertTrue(
                    p_compact.user.startswith("Task Instruction:\nt\n\nInitial measured state:\n"),
                    msg=f"{integ}: {p_compact.user[:80]!r}",
                )
                p_empty = builder(PromptContext(integration_name=integ, task="", episode=None, presentation_mode="compact"))
                self.assertEqual(p_empty.user, "", msg=integ)


class TestScratchLatestSnapshotAndPrompts(unittest.TestCase):
    def _make_snapshot_output(
        self,
        *,
        sid: str | None,
        sv: int | None,
        top_sv: bool = True,
        calibrated: bool = True,
        uncalibrated_explicit_none: bool = True,
        image_state_version: int | None = None,
    ) -> ToolOutput:
        q = rpy_to_quaternion([-3.085, 0.0, 1.571]).tolist()
        state: dict = {
            "arms": {
                "arm": {
                    "control_pose": {"position": [0.1, 0.2, 0.3], "quaternion": q},
                    "gripper": 1.0,
                },
            },
        }
        if sv is not None:
            state["state_version"] = sv
        extra: dict = {"state": state}
        if top_sv and sv is not None:
            extra["state_version"] = sv
        if image_state_version is not None:
            extra["image_state_version"] = image_state_version
        if sid is not None:
            extra["snapshot_id"] = sid
            cam_entry: dict = {"image_path": f"/tmp/{sid}.png", "image_size": [320, 320]}
            if calibrated:
                cam_entry["intrinsic_K"] = [[300.0, 0.0, 160.0], [0.0, 300.0, 160.0], [0.0, 0.0, 1.0]]
                cam_entry["T_world_from_optical"] = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]
            elif uncalibrated_explicit_none:
                # Matches real snapshot_metadata() output for uncalibrated cameras
                cam_entry["intrinsic_K"] = None
                cam_entry["T_world_from_optical"] = None
            extra["camera_calibration"] = {"agentview": cam_entry}
            extra["image_cameras"] = ["agentview"]
        return ToolOutput(extra=extra)

    def test_mcp_only_never_creates_scratch_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            projector = ModelPayloadProjector(
                PresentationPolicy(mode="compact", calibration_delta="off", short_snapshot_ids=True),
                omit_image_path=True,
                session_dir=tmp,
                write_scratch_snapshot=False,
                tool_metadata=default_embodied_tool_metadata(),
            )
            projector.project("r1", "capture_scene", self._make_snapshot_output(sid="sha_a", sv=1))
            self.assertFalse((Path(tmp) / SCRATCH_LATEST_SNAPSHOT_RELPATH).exists())

    def test_scratch_snapshot_lifecycle_allowlist_monotonicity_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap_file = Path(tmp) / SCRATCH_LATEST_SNAPSHOT_RELPATH
            projector = ModelPayloadProjector(
                PresentationPolicy(mode="compact", calibration_delta="off", short_snapshot_ids=True),
                omit_image_path=False,
                session_dir=tmp,
                write_scratch_snapshot=True,
                tool_metadata=default_embodied_tool_metadata(),
            )

            # 1. capture_scene writes short alias + state.arms[arm].pose + calibration
            projector.project("r1", "capture_scene", self._make_snapshot_output(sid="sha_1", sv=2, top_sv=True))
            self.assertTrue(snap_file.is_file())
            rec = json.loads(snap_file.read_text())
            self.assertEqual(rec["snapshot_id"], "s1")
            self.assertEqual(rec["state_version"], 2)
            self.assertEqual(rec["tool_name"], "capture_scene")
            self.assertIn("pose", rec["state"]["arms"]["arm"])
            self.assertEqual(rec["camera_calibration"]["agentview"]["image_path"], "/tmp/sha_1.png")

            # 2. view_env_state (even with snapshot_id + camera_calibration) MUST NOT overwrite
            projector.project("r2", "view_env_state", self._make_snapshot_output(sid="sha_step0", sv=0, top_sv=True))
            self.assertEqual(json.loads(snap_file.read_text())["snapshot_id"], "s1")

            # 3. locate MUST NOT overwrite
            projector.project("r3", "locate", ToolOutput(extra={"snapshot_id": "sha_1", "points": []}))
            self.assertEqual(json.loads(snap_file.read_text())["snapshot_id"], "s1")

            # 4. Equal state_version uncalibrated snapshot (both explicit None and omitted keys) MUST NOT clobber
            projector.project(
                "r4", "move",
                self._make_snapshot_output(sid="sha_uncal_none", sv=2, top_sv=False, calibrated=False, uncalibrated_explicit_none=True),
            )
            self.assertEqual(json.loads(snap_file.read_text())["snapshot_id"], "s1")
            projector.project(
                "r4b", "capture_scene",
                self._make_snapshot_output(sid="sha_uncal_omit", sv=2, top_sv=True, calibrated=False, uncalibrated_explicit_none=False),
            )
            self.assertEqual(json.loads(snap_file.read_text())["snapshot_id"], "s1")

            # 4c. Versionless snapshot (sv=None) MUST NOT overwrite once state_version >= 0 is tracked
            projector.project(
                "r4c", "capture_scene",
                self._make_snapshot_output(sid="sha_noversion", sv=None, top_sv=False, calibrated=True),
            )
            self.assertEqual(json.loads(snap_file.read_text())["snapshot_id"], "s1")

            # 5. move has no top-level state_version (only state.state_version) -> extracted cleanly!
            out5 = projector.project("r5", "move", self._make_snapshot_output(sid="sha_2", sv=5, top_sv=False))
            rec5 = json.loads(snap_file.read_text())
            self.assertEqual(rec5["snapshot_id"], out5.payload["snapshot_id"])
            self.assertEqual(rec5["state_version"], 5)
            self.assertEqual(rec5["tool_name"], "move")

            # 6. Out-of-order older background poll (sv=3 < 5) MUST NOT regress
            projector.project("r6", "move", self._make_snapshot_output(sid="sha_old", sv=3, top_sv=False))
            self.assertEqual(json.loads(snap_file.read_text())["state_version"], 5)

            # 7. Snapshot-less motion advancing state_version (sv=7 > 5) MUST invalidate stale snapshot_id/cal
            projector.project("r7", "grasp", self._make_snapshot_output(sid=None, sv=7, top_sv=False))
            rec7 = json.loads(snap_file.read_text())
            self.assertIsNone(rec7["snapshot_id"])
            self.assertEqual(rec7["state_version"], 7)
            self.assertEqual(rec7["camera_calibration"], {})
            self.assertEqual(rec7["tool_name"], "grasp")

            # 8. Subsequent capture_scene at sv=7 restores calibrated snapshot
            out8 = projector.project("r8", "capture_scene", self._make_snapshot_output(sid="sha_7", sv=7, top_sv=True))
            rec8 = json.loads(snap_file.read_text())
            self.assertEqual(rec8["snapshot_id"], out8.payload["snapshot_id"])
            self.assertEqual(rec8["state_version"], 7)
            self.assertIn("intrinsic_K", rec8["camera_calibration"]["agentview"])

            # 9. Motion tool with mismatched image_state_version retains image_state_version
            out9 = projector.project(
                "r9", "move",
                self._make_snapshot_output(sid="sha_9", sv=9, top_sv=False, image_state_version=8),
            )
            rec9 = json.loads(snap_file.read_text())
            self.assertEqual(rec9["snapshot_id"], out9.payload["snapshot_id"])
            self.assertEqual(rec9["state_version"], 9)
            self.assertEqual(rec9["image_state_version"], 8)

    def test_scratch_write_oserror_does_not_crash_projection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Agent sabotages scratch/latest_snapshot.json by creating a directory there
            bad_path = Path(tmp) / SCRATCH_LATEST_SNAPSHOT_RELPATH
            bad_path.mkdir(parents=True, exist_ok=True)
            projector = ModelPayloadProjector(
                PresentationPolicy(mode="compact", calibration_delta="off", short_snapshot_ids=True),
                omit_image_path=False,
                session_dir=tmp,
                write_scratch_snapshot=True,
                tool_metadata=default_embodied_tool_metadata(),
            )
            out = projector.project("r1", "move", self._make_snapshot_output(sid="sha_1", sv=1, top_sv=False))
            self.assertEqual(out.payload["snapshot_id"], "s1")

    def test_raw_mode_writes_uncompacted_snapshot_without_pose(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            projector = ModelPayloadProjector(
                PresentationPolicy(mode="raw", calibration_delta="off", short_snapshot_ids=False),
                omit_image_path=False,
                session_dir=tmp,
                write_scratch_snapshot=True,
                tool_metadata=default_embodied_tool_metadata(),
            )
            raw_out = self._make_snapshot_output(sid="full_sha_xyz", sv=4, top_sv=True)
            out = projector.project("r1", "capture_scene", raw_out)
            self.assertNotIn("pose", out.payload["state"]["arms"]["arm"])
            rec = json.loads((Path(tmp) / SCRATCH_LATEST_SNAPSHOT_RELPATH).read_text())
            self.assertEqual(rec["snapshot_id"], "full_sha_xyz")
            self.assertNotIn("pose", rec["state"]["arms"]["arm"])

    def test_prompt_gating_for_scratch_snapshot_shell_raw_and_devices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Legacy v1 (scratch_snapshot_enabled=False) -> storage_access present, NO latest_snapshot.json
            p_legacy = assemble_prompt(
                Prompt(user="u", system="s"),
                PromptContext(
                    integration_name="robouse",
                    task="u",
                    session_dir=Path(tmp),
                    codex_shell_tools=True,
                    scratch_snapshot_enabled=False,
                ),
            )
            self.assertIn("Observation images in", p_legacy.system or "")
            self.assertNotIn("latest_snapshot.json", p_legacy.system or "")

            # 2. v2 compact shell -> all 3 ergonomic bullets present
            p_shell = assemble_prompt(
                Prompt(user="u", system="s"),
                PromptContext(
                    integration_name="robouse",
                    task="u",
                    session_dir=Path(tmp),
                    allow_storage_access=True,
                    presentation_mode="compact",
                    scratch_snapshot_enabled=True,
                    can_execute_shell=True,
                ),
            )
            self.assertIn("latest_snapshot.json", p_shell.system or "")
            self.assertIn("side-by-side image", p_shell.system or "")
            self.assertIn("state.arms[arm].pose", p_shell.system or "")

            # 3. Claude image_view-only (can_execute_shell=False) -> no shell/Python bullet
            p_img_only = assemble_prompt(
                Prompt(user="u", system="s"),
                PromptContext(
                    integration_name="robouse",
                    task="u",
                    session_dir=Path(tmp),
                    allow_storage_access=True,
                    presentation_mode="compact",
                    scratch_snapshot_enabled=True,
                    can_execute_shell=False,
                ),
            )
            self.assertIn("latest_snapshot.json", p_img_only.system or "")
            self.assertNotIn("side-by-side image", p_img_only.system or "")

            # 4. raw mode -> no state.arms[arm].pose bullet
            p_raw = assemble_prompt(
                Prompt(user="u", system="s"),
                PromptContext(
                    integration_name="robouse",
                    task="u",
                    session_dir=Path(tmp),
                    allow_storage_access=True,
                    presentation_mode="raw",
                    scratch_snapshot_enabled=True,
                    can_execute_shell=True,
                ),
            )
            self.assertIn("latest_snapshot.json", p_raw.system or "")
            self.assertNotIn("state.arms[arm].pose", p_raw.system or "")

            # 5. devices-1 episode -> no state.arms[arm].pose bullet
            p_dev = assemble_prompt(
                Prompt(user="u", system="s"),
                PromptContext(
                    integration_name="robodojo",
                    task="u",
                    episode=SimpleNamespace(state=SimpleNamespace(kind="devices")),
                    session_dir=Path(tmp),
                    allow_storage_access=True,
                    presentation_mode="compact",
                    scratch_snapshot_enabled=True,
                    can_execute_shell=True,
                ),
            )
            self.assertNotIn("state.arms[arm].pose", p_dev.system or "")

            # 6. mcp_only (allow_storage_access=False) -> neither storage_access nor latest_snapshot.json leaks
            p_mcp = assemble_prompt(
                Prompt(user="u", system="s"),
                PromptContext(
                    integration_name="robouse",
                    task="u",
                    session_dir=Path(tmp),
                    allow_storage_access=False,
                    presentation_mode="compact",
                    scratch_snapshot_enabled=True,  # defensive check: still blocked when storage access is off
                    can_execute_shell=False,
                ),
            )
            self.assertNotIn("Observation images in", p_mcp.system or "")
            self.assertNotIn("latest_snapshot.json", p_mcp.system or "")

    def test_protocol_yamls_use_32_while_schema_default_stays_24(self) -> None:
        import yaml

        self.assertEqual(MoveToolConfig().max_steps_per_call, 24)
        for name in ("direct_rgb_compact_v2.yaml", "direct_rgb_compact_v2_shell.yaml"):
            data = yaml.safe_load((REPO_ROOT / "configs/protocols" / name).read_text())
            self.assertEqual(data["mcp_tools"]["move"]["max_steps_per_call"], 32, msg=name)


if __name__ == "__main__":
    unittest.main()
