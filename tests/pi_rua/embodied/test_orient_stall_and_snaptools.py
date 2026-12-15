"""Tests for Fix r4: singularity-free move targets, stall thresholds/stop_evidence, snap_tools, and 8-skill alignment."""

from __future__ import annotations

import importlib.resources
import json
import math
import subprocess
import sys
import tempfile
import threading
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from PIL import Image
from pydantic import ValidationError

from pi_rua.core.contracts import (
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    EnvironmentDescription,
    EnvironmentState,
    Pose,
    RequestRejected,
    StepReceipt,
)
from pi_rua.core.resolver import resolve_harness
from pi_rua.core.spec import PresentationPolicy
from pi_rua.embodied.manipulation.contracts import MOTION_PROFILES, MoveRequest, MoveTarget, RelativeRotation
from pi_rua.embodied.manipulation.motion import MotionExecutor
from pi_rua.embodied.manipulation.pose import (
    quaternion_distance,
    relative_rotation,
    rpy_to_quaternion,
)
from pi_rua.embodied.manipulation.provider import GripperTools, tool_specs
from pi_rua.embodied.manipulation.tracker import PoseTracker
from pi_rua.embodied.perception.triangulation import pinhole_calibration
from pi_rua.embodied.presentation import feedback_for_model
from pi_rua.embodied.registry import default_embodied_tool_metadata
from pi_rua.envs.adapters.prepared_episode import Episode
from pi_rua.interfaces.assembly import _materialize_scratch_snap_tools
from pi_rua.runtime.audit import _write_effective_audit_artifacts
from pi_rua.runtime.context.projection import ModelPayloadProjector
from pi_rua.runtime.context.prompt import Prompt, PromptContext, assemble_prompt
from pi_rua.runtime.tools.toolkit import ToolOutput

REPO_ROOT = Path(__file__).resolve().parents[3]


class _FakeMoveBackend:
    """Minimal controllable backend for MotionExecutor.move tests."""

    def __init__(
        self,
        arms: dict[str, Pose],
        *,
        rotation_reference: dict[str, str] | None = None,
        metadata_by_arm: dict[str, dict] | None = None,
        step_fn=None,
        opening_models: dict | None = None,
    ) -> None:
        rotation_reference = rotation_reference or {}
        metadata_by_arm = metadata_by_arm or {}
        self.description = EnvironmentDescription(
            control_frequency_hz=20.0,
            max_episode_steps=100,
            arms=[
                ArmDescription(
                    name=name,
                    control_frame="world",
                    grasp_site_description="fingertip center",
                    rotation_radius_m=0.15,
                    control=(
                        ArmControlCapabilities(
                            commands=("pose",),
                            rotation="fixed" if rotation_reference.get(name) == "target" else "full",
                            rotation_reference=rotation_reference.get(name, "measured"),
                        )
                        if name in rotation_reference
                        else None
                    ),
                )
                for name in arms
            ],
            cameras=[],
            metadata={"gripper_opening_models": opening_models or {}},
        )
        self.state = EnvironmentState(
            state_version=0,
            native_steps=0,
            ended=False,
            arms={
                name: ArmState(
                    control_pose=pose,
                    gripper=1.0,
                    gripper_command=1.0,
                    metadata=dict(metadata_by_arm.get(name, {})),
                )
                for name, pose in arms.items()
            },
        )
        self.step_fn = step_fn
        self.commands = []

    def read_state(self) -> EnvironmentState:
        return self.state.model_copy(deep=True)

    def step_pose(self, command) -> StepReceipt:
        self.commands.append(command)
        if self.step_fn is not None:
            next_arms = self.step_fn(len(self.commands), self.state, command)
        else:
            next_arms = {
                name: self.state.arms[name].model_copy(
                    update={"control_pose": cmd.pose, "gripper_command": cmd.gripper}
                )
                for name, cmd in command.arms.items()
            }
        self.state = self.state.model_copy(
            update={
                "state_version": self.state.state_version + 1,
                "native_steps": self.state.native_steps + 1,
                "arms": next_arms,
            }
        )
        return StepReceipt(accepted=True, state=self.state.model_copy(deep=True), diagnostics={})


class Design1MoveTargetTests(unittest.TestCase):
    def test_contract_accepts_valid_forms_and_rejects_invalid_combinations(self) -> None:
        t_pose = MoveTarget(arm="right", pose=(0.1, 0.2, 0.9, 3.14, 0.0, 0.0))
        self.assertIsNotNone(t_pose.pose)
        t_pos = MoveTarget(arm="right", position=(0.1, 0.2, 0.9))
        self.assertIsNone(t_pos.pose)
        t_rot = MoveTarget(arm="right", rotate=RelativeRotation(axis=(0.0, 1.0, 0.0), angle_rad=1.57, frame="world"))
        self.assertEqual(t_rot.rotate.frame, "world")
        t_both = MoveTarget(
            arm="right",
            position=(0.1, 0.2, 0.9),
            rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=-1.2, frame="local"),
        )
        self.assertEqual(t_both.rotate.frame, "local")

        # Mutual exclusivity & empty target
        with self.assertRaises(ValidationError):
            MoveTarget(arm="right", pose=(0, 0, 0, 0, 0, 0), position=(0, 0, 0))
        with self.assertRaises(ValidationError):
            MoveTarget(arm="right", pose=(0, 0, 0, 0, 0, 0), rotate={"axis": [0, 0, 1], "angle_rad": 0.5})
        with self.assertRaises(ValidationError):
            MoveTarget(arm="right")
        # Angle bound [-3.0, 3.0], non-zero axis, and NaN/Inf rejection
        with self.assertRaises(ValidationError):
            RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=3.01)
        with self.assertRaises(ValidationError):
            RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=-3.14)
        with self.assertRaises(ValidationError):
            RelativeRotation(axis=(0.0, 0.0, 0.0), angle_rad=0.5)
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValidationError):
                MoveTarget(arm="right", position=(bad_val, 0.0, 1.0))
            with self.assertRaises(ValidationError):
                RelativeRotation(axis=(bad_val, 0.0, 1.0), angle_rad=0.5)
            with self.assertRaises(ValidationError):
                RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=bad_val)

    def test_provider_schema_flat_and_validation_error_maps_to_concise_request_rejected(self) -> None:
        specs = {s.name: s for s in tool_specs(["right"])}
        move_spec = specs["move"]
        item_schema = move_spec.input_schema["properties"]["targets"]["items"]
        self.assertNotIn("oneOf", item_schema)
        self.assertNotIn("anyOf", item_schema)
        self.assertEqual(item_schema["required"], ["arm"])
        self.assertTrue({"pose", "position", "rotate"} <= set(item_schema["properties"]))
        self.assertIn("<=3 cm", move_spec.description)
        self.assertIn("0.35rad", move_spec.description)
        self.assertIn("<=0.10 rad", move_spec.description)

        ep = SimpleNamespace(
            description=SimpleNamespace(
                environment=SimpleNamespace(
                    arms=[
                        ArmDescription(
                            name="right",
                            control_frame="world",
                            grasp_site_description="fingertip center",
                            rotation_radius_m=0.15,
                        )
                    ],
                    cameras=[],
                    metadata={},
                )
            ),
            invoke=lambda fn, **kw: fn(**kw),
        )
        tools = GripperTools(ep)
        prompt_text = "".join(c.system or "" for c in tools.prompt_contributions)
        self.assertIn("position/rotate", prompt_text)
        with self.assertRaises(RequestRejected) as ctx:
            tools.move(targets=[{"arm": "right", "pose": [0, 0, 0, 0, 0, 0], "position": [0, 0, 0]}])
        self.assertNotIn("pydantic.dev", str(ctx.exception))
        self.assertIn("Invalid move request", str(ctx.exception))

        # End-to-end Episode.invoke catches RequestRejected and returns ToolOutput(no_execution=True)
        real_ep = Episode.__new__(Episode)
        real_ep.lock = threading.Lock()
        real_ep.finished = False
        real_ep.env = SimpleNamespace(uncertain=False)
        real_ep.description = ep.description
        real_tools = GripperTools(real_ep)
        out = real_tools._invoke_tool(
            real_tools.move,
            targets=[{"arm": "right", "pose": [0, 0, 0, 0, 0, 0], "position": [0, 0, 0]}],
        )
        self.assertFalse(out.success)
        self.assertTrue(out.extra.get("no_execution"))
        self.assertIn("Invalid move request", out.error or "")

    def test_position_only_preserves_gimbal_lock_quaternion_and_rotate_applies_so3(self) -> None:
        # Exact pitch = -pi/2 gimbal-lock orientation
        gimbal_q = tuple(rpy_to_quaternion([0.4, -math.pi / 2.0, -0.7]).tolist())
        backend = _FakeMoveBackend({"right": Pose(position=(0.0, 0.0, 1.0), quaternion=gimbal_q)})
        fb = MotionExecutor(backend).move(
            MoveRequest(targets=[MoveTarget(arm="right", position=(0.0, -0.10, 1.0))], max_steps=10)
        )
        self.assertEqual(fb["stop_reason"], "pose_reached")
        self.assertAlmostEqual(
            quaternion_distance(fb["arms"]["right"]["actual_quaternion"], gimbal_q), 0.0, places=9
        )
        self.assertTrue(np.allclose(fb["arms"]["right"]["actual_position"], [0.0, -0.10, 1.0], atol=1e-6))

        # Relative world rotation by +90 deg around Y from vertical down -> exact horizontal
        down_q = tuple(rpy_to_quaternion([math.pi, 0.0, 0.0]).tolist())
        expected_q = relative_rotation(down_q, [0.0, 1.0, 0.0], math.pi / 2.0, "world")
        backend_rot = _FakeMoveBackend({"right": Pose(position=(0.1, 0.2, 1.1), quaternion=down_q)})
        fb_rot = MotionExecutor(backend_rot).move(
            MoveRequest(
                targets=[MoveTarget(arm="right", rotate=RelativeRotation(axis=(0, 1, 0), angle_rad=math.pi / 2.0, frame="world"))],
                max_steps=16,
            )
        )
        self.assertEqual(fb_rot["stop_reason"], "pose_reached")
        self.assertAlmostEqual(quaternion_distance(fb_rot["arms"]["right"]["actual_quaternion"], expected_q), 0.0, places=6)
        self.assertTrue(np.allclose(fb_rot["arms"]["right"]["actual_position"], [0.1, 0.2, 1.1], atol=1e-6))

        # Local-frame rotation AND combined position + rotate in one MotionExecutor.move call
        tilted_q = tuple(rpy_to_quaternion([math.pi, 0.3, 0.5]).tolist())
        expected_local_q = relative_rotation(tilted_q, [0.0, 0.0, 1.0], -1.0, "local")
        backend_combo = _FakeMoveBackend({"right": Pose(position=(0.1, 0.2, 1.1), quaternion=tilted_q)})
        fb_combo = MotionExecutor(backend_combo).move(
            MoveRequest(
                targets=[
                    MoveTarget(
                        arm="right",
                        position=(0.15, 0.22, 1.05),
                        rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=-1.0, frame="local"),
                    )
                ],
                max_steps=16,
            )
        )
        self.assertEqual(fb_combo["stop_reason"], "pose_reached")
        self.assertAlmostEqual(
            quaternion_distance(fb_combo["arms"]["right"]["actual_quaternion"], expected_local_q), 0.0, places=6
        )
        self.assertTrue(np.allclose(fb_combo["arms"]["right"]["actual_position"], [0.15, 0.22, 1.05], atol=1e-6))

    def test_position_only_respects_rotation_reference_target_backends(self) -> None:
        # RoboCasa fixed-rotation backend: control_pose drifted, target_quaternion holds the fixed reference.
        target_q = tuple(rpy_to_quaternion([math.pi, 0.0, 0.0]).tolist())
        drifted_q = tuple(rpy_to_quaternion([math.pi, 0.08, 0.05]).tolist())
        backend = _FakeMoveBackend(
            {"right": Pose(position=(0.0, 0.0, 1.0), quaternion=drifted_q)},
            rotation_reference={"right": "target"},
            metadata_by_arm={"right": {"target_quaternion": list(target_q)}},
        )
        fb = MotionExecutor(backend).move(
            MoveRequest(targets=[MoveTarget(arm="right", position=(0.02, 0.0, 1.0))], max_steps=10)
        )
        self.assertEqual(fb["stop_reason"], "pose_reached")
        self.assertAlmostEqual(quaternion_distance(fb["arms"]["right"]["target_quaternion"], target_q), 0.0, places=9)

        # Explicit target_quaternion=None falls back cleanly to measured control_pose.quaternion
        backend_none = _FakeMoveBackend(
            {"right": Pose(position=(0.0, 0.0, 1.0), quaternion=drifted_q)},
            rotation_reference={"right": "target"},
            metadata_by_arm={"right": {"target_quaternion": None}},
        )
        fb_none = MotionExecutor(backend_none).move(
            MoveRequest(targets=[MoveTarget(arm="right", position=(0.02, 0.0, 1.0))], max_steps=10)
        )
        self.assertEqual(fb_none["stop_reason"], "pose_reached")
        self.assertAlmostEqual(quaternion_distance(fb_none["arms"]["right"]["target_quaternion"], drifted_q), 0.0, places=9)

    def test_dual_arm_mixed_position_and_pose_targets(self) -> None:
        q0 = (1.0, 0.0, 0.0, 0.0)
        q1 = tuple(rpy_to_quaternion([0.0, 0.0, 0.5]).tolist())
        backend = _FakeMoveBackend(
            {
                "left": Pose(position=(0.0, 0.2, 1.0), quaternion=q0),
                "right": Pose(position=(0.0, -0.2, 1.0), quaternion=q0),
            }
        )
        fb = MotionExecutor(backend).move(
            MoveRequest(
                targets=[
                    MoveTarget(arm="left", position=(0.04, 0.2, 1.0)),
                    MoveTarget(arm="right", pose=(0.0, -0.24, 1.0, 0.0, 0.0, 0.5)),
                ],
                max_steps=10,
            )
        )
        self.assertEqual(fb["stop_reason"], "pose_reached")
        self.assertAlmostEqual(quaternion_distance(fb["arms"]["left"]["target_quaternion"], q0), 0.0, places=9)
        self.assertAlmostEqual(quaternion_distance(fb["arms"]["left"]["actual_quaternion"], q0), 0.0, places=6)
        self.assertAlmostEqual(quaternion_distance(fb["arms"]["right"]["target_quaternion"], q1), 0.0, places=9)
        self.assertLessEqual(quaternion_distance(fb["arms"]["right"]["actual_quaternion"], q1), 0.1)


class Design2StallAndDiagnosticsTests(unittest.TestCase):
    def test_precision_and_final_settling_do_not_false_stall(self) -> None:
        q = (1.0, 0.0, 0.0, 0.0)
        # Slow precision move with tight ptol=0.004 making 0.6 mm/step progress -> 1.8 mm over 3 steps > 0.4 mm floor
        tracker = PoseTracker(
            initial_pose=[0.0, 0.0, 0.0, *q],
            target_xyz=[0.03, 0.0, 0.0],
            target_quaternion=q,
            gripper=1.0,
            rotation_radius_m=0.15,
            profile=MOTION_PROFILES["precision"].model_copy(update={"position_tolerance_m": 0.004}),
        )
        for step in range(1, 10):
            res = tracker.update([0.0006 * step, 0.0, 0.0, *q])
            self.assertIsNone(res, msg=f"unexpected stall on precision step {step}")

        # Final settling band (<= max(2*0.004, 0.010) = 0.010 m) preserves 0.1*ptol = 0.4 mm on standard
        tracker_settle = PoseTracker(
            initial_pose=[0.0, 0.0, 0.0, *q],
            target_xyz=[0.009, 0.0, 0.0],
            target_quaternion=q,
            gripper=1.0,
            rotation_radius_m=0.15,
            profile=MOTION_PROFILES["standard"].model_copy(update={"position_tolerance_m": 0.004}),
        )
        # 0.2 mm/step -> 0.6 mm / 3 steps (> 0.4 mm settling threshold, < 1.5 mm transit floor)
        for step in range(1, 8):
            res = tracker_settle.update([0.0002 * step, 0.0, 0.0, *q])
            self.assertIsNone(res, msg=f"false stall during final settling step {step}")

    def test_orientation_transit_floor_and_settling_calibration(self) -> None:
        q0 = (1.0, 0.0, 0.0, 0.0)
        q_target_far = tuple(relative_rotation(q0, [0.0, 1.0, 0.0], 1.2, "world").tolist())

        # Unobstructed slow rotation (0.00278 rad/step -> 0.00834 rad over 3 steps) on standard with otol=0.08:
        # floor is min(0.005, 0.35*0.015)=0.005, otol*0.1=0.008 -> 0.00834 > 0.008 -> 0 false stalls!
        tracker_slow = PoseTracker(
            initial_pose=[0.0, 0.0, 0.0, *q0],
            target_xyz=[0.0, 0.0, 0.0],
            target_quaternion=q_target_far,
            gripper=1.0,
            rotation_radius_m=0.15,
            profile=MOTION_PROFILES["standard"].model_copy(update={"orientation_tolerance_rad": 0.08}),
        )
        for step in range(1, 10):
            q_step = relative_rotation(q0, [0.0, 1.0, 0.0], 0.00278 * step, "world")
            res = tracker_slow.update([0.0, 0.0, 0.0, *q_step])
            self.assertIsNone(res, msg=f"false stall on unobstructed slow rotation step {step}")

        # Obstructed rotation with tight otol=0.02 on approach (floor=min(0.005, 0.20*0.015)=0.003 > 0.002):
        # 0.0008 rad/step -> 0.0024 rad over 3 steps (would dodge 0.002, caught by 0.003 floor in 4 steps!)
        tracker_blocked = PoseTracker(
            initial_pose=[0.0, 0.0, 0.0, *q0],
            target_xyz=[0.0, 0.0, 0.0],
            target_quaternion=q_target_far,
            gripper=1.0,
            rotation_radius_m=0.15,
            profile=MOTION_PROFILES["approach"].model_copy(update={"orientation_tolerance_rad": 0.02}),
        )
        stall_res = None
        for step in range(1, 8):
            q_step = relative_rotation(q0, [0.0, 1.0, 0.0], 0.0008 * step, "world")
            stall_res = tracker_blocked.update([0.0, 0.0, 0.0, *q_step])
            if stall_res is not None:
                self.assertEqual(step, 4)
                break
        self.assertIsNotNone(stall_res)
        self.assertEqual(stall_res[0], "stalled")
        self.assertAlmostEqual(stall_res[1]["orientation_improvement_threshold_rad"], 0.003, places=6)
        self.assertFalse(stall_res[1]["orientation_reached"])

        # Direct check of the 0.005 cap on standard (0.35 * 0.015 = 0.00525 -> capped at 0.005) with otol=0.02
        tracker_std_cap = PoseTracker(
            initial_pose=[0.0, 0.0, 0.0, *q0],
            target_xyz=[0.0, 0.0, 0.0],
            target_quaternion=q_target_far,
            gripper=1.0,
            rotation_radius_m=0.15,
            profile=MOTION_PROFILES["standard"].model_copy(update={"orientation_tolerance_rad": 0.02}),
        )
        std_stall = None
        for step in range(1, 8):
            q_step = relative_rotation(q0, [0.0, 1.0, 0.0], 0.001 * step, "world")
            std_stall = tracker_std_cap.update([0.0, 0.0, 0.0, *q_step])
            if std_stall is not None:
                break
        self.assertIsNotNone(std_stall)
        self.assertAlmostEqual(std_stall[1]["orientation_improvement_threshold_rad"], 0.005, places=6)

        # Orientation final settling (error <= max(2*otol, 0.15) = 0.15 rad) preserves 0.1*otol = 0.002 rad
        q_target_near = tuple(relative_rotation(q0, [0.0, 1.0, 0.0], 0.12, "world").tolist())
        tracker_orient_settle = PoseTracker(
            initial_pose=[0.0, 0.0, 0.0, *q0],
            target_xyz=[0.0, 0.0, 0.0],
            target_quaternion=q_target_near,
            gripper=1.0,
            rotation_radius_m=0.15,
            profile=MOTION_PROFILES["standard"].model_copy(update={"orientation_tolerance_rad": 0.02}),
        )
        # 0.0008 rad/step -> 0.0024 rad / 3 steps (> 0.002 settling threshold, < 0.005 transit floor)
        for step in range(1, 8):
            q_step = relative_rotation(q0, [0.0, 1.0, 0.0], 0.0008 * step, "world")
            res = tracker_orient_settle.update([0.0, 0.0, 0.0, *q_step])
            self.assertIsNone(res, msg=f"false stall during orientation final settling step {step}")

    def test_obstructed_tight_ptol_stalls_fast_with_directional_stop_evidence(self) -> None:
        q = (1.0, 0.0, 0.0, 0.0)
        for target_x in (-0.10, -0.015):  # both far (10 cm) and near-wall (1.5 cm)
            def blocked_step(step_idx, state, cmd):
                # Simulates 0.25 mm/step OSC compliance jitter (0.75 mm over 3 steps; used to dodge 0.4 mm threshold!)
                jitter = -0.00025 * step_idx
                return {
                    "right": state.arms["right"].model_copy(
                        update={"control_pose": Pose(position=(jitter, 0.0, 1.0), quaternion=q)}
                    )
                }

            backend = _FakeMoveBackend({"right": Pose(position=(0.0, 0.0, 1.0), quaternion=q)}, step_fn=blocked_step)
            fb = MotionExecutor(backend).move(
                MoveRequest(
                    profile="approach",
                    targets=[MoveTarget(arm="right", position=(target_x, 0.0, 1.0))],
                    max_steps=20,
                    position_tolerance_m=0.004,
                )
            )
            self.assertEqual(fb["stop_reason"], "stalled")
            self.assertEqual(fb["steps_executed"], 4)
            ev = fb["stop_evidence"]
            self.assertFalse(ev["position_reached"])
            self.assertTrue(ev["orientation_reached"])
            self.assertLess(ev["total_translation_m"], 0.002)
            self.assertLess(ev["remaining_delta_xyz"][0], -0.01)

            # Raw keeps failures; compact deduplicates single-arm failures without mutating input
            fb_copy = deepcopy(fb)
            compact = feedback_for_model(fb)
            self.assertEqual(fb, fb_copy)
            self.assertIn("failures", fb["stop_evidence"])
            self.assertNotIn("failures", compact["stop_evidence"])
            self.assertIn("remaining_delta_xyz", compact["stop_evidence"])

    def test_max_steps_stop_evidence_and_dual_arm_failures_and_pose_reached_none(self) -> None:
        q = (1.0, 0.0, 0.0, 0.0)
        # Slow progress hitting max_steps=3 -> emits stop_evidence.arms
        def slow_step(step_idx, state, cmd):
            return {
                "right": state.arms["right"].model_copy(
                    update={"control_pose": Pose(position=(0.01 * step_idx, 0.0, 1.0), quaternion=q)}
                )
            }

        backend = _FakeMoveBackend({"right": Pose(position=(0.0, 0.0, 1.0), quaternion=q)}, step_fn=slow_step)
        fb = MotionExecutor(backend).move(
            MoveRequest(targets=[MoveTarget(arm="right", position=(0.20, 0.0, 1.0))], max_steps=3)
        )
        self.assertEqual(fb["stop_reason"], "max_steps")
        self.assertIsNotNone(fb["stop_evidence"])
        arm_ev = fb["stop_evidence"]["arms"]["right"]
        self.assertFalse(arm_ev["position_reached"])
        self.assertAlmostEqual(arm_ev["total_translation_m"], 0.03, places=5)
        self.assertAlmostEqual(arm_ev["remaining_delta_xyz"][0], 0.17, places=5)

        # Dual-arm max_steps where left reaches target and right remains unreached -> only unreached arm in stop_evidence["arms"]
        def dual_partial_step(step_idx, state, cmd):
            return {
                "left": state.arms["left"].model_copy(
                    update={"control_pose": cmd.arms["left"].pose}
                ),
                "right": state.arms["right"].model_copy(
                    update={"control_pose": Pose(position=(0.01 * step_idx, -0.2, 1.0), quaternion=q)}
                ),
            }

        backend_dual = _FakeMoveBackend(
            {
                "left": Pose(position=(0.0, 0.2, 1.0), quaternion=q),
                "right": Pose(position=(0.0, -0.2, 1.0), quaternion=q),
            },
            step_fn=dual_partial_step,
        )
        fb_dual_max = MotionExecutor(backend_dual).move(
            MoveRequest(
                targets=[
                    MoveTarget(arm="left", position=(0.02, 0.2, 1.0)),
                    MoveTarget(arm="right", position=(0.20, -0.2, 1.0)),
                ],
                max_steps=3,
            )
        )
        self.assertEqual(fb_dual_max["stop_reason"], "max_steps")
        self.assertEqual(set(fb_dual_max["stop_evidence"]["arms"].keys()), {"right"})
        self.assertAlmostEqual(fb_dual_max["stop_evidence"]["arms"]["right"]["remaining_delta_xyz"][0], 0.17, places=5)

        # Normal pose_reached -> stop_evidence stays None
        backend_ok = _FakeMoveBackend({"right": Pose(position=(0.0, 0.0, 1.0), quaternion=q)})
        fb_ok = MotionExecutor(backend_ok).move(
            MoveRequest(targets=[MoveTarget(arm="right", position=(0.02, 0.0, 1.0))], max_steps=10)
        )
        self.assertEqual(fb_ok["stop_reason"], "pose_reached")
        self.assertIsNone(fb_ok["stop_evidence"])

        # Dual-arm failures preserved in compact feedback
        dual_fb = {
            "stop_reason": "stalled",
            "stop_evidence": {
                "arm": "left",
                "position_reached": False,
                "failures": {
                    "left": {"stop_reason": "stalled", "position_reached": False},
                    "right": {"stop_reason": "stalled", "position_reached": False},
                },
            },
        }
        compact_dual = feedback_for_model(dual_fb)
        self.assertEqual(set(compact_dual["stop_evidence"]["failures"].keys()), {"left", "right"})

        # max_steps with all arm poses reached (only calibrated gripper pending) -> stop_evidence stays None
        opening_model = {
            "kind": "affine_pad_gap_v1",
            "min_opening_m": 0.0,
            "max_opening_m": 0.08,
            "closed_command": 0.0,
            "command_offset_m": 0.0,
            "command_scale_m": 0.08,
        }
        def grip_lag(step_idx, state, cmd):
            arm_s = state.arms["right"]
            return {
                "right": arm_s.model_copy(
                    update={
                        "control_pose": cmd.arms["right"].pose,
                        "gripper": 0.9 - 0.05 * step_idx,
                        "metadata": {"gripper_opening_m": 0.072 - 0.004 * step_idx},
                    }
                )
            }
        backend_grip = _FakeMoveBackend(
            {"right": Pose(position=(0.0, 0.0, 1.0), quaternion=q)},
            step_fn=grip_lag,
            metadata_by_arm={"right": {"gripper_opening_m": 0.078}},
            opening_models={"right": opening_model},
        )
        fb_grip = MotionExecutor(backend_grip).move(
            MoveRequest(targets=[MoveTarget(arm="right", position=(0.0, 0.0, 1.0), gripper=0.0)], max_steps=2)
        )
        self.assertEqual(fb_grip["stop_reason"], "max_steps")
        self.assertTrue(fb_grip["pose_reached"])
        self.assertIsNone(fb_grip["stop_evidence"])

        # Diverging stop also attaches stop_diagnostics
        tracker_div = PoseTracker(
            initial_pose=[0.0, 0.0, 0.0, *q],
            target_xyz=[0.05, 0.0, 0.0],
            target_quaternion=q,
            gripper=1.0,
            rotation_radius_m=0.15,
            profile=MOTION_PROFILES["standard"],
        )
        self.assertIsNone(tracker_div.update([-0.03, 0.0, 0.0, *q]))
        div = tracker_div.update([-0.06, 0.0, 0.0, *q])
        self.assertIsNotNone(div)
        self.assertEqual(div[0], "diverging")
        self.assertFalse(div[1]["position_reached"])
        self.assertAlmostEqual(div[1]["total_translation_m"], 0.06, places=5)
        self.assertAlmostEqual(div[1]["remaining_delta_xyz"][0], 0.11, places=5)


class Design3SnapToolsAndIsolationTests(unittest.TestCase):
    def _make_camera_cal(self, origin, yaw_deg=0.0, pitch_down_deg=35.0):
        # Construct an exact orthonormal optical-to-world transform looking downward from origin
        k = np.array([[280.0, 0.0, 160.0], [0.0, 280.0, 160.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Optical z forward, x right, y down
        th = math.radians(pitch_down_deg)
        yw = math.radians(yaw_deg)
        z_axis = np.array([math.cos(th) * math.cos(yw), math.cos(th) * math.sin(yw), -math.sin(th)])
        z_axis /= np.linalg.norm(z_axis)
        world_up = np.array([0.0, 0.0, 1.0])
        x_axis = np.cross(z_axis, world_up)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        t = np.eye(4, dtype=np.float64)
        t[:3, 0] = x_axis
        t[:3, 1] = y_axis
        t[:3, 2] = z_axis
        t[:3, 3] = np.asarray(origin, dtype=np.float64)
        return k, t

    def _run_snap(self, script: Path, args: list[str], *, cwd: Path | None = None) -> tuple[int, dict]:
        proc = subprocess.run(
            [sys.executable, str(script), *args],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertTrue(proc.stdout.strip(), msg=f"stderr={proc.stderr}")
        return proc.returncode, json.loads(proc.stdout)

    def test_snap_tools_resource_and_cli_compact_float64_and_edge_cases(self) -> None:
        raw_bytes = (
            importlib.resources.files("pi_rua.resources")
            .joinpath("scratch", "snap_tools.py")
            .read_bytes()
        )
        self.assertIn(b"DEFAULT_SNAPSHOT", raw_bytes)

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "session"
            session_dir.mkdir()
            script = _materialize_scratch_snap_tools(session_dir)
            self.assertTrue(script.is_file())

            img_dir = session_dir / "images"
            img_dir.mkdir()
            img1 = img_dir / "agentview.png"
            img2 = img_dir / "wrist.png"
            img_hd = img_dir / "wide_hd.png"
            Image.new("RGB", (320, 320), (80, 100, 120)).save(img1)
            Image.new("RGB", (320, 320), (120, 80, 100)).save(img2)
            Image.new("RGB", (1280, 720), (60, 60, 60)).save(img_hd)

            k, t = self._make_camera_cal([-0.6, -0.3, 1.4], yaw_deg=25.0, pitch_down_deg=35.0)
            target_world = np.array([-0.15, -0.10, 0.92], dtype=np.float64)

            # (a) Exact float64 parity vs triangulation.pinhole_calibration
            snap_f64 = session_dir / "scratch" / "latest_snapshot.json"
            snap_f64.write_text(json.dumps({
                "snapshot_id": "s1",
                "state_version": 2,
                "tool_name": "capture_scene",
                "state": {"arms": {"right": {"pose": [0.1, -0.2, 1.0, 3.14, 0.0, 0.0], "gripper": 1.0}}, "native_steps": 2, "ended": False},
                "image_cameras": ["agentview", "wrist"],
                "camera_calibration": {
                    "agentview": {
                        "image_size_wh": [320, 320],
                        "image_path": str(img1),
                        "intrinsic_K": k.tolist(),
                        "T_world_from_optical": t.tolist(),
                    },
                    "wrist": {
                        "image_size_wh": [320, 320],
                        "image_path": str(img2),
                        "calibration": {"status": "uncalibrated"},
                    },
                },
            }))

            # Run from a completely different working directory (tests sibling latest_snapshot.json lookup!)
            with tempfile.TemporaryDirectory() as other_tmp:
                other_cwd = Path(other_tmp)
                code, info_out = self._run_snap(script, ["info"], cwd=other_cwd)
                self.assertEqual(code, 0)
                self.assertEqual(info_out["snapshot_id"], "s1")
                self.assertTrue(info_out["cameras"]["agentview"]["calibrated"])
                self.assertFalse(info_out["cameras"]["wrist"]["calibrated"])

                # Verify sheet with negative multi-value --xyz before --out, mixed calibrated+uncalibrated, and behind-camera point
                behind_pt = t[:3, 3] - 0.5 * t[:3, 2]
                out_png = session_dir / "scratch" / "out_sheet.png"
                code, sheet_out = self._run_snap(
                    script,
                    [
                        "sheet",
                        "--xyz",
                        f"target:{target_world[0]},{target_world[1]},{target_world[2]}",
                        f"{behind_pt[0]},{behind_pt[1]},{behind_pt[2]}",
                        "--out",
                        str(out_png),
                    ],
                    cwd=other_cwd,
                )
                self.assertEqual(code, 0, msg=sheet_out)
                self.assertTrue(out_png.is_file())
                self.assertFalse(sheet_out["projections"]["wrist"]["calibrated"])
                p_target = sheet_out["projections"]["agentview"]["points"]["target"]
                self.assertTrue(p_target["in_front"])
                p_behind = sheet_out["projections"]["agentview"]["points"]["p2"]
                self.assertFalse(p_behind["in_front"])
                self.assertIsNone(p_behind["xy"])

                # Exact float64 sheet --xyz projection AND ray round-trip parity with triangulation.pinhole_calibration
                fake_frame = SimpleNamespace(intrinsic_K=k, T_world_from_optical=t, calibration=None)
                k_ref, t_ref = pinhole_calibration(fake_frame)
                opt_ref = t_ref[:3, :3].T @ (target_world - t_ref[:3, 3])
                proj_ref = k_ref @ opt_ref
                x_ref, y_ref = float(proj_ref[0] / proj_ref[2]), float(proj_ref[1] / proj_ref[2])
                self.assertEqual(p_target["xy"], [round(x_ref, 2), round(y_ref, 2)])
                self.assertTrue(p_target["in_bounds"])
                self.assertTrue(p_target["in_crop"])

                code, ray_out = self._run_snap(
                    script, ["ray", f"agentview:{x_ref:.10f},{y_ref:.10f}", "--z", f"{target_world[2]}"], cwd=other_cwd
                )
                self.assertEqual(code, 0, msg=ray_out)
                self.assertTrue(ray_out["in_front"])
                self.assertTrue(np.allclose(ray_out["point_xyz"], target_world, atol=1e-4))

                # Negative --z, scientific notation --z -1e-2, and --flag=value ergonomics + duplicate --xyz labels
                code, ray_neg = self._run_snap(script, ["ray", "agentview:160,160", "--z=-1e-2"], cwd=other_cwd)
                self.assertEqual(code, 0, msg=ray_neg)
                self.assertEqual(ray_neg["plane_z"], -0.01)

                dup_png = session_dir / "scratch" / "dup_sheet.png"
                code, dup_out = self._run_snap(
                    script,
                    [
                        "sheet",
                        "--crops=agentview:0,0,320,320",
                        f"--xyz=dup:{target_world[0]},{target_world[1]},{target_world[2]}",
                        f"dup:{target_world[0] + 0.05},{target_world[1]},{target_world[2]}",
                        f"--out={dup_png}",
                        "--grid=40",
                        "--scale=1",
                    ],
                    cwd=other_cwd,
                )
                self.assertEqual(code, 0, msg=dup_out)
                self.assertTrue(dup_png.is_file())
                self.assertEqual(set(dup_out["projections"]["agentview"]["points"].keys()), {"dup", "dup#2"})

                # Behind-camera plane z=2.5 (above camera looking down) -> in_front=False, point_xyz=None
                code, ray_behind = self._run_snap(script, ["ray", "agentview:160,160", "--z", "2.5"], cwd=other_cwd)
                self.assertEqual(code, 0, msg=ray_behind)
                self.assertFalse(ray_behind["in_front"])
                self.assertIsNone(ray_behind["point_xyz"])

                # Error guards: out-of-bounds ray pixel, near-horizontal parallel ray, inf crop bound,
                # corrupt PNG, unwritable --out, image_cameras mismatch fallback, and bad calibration in ray
                code, oob_ray = self._run_snap(script, ["ray", "agentview:500,500", "--z", "0.9"], cwd=other_cwd)
                self.assertEqual(code, 1)
                self.assertFalse(oob_ray["ok"])

                code, inf_crop = self._run_snap(script, ["sheet", "--crops", "agentview:0,0,inf,100"], cwd=other_cwd)
                self.assertEqual(code, 1)
                self.assertFalse(inf_crop["ok"])

                code, bad_out = self._run_snap(script, ["sheet", "--out", str(session_dir / "scratch")], cwd=other_cwd)
                self.assertEqual(code, 1)
                self.assertFalse(bad_out["ok"])

            # Parallel horizontal ray (optical +Z lies in world XY plane, dir_world[2] == 0)
            t_horiz = np.eye(4, dtype=np.float64)
            t_horiz[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
            t_horiz[:3, 3] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            bad_png = session_dir / "corrupt.png"
            bad_png.write_bytes(b"not-a-valid-png")
            snap_edge = session_dir / "scratch" / "edge_snap.json"
            snap_edge.write_text(json.dumps({
                "snapshot_id": "s_edge",
                "state_version": 8,
                "image_cameras": ["ghost_cam"],
                "camera_calibration": {
                    "horiz": {
                        "image_size_wh": [320, 320],
                        "image_path": str(img1),
                        "intrinsic_K": k.tolist(),
                        "T_world_from_optical": t_horiz.tolist(),
                    },
                    "bad_status": {
                        "image_size_wh": [320, 320],
                        "image_path": str(img1),
                        "intrinsic_K": k.tolist(),
                        "T_world_from_optical": t.tolist(),
                        "calibration": {"status": "unavailable"},
                    },
                    "non_ortho": {
                        "image_size_wh": [320, 320],
                        "image_path": str(img1),
                        "intrinsic_K": k.tolist(),
                        "T_world_from_optical": [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]],
                    },
                    "null_entry": {
                        "image_size_wh": [320, 320],
                        "image_path": str(img1),
                        "intrinsic_K": [[None, 0, 160], [0, 280, 160], [0, 0, 1]],
                        "T_world_from_optical": t.tolist(),
                    },
                    "corrupt_img": {
                        "image_size_wh": [320, 320],
                        "image_path": str(bad_png),
                    },
                },
            }))
            code, par_ray = self._run_snap(script, ["ray", "horiz:160,160", "--z", "0.9", f"--snapshot={snap_edge}"])
            self.assertEqual(code, 1)
            self.assertFalse(par_ray["ok"])
            for bad_cam in ("bad_status", "non_ortho", "null_entry"):
                code, bad_cal_ray = self._run_snap(
                    script, ["ray", f"{bad_cam}:160,160", "--z", "0.9", f"--snapshot={snap_edge}"]
                )
                self.assertEqual(code, 1, msg=bad_cam)
                self.assertFalse(bad_cal_ray["ok"], msg=bad_cam)
            code, corrupt_res = self._run_snap(
                script, ["sheet", "--crops", "corrupt_img:0,0,100,100", f"--snapshot={snap_edge}"]
            )
            self.assertEqual(code, 1)
            self.assertFalse(corrupt_res["ok"])
            # Mismatched image_cameras falls back cleanly to available raw_cals (without empty-max crash)
            snap_fallback = session_dir / "scratch" / "fallback_snap.json"
            snap_fallback.write_text(json.dumps({
                "snapshot_id": "s_fb",
                "state_version": 9,
                "image_cameras": ["ghost_cam"],
                "camera_calibration": {
                    "agentview": {"image_size_wh": [320, 320], "image_path": str(img1)},
                },
            }))
            code, fb_sheet = self._run_snap(script, ["sheet", f"--snapshot={snap_fallback}"])
            self.assertEqual(code, 0, msg=fb_sheet)
            self.assertEqual(fb_sheet["panels"][0]["camera"], "agentview")

            # (b) End-to-end real ModelPayloadProjector(mode="compact") quantized 4-decimal latest_snapshot.json!
            projector = ModelPayloadProjector(
                PresentationPolicy(mode="compact", calibration_delta="off", short_snapshot_ids=True),
                omit_image_path=False,
                session_dir=session_dir,
                write_scratch_snapshot=True,
                tool_metadata=default_embodied_tool_metadata(),
            )
            raw_tool_out = ToolOutput(
                extra={
                    "snapshot_id": "a" * 64,
                    "state_version": 5,
                    "state": {
                        "state_version": 5,
                        "native_steps": 5,
                        "ended": False,
                        "arms": {"right": {"control_pose": {"position": [0.0, 0.0, 1.0], "quaternion": [1.0, 0.0, 0.0, 0.0]}, "gripper": 1.0}},
                    },
                    "image_cameras": ["agentview"],
                    "camera_calibration": {
                        "agentview": {
                            "image_size_wh": [320, 320],
                            "image_path": str(img1),
                            "intrinsic_K": k.tolist(),
                            "T_world_from_optical": t.tolist(),
                        }
                    },
                }
            )
            projector.project("call-1", "capture_scene", raw_tool_out)
            code, compact_sheet = self._run_snap(
                script, ["sheet", "--crops", "agentview:100,100,180,180", "--xyz", "-0.15,-0.10,0.92"]
            )
            self.assertEqual(code, 0, msg=compact_sheet)
            self.assertTrue(compact_sheet["projections"]["agentview"]["calibrated"])
            self.assertGreater(compact_sheet["panels"][0]["scale"], 1.5)  # small crop magnified

            code, compact_ray = self._run_snap(
                script, ["ray", f"agentview:{x_ref:.2f},{y_ref:.2f}", "--z", f"{target_world[2]}"]
            )
            self.assertEqual(code, 0, msg=compact_ray)
            self.assertTrue(np.allclose(compact_ray["point_xyz"], target_world, atol=2e-3))

            # HD uncalibrated camera panel capped to <=480 px
            snap_hd = session_dir / "scratch" / "hd_snap.json"
            snap_hd.write_text(json.dumps({
                "snapshot_id": "s2",
                "state_version": 6,
                "state": {"kind": "devices", "devices": {"arm0": {}}, "ended": False},
                "camera_calibration": {"wide": {"image_size_wh": [1280, 720], "image_path": str(img_hd)}},
            }))
            code, dev_info = self._run_snap(script, ["info", "--snapshot", str(snap_hd)])
            self.assertEqual(code, 0)
            self.assertEqual(dev_info["state"]["kind"], "devices")
            code, hd_sheet = self._run_snap(script, ["sheet", "--snapshot", str(snap_hd)])
            self.assertEqual(code, 0)
            self.assertLessEqual(hd_sheet["output_size_wh"][0], 480)

            # Invalidated snapshot: info succeeds with snapshot_id=None; sheet & ray return clean JSON error
            snap_inv = session_dir / "scratch" / "inv_snap.json"
            snap_inv.write_text(json.dumps({
                "snapshot_id": None,
                "state_version": 7,
                "state": {"arms": {"right": {"control_pose": {"position": [0, 0, 1], "quaternion": [1, 0, 0, 0]}}}},
                "camera_calibration": {},
            }))
            code, inv_info = self._run_snap(script, ["info", "--snapshot", str(snap_inv)])
            self.assertEqual(code, 0)
            self.assertIsNone(inv_info["snapshot_id"])
            code, inv_sheet = self._run_snap(script, ["sheet", "--snapshot", str(snap_inv)])
            self.assertEqual(code, 1)
            self.assertFalse(inv_sheet["ok"])
            code, inv_ray = self._run_snap(script, ["ray", "agentview:10,10", "--z", "0.9", "--snapshot", str(snap_inv)])
            self.assertEqual(code, 1)
            self.assertFalse(inv_ray["ok"])

    def test_prompt_and_strict_startup_audit_gate_snap_tools_to_shell_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "session"
            session_dir.mkdir()
            # Shell enabled -> mentions snap_tools.py, locate, and side-by-side image
            p_shell = assemble_prompt(
                Prompt(user="u", system="s"),
                PromptContext(
                    integration_name="robouse",
                    task="u",
                    session_dir=session_dir,
                    allow_storage_access=True,
                    presentation_mode="compact",
                    scratch_snapshot_enabled=True,
                    can_execute_shell=True,
                ),
            )
            self.assertIn("snap_tools.py", p_shell.system or "")
            self.assertIn("locate(method=\"triangulate\")", p_shell.system or "")
            self.assertIn("side-by-side image", p_shell.system or "")

            # Shell enabled with locate disabled in tool_names -> keeps snap_tools.py, omits locate(method="triangulate")
            p_shell_no_locate = assemble_prompt(
                Prompt(user="u", system="s"),
                PromptContext(
                    integration_name="robouse",
                    task="u",
                    session_dir=session_dir,
                    allow_storage_access=True,
                    presentation_mode="compact",
                    scratch_snapshot_enabled=True,
                    can_execute_shell=True,
                    tool_names=("capture_scene", "move", "execute_shell", "view_image"),
                ),
            )
            self.assertIn("snap_tools.py", p_shell_no_locate.system or "")
            self.assertNotIn("locate(method=\"triangulate\")", p_shell_no_locate.system or "")

            # image_view only & mcp_only -> zero mention of snap_tools.py
            for allow_storage in (True, False):
                p_no_shell = assemble_prompt(
                    Prompt(user="u", system="s"),
                    PromptContext(
                        integration_name="robouse",
                        task="u",
                        session_dir=session_dir,
                        allow_storage_access=allow_storage,
                        presentation_mode="compact",
                        scratch_snapshot_enabled=allow_storage,
                        can_execute_shell=False,
                    ),
                )
                self.assertNotIn("snap_tools.py", p_no_shell.system or "")

            # strict_startup_audit rejects materialized snap_tools.py for BOTH mcp_only and image_view-only
            proto_mcp = yaml.safe_load((REPO_ROOT / "configs/protocols/direct_rgb_compact_v2.yaml").read_text())
            proto_img = deepcopy(proto_mcp)
            proto_img["agent"]["sdk_tools"] = {
                "mode": "allowlist",
                "allow_capabilities": ["image_view"],
                "allow_builtins": [],
            }
            _materialize_scratch_snap_tools(session_dir)
            for proto_cfg, allow_storage in ((proto_mcp, False), (proto_img, True)):
                resolved = resolve_harness(
                    proto_cfg,
                    benchmark={"name": "libero", "cameras": ["agentview", "robot0_eye_in_hand"]},
                    model={"model": "m"},
                )
                bundle = SimpleNamespace(resolved=resolved, harness_sha256="abc")
                final_schemas = [{"name": n} for n in resolved.mcp_tools.enabled_tool_names()]
                with self.assertRaises(RuntimeError) as ctx:
                    _write_effective_audit_artifacts(
                        harness_bundle=bundle,
                        session=SimpleNamespace(episode=None),
                        session_dir=session_dir,
                        final_schemas=final_schemas,
                        assembled_prompt=Prompt(user="u", system="clean"),
                        allow_storage_access=allow_storage,
                    )
                self.assertIn("snap_tools.py", str(ctx.exception))

            # Positive pass: strict_startup_audit succeeds when shell is enabled and snap_tools.py is materialized
            proto_shell = yaml.safe_load((REPO_ROOT / "configs/protocols/direct_rgb_compact_v2_shell.yaml").read_text())
            resolved_shell = resolve_harness(
                proto_shell,
                benchmark={"name": "libero", "cameras": ["agentview", "robot0_eye_in_hand"]},
                model={"model": "m"},
            )
            bundle_shell = SimpleNamespace(resolved=resolved_shell, harness_sha256="abc")
            shell_schemas = [{"name": n} for n in resolved_shell.mcp_tools.enabled_tool_names()]
            _write_effective_audit_artifacts(
                harness_bundle=bundle_shell,
                session=SimpleNamespace(episode=None),
                session_dir=session_dir,
                final_schemas=shell_schemas,
                assembled_prompt=p_shell,
                allow_storage_access=True,
            )

            # Packaging invariants: snap_tools.py declared in pyproject.toml + MANIFEST.in, no scratch/__init__.py
            pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
            manifest_text = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
            self.assertIn("scratch/snap_tools.py", pyproject_text)
            self.assertIn("scratch/snap_tools.py", manifest_text)
            self.assertFalse((REPO_ROOT / "src/pi_rua/resources/scratch/__init__.py").exists())


class Design4SkillsAndProtocolAlignmentTests(unittest.TestCase):
    def test_both_compact_v2_protocols_select_all_8_skills_and_rgb_grounding_is_shell_agnostic(self) -> None:
        expected = [
            "evidence-driven-gripper",
            "rgb-grounding",
            "pose-targeting",
            "grasp-geometry",
            "held-object-geometry",
            "placement-and-engagement",
            "contact-effect",
            "motion-recovery",
        ]
        for fname in ("direct_rgb_compact_v2.yaml", "direct_rgb_compact_v2_shell.yaml"):
            data = yaml.safe_load((REPO_ROOT / "configs/protocols" / fname).read_text())
            self.assertEqual(data["skills"]["select"], expected, msg=fname)
        rgb_skill = (REPO_ROOT / "context/skills/rgb-grounding/SKILL.md").read_text(encoding="utf-8")
        self.assertNotIn("snap_tools", rgb_skill)
        pose_skill = (REPO_ROOT / "context/skills/pose-targeting/SKILL.md").read_text(encoding="utf-8")
        self.assertNotIn("All six numbers are required", pose_skill)
        self.assertIn("rotate", pose_skill)


if __name__ == "__main__":
    unittest.main()
