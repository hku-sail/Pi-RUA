"""Tests for RoboTwin camera roles, arm capabilities, and GripperTools wrist auto-attachment."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from pi_rua.core.contracts import (
    ArmControlCapabilities,
    ArmDescription,
    CameraDescription,
    EnvironmentDescription,
    EpisodeInfo,
)
from pi_rua.embodied.manipulation.provider import GripperTools
from pi_rua.envs.adapters.robotwin.adapter import CAMERAS, RoboTwinAdapter


class _FakeJoint:
    def __init__(self, name: str, limits: tuple[float, float] = (-3.0, 3.0)):
        self._name = name
        self._limits = np.array([[limits[0], limits[1]]], dtype=float)

    def get_type(self) -> str:
        return "revolute"

    def get_name(self) -> str:
        return self._name

    def get_limits(self) -> np.ndarray:
        return self._limits


class _FakeEntity:
    def __init__(self, joints: list[_FakeJoint], qpos: list[float]):
        self._joints = joints
        self._qpos = np.asarray(qpos, dtype=float)

    def get_active_joints(self) -> list[_FakeJoint]:
        return self._joints

    def get_qpos(self) -> np.ndarray:
        return self._qpos


def _make_fake_robotwin_env():
    left_arm_joints = [_FakeJoint(f"left_j{i}") for i in range(1, 7)]
    left_gripper_joint = _FakeJoint("left_gripper", (0.0, 0.045))
    left_entity = _FakeEntity([*left_arm_joints, left_gripper_joint], [0.0] * 6 + [0.045])

    right_arm_joints = [_FakeJoint(f"right_j{i}") for i in range(1, 7)]
    right_gripper_joint = _FakeJoint("right_gripper", (0.0, 0.045))
    right_entity = _FakeEntity([*right_arm_joints, right_gripper_joint], [0.0] * 6 + [0.045])

    robot = SimpleNamespace(
        left_entity=left_entity,
        left_arm_joints=left_arm_joints,
        left_gripper=[(left_gripper_joint, 1.0, 0.0)],
        left_gripper_scale=(0.0, 0.045),
        get_left_tcp_pose=lambda: [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
        get_left_gripper_val=lambda: 1.0,
        right_entity=right_entity,
        right_arm_joints=right_arm_joints,
        right_gripper=[(right_gripper_joint, 1.0, 0.0)],
        right_gripper_scale=(0.0, 0.045),
        get_right_tcp_pose=lambda: [0.1, -0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
        get_right_gripper_val=lambda: 1.0,
    )
    obs = {"observation": {cam: {} for cam in CAMERAS}}
    return SimpleNamespace(
        robot=robot,
        step_lim=100,
        take_action_cnt=0,
        eval_success=False,
        get_obs=lambda: obs,
        close_env=lambda: None,
    )


class RoboTwinCameraAndCapabilityTests(unittest.TestCase):
    def test_robotwin_adapter_exposes_camera_roles_and_arm_capabilities(self) -> None:
        expected_control = ArmControlCapabilities(
            commands=["pose"],
            rotation="full",
            rotation_reference="measured",
        )
        for depth_enabled in (False, True):
            with self.subTest(depth_enabled=depth_enabled):
                adapter = RoboTwinAdapter(
                    _make_fake_robotwin_env(),
                    episode_id="ep_rt",
                    instruction="pick cube",
                    metadata={},
                    depth_enabled=depth_enabled,
                )
                cam_map = {cam.name: cam for cam in adapter.description.cameras}
                self.assertEqual(set(cam_map), {"head_camera", "left_camera", "right_camera"})
                self.assertEqual(cam_map["head_camera"].role, "scene")
                self.assertEqual(cam_map["left_camera"].role, "wrist")
                self.assertEqual(cam_map["right_camera"].role, "wrist")
                for cam in cam_map.values():
                    self.assertEqual(cam.has_depth, depth_enabled)
                    self.assertTrue(cam.has_calibration)

                arm_map = {arm.name: arm for arm in adapter.description.arms}
                self.assertEqual(set(arm_map), {"left", "right"})
                self.assertEqual(arm_map["left"].control, expected_control)
                self.assertEqual(arm_map["right"].control, expected_control)

    def test_gripper_tools_action_cameras_includes_matching_wrist_cameras(self) -> None:
        env_desc = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name="left",
                    control_frame="world",
                    rotation_radius_m=0.15,
                    grasp_site_description="Left TCP",
                    control=ArmControlCapabilities(
                        commands=["pose"],
                        rotation="full",
                        rotation_reference="measured",
                    ),
                ),
                ArmDescription(
                    name="right",
                    control_frame="world",
                    rotation_radius_m=0.15,
                    grasp_site_description="Right TCP",
                    control=ArmControlCapabilities(
                        commands=["pose"],
                        rotation="full",
                        rotation_reference="measured",
                    ),
                ),
            ],
            cameras=[
                CameraDescription(name="head_camera", role="scene", has_depth=False, has_calibration=True),
                CameraDescription(name="left_camera", role="wrist", has_depth=False, has_calibration=True),
                CameraDescription(name="right_camera", role="wrist", has_depth=False, has_calibration=True),
            ],
            control_frequency_hz=30.0,
            max_episode_steps=100,
        )
        episode = SimpleNamespace(
            description=EpisodeInfo(
                episode_id="ep_rt_tools",
                task="pick cube",
                environment=env_desc,
                integration="robotwin",
            )
        )
        tools = GripperTools(episode)

        self.assertEqual(tools._action_cameras(["left"]), ["head_camera", "left_camera"])
        self.assertEqual(tools._action_cameras(["right"]), ["head_camera", "right_camera"])
        self.assertEqual(
            tools._action_cameras(["left", "right"]),
            ["head_camera", "left_camera", "right_camera"],
        )


if __name__ == "__main__":
    unittest.main()
