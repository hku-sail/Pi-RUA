"""Unit tests for RoboTwin adapter gripper normalization and native EE actions."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from pi_rua.core.contracts import ArmCommand, Pose
from pi_rua.envs.adapters.robotwin.adapter import measured_arm, native_ee_action


class _FakeJoint:
    def __init__(self, name: str, jtype: str, limits=None, *, use_attr: bool = False):
        self._name = name
        self._type = jtype
        if use_attr:
            self.limits = limits
        else:
            self._limits = limits

    def get_name(self) -> str:
        return self._name

    def get_type(self) -> str:
        return self._type

    def get_limits(self):
        if hasattr(self, "_limits"):
            return self._limits
        raise AttributeError("limits only exposed as attribute")


class _FakeAttrLimitsJoint:
    """Joint exposing limits via `.limits` attribute without `get_limits()`."""

    def __init__(self, name: str, jtype: str, limits=None):
        self.name = name
        self.type = jtype
        self.limits = limits


class _FakeEntity:
    def __init__(self, active_joints, qpos):
        self._active_joints = list(active_joints)
        self._qpos = np.asarray(qpos, dtype=float)

    def get_active_joints(self):
        return list(self._active_joints)

    def get_qpos(self):
        return self._qpos.copy()


def _make_robot(
    *,
    grip_qpos: float,
    gripper_scale: tuple[float, float] = (-0.01, 0.045),
    multiplier: float = 1.0,
    offset: float = 0.0,
    limits=None,
    use_attr_limits: bool = False,
    gripper_command: float = 0.0,
):
    arm_joint = _FakeJoint("fl_joint1", "revolute", np.array([[-3.0, 3.0]], dtype=np.float32))
    if use_attr_limits:
        grip_joint = _FakeAttrLimitsJoint("fl_joint7", "prismatic", limits)
    else:
        grip_joint = _FakeJoint("fl_joint7", "prismatic", limits)
    entity = _FakeEntity([arm_joint, grip_joint], [0.0, grip_qpos])
    return SimpleNamespace(
        left_entity=entity,
        left_arm_joints=[arm_joint],
        left_gripper=[(grip_joint, multiplier, offset)],
        left_gripper_scale=gripper_scale,
        get_left_tcp_pose=lambda: [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
        get_left_gripper_val=lambda: gripper_command,
    )


@pytest.mark.parametrize("upper_limit", [0.045, 0.04765])
def test_measured_arm_agilex_overdriven_closed_scale(upper_limit: float) -> None:
    limits = np.array([[0.0, upper_limit]], dtype=np.float32)

    # Empty gripper at physical stop qpos=0.0 maps to 0.0 (not 2/11 ~= 0.18182).
    closed_state = measured_arm(_make_robot(grip_qpos=0.0, limits=limits), "left")
    assert closed_state.gripper == pytest.approx(0.0, abs=1e-7)

    # Fully open at configured scale upper bound maps to 1.0.
    open_state = measured_arm(_make_robot(grip_qpos=0.045, limits=limits), "left")
    assert open_state.gripper == pytest.approx(1.0, abs=1e-7)

    # Midpoint maps linearly to 0.5.
    mid_state = measured_arm(_make_robot(grip_qpos=0.0225, limits=limits), "left")
    assert mid_state.gripper == pytest.approx(0.5, abs=1e-7)

    # Gripping an object at qpos=0.015 remains clearly non-empty (1/3).
    held_state = measured_arm(_make_robot(grip_qpos=0.015, limits=limits), "left")
    assert held_state.gripper == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_measured_arm_negative_multiplier_and_reversed_scale() -> None:
    # Case 1: reversed scale (opened < closed) with positive multiplier and over-driven closed.
    # Physical joint in [0.0, 0.045], closed over-driven to 0.055, opened at 0.0.
    limits = np.array([[0.0, 0.045]], dtype=float)
    for qpos, expected in ((0.045, 0.0), (0.0225, 0.5), (0.0, 1.0)):
        robot = _make_robot(
            grip_qpos=qpos,
            gripper_scale=(0.055, 0.0),
            multiplier=1.0,
            offset=0.0,
            limits=limits,
        )
        assert measured_arm(robot, "left").gripper == pytest.approx(expected, abs=1e-7)

    # Case 2: negative multiplier + reversed scale + non-zero offset.
    # q = -2.0 * u + 0.01; physical q in [0.01, 0.10] -> u in [-0.045, 0.0].
    # Scale closed=0.01 (over-driven past u_hi=0.0), opened=-0.045.
    limits_neg = np.array([[0.01, 0.10]], dtype=float)
    for qpos, expected in ((0.01, 0.0), (0.055, 0.5), (0.10, 1.0)):
        robot = _make_robot(
            grip_qpos=qpos,
            gripper_scale=(0.01, -0.045),
            multiplier=-2.0,
            offset=0.01,
            limits=limits_neg,
        )
        assert measured_arm(robot, "left").gripper == pytest.approx(expected, abs=1e-7)

    # Case 3: negative multiplier with normal scale (opened > closed).
    # q = -1.0 * u; physical q in [-0.045, 0.0] -> u in [0.0, 0.045].
    # Scale closed=-0.01 (over-driven), opened=0.045.
    limits_neg_q = np.array([[-0.045, 0.0]], dtype=float)
    for qpos, expected in ((0.0, 0.0), (-0.0225, 0.5), (-0.045, 1.0)):
        robot = _make_robot(
            grip_qpos=qpos,
            gripper_scale=(-0.01, 0.045),
            multiplier=-1.0,
            offset=0.0,
            limits=limits_neg_q,
        )
        assert measured_arm(robot, "left").gripper == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize(
    "limits",
    [
        None,
        np.array([[-np.inf, np.inf]], dtype=float),
        np.array([[-1e6, 1e6]], dtype=float),
        np.array([[np.nan, 0.045]], dtype=float),
        np.array([[0.045, 0.0]], dtype=float),      # inverted physical limits
        np.array([[0.05, 0.10]], dtype=float),      # disjoint from (-0.01, 0.045)
        "malformed",
    ],
)
def test_measured_arm_missing_or_non_constraining_limits_fallback(limits) -> None:
    robot = _make_robot(grip_qpos=0.0, gripper_scale=(-0.01, 0.045), limits=limits)
    state = measured_arm(robot, "left")
    # Without constraining limits, falls back cleanly to raw (closed, opened) = (-0.01, 0.045).
    assert state.gripper == pytest.approx(0.01 / 0.055, abs=1e-7)


def test_measured_arm_one_sided_finite_and_1d_attr_limits() -> None:
    # One-sided finite lower limit [0.0, inf] still clamps over-driven closed=-0.01 to 0.0.
    robot_inf = _make_robot(
        grip_qpos=0.0,
        gripper_scale=(-0.01, 0.045),
        limits=np.array([[0.0, np.inf]], dtype=float),
    )
    assert measured_arm(robot_inf, "left").gripper == pytest.approx(0.0, abs=1e-7)

    # 1D `.limits` attribute fallback (no `get_limits()` method) also clamps cleanly.
    robot_attr = _make_robot(
        grip_qpos=0.0,
        gripper_scale=(-0.01, 0.045),
        limits=[0.0, 0.045],
        use_attr_limits=True,
    )
    assert measured_arm(robot_attr, "left").gripper == pytest.approx(0.0, abs=1e-7)


def test_measured_arm_rejects_non_invertible_scale() -> None:
    with pytest.raises(ValueError, match="invertible"):
        measured_arm(_make_robot(grip_qpos=0.0, multiplier=0.0, limits=[[0.0, 0.045]]), "left")
    with pytest.raises(ValueError, match="invertible"):
        measured_arm(
            _make_robot(grip_qpos=0.0, gripper_scale=(0.02, 0.02), limits=[[0.0, 0.045]]),
            "left",
        )


def test_native_ee_action_unchanged() -> None:
    quat_z90 = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
    commands = {
        "left": ArmCommand(
            pose=Pose(position=[0.1, 0.2, 0.3], quaternion=quat_z90),
            gripper=0.0,
        ),
        "right": ArmCommand(
            pose=Pose(position=[-0.1, 0.2, 0.3], quaternion=[1.0, 0.0, 0.0, 0.0]),
            gripper=1.0,
        ),
    }
    action = native_ee_action(commands)
    assert action.shape == (16,)
    # Left TCP rotated +90 deg about Z: local +X -> world +Y, so EE position = pos - 0.12 * [0, 1, 0].
    np.testing.assert_allclose(action[:3], [0.1, 0.08, 0.3], atol=1e-7)
    np.testing.assert_allclose(action[3:7], quat_z90, atol=1e-7)
    assert action[7] == pytest.approx(0.0, abs=1e-12)
    # Right TCP identity orientation: local +X -> world +X, so EE position = pos - 0.12 * [1, 0, 0].
    np.testing.assert_allclose(action[8:11], [-0.22, 0.2, 0.3], atol=1e-7)
    np.testing.assert_allclose(action[11:15], [1.0, 0.0, 0.0, 0.0], atol=1e-7)
    assert action[15] == pytest.approx(1.0, abs=1e-12)
