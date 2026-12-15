"""Trajectory timing regression with fake hardware and sampled derivative bounds."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from tests.pi_rua.envs.test_i2rt_command_bridge import BridgeClient, bridge_for, controller_module
from tests.pi_rua.envs.test_i2rt_integration import rig as rig
from tests.pi_rua.envs.test_i2rt_manipulation import manipulation_rig

from pi_rua.core.contracts import JointCommand, RequestRejected
from pi_rua.envs.adapters.i2rt.control import joint_chunks, joint_sequence, motion_profile


@pytest.mark.parametrize("distance", [0, 0.001, 0.02, 0.1, 0.35, 0.8, 1.5, 3.0])
def test_faster_profile_keeps_bounds_endpoints_and_inactive_arm(distance):
    start = {n: [0.0] * 6 + [0.4] for n in ("left", "right")}
    target = copy.deepcopy(start)
    target["left"][5] = distance
    chunks = joint_chunks(start, target, **motion_profile("manipulation"))
    old = joint_chunks(start, target)
    assert sum(len(r) / hz for r, hz in chunks) <= sum(len(r) / hz for r, hz in old)
    assert len(chunks) == len(old)  # preserve rest-to-rest waypoints
    previous = np.array(start["left"] + start["right"])
    for rows, hz in chunks:
        q = np.array(rows)
        assert len(q) <= 1000 and hz == 50
        np.testing.assert_allclose(q[0], previous)
        np.testing.assert_allclose(q[:, 7:], np.broadcast_to(start["right"], q[:, 7:].shape))
        assert np.all(q[:, 6] == 0.4)
        assert np.all(np.diff(q[:, 5]) >= -1e-12)
        # Include held endpoints so initial/final derivatives are covered as well.
        padded = np.concatenate([np.repeat(q[:1], 3, axis=0), q, np.repeat(q[-1:], 3, axis=0)])
        for order, cap in enumerate((0.5, 1.0, 5.0), 1):
            assert np.abs(np.diff(padded, n=order, axis=0) * hz**order).max() <= cap + 1e-7
        previous = q[-1]
    np.testing.assert_allclose(previous, target["left"] + target["right"])


def test_gripper_caps_and_commissioning_are_unchanged():
    assert motion_profile("commissioning") == dict(velocity=0.1, acceleration=0.2, jerk=1.0)
    start = {n: [0.0] * 7 for n in ("left", "right")}
    target = copy.deepcopy(start)
    target["left"][6] = 1
    assert joint_sequence(start, target) == joint_sequence(start, target, **motion_profile("manipulation"))
    for value in (0, -1, float("nan"), float("inf")):
        with pytest.raises(RequestRejected):
            joint_sequence(start, target, velocity=value)


def test_native_protection_cannot_be_exceeded():
    arm = SimpleNamespace(limits=SimpleNamespace(velocity=[1] * 7, acceleration=[2] * 7, jerk=[10] * 7))
    check = controller_module().check_motion_profile
    check({"left": arm, "right": arm}, "manipulation")
    arm.limits.velocity[5] = 0.2
    with pytest.raises(ValueError, match="velocity"):
        check({"left": arm}, "manipulation")


def test_bridge_validation_execution_and_live_preview_use_same_caps(rig, tmp_path):
    backend, fake = manipulation_rig(rig)
    bridge, robot = bridge_for(fake, tmp_path)
    backend.controller = BridgeClient(bridge)
    target = copy.deepcopy(fake.positions)
    target["left"][5] += 0.35
    command = JointCommand(arms={"left": dict(joints=target["left"][:6], gripper=target["left"][6])})
    preview = backend.preview_commands([command])
    validation = bridge.call("validate", dict(targets=target, control_contract_sha256=fake.contract.sha256))
    assert validation["trajectory_limits"] == dict(velocity=0.5, acceleration=1.0, jerk=5.0, dt=0.02)
    assert backend.description.metadata["max_velocity_rad_s"] == [0.5] * 6
    assert backend.description.metadata["max_acceleration_rad_s2"] == 1
    assert backend.description.metadata["max_jerk_rad_s3"] == 5
    # Native sequence includes the first row in execution timing (one control tick).
    assert preview["duration_s"] + 0.02 == pytest.approx(validation["trajectory_duration_s"])
    assert preview["controller_trajectory"] == validation
    backend.step_joints(command)
    executed_duration = sum(len(a["positions"]) / a["rate_hz"] for a in robot.calls)
    assert executed_duration == pytest.approx(validation["trajectory_duration_s"])
    backend.close()


def test_live_preview_rejects_legacy_bridge_caps_with_new_contract(rig):
    from pi_rua.core.contracts import RequestRejected

    backend, fake = manipulation_rig(rig)
    raw = fake.state
    fake.state = lambda: dict(raw(), trajectory_limits=dict(velocity=0.1, acceleration=0.2, jerk=1.0, dt=0.02))
    with pytest.raises(RequestRejected, match="trajectory limits"):
        backend.read_state()
    backend.close()
