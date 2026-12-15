"""Frozen PEAR agreement and truthful arrival; all control is synthetic/offline."""

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy", minversion="1.16", reason="Install the i2rt-perception extra for kinematics tests")

from scipy.spatial.transform import Rotation
from tests.pi_rua.envs.test_i2rt_command_bridge import BridgeClient, bridge_for
from tests.pi_rua.envs.test_i2rt_integration import command
from tests.pi_rua.envs.test_i2rt_integration import rig as rig
from tests.pi_rua.envs.test_i2rt_manipulation import manipulation_rig

from pi_rua.core.contracts import RequestRejected
from pi_rua.embodied.manipulation.contracts import MoveRequest
from pi_rua.embodied.manipulation.motion import MotionExecutor
from pi_rua.envs.adapters.i2rt.backend import I2rtPreviewBackend
from pi_rua.envs.adapters.i2rt.control_contract import ControlContract
from pi_rua.envs.adapters.i2rt.kinematics import IKRejected, pose_fields


def test_contract_file_model_profile_and_peer_pins(rig):
    b, c = manipulation_rig(rig)
    path = rig.config.parent / "control-contract.json"
    contract = ControlContract.load(path, c.contract.sha256)
    contract.check_models(b.geometry.hashes, b.config["tcp_calibration"]["sha256"])
    with pytest.raises(ValueError, match="model/TCP"):
        contract.check_models({}, None)
    with pytest.raises(ValueError, match="hash"):
        ControlContract.load(path, "wrong")
    for key in ("move_profiles", "trajectory_profiles"):
        bad = copy.deepcopy(contract.value)
        bad[key] = {}
        with pytest.raises(ValueError):
            ControlContract(bad)
    raw = c.state
    c.state = lambda: dict(raw(), control_contract_sha256="other")
    with pytest.raises(RequestRejected, match="CONTRACT_MISMATCH"):
        b.step_joints(command(rig))
    assert not c.calls


def test_bridge_rejects_wrong_contract_before_dispatch(rig, tmp_path):
    b, c = manipulation_rig(rig)
    bridge, robot = bridge_for(c, tmp_path)
    with pytest.raises(RequestRejected, match="CONTRACT_MISMATCH"):
        bridge.call("execute", dict(control_contract_sha256="wrong"))
    assert not robot.calls
    bridge.policy.lower[0, 2] += 0.01
    with pytest.raises(ValueError, match="bounds"):
        bridge.call("validate", dict(control_contract_sha256=c.contract.sha256))
    assert not robot.calls


def test_sample_period_drift_is_rejected(rig):
    b, c = manipulation_rig(rig)
    raw = c.state
    c.state = lambda: dict(raw(), trajectory_limits=dict(velocity=0.5, acceleration=1.0, jerk=5.0, dt=0.04))
    with pytest.raises(RequestRejected, match="trajectory limits"):
        b.read_state()


@pytest.mark.parametrize(
    "position,angle,accepted", [(0.00049, 0, True), (0.00051, 0, False), (0, 0.0049, True), (0, 0.0051, False)]
)
def test_independent_fk_acceptance_boundaries(rig, monkeypatch, position, angle, accepted):
    b, _ = manipulation_rig(rig)
    k = b.kinematics
    q = np.array(rig.q["left"])
    target = k.fk_matrix("left", q)
    target[0, 3] += position
    target[:3, :3] = Rotation.from_rotvec([angle, 0, 0]).as_matrix() @ target[:3, :3]
    # Controlled solver candidate; independent production FK decides acceptance.
    monkeypatch.setattr(
        "pi_rua.envs.adapters.i2rt.kinematics.least_squares", lambda *a, **kw: SimpleNamespace(x=q, status=1)
    )
    if accepted:
        result = k.ik("left", pose_fields(target), q, max_joint_delta=1)
        assert result["position_error_m"] <= 0.0005 and result["orientation_error_rad"] <= 0.005
    else:
        with pytest.raises(IKRejected):
            k.ik("left", pose_fields(target), q, max_joint_delta=1)


@pytest.mark.parametrize("error,converged", [(0.00024, True), (0.00026, False)])
def test_solver_convergence_is_half_acceptance(rig, monkeypatch, error, converged):
    b, _ = manipulation_rig(rig)
    k = b.kinematics
    q = np.array(rig.q["left"])
    target = k.fk_matrix("left", q)
    target[0, 3] += error
    observed = []

    def solve(*args, callback, **kwargs):
        try:
            callback(SimpleNamespace(x=q))
        except StopIteration:
            observed.append(True)
        else:
            observed.append(False)
        return SimpleNamespace(x=q, status=-2 if converged else 1)

    monkeypatch.setattr("pi_rua.envs.adapters.i2rt.kinematics.least_squares", solve)
    k.ik("left", pose_fields(target), q)
    assert observed and all(x == converged for x in observed)


@pytest.mark.parametrize("unreached_arm", ["left", "right"])
def test_settled_native_feedback_does_not_override_tcp_tolerance(rig, unreached_arm):
    b, c = manipulation_rig(rig)
    state = b.read_state()
    original = c.call

    def track(operation, **body):
        before = copy.deepcopy(c.positions)
        result = original(operation, **body)
        if operation == "execute":
            c.positions[unreached_arm] = before[unreached_arm]
        return result

    c.call = track
    targets = []
    for n in ("left", "right"):
        p = list(state.arms[n].control_pose.position)
        p[0] -= 0.004
        targets.append(dict(arm=n, position=p))
    request = MoveRequest(targets=targets, position_tolerance_m=0.001, max_steps=2)
    result = MotionExecutor(b).move(request)
    assert not result["pose_reached"]
    assert result["stop_reason"] not in ("pose_reached", "targets_reached")
    assert b.read_state().metadata["controller_settled"]
    # The explicit 1 mm request remains effective despite standard's 30 mm default.
    assert request.parameters().position_tolerance_m == 0.001


def test_unsettled_completion_never_returns_accepted_receipt(rig):
    b, c = manipulation_rig(rig)
    original = c.call

    def incomplete(op, **body):
        result = original(op, **body)
        return dict(result, settled=False) if op == "execute" else result

    c.call = incomplete
    with pytest.raises(RuntimeError, match="settled arrival"):
        b.step_joints(command(rig, 0.01))
    assert len([x for x in c.calls if x[0] == "execute"]) == 1


def test_native_unsettled_result_stops_bridge(rig, tmp_path):
    b, c = manipulation_rig(rig)
    bridge, robot = bridge_for(c, tmp_path)
    b.controller = BridgeClient(bridge)
    original = robot.execute

    def incomplete(*a, **kw):
        original(*a, **kw)
        return SimpleNamespace(to_record=lambda: dict(status="completed", settled=False))

    robot.execute = incomplete
    cmd = command(rig, 0.01)
    cmd.arms["left"].gripper = 0.5
    with pytest.raises(RuntimeError):
        b.step_joints(cmd)
    assert robot.stops == 1 and len(robot.calls) == 1


def test_deployed_effective_ranges_feedback_and_camera_fk(tmp_path):
    path = os.environ.get("I2RT_OFFLINE_STATION_CONFIG")
    if not path:
        pytest.skip("Provide immutable station assets for actual-model offline validation")
    b = I2rtPreviewBackend(path, SimpleNamespace(mode="recorded"), episode_id="contract-test")
    assert b.control_contract is not None
    for n in ("left", "right"):
        limits = b.kinematics.limits_for(n)
        assert limits[1, 0] == -0.1 and limits[2, 0] == -0.1 and limits[3, 0] == -1.68
        q = np.array([0.1, 0.2, -0.02, 0, 0.1, 0])
        b.kinematics.check(n, q)
        direct = b.geometry.bases[n] @ b.geometry.flange(q, n) @ b.kinematics.tcp_transforms[n]
        np.testing.assert_allclose(b.kinematics.fk_matrix(n, q), direct, atol=1e-12)
        assert np.isfinite(b.geometry.cameras({a: q for a in ("left", "right")})[n + "_wrist"]).all()
        q[2] = -0.119
        b.kinematics.check(n, q, margin=b.kinematics.feedback_margin)
        with pytest.raises(RequestRejected):
            b.kinematics.check(n, q)
        q[2] = -0.121
        with pytest.raises(RequestRejected):
            b.kinematics.check(n, q, margin=b.kinematics.feedback_margin)
        # Mathematical FK does not itself grant permission for a feedback or target.
        assert np.isfinite(b.kinematics.fk_matrix(n, q)).all()
        with pytest.raises(ValueError):
            b.geometry.cameras({a: q for a in ("left", "right")})
    native_path = os.environ.get("I2RT_OFFLINE_CONTROLLER_CONFIG")
    if not native_path:
        pytest.skip("Provide I2RT_OFFLINE_CONTROLLER_CONFIG for frozen native provenance validation")
    native = Path(native_path)
    b.control_contract.check_controller_config(native)
    changed = json.loads(native.read_text())
    changed["robot"]["position_tolerance"] = 0.03
    altered = tmp_path / "altered-controller-test.json"
    altered.write_text(json.dumps(changed))
    try:
        with pytest.raises(ValueError, match="frozen PEAR"):
            b.control_contract.check_controller_config(altered)
    finally:
        altered.unlink()
