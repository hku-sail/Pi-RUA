"""Model-visible planning schemas and the exact shared move loop without hardware."""

import copy
import json
import os
from types import SimpleNamespace

import jsonschema
import numpy as np
import pytest
from tests.pi_rua.envs.test_i2rt_command_bridge import BridgeClient, bridge_for
from tests.pi_rua.envs.test_i2rt_integration import rig as rig
from tests.pi_rua.envs.test_i2rt_manipulation import manipulation_rig

from pi_rua.core.contracts import EnvironmentState, RequestRejected
from pi_rua.embodied.manipulation.contracts import MoveRequest
from pi_rua.embodied.manipulation.motion import MotionExecutor
from pi_rua.envs.adapters.i2rt.backend import I2rtPreviewBackend
from pi_rua.envs.adapters.i2rt.kinematics import IKRejected
from pi_rua.envs.adapters.i2rt.move_preview import preview_move
from pi_rua.envs.adapters.i2rt.planning import PlanningRequest, PlanningTools, complete_schema


def test_complete_schema_resolves_all_union_variants_and_parses_examples():
    schema = complete_schema(PlanningRequest)
    assert "$ref" not in json.dumps(schema) and "$defs" not in schema
    jsonschema.Draft202012Validator.check_schema(schema)
    commands = [
        dict(kind="pose", arms=dict(left=dict(pose=dict(position=[0.3, 0.2, 0.2], quaternion=[1, 0, 0, 0]), gripper=1)))
    ]
    for args in [
        dict(operation="preview", expected_state_version=0, commands=commands),
        dict(
            operation="validate",
            expected_state_version=0,
            move=dict(targets=[dict(arm="left", position=[0.3, 0.2, 0.2])], profile="approach"),
        ),
    ]:
        jsonschema.validate(args, schema)
        PlanningRequest.model_validate(args)
    bad = copy.deepcopy(commands)
    del bad[0]["arms"]["left"]["gripper"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(dict(operation="preview", expected_state_version=0, commands=bad), schema)
    with pytest.raises(ValueError):
        PlanningRequest(
            operation="ik",
            expected_state_version=0,
            move=MoveRequest(targets=[dict(arm="left", position=[0.3, 0.2, 0.2])]),
        )
    actual = PlanningTools(None)._build_tool_defs()[0].spec["input_schema"]
    assert actual == schema


def test_one_rad_live_ik_limit_and_explicit_error(rig):
    backend, _ = manipulation_rig(rig)
    try:
        assert backend.description.metadata["max_ik_joint_delta_rad"] == 1
        seed = np.array(rig.q["left"])
        goal = seed.copy()
        goal[5] += 0.55
        pose = backend.kinematics.fk("left", goal)
        with pytest.raises(IKRejected) as exc:
            backend.kinematics.ik("left", pose, seed, max_joint_delta=0.35)
        assert exc.value.diagnostics["code"] == "IK_STEP_LIMIT"
        assert exc.value.diagnostics["arm"] == "left"
        assert exc.value.diagnostics["exceeded_joints"] == [
            dict(joint="joint6", index_1based=6, state_joints_index_0based=5, delta_rad=pytest.approx(0.55, abs=1e-3))
        ]
        solved = backend.kinematics.ik("left", pose, seed, max_joint_delta=backend.max_ik_joint_delta)
        assert solved["solution_joint_delta_rad"] <= 1
        far = pose.model_copy(update={"position": [100.0, 100.0, 100.0]})
        with pytest.raises(IKRejected) as exc:
            backend.kinematics.ik("left", far, seed, max_joint_delta=1)
        assert exc.value.diagnostics["code"] in ("IK_JOINT_BOUNDARY", "IK_POSE_RESIDUAL", "IK_SEARCH_EXHAUSTED")
        assert "position_error_mm" in exc.value.diagnostics
        assert exc.value.diagnostics["position_only_in_bounds"] is False
    finally:
        backend.close()


@pytest.mark.parametrize("profile", ["standard", "approach", "precision"])
@pytest.mark.parametrize("arms", [("left",), ("left", "right")])
def test_preview_waypoints_match_actual_shared_move_loop(rig, tmp_path, profile, arms):
    backend, fake = manipulation_rig(rig)
    bridge, robot = bridge_for(fake, tmp_path)
    backend.controller = BridgeClient(bridge)
    try:
        backend.capture()
        state = backend.read_state()
        targets = []
        for name in arms:
            p = state.arms[name].control_pose.position
            targets.append(dict(arm=name, position=[p[0] - 0.03, p[1], p[2]]))
        args = dict(targets=targets, profile=profile, position_tolerance_m=0.001)
        request = PlanningRequest(
            operation="preview", expected_state_version=state.state_version, move=MoveRequest(**args)
        )
        plan = backend.plan(request)
        assert plan["valid"] and plan["no_execution"] and not robot.calls
        assert plan["waypoint_count"] >= 1
        assert plan["duration_s"] == pytest.approx(plan["controller_trajectory"]["trajectory_duration_s"])
        # Execute the production live adapter/bridge against NativeRobot fake feedback only.
        result = MotionExecutor(backend).move(MoveRequest(**plan["move"]))
        assert result["pose_reached"]
        dispatched = [
            json.loads(line)["targets"]
            for line in bridge.log.read_text().splitlines()
            if json.loads(line)["event"] == "dispatch"
        ]
        assert len(dispatched) == plan["waypoint_count"]
        for actual, expected in zip(dispatched, plan["joint_targets"], strict=True):
            for arm in actual:
                np.testing.assert_allclose(actual[arm], expected[arm], atol=1e-8, rtol=0)
        previous = {n: a.joints for n, a in state.arms.items()}
        for target in plan["joint_targets"]:
            for n in previous:
                assert np.max(abs(np.array(target[n][:6]) - previous[n])) <= 1 + 1e-9
            previous = {n: target[n][:6] for n in target}
        assert backend.read_state().native_steps == plan["waypoint_count"]
        if len(arms) == 2:
            rows = np.asarray(robot.calls[0]["positions"])
            assert np.max(abs(rows[-1, :6] - rows[0, :6])) > 0.005
            assert np.max(abs(rows[-1, 7:13] - rows[0, 7:13])) > 0.005
    finally:
        backend.close()


def test_move_preview_rejects_gripper_change_and_stale_state(rig, tmp_path):
    backend, fake = manipulation_rig(rig)
    bridge, robot = bridge_for(fake, tmp_path)
    backend.controller = BridgeClient(bridge)
    try:
        backend.capture()
        s = backend.read_state()
        p = s.arms["left"].control_pose.position
        args = dict(targets=[dict(arm="left", position=p, gripper=0 if s.arms["left"].gripper_command != 0 else 1)])
        with pytest.raises(RequestRejected, match="gripper"):
            backend.plan(
                PlanningRequest(operation="preview", expected_state_version=s.state_version, move=MoveRequest(**args))
            )
        with pytest.raises(RequestRejected, match="stale"):
            backend.plan(
                PlanningRequest(
                    operation="preview",
                    expected_state_version=s.state_version + 1,
                    move=MoveRequest(targets=[dict(arm="left", position=p)]),
                )
            )
        assert not robot.calls
    finally:
        backend.close()


def test_tier1_joint_limit_proprioception_in_live_state_and_move_preview(rig, tmp_path):
    backend, fake = manipulation_rig(rig)
    bridge, robot = bridge_for(fake, tmp_path)
    backend.controller = BridgeClient(bridge)
    try:
        backend.capture()
        s0 = backend.read_state()
        meta0 = s0.arms["left"].metadata
        assert meta0["joint_limit_margin_rad"] > 0.2 and "joint_limit_tightest" not in meta0
        lower = backend.kinematics.limits_for("left")[:, 0]
        fake.positions["left"][3] = float(lower[3] + 0.05)
        fake.generation += 1
        s1 = backend.read_state()
        meta1 = s1.arms["left"].metadata
        assert meta1["joint_limit_margin_rad"] == pytest.approx(0.05, abs=1e-4)
        assert meta1["joint_limit_tightest"] == dict(
            joint="joint4", index=4, total_joints=6, bound="lower", margin_rad=0.05
        )
        # Previewing a move on a pinned state updates predicted_final_state proprioception cleanly.
        p = s1.arms["left"].control_pose.position
        plan = backend.plan(
            PlanningRequest(
                operation="preview",
                expected_state_version=s1.state_version,
                move=MoveRequest(targets=[dict(arm="left", position=[p[0] - 0.01, p[1], p[2]])], profile="precision"),
            )
        )
        pred_meta = plan["predicted_final_state"]["arms"]["left"]["metadata"]
        assert "joint_limit_margin_rad" in pred_meta
        assert not robot.calls
    finally:
        backend.close()


def test_real_model_f02034_boundary_disambiguation_without_hardware():
    config = os.environ.get("I2RT_OFFLINE_STATION_CONFIG")
    if not config:
        pytest.skip("Provide immutable station assets for actual-model offline validation")
    backend = I2rtPreviewBackend(config, SimpleNamespace(mode="recorded"), episode_id="f02034-diag")
    try:
        q_left = [-0.1253147, 1.9502985, 1.6226183, -1.2674868, 0.1271894, -0.3706236]
        q_right = [0.0, 1.5, 1.5, -1.0, 0.0, 0.0]
        backend._q = {"left": np.array(q_left), "right": np.array(q_right)}
        backend._snapshot = {"snapshot_id": "offline", "captured_at": 0.0}
        state = EnvironmentState.model_validate(backend.read_state().model_dump(mode="json"))
        backend.max_ik_joint_delta = 1.0
        req = MoveRequest(
            profile="standard",
            position_tolerance_m=0.01,
            targets=[dict(arm="left", position=[0.34, -0.09, 0.12])],
        )
        with pytest.raises(IKRejected) as exc:
            preview_move(backend, req, state)
        diag = exc.value.diagnostics
        assert diag["code"] == "IK_JOINT_BOUNDARY"
        assert diag["arm"] == "left"
        assert diag["waypoint_index"] == 5
        assert diag["joints_at_boundary"] == [4]
        assert diag["joint_indexing"] == "1_based_in_joints_at_boundary"
        assert len(diag["boundary_joints"]) == 1
        bj = diag["boundary_joints"][0]
        assert bj["joint"] == "joint4"
        assert bj["index_1based"] == 4 and bj["state_joints_index_0based"] == 3
        assert bj["bound"] == "lower" and bj["limit_rad"] == pytest.approx(-1.68)
        assert diag["position_only_in_bounds"] is True
        assert diag["position_only_error_mm"] < 0.5
        assert len(diag["failed_waypoint_position"]) == 3 and len(diag["failed_waypoint_quaternion"]) == 4
    finally:
        backend.close()
