"""Native tuple feedback and settled-HOLD drift through the real i2rt bridge."""

import copy
import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from tests.pi_rua.envs import test_i2rt_integration as integration_tests
from tests.pi_rua.envs.test_i2rt_live import FakeController
from tests.pi_rua.envs.test_i2rt_manipulation import manipulation_rig

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.resolver import resolve_harness
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.envs.adapters.i2rt.control import ExecutionPolicy
from pi_rua.envs.adapters.i2rt.results import run_summary
from pi_rua.envs.adapters.i2rt.server import make_service, router_for
from pi_rua.runtime.artifacts.assets import freeze_assets
from pi_rua.runtime.transport.hosting import HttpServer, create_app

ROOT, rig = integration_tests.ROOT, integration_tests.rig


def controller_module():
    spec = importlib.util.spec_from_file_location("i2rt_bridge_test", ROOT / "scripts/deployment/i2rt_controller.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NativeRobot:
    """Same tuple vectors as PEAR ArmState.feedback; no hardware driver."""

    session_id = "fake"
    control_period_s = 0.02

    def __init__(self, controller):
        self.c = controller
        self.calls = []
        self.stops = 0

    def status(self, **_):
        state = self.c.state()
        for arm in state["arms"].values():
            arm["position"] = tuple(arm["position"])
            arm["velocity"] = tuple(arm["velocity"])
        state["targets"] = {n: tuple(q) for n, q in state["targets"].items()}
        self.last_snapshot = state
        return state

    def observe(self):
        return dict(control_snapshot=self.status())

    def execute(self, action, *, reference_observation, **_):
        assert reference_observation["control_snapshot"]["generation"] == self.c.generation
        self.calls.append(copy.deepcopy(action))
        if action["type"] == "joint_positions":
            assert len(action["positions"]) <= 1000
            row = action["positions"][-1]
            self.c.positions = dict(left=row[:7], right=row[7:])
        else:
            assert action["type"] == "gripper"
            self.c.positions[action["side"]][6] = 1.0 if action["command"] == "open" else 0.2
        self.c.generation += 1
        return SimpleNamespace(to_record=lambda: dict(status="completed", settled=True))

    def stop(self):
        self.stops += 1
        self.c.stopped = True


def bridge_for(c, tmp_path):
    robot = NativeRobot(c)
    policy = ExecutionPolicy([[-3.0] * 6 + [0.0]] * 2, [[3.0] * 6 + [1.0]] * 2, mode="manipulation", allow_gripper=True)
    if c.contract:
        policy.lower = np.array([c.contract.value["arms"][n]["lower"] for n in ("left", "right")])
        policy.upper = np.array([c.contract.value["arms"][n]["upper"] for n in ("left", "right")])
    bridge = controller_module().Bridge(robot, policy, tmp_path / "bridge.jsonl", c.contract)
    policy.bind(bridge.state())
    return bridge, robot


class BridgeClient:
    def __init__(self, bridge):
        self.bridge = bridge

    def state(self):
        return self.bridge.state()

    def call(self, operation, **body):
        return self.bridge.call(operation, body)

    def stop(self):
        return self.bridge.stop("test")

    def close(self):
        pass


def test_native_tuple_validate_move_hold_and_idempotent_stop(rig, tmp_path):
    c = FakeController(rig.q)
    bridge, robot = bridge_for(c, tmp_path)
    state = bridge.state()
    assert isinstance(state["arms"]["left"]["position"], list)
    assert isinstance(robot.last_snapshot["arms"]["left"]["position"], tuple)
    for delta in (0.0, 0.02):
        target = copy.deepcopy(c.positions)
        target["left"][5] += delta
        assert bridge.call("validate", dict(targets=target))["valid"]
        result = bridge.call(
            "execute", dict(request_id=str(delta), session="fake", generation=c.generation, targets=target)
        )
        assert result["status"] == "completed"
    assert len(robot.calls) == 2
    bridge.stop("first")
    bridge.stop("cleanup")
    bridge.stop("launcher")
    assert robot.stops == 1


def test_realistic_gripper_drift_still_rejects_mixed_target(rig, tmp_path):
    c = FakeController(rig.q)
    bridge, robot = bridge_for(c, tmp_path)
    old = copy.deepcopy(c.positions)
    c.positions["right"][2] += 0.0003814755474174092
    c.positions["right"][3] += 0.003814755474174092
    c.positions["right"][4] -= 0.0003814755474138565
    old["left"][6] = 0
    # Reproduces the actual 20261130-214900 run without widening the 0.002 guard.
    with pytest.raises(RequestRejected, match="separate"):
        bridge.call("execute", dict(request_id="stale-grip", session="fake", generation=0, targets=old))
    assert not robot.calls
    fresh = copy.deepcopy(c.positions)
    fresh["left"][6] = 0
    assert (
        bridge.call("execute", dict(request_id="fresh-grip", session="fake", generation=0, targets=fresh))["status"]
        == "completed"
    )
    assert [x["type"] for x in robot.calls] == ["joint_positions", "gripper"]


@pytest.mark.parametrize("fail_at,unknown", [(1, False), (2, False), (2, True)])
def test_tools_refresh_both_arms_before_gripper_hold_and_move(rig, tmp_path, fail_at, unknown):
    from pi_rua.interfaces.config import AgentConfig, SessionConfig
    from pi_rua.interfaces.session import Session

    b, c = manipulation_rig(rig)
    bridge, robot = bridge_for(c, tmp_path)
    b.controller = BridgeClient(bridge)
    spec = resolve_harness(
        yaml.safe_load((ROOT / "configs/protocols/i2rt_manipulation.yaml").read_text()),
        tool_registry=default_tool_config_registry(),
    )
    freeze_assets(spec, workspace_root=ROOT, run_dir=tmp_path / "bundle")
    service = make_service(b, tmp_path / "service")
    host = HttpServer(create_app(router_for(service)))
    session = None
    try:
        host.start_background()
        session = Session(
            SessionConfig(
                integration="i2rt",
                no_sam3=True,
                env_url=f"http://127.0.0.1:{host.server_port}",
                harness_spec=tmp_path / "bundle/resolved_harness.json",
                output_dir=tmp_path / "sessions",
                agent=AgentConfig(model="unused"),
            )
        ).start()
        c.positions["left"][3] += 0.006485084306099509
        c.positions["right"][3] += 0.006866559853513365
        settled = {n: np.array(q[:6]) for n, q in c.positions.items()}
        for tool, args in [
            ("grasp", dict(targets=[dict(arm="left")], steps=4)),
            ("release", dict(targets=[dict(arm="left")], steps=4)),
            ("hold", dict(steps=1)),
        ]:
            result = session.tools.call(tool, args)
            assert result.success, result.error
            for n, q in settled.items():
                np.testing.assert_allclose(c.positions[n][:6], q, atol=1e-7)
        assert any(x.get("command") == "close" for x in robot.calls)
        assert any(x.get("command") == "open" for x in robot.calls)
        pose = b.read_state().arms["left"].control_pose
        result = session.tools.call(
            "move", dict(targets=[dict(arm="left", position=[pose.position[0] + 0.002, *pose.position[1:]])])
        )
        assert result.success, result.error
        np.testing.assert_allclose(c.positions["right"][:6], settled["right"], atol=1e-7)
        # A later primitive failure must not erase already acknowledged motion.
        original_step = b.step_pose
        attempts = 0

        def fail_step(command):
            nonlocal attempts
            attempts += 1
            if attempts == fail_at:
                if unknown:
                    raise RuntimeError("Injected unknown controller outcome")
                raise RequestRejected("Injected pre-dispatch rejection")
            return original_step(command)

        b.step_pose = fail_step
        before = b.read_state()
        p = before.arms["left"].control_pose.position
        result = session.tools.call(
            "move",
            dict(
                targets=[dict(arm="left", position=[p[0] - 0.03, p[1], p[2]])],
                profile="precision",
                position_tolerance_m=0.001,
            ),
        )
        assert not result.success
        assert result.extra["no_execution"] is (fail_at == 1)
        assert result.extra["execution_status"] == (
            "not_started" if fail_at == 1 else "unknown" if unknown else "partial"
        )
        if fail_at == 2:
            assert result.extra["completed_primitive_steps"] == 1
            assert result.extra["execution_uncertain"] is unknown
            assert result.extra["state"]["native_steps"] == before.native_steps + 1
        assert attempts == fail_at
    finally:
        if session:
            session.close()
        host.stop()
        service.close()


def test_terminal_summary_does_not_call_agent_exit_task_success(tmp_path):
    session = tmp_path / "agent/result/sessions/run"
    session.mkdir(parents=True)
    (session / "result.json").write_text(
        json.dumps(dict(task_success=None, error=None, agent_message="Task not completed: rejected before execution."))
    )
    (session / "native_outcome.json").write_text(json.dumps(dict(native_steps=0)))
    controller = tmp_path / "controller"
    controller.mkdir()
    (controller / "control.jsonl").write_text(
        json.dumps(dict(event="rejected_or_failed", error="tuple/list mismatch")) + "\n"
    )
    summary = run_summary(tmp_path)
    assert summary["session_completed"] and summary["execution_blocked"]
    assert summary["task_success"] is None and summary["native_steps"] == 0
    assert summary["controller_errors"] == ["tuple/list mismatch"]
    assert "not completed" in summary["model_summary"]
    assert "completed" not in summary
