"""Live protocol tests use a synthetic controller, never a CAN interface."""

import copy
import importlib.util
import json
import time
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import yaml
from tests.pi_rua.envs import test_i2rt_integration as integration_tests

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.resolver import resolve_harness
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.envs.adapters.i2rt.control import ControllerClient, ExecutionPolicy, checked_feedback, joint_sequence
from pi_rua.envs.adapters.i2rt.live_backend import I2rtLiveBackend
from pi_rua.envs.adapters.i2rt.server import make_service, router_for
from pi_rua.runtime.artifacts.assets import freeze_assets
from pi_rua.runtime.transport.hosting import HttpServer, create_app

ROOT, command, rig = integration_tests.ROOT, integration_tests.command, integration_tests.rig


class FakeController:
    def __init__(self, q):
        self.positions = {n: list(v) + [0.5] for n, v in q.items()}
        self.generation, self.stopped, self.calls = 0, False, []
        self.allow_gripper = True
        self.contract = None

    def state(self):
        return dict(
            controller_session="fake",
            trajectory_limits=dict(velocity=0.1, acceleration=0.2, jerk=1.0, dt=0.02),
            control_contract_sha256=self.contract.sha256 if self.contract else None,
            generation=self.generation,
            status="READY",
            stopped=self.stopped,
            fault=None,
            arrival=dict(settled=True),
            allow_gripper=self.allow_gripper,
            targets=copy.deepcopy(self.positions),
            arms={
                n: dict(position=q[:], velocity=[0.0] * 7, sampled_monotonic_s=time.monotonic())
                for n, q in self.positions.items()
            },
        )

    def call(self, operation, **body):
        self.calls.append((operation, body))
        if operation == "execute":
            assert body["generation"] == self.generation
            self.positions = copy.deepcopy(body["targets"])
            self.generation += 1
            return dict(status="completed", settled=True)
        return {}

    def stop(self):
        self.stopped = True

    def close(self):
        pass


def configure_live_contract(fixture, controller):
    from pi_rua.envs.adapters.i2rt.control_contract import ControlContract, derive_contract

    cfg = json.loads(fixture.config.read_text())
    frozen = dict(
        robot=dict(
            geometry=dict(position_residual_m=0.0005, rotation_residual_rad=0.005),
            feedback_position_tolerance=0.02,
            position_tolerance=0.02,
            velocity_tolerance=0.06,
            arms={
                n: dict(joint_offsets=[0] * 6, limits=dict(lower_bounds=[-2.8] * 6 + [0], upper_bounds=[2.8] * 6 + [1]))
                for n in ("left", "right")
            },
        ),
        control=dict(rate_hz=50, settle_window_s=0.5, settle_timeout_s=3),
    )
    value = derive_contract(
        frozen, "synthetic-controller", fixture.geometry.hashes, cfg.get("tcp_calibration", {}).get("sha256")
    )
    path = fixture.config.parent / "control-contract.json"
    path.write_text(json.dumps(value))
    controller.contract = ControlContract.load(path)
    cfg["control_contract"] = dict(path=path.name, sha256=controller.contract.sha256)
    fixture.config.write_text(json.dumps(cfg))
    return controller.contract


def live_rig(rig):
    controller = FakeController(rig.q)
    configure_live_contract(rig, controller)

    def read():
        manifest = copy.deepcopy(rig.manifest)
        q = {n: v[:6] for n, v in controller.positions.items()}
        manifest.update(captured_at=time.time(), snapshot_id=str(controller.generation))
        manifest["state"]["metadata"]["measured_joints_rad"] = q
        for n, t in rig.geometry.cameras(q).items():
            manifest["cameras"][n]["T_world_from_optical"] = t.tolist()
        return manifest, rig.images

    backend = I2rtLiveBackend(
        rig.config,
        SimpleNamespace(mode="controller_capture", read=read),
        controller,
        episode_id="live-test",
        heartbeat=False,
    )
    return backend, controller


def test_stale_fault_and_stop_feedback_are_rejected(rig):
    c = FakeController(rig.q)
    s = c.state()
    s["arms"]["left"]["sampled_monotonic_s"] -= 1
    with pytest.raises(RequestRejected, match="stale"):
        checked_feedback(s)
    c.stopped = True
    with pytest.raises(RequestRejected, match="stop"):
        checked_feedback(c.state())


def test_fixed_envelope_dual_arm_and_gripper_guards(rig):
    c = FakeController(rig.q)
    lower = [[-3.0] * 6 + [0.0]] * 2
    upper = [[3.0] * 6 + [1.0]] * 2
    p = ExecutionPolicy(lower, upper)
    p.bind(c.state())
    t = copy.deepcopy(c.positions)
    t["left"][5] += 0.01
    p.validate(c.state(), t)
    t["right"][5] += 0.01
    p.validate(c.state(), t)
    t = copy.deepcopy(c.positions)
    t["left"][5] += 0.16
    with pytest.raises(RequestRejected, match="envelope"):
        p.validate(c.state(), t)
    t = copy.deepcopy(c.positions)
    t["left"][6] = 0.0
    with pytest.raises(RequestRejected, match="Gripper"):
        p.validate(c.state(), t)


def test_sequence_endpoint_velocity_and_acceleration_bounds(rig):
    c = FakeController(rig.q)
    target = copy.deepcopy(c.positions)
    target["left"][5] += 0.15
    rows, rate = joint_sequence(c.positions, target)
    q = np.asarray(rows)
    assert len(rows) <= 1000
    np.testing.assert_allclose(q[0], np.r_[c.positions["left"], c.positions["right"]])
    np.testing.assert_allclose(q[-1], np.r_[target["left"], target["right"]])
    assert abs(np.diff(q, axis=0) * rate).max() <= 0.101
    assert abs(np.diff(q, n=2, axis=0) * rate**2).max() <= 0.201
    assert abs(np.diff(q, n=3, axis=0) * rate**3).max() <= 1.01


def test_live_state_versions_and_motion_receipts(rig):
    b, c = live_rig(rig)
    b.capture()
    assert not b.read_state().metadata["historical"]
    first = b.read_state().state_version
    cmd = command(rig, 0.01)
    cmd.arms["left"].gripper = 0.5
    receipt = b.step_joints(cmd)
    assert receipt.accepted and receipt.state.state_version > first
    assert receipt.state.native_steps == 1
    assert c.positions["right"][:6] == rig.q["right"]
    b.capture()
    assert b.read_state().state_version == receipt.state.state_version
    b.close()
    assert c.stopped


def test_failed_execution_is_not_success_or_retried(rig):
    b, c = live_rig(rig)
    c.call = lambda *a, **k: dict(status="failed", error="tracking fault")
    with pytest.raises(RuntimeError, match="did not complete"):
        b.step_joints(command(rig))
    assert b._steps == 0


def test_live_full_session_exposes_standard_tools_and_finishes_unscored(rig, tmp_path):
    from pi_rua.interfaces.config import AgentConfig, SessionConfig
    from pi_rua.interfaces.session import Session

    b, c = live_rig(rig)
    protocol = yaml.safe_load((ROOT / "configs/protocols/i2rt_manipulation.yaml").read_text())
    resolved = resolve_harness(protocol, tool_registry=default_tool_config_registry())
    freeze_assets(resolved, workspace_root=ROOT, run_dir=tmp_path / "bundle")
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
                instruction="Synthetic commissioning only",
                agent=AgentConfig(model="unused"),
            )
        ).start()
        _ = session.prompt
        assert session.tools.call("capture_scene", {}).success
        # Exercise the standard move tool through HTTP, with a tiny translation at current flange orientation.
        pose = b.read_state().arms["left"].control_pose
        point = list(pose.position)
        point[0] += 0.001
        result = session.tools.call("move", dict(targets=[dict(arm="left", position=point)]))
        assert result.success, result.error
        assert any(op == "execute" for op, _ in c.calls)
        assert session.tools.call("finish", dict(summary="Synthetic test completed; not a physical success")).success
        assert c.stopped
    finally:
        if session:
            session.close()
        host.stop()
        service.close()


def test_sandbox_routes_cannot_access_operator_controller():
    spec = importlib.util.spec_from_file_location("sandbox", ROOT / "scripts/deployment/i2rt_agent_sandbox.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.allowed_environment_path("POST", "/steps")
    assert not module.allowed_environment_path("POST", "/steps", dry_run=True)
    for path in ["/arm", "/enable", "/stop", "/../../controller/execute", "/artifacts/../../config"]:
        assert not module.allowed_environment_path("POST", path)
        assert not module.allowed_environment_path("GET", path)


def test_controller_bridge_duplicate_stale_and_gripper_contact(rig, tmp_path):
    spec = importlib.util.spec_from_file_location("controller_bridge", ROOT / "scripts/deployment/i2rt_controller.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    c = FakeController(rig.q)
    calls = []

    class Robot:
        session_id = "fake"
        control_period_s = 0.01

        def status(self, **_):
            return c.state()

        def observe(self):
            return dict(control_snapshot=c.state())

        def execute(self, action, **_):
            assert _["reference_observation"]["control_snapshot"]["generation"] == c.generation
            calls.append(action)
            c.generation += 1
            if action["type"] == "joint_positions":
                row = action["positions"][-1]
                c.positions = dict(left=row[:7], right=row[7:])
            else:
                # Contact stops closing at 0.2, not at zero. The retained intent must still be close.
                c.positions[action["side"]][6] = 0.2 if action["command"] == "close" else 1.0
            return SimpleNamespace(to_record=lambda: dict(status="completed", reached=False, settled=True))

        def stop(self):
            c.stopped = True

    policy = ExecutionPolicy([[-3.0] * 6 + [0.0]] * 2, [[3.0] * 6 + [1.0]] * 2, allow_gripper=True)
    policy.bind(c.state())
    bridge = module.Bridge(Robot(), policy, tmp_path / "bridge.jsonl")
    opened = copy.deepcopy(c.positions)
    opened["left"][6] = 1.0
    translated = copy.deepcopy(opened)
    translated["left"][5] += 0.01
    assert bridge.call("validate", dict(targets_sequence=[opened, translated]))["valid"]
    assert not calls and c.positions["left"][6] == 0.5
    with pytest.raises(RequestRejected, match="separate"):
        bridge.call("validate", dict(targets=translated))
    targets = copy.deepcopy(c.positions)
    targets["left"][6] = 0.0
    body = dict(request_id="once", session="fake", generation=0, targets=targets)
    result = bridge.call("execute", body)
    assert result["status"] == "completed"
    assert [x["type"] for x in calls] == ["joint_positions", "gripper"]
    assert bridge.state()["targets"]["left"][6] == 0.0
    assert bridge.state()["native_targets"]["left"][6] == 0.2
    with pytest.raises(ValueError, match="duplicate"):
        bridge.call("execute", body)
    body["request_id"] = "stale"
    with pytest.raises(ValueError, match="generation"):
        bridge.call("execute", body)
    bridge.stop("test")
    with pytest.raises(RequestRejected, match="stop"):
        bridge.call("execute", {**body, "generation": c.generation})
    assert len(calls) == 2


def test_partial_controller_error_keeps_execution_uncertain():
    client = ControllerClient("/unused")
    client.client.close()
    client.client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, json=dict(ok=False, error="lost after dispatch", execution_uncertain=True)
            )
        )
    )
    try:
        with pytest.raises(RuntimeError, match="may have executed"):
            client.call("execute")
    finally:
        client.close()
