"""Full execution contracts; synthetic controller or offline FK only, never hardware."""

import copy
import hashlib
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy", minversion="1.16", reason="Install the i2rt-perception extra for kinematics tests")

import yaml
from scipy.spatial.transform import Rotation
from tests.pi_rua.envs import test_i2rt_integration as integration_tests
from tests.pi_rua.envs.test_i2rt_live import FakeController, configure_live_contract

from pi_rua.core.contracts import Pose, RequestRejected
from pi_rua.core.resolver import resolve_harness
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.envs.adapters.i2rt.backend import I2rtPreviewBackend
from pi_rua.envs.adapters.i2rt.control import ExecutionPolicy, joint_chunks, joint_sequence
from pi_rua.envs.adapters.i2rt.kinematics import pose_fields, pose_matrix
from pi_rua.envs.adapters.i2rt.live_backend import I2rtLiveBackend
from pi_rua.envs.adapters.i2rt.server import make_service, router_for
from pi_rua.runtime.artifacts.assets import freeze_assets
from pi_rua.runtime.transport.hosting import HttpServer, create_app

ROOT, rig = integration_tests.ROOT, integration_tests.rig


def add_synthetic_tcp(fixture):
    transform = np.eye(4)
    transform[:3, :3] = np.diag([-1.0, 1.0, -1.0])
    transform[2, 3] = 0.12  # Synthetic fixture, not a physical station calibration.
    tcp = dict(
        schema_version=1,
        control_frame="grasp_tcp",
        units="metres",
        model_sha256=fixture.geometry.hashes,
        T_flange_tcp={n: transform.tolist() for n in ("left", "right")},
    )
    p = fixture.config.parent / "tcp.json"
    p.write_text(json.dumps(tcp))
    cfg = json.loads(fixture.config.read_text())
    cfg["tcp_calibration"] = dict(path=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    fixture.config.write_text(json.dumps(cfg))


def manipulation_rig(fixture):
    add_synthetic_tcp(fixture)
    c = FakeController(fixture.q)
    configure_live_contract(fixture, c)
    original = c.state
    c.state = lambda: dict(
        original(),
        execution_mode="manipulation",
        max_excursion_rad=None,
        trajectory_limits=dict(velocity=0.5, acceleration=1.0, jerk=5.0, dt=0.02),
    )

    def read():
        m = copy.deepcopy(fixture.manifest)
        q = {n: v[:6] for n, v in c.positions.items()}
        m["state"]["metadata"]["measured_joints_rad"] = q
        for n, t in fixture.geometry.cameras(q).items():
            m["cameras"][n]["T_world_from_optical"] = t.tolist()
        return m, fixture.images

    b = I2rtLiveBackend(
        fixture.config,
        SimpleNamespace(mode="controller_capture", read=read),
        c,
        episode_id="synthetic-manipulation",
        heartbeat=False,
        mode="manipulation",
    )
    return b, c


def test_full_policy_has_no_startup_envelope_but_preserves_limits(rig):
    c = FakeController(rig.q)
    p = ExecutionPolicy([[-3] * 6 + [0]] * 2, [[3] * 6 + [1]] * 2, mode="manipulation", allow_gripper=True)
    p.bind(c.state())
    target = copy.deepcopy(c.positions)
    target["left"][5] += 1.5
    p.validate(c.state(), target)
    assert p.max_excursion is None
    rows, rate = joint_sequence(c.positions, target)
    assert len(rows) > 1000
    chunks = joint_chunks(c.positions, target)
    assert len(chunks) > 1 and all(len(r) <= 1000 for r, _ in chunks)
    for (a, _), (b, _) in zip(chunks, chunks[1:], strict=False):
        np.testing.assert_allclose(a[-1], b[0])
    q = np.asarray(rows)
    assert abs(np.diff(q, axis=0) * rate).max() <= 0.101
    assert abs(np.diff(q, n=2, axis=0) * rate**2).max() <= 0.201
    assert abs(np.diff(q, n=3, axis=0) * rate**3).max() <= 1.01
    target["left"][5] = 3.01
    with pytest.raises(RequestRejected, match="limits"):
        p.validate(c.state(), target)
    with pytest.raises(ValueError, match="no startup"):
        ExecutionPolicy([[-3] * 6 + [0]] * 2, [[3] * 6 + [1]] * 2, mode="manipulation", max_excursion=10)


def test_gripper_and_motion_cannot_be_combined(rig):
    c = FakeController(rig.q)
    p = ExecutionPolicy([[-3] * 6 + [0]] * 2, [[3] * 6 + [1]] * 2, mode="manipulation", allow_gripper=True)
    p.bind(c.state())
    target = copy.deepcopy(c.positions)
    target["left"][6] = 1
    p.validate(c.state(), target)
    target["left"][5] += 0.01
    with pytest.raises(RequestRejected, match="separate"):
        p.validate(c.state(), target)


def test_tcp_state_fk_ik_preview_and_camera_chain_agree(rig):
    b, c = manipulation_rig(rig)
    b.capture()
    initial_cameras = rig.geometry.cameras(rig.q)
    for n in ("left", "right"):
        flange = rig.geometry.bases[n] @ rig.geometry.flange(rig.q[n])
        expected = flange @ b.kinematics.tcp_transforms[n]
        np.testing.assert_allclose(pose_matrix(b.read_state().arms[n].control_pose), expected, atol=1e-8)
        assert b.description.arms[0].control_frame == "left_grasp_tcp"
        q = np.array(rig.q[n])
        q[5] += 0.03
        target = b.kinematics.fk(n, q)
        solved = b.kinematics.ik(n, target, rig.q[n], max_joint_delta=0.35)
        actual, expected = pose_matrix(Pose(**solved["pose"])), pose_matrix(target)
        assert np.linalg.norm(actual[:3, 3] - expected[:3, 3]) <= b.kinematics.position_accept_m
        assert (
            Rotation.from_matrix(actual[:3, :3] @ expected[:3, :3].T).magnitude() <= b.kinematics.orientation_accept_rad
        )
    for n, t in initial_cameras.items():
        np.testing.assert_allclose(b.geometry.cameras(rig.q)[n], t)
    b.close()


def test_tcp_provenance_and_mode_mismatch_fail_closed(rig):
    b, c = manipulation_rig(rig)
    c.state = lambda: dict(
        FakeController(rig.q).state(), execution_mode="commissioning", control_contract_sha256=c.contract.sha256
    )
    with pytest.raises(RequestRejected, match="mode mismatch"):
        b.read_state()
    b.close()
    p = rig.config.parent / "tcp.json"
    p.write_text(p.read_text() + " ")
    with pytest.raises(ValueError, match="hash mismatch"):
        I2rtPreviewBackend(rig.config, SimpleNamespace(mode="recorded"), episode_id="bad")


def test_manipulation_session_actual_skills_tools_and_tcp_move(rig, tmp_path):
    from pi_rua.interfaces.config import AgentConfig, SessionConfig
    from pi_rua.interfaces.session import Session

    b, c = manipulation_rig(rig)
    protocol = yaml.safe_load((ROOT / "configs/protocols/i2rt_manipulation.yaml").read_text())
    resolved = resolve_harness(protocol, tool_registry=default_tool_config_registry())
    freeze_assets(resolved, workspace_root=ROOT, run_dir=tmp_path / "bundle")
    service = make_service(b, tmp_path / "service", "Place the egg in the bowl")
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
        prompt = session.prompt
        assert "available_skills" in prompt.system
        robot_rules = (ROOT / "context/prompts/robots/i2rt_yam_ultra.md").read_text()
        assert robot_rules.strip() in prompt.system
        assert "Robot Operational Baseline" in prompt.system
        assert "grasp_tcp" in prompt.system
        assert len(session._assembly.integration_session.episode._skill_catalog.names) == 8
        for entry in session._assembly.integration_session.episode._skill_catalog.entries:
            assert session.tools.call("read_skill", dict(path=entry.name)).success
            for ref in entry.references:
                assert session.tools.call("read_skill", dict(path=ref)).success
        assert not session.tools.call("read_skill", dict(path="../../etc/passwd")).success
        schemas = {t["name"]: t for t in session.tools.list()}
        assert "read_skill" in schemas and "write_skill" not in schemas
        assert "rejects displacement" in schemas["move"]["description"]
        pose = b.read_state().arms["left"].control_pose
        result = session.tools.call(
            "move", dict(targets=[dict(arm="left", position=[pose.position[0] + 0.002, *pose.position[1:]])])
        )
        assert result.success, result.error
        assert any(op == "execute" for op, _ in c.calls)
        assert session.tools.call("finish", dict(summary="synthetic only")).success
    finally:
        if session:
            session.close()
        host.stop()
        service.close()


def test_real_model_matches_exported_pear_tcp_without_hardware():
    config = os.environ.get("I2RT_OFFLINE_STATION_CONFIG")
    if not config:
        pytest.skip("station assets required; set I2RT_OFFLINE_STATION_CONFIG for offline validation")
    b = I2rtPreviewBackend(config, SimpleNamespace(mode="recorded"), episode_id="offline-tcp")
    samples = b.kinematics.tcp["reference_samples"]
    assert len(samples) == 198
    for i, s in enumerate(samples):
        got = b.kinematics.fk_matrix(s["arm"], s["joints"])
        np.testing.assert_allclose(got, s["world_tcp"], atol=1e-8, rtol=0)
        if i % 18 == 0:
            seed = np.asarray(s["joints"]).copy()
            seed[5] += 0.01
            result = b.kinematics.ik(s["arm"], pose_fields(np.array(s["world_tcp"])), seed, max_joint_delta=0.35)
            actual = b.kinematics.fk_matrix(s["arm"], result["joints"])
            expected = np.array(s["world_tcp"])
            assert np.linalg.norm(actual[:3, 3] - expected[:3, 3]) <= b.kinematics.position_accept_m
            assert (
                Rotation.from_matrix(actual[:3, :3] @ expected[:3, :3].T).magnitude()
                <= b.kinematics.orientation_accept_rad
            )
    b.close()
