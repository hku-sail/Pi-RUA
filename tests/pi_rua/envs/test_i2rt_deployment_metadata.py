"""Deployment approval, frozen model input and live controller timing agree."""

import copy
import json

import pytest
import yaml
from tests.pi_rua.envs.test_i2rt_command_bridge import BridgeClient, bridge_for
from tests.pi_rua.envs.test_i2rt_integration import ROOT
from tests.pi_rua.envs.test_i2rt_integration import rig as rig
from tests.pi_rua.envs.test_i2rt_manipulation import manipulation_rig

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.resolver import resolve_harness
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.envs.adapters.i2rt.server import make_service, router_for
from pi_rua.interfaces.config import AgentConfig, SessionConfig
from pi_rua.interfaces.session import Session
from pi_rua.runtime.artifacts.assets import freeze_assets
from pi_rua.runtime.transport.hosting import HttpServer, create_app


def approve(fixture):
    cfg = json.loads(fixture.config.read_text())
    spec = cfg["perception_candidate"]
    spec["operational_validation"] = dict(
        status="validated_for_manipulation",
        basis="operator_confirmed_batch_experiments",
        confirmed_on="2026-12-01",
        calibration_sha256=spec["sha256"],
    )
    fixture.config.write_text(json.dumps(cfg))
    calibration = fixture.geometry.apply_perception_candidate(spec, fixture.config.parent)
    for frame in fixture.manifest["cameras"].values():
        frame["calibration"]["perception_candidate"] = copy.deepcopy(calibration)
        frame["calibration"]["accuracy_validated"] = True
    return spec, calibration


def test_approval_changes_status_not_extrinsic_matrices_and_is_hash_bound(rig):
    cfg = json.loads(rig.config.read_text())
    artifact = rig.config.parent / cfg["perception_candidate"]["path"]
    before = artifact.read_bytes()
    head, mounts = rig.geometry.head.copy(), copy.deepcopy(rig.geometry.mounts)
    spec, cal = approve(rig)
    assert cal["motion_approved"] is True and cal["accuracy_validated"] is True
    assert cal["status"] == "validated_for_manipulation"
    assert "assumptions" not in cal  # Historical fitting notes are not current deployment restrictions.
    assert artifact.read_bytes() == before
    import numpy as np

    np.testing.assert_array_equal(head, rig.geometry.head)
    for side in mounts:
        np.testing.assert_array_equal(mounts[side], rig.geometry.mounts[side])
    spec["operational_validation"]["calibration_sha256"] = "wrong"
    with pytest.raises(ValueError, match="validation record"):
        rig.geometry.apply_perception_candidate(spec, rig.config.parent)


def test_real_session_prompt_uses_approved_calibration_and_current_motion_caps(rig, tmp_path):
    approve(rig)
    backend, fake = manipulation_rig(rig)
    bridge, robot = bridge_for(fake, tmp_path)
    backend.controller = BridgeClient(bridge)
    # Deliberately do NOT call read_state first: this reproduces the stale frozen description.
    service = make_service(backend, tmp_path / "service", "Place the egg in the bowl")
    info = service.info()
    assert info.environment.metadata["max_velocity_rad_s"] == [0.5] * 6
    assert info.environment.metadata["max_acceleration_rad_s2"] == 1
    assert info.environment.metadata["max_jerk_rad_s3"] == 5
    assert info.environment.control_frequency_hz == 50
    config = yaml.safe_load((ROOT / "configs/protocols/i2rt_manipulation.yaml").read_text())
    freeze_assets(
        resolve_harness(config, tool_registry=default_tool_config_registry()),
        workspace_root=ROOT,
        run_dir=tmp_path / "bundle",
    )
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
        prompt = session.prompt.system
        assert "candidate_only_not_for_motion" not in prompt
        assert '"motion_approved":false' not in prompt
        assert '"motion_approved":true' in prompt
        assert "validated_for_manipulation" in prompt
        assert '"max_velocity_rad_s":[0.5,0.5,0.5,0.5,0.5,0.5]' in prompt
        assert '"max_acceleration_rad_s2":1.0' in prompt
        assert '"max_jerk_rad_s3":5.0' in prompt
        assert "available_skills" in prompt
        assert '"max_ik_joint_delta_rad":1.0' in prompt
        assert '"simultaneous_arm_motion":true' in prompt
        assert "Execute one arm at a time" not in prompt
        move = next(t for t in session.tools.list() if t["name"] == "move")
        assert "Only one arm may move" not in move["description"]
        assert "One or both arms may move" in move["description"]
        planning = next(t for t in session.tools.list() if t["name"] == "plan_motion")
        assert "$ref" not in json.dumps(planning)
        assert "move" in planning["input_schema"]["properties"]
        state = backend.read_state()
        xyz = list(state.arms["left"].control_pose.position)
        xyz[0] += 0.002
        result = session.tools.call(
            "plan_motion",
            dict(
                operation="preview",
                expected_state_version=state.state_version,
                move=dict(targets=[dict(arm="left", position=xyz)], profile="approach", position_tolerance_m=0.001),
            ),
        )
        assert result.success, result.error
        assert session.tools.call("capture_scene", dict(cameras=["head", "left_wrist", "right_wrist"])).success
        assert not robot.calls
    finally:
        if session:
            session.close()
        host.stop()
        service.close()


def test_approved_capture_rejects_stale_or_tampered_status(rig):
    approve(rig)
    backend, _ = manipulation_rig(rig)
    try:
        backend.capture()
        for field, value in [
            ("motion_approved", False),
            ("accuracy_validated", False),
            ("status", "candidate_only_not_for_motion"),
        ]:
            cal = rig.manifest["cameras"]["head"]["calibration"]["perception_candidate"]
            old = cal[field]
            cal[field] = value
            with pytest.raises(RequestRejected, match="provenance"):
                backend.capture()
            cal[field] = old
    finally:
        backend.close()
