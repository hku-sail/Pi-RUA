"""No-hardware contracts, real HTTP prepared session and bounded kinematics."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy", minversion="1.16", reason="Install the i2rt-perception extra for kinematics tests")

import yaml
from fastapi.testclient import TestClient

from pi_rua.core.contracts import ArmCommand, JointCommand, JointTarget, Pose, PoseCommand, RequestRejected
from pi_rua.core.resolver import resolve_harness
from pi_rua.embodied.planning.provider import PlanningRequest
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.envs.adapters import load_integration
from pi_rua.envs.adapters.i2rt.backend import I2rtPreviewBackend
from pi_rua.envs.adapters.i2rt.geometry import StationGeometry
from pi_rua.envs.adapters.i2rt.server import make_service, router_for
from pi_rua.envs.adapters.i2rt.sources import SupportedCaptureSource
from pi_rua.runtime.artifacts.assets import freeze_assets
from pi_rua.runtime.transport.hosting import HttpServer, create_app

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def rig(tmp_path):
    axes = ("0 0 1", "0 1 0", "0 1 0", "1 0 0", "0 1 0", "0 0 1")
    joints = []
    for i, axis in enumerate(axes, 1):
        parent = "base" if i == 1 else f"link{i - 1}"
        child = "gripper" if i == 6 else f"link{i}"
        joints.append(
            f'<joint name="joint{i}" type="revolute"><parent link="{parent}"/>'
            f'<child link="{child}"/><origin xyz="0.07 0 0.06"/><axis xyz="{axis}"/>'
            '<limit lower="-2.8" upper="2.8" velocity="1"/></joint>'
        )
    arm = tmp_path / "arm.urdf"
    arm.write_text('<robot name="synthetic">' + "".join(joints) + "</robot>")
    station = tmp_path / "station.urdf"
    station.write_text(
        '<robot name="synthetic">'
        + "".join(
            f'<joint name="{n}" type="fixed"><parent link="{a}"/><child link="{b}"/><origin xyz="{xyz}"/></joint>'
            for n, a, b, xyz in [
                ("top_camera_joint", "left_base", "top_camera", "0 -0.305 1"),
                ("right_base_joint", "left_base", "right_base", "0 -0.61 0"),
                ("left_camera_joint", "left_gripper", "left_camera", "0 0.03 0.05"),
                ("right_camera_joint", "right_gripper", "right_camera", "0 0.03 0.05"),
            ]
        )
        + "</robot>"
    )
    geo = StationGeometry(arm, station)
    candidate = tmp_path / "candidate.json"
    candidate.write_text(
        json.dumps(
            dict(
                mounts_A_train=dict(
                    status="candidate_only_not_for_motion",
                    head=dict(matrix=geo.head.tolist()),
                    mounts={n: dict(matrix=t.tolist()) for n, t in geo.mounts.items()},
                    assumptions=[],
                    train_labels=[],
                )
            )
        )
    )
    spec = dict(
        path=candidate.name,
        model="mounts_A_train",
        model_sha256=geo.hashes,
        sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
    )
    config = tmp_path / "station.json"
    config.write_text(
        json.dumps(
            dict(
                arm_urdf=arm.name,
                station_urdf=station.name,
                profile=dict(width=848, height=480, fps=30),
                perception_candidate=spec,
            )
        )
    )
    q = {n: [0.1, 0.4, -0.6, 0.2, 0.3, -0.1] for n in ("left", "right")}
    poses = geo.cameras(q)
    manifest = dict(
        snapshot_id="saved",
        captured_at=10.0,
        state=dict(metadata=dict(measured_joints_rad=q)),
        cameras={
            n: dict(
                image_size=[480, 848],
                intrinsic_K=[[450.0, 0.0, 424.0], [0.0, 450.0, 240.0], [0.0, 0.0, 1.0]],
                T_world_from_optical=t.tolist(),
                calibration=dict(
                    status="valid",
                    model_sha256=geo.hashes,
                    perception_candidate=dict(sha256=spec["sha256"], model="mounts_A_train", motion_approved=False),
                ),
            )
            for n, t in poses.items()
        },
    )
    images = {n: np.zeros((480, 848, 3), dtype=np.uint8) for n in poses}
    source = SimpleNamespace(mode="recorded", read=lambda: (copy.deepcopy(manifest), images))
    backend = I2rtPreviewBackend(config, source, episode_id="test-i2rt")
    return SimpleNamespace(backend=backend, config=config, manifest=manifest, images=images, geometry=geo, q=q)


def initialize(rig):
    rig.backend.capture()
    return rig.backend


def test_720_profile_uses_exact_recorded_dimensions(rig):
    config = json.loads(rig.config.read_text())
    config["profile"] = dict(width=1280, height=720, fps=30)
    rig.config.write_text(json.dumps(config))
    for camera in rig.manifest["cameras"].values():
        camera["image_size"] = [720, 1280]
    images = {name: np.zeros((720, 1280, 3), dtype=np.uint8) for name in rig.images}
    source = SimpleNamespace(mode="recorded", read=lambda: (copy.deepcopy(rig.manifest), images))
    backend = I2rtPreviewBackend(rig.config, source, episode_id="test-720")
    backend.capture()
    assert backend.description.metadata["camera_profile"] == config["profile"]
    images["head"] = np.zeros((480, 848, 3), dtype=np.uint8)
    with pytest.raises(RequestRejected, match="configured image size"):
        backend.capture()


def command(rig, delta=0.02):
    q = np.array(rig.q["left"])
    q[5] += delta
    return JointCommand(arms=dict(left=JointTarget(joints=q.tolist(), gripper=0.0)))


def test_registration_is_lazy_and_source_constructor_has_no_hardware_access(rig, monkeypatch):
    import builtins

    original = builtins.__import__

    def guarded(name, *a, **k):
        if name.split(".")[0] in ("can", "pyrealsense2", "i2rt"):
            raise AssertionError(f"Unexpected hardware import: {name}")
        return original(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", guarded)
    spec = load_integration("i2rt").get_integration_spec()
    assert spec.name == "i2rt" and not spec.allow_automatic_retry
    assert "plan_motion" in spec.eval_tool_names
    # Registration is shared; session mode/harness gates actual motion tools.
    assert {"move", "hold", "grasp", "release"} <= set(spec.eval_tool_names)
    source = SupportedCaptureSource({}, ".", "unused", supported_arms=True)
    assert source.count == 0
    with pytest.raises(ValueError):
        SupportedCaptureSource({}, ".", "unused")
    initialize(rig)
    assert rig.backend.read_state().metadata["historical"]


def test_kinematics_fk_ik_roundtrip_and_unreachable(rig):
    b = initialize(rig)
    k = b.kinematics
    for arm in ("left", "right"):
        q = np.array(rig.q[arm]) + [0.03, -0.02, 0.02, 0, 0.02, -0.03]
        np.testing.assert_allclose(k.fk_matrix(arm, q), rig.geometry.bases[arm] @ rig.geometry.flange(q), atol=1e-10)
        target = k.fk(arm, q)
        answer = k.ik(arm, target, rig.q[arm])
        assert answer["position_error_m"] < 1e-4
        assert answer["orientation_error_rad"] < 1e-3
        assert not answer["execution_allowed"]
    with pytest.raises(RequestRejected, match="IK_(POSE_RESIDUAL|JOINT_BOUNDARY|SEARCH_EXHAUSTED)"):
        k.ik("left", Pose(position=[9.0, 9.0, 9.0], quaternion=[1.0, 0.0, 0.0, 0.0]), rig.q["left"])
    for bad in ([0] * 5, [float("nan")] * 6):
        with pytest.raises(RequestRejected):
            k.fk("left", bad)
    assert np.isfinite(k.fk_matrix("left", [3.0] * 6)).all()
    with pytest.raises(RequestRejected):
        k.check("left", [3.0] * 6)


def test_preview_bounds_holds_other_arm_and_does_not_change_state(rig):
    b = initialize(rig)
    before = b.read_state().model_dump()
    plan = b.preview_commands([command(rig), command(rig, -0.01)])
    assert plan["valid"] and not plan["collision_checked"] and not plan["execution_allowed"]
    assert plan["duration_s"] > 0
    for sample in plan["trajectory"]:
        for arm, row in sample["arms"].items():
            assert np.max(np.abs(row["velocity_rad_s"])) <= 0.1 + 1e-10
            assert np.max(np.abs(row["acceleration_rad_s2"])) <= 0.2 + 1e-10
            if arm == "right":
                np.testing.assert_allclose(row["joints"], rig.q[arm])
    after = b.read_state().model_dump()
    before["metadata"].pop("observation_age_s")
    after["metadata"].pop("observation_age_s")
    assert before == after
    assert plan["trajectory"][-1]["arms"]["left"]["joints"] == command(rig, -0.01).arms["left"].joints
    q = np.array(rig.q["left"])
    q[5] += 0.01
    pose = b.kinematics.fk("left", q)
    assert b.preview_commands([PoseCommand(arms=dict(left=ArmCommand(pose=pose, gripper=0.0)))])["valid"]


def test_bad_targets_and_all_execution_paths_rejected(rig):
    b = initialize(rig)
    for handler in (b.step_pose, b.step_joints, b.step_native):
        with pytest.raises(RequestRejected, match="disabled"):
            handler(command(rig))
    bad = command(rig)
    bad.arms["left"].gripper = 1.0
    with pytest.raises(RequestRejected, match="Gripper"):
        b.preview_commands([bad])
    with pytest.raises(RequestRejected):
        b.validate_commands([command(rig)], "execute")
    with pytest.raises(RequestRejected):
        b.plan(PlanningRequest(operation="fk", expected_state_version=1, arm="left", joints=rig.q["left"]))
    rig.manifest["snapshot_id"] = "next"
    b.capture()
    assert b.read_state().state_version == 1
    with pytest.raises(RequestRejected):
        b.plan(PlanningRequest(operation="fk", expected_state_version=0, arm="left", joints=rig.q["left"]))
    b.close()
    with pytest.raises(RequestRejected):
        b.capture()


@pytest.mark.parametrize("damage", ["profile", "pose", "candidate", "joints"])
def test_capture_rejects_mismatched_calibration(rig, damage):
    if damage == "profile":
        rig.manifest["cameras"]["head"]["image_size"] = [480, 640]
    if damage == "pose":
        rig.manifest["cameras"]["left_wrist"]["T_world_from_optical"][0][3] += 0.01
    if damage == "candidate":
        rig.manifest["cameras"]["head"]["calibration"]["perception_candidate"]["sha256"] = "bad"
    if damage == "joints":
        rig.manifest["state"]["metadata"]["measured_joints_rad"]["left"][0] = float("nan")
    with pytest.raises(RequestRejected):
        rig.backend.capture()


def test_http_planning_identity_and_execution_denial(rig, tmp_path):
    service = make_service(rig.backend, tmp_path / "service")
    with TestClient(create_app(router_for(service))) as client:
        info = client.get("/info").json()
        assert "motion" not in info["capabilities"]

        def post(path, payload, seq):
            return client.post(
                "/" + path,
                json=dict(identity=dict(episode_id="test-i2rt", request_id=f"r{seq}", sequence=seq), payload=payload),
            )

        reply = post("planning", dict(operation="fk", expected_state_version=0, arm="left", joints=rig.q["left"]), 1)
        assert reply.status_code == 200, reply.text
        assert not reply.json()["motion_enabled"]
        rejected = post(
            "planning", dict(operation="fk", expected_state_version=99, arm="left", joints=rig.q["left"]), 2
        )
        assert rejected.status_code == 422
        rejected = post("steps", dict(command=command(rig).model_dump(mode="json"), expected_state_version=0), 3)
        assert rejected.status_code == 422
        assert rejected.json()["error"]["execution_status"] == "not_started"
        assert rig.backend.read_state().native_steps == 0
    service.close()


def test_full_prepared_session_retains_planning_tool(rig, tmp_path):
    from pi_rua.interfaces.config import AgentConfig, SessionConfig
    from pi_rua.interfaces.session import Session

    protocol = yaml.safe_load((ROOT / "configs/protocols/i2rt_manipulation.yaml").read_text())
    for name in ("move", "grasp", "release", "hold"):
        protocol["mcp_tools"][name] = False
    resolved = resolve_harness(protocol, tool_registry=default_tool_config_registry())
    bundle = tmp_path / "bundle"
    freeze_assets(resolved, workspace_root=ROOT, run_dir=bundle)
    service = make_service(rig.backend, tmp_path / "service")
    host = HttpServer(create_app(router_for(service)))
    session = None
    try:
        host.start_background()
        session = Session(
            SessionConfig(
                integration="i2rt",
                agent=AgentConfig(model="offline-test-no-model-calls", reasoning_effort="high"),
                harness_spec=bundle / "resolved_harness.json",
                env_url=f"http://127.0.0.1:{host.server_port}",
                no_sam3=True,
                output_dir=tmp_path / "sessions",
            )
        ).start()
        names = {t["name"] for t in session.tools.list()}
        assert names == {
            "view_env_state",
            "capture_scene",
            "locate",
            "crop_zoom",
            "plan_motion",
            "finish",
            "read_skill",
        }
        prompt = session.prompt
        core = (ROOT / "context/prompts/domains/manipulation_common_core.md").read_text()
        assert core.strip() in prompt.system
        core_sections = [s for s in prompt.sections if s.layer == "domain_core"]
        assert len(core_sections) == 1
        assert core_sections[0].sha256 == hashlib.sha256(core.encode()).hexdigest()
        assert "Execution is disabled." in prompt.system
        assert "there is no status argument" in " ".join(prompt.system.split())
        assert prompt.system.index(protocol["prompts"]["hint"]) > prompt.system.index(core.strip())
        result = session.tools.call(
            "plan_motion",
            dict(operation="preview", expected_state_version=0, commands=[command(rig).model_dump(mode="json")]),
        )
        assert result.success, result.error
        assert result.extra["execution_allowed"] is False
        done = session.tools.call("finish", dict(summary="Offline review only"))
        assert done.success, done.error
        assert done.extra["outcome"]["task_success"] is None
        assert "848x480" in session.prompt.system
    finally:
        if session:
            session.close()
        host.stop()
        service.close()


def test_i2rt_completion_tools_follow_tagged_codex_contract():
    from types import SimpleNamespace

    from pi_rua.core.tool_contracts import TOOL_TAG_MAIN_AGENT_ONLY
    from pi_rua.envs.adapters.i2rt.perception_session import PerceptionCompletion
    from pi_rua.envs.adapters.i2rt.session import PreviewCompletion
    from pi_rua.runtime.agents.codex.agent import _completion_tools_from_metadata

    for provider in (PreviewCompletion, PerceptionCompletion):
        definitions = {tool.name: tool for tool in provider.declared_tool_defs_static()}
        assert _completion_tools_from_metadata(SimpleNamespace(tools=definitions), None) == ("finish",)
        assert TOOL_TAG_MAIN_AGENT_ONLY in definitions["finish"].metadata.tags
