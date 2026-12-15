"""Perception geometry and the non-motion hardware boundary, without devices."""

import hashlib
import json
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from pi_rua.core.contracts import RequestRejected
from pi_rua.embodied.perception.frames import CameraFrame
from pi_rua.envs.adapters.i2rt.commission import checked_stationary_joints
from pi_rua.envs.adapters.i2rt.geometry import StationGeometry
from pi_rua.envs.adapters.i2rt.joints import read_disabled_position, read_register
from pi_rua.envs.adapters.i2rt.replay import RecordedScene
from pi_rua.envs.services.environment.snapshots import CapturedObservation, SnapshotStore
from pi_rua.runtime.artifacts.store import ArtifactStore


def test_candidate_override_preserves_fk_and_rejects_invalid_transforms(tmp_path):
    g = StationGeometry.__new__(StationGeometry)
    g.hashes = {"arm_urdf": "arm", "station_urdf": "station"}
    g.bases = {s: np.eye(4) for s in ("left", "right")}
    flange = np.eye(4)
    flange[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    g.flange = lambda q, arm=None: flange
    mount = np.eye(4)
    mount[0, 3] = 0.1
    candidate = dict(
        status="candidate_only_not_for_motion",
        assumptions=[],
        train_labels=["A0"],
        head={"matrix": np.eye(4).tolist()},
        mounts={s: {"matrix": mount.tolist()} for s in g.bases},
    )
    path = tmp_path / "candidate.json"
    spec = dict(path=path.name, model="test", model_sha256=g.hashes.copy())

    def save():
        path.write_text(json.dumps({"test": candidate}))
        spec["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    save()
    metadata = g.apply_perception_candidate(spec, tmp_path)
    assert not metadata["motion_approved"] and not metadata["accuracy_validated"]
    poses = g.cameras({"left": [0] * 6, "right": [0] * 6})
    np.testing.assert_allclose(poses["left_wrist"][:3, 3], [0, 0.1, 0])
    assert set(g.cameras()) == {"head"}
    spec["sha256"] = "wrong"
    with pytest.raises(ValueError, match="hash mismatch"):
        g.apply_perception_candidate(spec, tmp_path)
    candidate["mounts"]["right"]["matrix"][0][0] = -1
    save()
    with pytest.raises(ValueError, match="rigid transforms"):
        g.apply_perception_candidate(spec, tmp_path)
    np.testing.assert_allclose(g.mounts["right"], mount)  # Failure is atomic.


def message(data, mid=1):
    return SimpleNamespace(data=bytearray(data), arbitration_id=mid + 16, is_extended_id=False, is_error_frame=False)


def test_register_filters_foreign_response_and_only_reads():
    pytest.importorskip("can")
    bus = Mock()
    bus.recv.side_effect = [
        message([2, 0, 51, 81] + list(struct.pack("<f", 9.0)), 2),
        message([1, 0, 51, 81] + list(struct.pack("<f", 0.25))),
    ]
    assert read_register(bus, 1, 81) == 0.25
    request = bus.send.call_args.args[0]
    assert request.arbitration_id == 0x7FF
    assert list(request.data) == [1, 0, 51, 81, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        read_register(bus, 1, 10)


def test_nonfinite_register_not_accepted_as_position():
    pytest.importorskip("can")
    bus = Mock()
    bus.recv.return_value = message([1, 0, 51, 81, 255, 255, 255, 255])
    with pytest.raises(ValueError, match="nonfinite"):
        read_register(bus, 1, 81)


def test_disable_mode_only_sends_disable_and_requires_disabled_feedback():
    pytest.importorskip("can")
    bus = Mock()
    bus.recv.side_effect = [None, message([1, 128, 0, 0, 0, 0, 25, 25])]
    q = read_disabled_position(bus, 1, 12.5)
    assert abs(q) < 0.0002
    request = bus.send.call_args.args[0]
    assert request.arbitration_id == 1 and list(request.data) == [255] * 7 + [253]
    bus.recv.side_effect = [None, message([17, 128, 0, 0, 0, 0, 25, 25])]
    with pytest.raises(RuntimeError, match="disabled state"):
        read_disabled_position(bus, 1, 12.5)


def test_joint_bracket_rejects_motion_and_stale_samples():
    geo = SimpleNamespace(normalize_joints=lambda q: np.asarray(q))
    a = dict(started_monotonic_s=1.0, ended_monotonic_s=1.01, raw_joints_rad={"left": [0.0] * 6, "right": [0.0] * 6})
    b = dict(started_monotonic_s=1.04, ended_monotonic_s=1.05, raw_joints_rad={"left": [0.001] * 6, "right": [0.0] * 6})
    assert checked_stationary_joints(a, b, geo)[1]["max_joint_delta_rad"] == 0.001
    b["raw_joints_rad"]["left"][0] = 0.01
    with pytest.raises(ValueError, match="moved"):
        checked_stationary_joints(a, b, geo)
    b["ended_monotonic_s"] = 2.0
    with pytest.raises(ValueError, match="too long"):
        checked_stationary_joints(a, b, geo)


def test_actual_locate_on_persisted_snapshot_and_missing_extrinsic(tmp_path):
    store = ArtifactStore(tmp_path)
    k = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1.0]])
    t = np.eye(4)
    t[0, 3] = 0.2
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    cameras = {
        "head": CameraFrame(rgb, intrinsic_K=k, T_world_from_optical=np.eye(4)),
        "left_wrist": CameraFrame(rgb, intrinsic_K=k, T_world_from_optical=t),
        "right_wrist": CameraFrame(rgb, intrinsic_K=k),
    }
    manifest = SnapshotStore(store).publish(CapturedObservation("test", 0, 1.0, {}, cameras))
    (tmp_path / "snapshot.json").write_text(json.dumps(manifest))
    for n in cameras:
        Image.fromarray(np.full((100, 100), 255, dtype=np.uint8)).save(tmp_path / f"{n}-valid.png")
    store.close()
    scene = RecordedScene(tmp_path)
    try:
        args = dict(
            method="triangulate",
            observations=[{"camera": "head", "pixel": [50, 50]}, {"camera": "left_wrist", "pixel": [50, 30]}],
        )
        result = scene.locate(**args).extra
        assert result["geometry"]["valid"]
        np.testing.assert_allclose(result["geometry"]["point_xyz"], [0, 0, 1], atol=1e-8)
        args["observations"][1]["camera"] = "right_wrist"
        with pytest.raises(RequestRejected):
            scene.locate(**args)
        args["observations"][1] = {"camera": "left_wrist", "pixel": [-1, 20]}
        with pytest.raises(RequestRejected, match="valid region"):
            scene.locate(**args)
    finally:
        scene.close()


def test_sdk_inverse_distortion_rectification_without_hardware():
    rs = pytest.importorskip("pyrealsense2")
    pytest.importorskip("cv2")
    from pi_rua.envs.adapters.i2rt.cameras import rectification_map

    intr = rs.intrinsics()
    intr.width = 64
    intr.height = 48
    intr.fx = 39.0
    intr.fy = 39.0
    intr.ppx = 32.0
    intr.ppy = 24.0
    intr.model = rs.distortion.inverse_brown_conrady
    intr.coeffs = [-0.053, 0.057, 0.0008, -0.0005, -0.019]
    result = rectification_map(rs, intr)
    assert result["check"]["sdk_ray_error_max_px"] < 0.05
    assert result["valid"][24, 32]


def test_checkerboard_pose_and_cross_projection_use_optical_from_board():
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    from pi_rua.envs.adapters.i2rt.checkerboard import cross_project, fit_board, rotation_deg

    points = np.zeros((88, 3), dtype=np.float64)
    points[:, :2] = np.mgrid[:11, :8].T.reshape(-1, 2) * 0.015
    k = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1.0]])
    r = np.array([0.25, -0.1, 0.05])
    t = np.array([-0.05, -0.03, 0.7])
    pixels = cv2.projectPoints(points, r, t, k, None)[0].reshape(-1, 2)
    recovered, quality = fit_board(points, pixels, k)
    assert quality["rms_px"] < 1e-5
    np.testing.assert_allclose(recovered[:3, 3], t, atol=1e-6)
    assert rotation_deg(recovered[:3, :3].T @ cv2.Rodrigues(r)[0]) < 1e-4
    world_from_camera = np.eye(4)
    world_from_camera[:3, :3] = cv2.Rodrigues(np.array([0.1, 0.2, -0.3]))[0]
    world_from_camera[:3, 3] = [0.2, -0.3, 0.1]
    world_from_board = world_from_camera @ recovered
    projected, errors = cross_project(points, world_from_board, world_from_camera, k, pixels)
    np.testing.assert_allclose(projected, pixels, atol=1e-5)
    assert max(errors) < 1e-5
    bad_camera = world_from_camera.copy()
    bad_camera[:3, 3] += world_from_camera[:3, :3] @ [0.05, 0, 0]
    assert np.median(cross_project(points, world_from_board, bad_camera, k, pixels)[1]) > 20
    bad_camera[:3, 3] += world_from_camera[:3, :3] @ [0, 0, 2]
    assert cross_project(points, world_from_board, bad_camera, k, pixels) == (None, None)
