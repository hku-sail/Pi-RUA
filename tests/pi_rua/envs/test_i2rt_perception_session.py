import json

import numpy as np
import pytest
from PIL import Image

from pi_rua.embodied.perception.frames import CameraFrame
from pi_rua.envs.adapters.i2rt.perception_session import (
    ALLOWED_TOOLS,
    PerceptionEpisode,
    build_toolkit,
)
from pi_rua.envs.services.environment.snapshots import (
    CapturedObservation,
    SnapshotStore,
)
from pi_rua.runtime.artifacts.store import ArtifactStore


@pytest.fixture(params=[640, 848])
def perception(tmp_path, request):
    width = request.param
    source = tmp_path / "capture"
    raw = ArtifactStore(source)
    k = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
    frames = {}
    for name, x in (("head", 0), ("left_wrist", 0.1), ("right_wrist", -0.1)):
        t = np.eye(4)
        t[0, 3] = x
        frames[name] = CameraFrame(
            np.zeros((480, width, 3), dtype=np.uint8),
            intrinsic_K=k,
            T_world_from_optical=t,
            calibration=dict(status="valid", perception_candidate=dict(model="mounts_A_train", motion_approved=False)),
        )
        mask = np.full((480, width), 255, dtype=np.uint8)
        mask[0, 0] = 0
        Image.fromarray(mask).save(source / f"{name}-valid.png")
    manifest = SnapshotStore(raw).publish(CapturedObservation("test", 0, 1.0, dict(native_steps=0), frames))
    (source / "snapshot.json").write_text(json.dumps(manifest))
    raw.close()
    output = tmp_path / "session"
    store = ArtifactStore(output)
    episode = PerceptionEpisode(output, store, lambda index: source, max_captures=1, image_size=(480, width))
    toolkit = build_toolkit(episode)
    try:
        yield episode, toolkit
    finally:
        episode.close()
        store.close()


def call(toolkit, name, **arguments):
    return toolkit.execute_tool(name, arguments)


def test_capture_rejects_resolution_different_from_station_config(perception):
    ep, toolkit = perception
    ep.image_size = (480, 848 if ep.image_size[1] == 640 else 640)
    result = call(toolkit, "capture_scene")
    assert not result.success
    assert not ep.scenes


def test_model_observation_tools_and_no_motion_surface(perception):
    ep, toolkit = perception
    assert set(toolkit.get_tool_names()) == ALLOWED_TOOLS
    for name in ("move", "grasp", "release", "exec_command", "shell", "write_file"):
        assert not call(toolkit, name).success
    captured = call(toolkit, "capture_scene")
    assert captured.success and len(captured.images) == 3
    assert not call(toolkit, "capture_scene").success  # Bounded hardware access.
    sid = captured.extra["snapshot_id"]
    crop = call(toolkit, "crop_zoom", snapshot_id=sid, camera="head", box_xyxy=[300, 220, 340, 260], draw_grid=True)
    assert crop.success and len(crop.images) == 1
    assert crop.extra["crop_box_xyxy"] == [300, 220, 340, 260]
    assert call(toolkit, "view_env_state").extra["snapshot_id"] == sid
    bad = call(
        toolkit,
        "locate",
        snapshot_id=sid,
        method="triangulate",
        observations=[dict(camera="head", pixel=[0, 0]), dict(camera="left_wrist", pixel=[240, 280])],
    )
    assert not bad.success and "valid region" in bad.error
    assert ep.submission is None


def test_submission_requires_real_valid_geometry_and_matching_projection(perception):
    ep, toolkit = perception
    assert not call(
        toolkit,
        "finish",
        status="localized",
        object_name="egg",
        feature="mark",
        limitations="candidate calibration",
        locate_record_id="invented",
        project_record_id="invented",
    ).success
    sid = call(toolkit, "capture_scene").extra["snapshot_id"]
    tri = call(
        toolkit,
        "locate",
        method="triangulate",
        snapshot_id=sid,
        observations=[dict(camera="head", pixel=[240, 320]), dict(camera="left_wrist", pixel=[240, 280])],
    )
    assert tri.success and tri.extra["geometry"]["valid"]
    np.testing.assert_allclose(tri.extra["geometry"]["point_xyz"], [0, 0, 1], atol=1e-9)
    wrong = call(
        toolkit,
        "locate",
        method="project",
        snapshot_id=sid,
        points_xyz=[[0.1, 0, 1]],
        cameras=["head", "left_wrist", "right_wrist"],
    )
    args = dict(
        status="localized",
        object_name="egg",
        feature="mark",
        limitations="synthetic geometry only",
        locate_record_id=tri.extra["perception_record_id"],
    )
    assert not call(toolkit, "finish", **args, project_record_id=wrong.extra["perception_record_id"]).success
    projected = call(
        toolkit,
        "locate",
        method="project",
        snapshot_id=sid,
        points_xyz=[tri.extra["geometry"]["point_xyz"]],
        cameras=["head", "left_wrist", "right_wrist"],
    )
    submitted = call(toolkit, "finish", **args, project_record_id=projected.extra["perception_record_id"])
    assert submitted.success and ep.finished
    assert ep.submission["accuracy_validated"] is False
    assert not call(toolkit, "capture_scene").success


def test_inconclusive_does_not_claim_localization(perception):
    ep, toolkit = perception
    result = call(
        toolkit,
        "finish",
        status="inconclusive",
        object_name="egg",
        feature="",
        limitations="Cannot identify a shared feature",
    )
    assert result.success and ep.submission["status"] == "inconclusive"
    assert "point_xyz" not in ep.submission


def test_failed_capture_attempts_are_bounded_and_have_unique_output_indices(perception):
    ep, toolkit = perception
    attempts = []
    ep.max_captures = 2

    def fail_capture(index):
        attempts.append(index)
        raise ValueError("Camera unavailable")

    ep._capture = fail_capture
    assert not call(toolkit, "capture_scene").success
    assert not call(toolkit, "capture_scene").success
    result = call(toolkit, "capture_scene")
    assert not result.success and "limit" in result.error
    assert attempts == [0, 1]
