import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

from pi_rua.core.spec import LocateToolConfig, ResolvedLocateToolConfig
from pi_rua.embodied.perception.epipolar import _visible_ray_segment, correspondence_guide
from pi_rua.embodied.perception.triangulation import triangulate
from pi_rua.envs.services.environment.snapshots import CameraFrame


class EpipolarGuidanceTests(unittest.TestCase):
    def test_rectangular_cameras_match_known_world_point(self):
        k = np.array([[80, 0, 25], [0, 100, 45], [0, 0, 1]])
        second_pose = np.eye(4)
        second_pose[:3, 3] = [0.2, 0, 0]
        frames = [CameraFrame(np.zeros((90, 60, 3), np.uint8), intrinsic_K=k, T_world_from_optical=t)
                  for t in (np.eye(4), second_pose)]
        # Rectangular 60x90 (W=60, H=90): world point (0.1, 0.05, 1.0) -> cam1 [x=33, y=50], cam2 [x=17, y=50]
        obs = [{"camera": "first", "pixel": [33, 50]}, {"camera": "second", "pixel": [17, 70]}]
        invalid = triangulate(frames, [o["pixel"] for o in obs])
        guide = correspondence_guide(frames, obs, invalid)
        self.assertEqual(guide["segment_xy"], [[0, 50], [33, 50]])
        self.assertEqual(guide["target_camera"], "second")
        valid = triangulate(frames, [[33, 50], [17, 50]])
        self.assertTrue(valid["valid"])
        self.assertIsNone(correspondence_guide(frames, obs, valid))
        self.assertIsNone(correspondence_guide([frames[0]] * 2, obs, invalid))
        self.assertIsNone(correspondence_guide(frames + [frames[0]], obs, invalid))
        self.assertNotIn("point_xyz", invalid)

    def test_opt_in_preview_reads_two_rgb_views_without_depth_or_world_point(self):
        from pi_rua.core.contracts import RequestRejected
        from pi_rua.core.spec import PresentationPolicy
        from pi_rua.embodied.perception.provider import SceneTools, tool_specs
        from pi_rua.runtime.context.projection import ModelPayloadProjector

        views = ["a", "b"]
        def locate_schema(methods):
            specs = tool_specs(views, segmentation_enabled=False, depth_cameras=[], allowed_locate_methods=methods)
            return next(spec for spec in specs if spec.name == "locate").input_schema["properties"]
        self.assertNotIn("target_camera", locate_schema(["triangulate"]))
        self.assertNotIn("target_camera", locate_schema(None))
        self.assertIn("epipolar", locate_schema(["triangulate", "epipolar"])["method"]["enum"])
        k = np.array([[80, 0, 25], [0, 100, 45], [0, 0, 1]])
        poses = [np.eye(4), np.eye(4)]
        poses[1][0, 3] = .2
        raw = BytesIO()
        Image.new("RGB", (60, 90)).save(raw, format="PNG")
        mirror = Mock()
        mirror.store.read_bytes.return_value = raw.getvalue()
        mirror.mirror_ref.side_effect = lambda ref: {"artifact_id": ref}
        cameras = [SimpleNamespace(name=n, has_calibration=True) for n in views]
        episode = SimpleNamespace(env=Mock(), artifact_mirror=mirror, artifacts=Mock(),
                                  resolve_snapshot_id=lambda token: "original",
                                  description=SimpleNamespace(environment=SimpleNamespace(cameras=cameras, metadata={})))
        episode.artifacts.put_bytes.return_value = {"artifact_id": "overlay"}
        episode.env.snapshot.return_value = {"state_version": 7, "cameras": {
            n: {"rgb": n, "depth_m": "unused", "intrinsic_K": k, "T_world_from_optical": pose}
            for n, pose in zip(views, poses, strict=True)}}
        tools = SceneTools(episode, allowed_locate_methods=["triangulate", "epipolar"])
        arguments = dict(method="epipolar", snapshot_id="s1", camera="a", point=[33, 50], target_camera="b")
        with self.assertRaises(RequestRejected):
            SceneTools(episode, allowed_locate_methods=["triangulate"]).locate(**arguments)
        with self.assertRaises(RequestRejected):
            tools.locate(**dict(arguments, target_camera="a"))
        result = tools.locate(**arguments)
        episode.env.snapshot.assert_called_once_with("original")
        self.assertEqual(result.extra["requested_snapshot_id"], "s1")
        self.assertEqual(result.extra["segment_xy"], [[0, 50], [33, 50]])
        self.assertNotIn("geometry", result.extra)
        self.assertEqual([c.args[0] for c in mirror.store.read_bytes.call_args_list], views)
        with Image.open(BytesIO(result.images[1].data)) as image:
            self.assertEqual(image.getpixel((17, 50)), (0, 255, 255))
            self.assertEqual(image.getpixel((17, 55)), (0, 0, 0))
        with Image.open(BytesIO(result.images[0].data)) as image:
            self.assertEqual(image.getpixel((33, 46)), (255, 0, 0))

        from pi_rua.embodied.registry import default_embodied_tool_metadata

        projector = ModelPayloadProjector(PresentationPolicy(), tool_metadata=default_embodied_tool_metadata())
        wire = projector.project("with-segment", "locate", result).payload
        self.assertEqual((wire["snapshot_id"], wire["segment_xy"]), ("s1", [[0, 50], [33, 50]]))
        self.assertNotIn("snapshot_is_historical", wire)
        episode.state = SimpleNamespace(state_version=12)
        old_point = tools.locate(method="triangulate", snapshot_id="s1", observations=[
            {"camera": "a", "pixel": [33, 50]}, {"camera": "b", "pixel": [17, 50]},
        ])
        self.assertTrue(old_point.extra["geometry"]["valid"])
        self.assertTrue(old_point.extra["snapshot_is_historical"])
        self.assertEqual(old_point.extra["state_version"], 7)
        with self.assertRaises(ValueError):
            tools.locate(**dict(arguments, point=[33, 90]))
        # Identical optical centres do not give a line segment in the other image.
        poses[1][0, 3] = 0
        empty = projector.project("without-segment", "locate", tools.locate(**arguments)).payload
        self.assertIsNone(empty["segment_xy"])
        self.assertEqual(empty["reason"], "no_visible_epipolar_segment")
        self.assertTrue(empty["snapshot_is_historical"])
        self.assertEqual(empty["latest_completed_state_version"], 12)

    def test_frustum_clips_positive_depth_at_edges_and_inside_epipole(self):
        # In-image epipole (x=2, y=2); the line extending left of it is behind the anchor.
        identity = np.eye(3)
        shape = (5, 10)  # (H=5, W=10) -> x in [0..9], y in [0..4]
        cases = [
            ([2, 2, 1], [1, 0, 0], [[2, 2], [9, 2]]),
            ([3, -3, 1], [0, 1, 0], [[3, 0], [3, 4]]),
            ([-2, -2, -1], [2, 1, 1], [[2, 0], [2, 1]]),
            ([12, 2, 1], [1, 0, 0], None),  # only the negative half-ray intersects
            ([0, 0, -1], [1, 0, -1], None),
            ([0, 0, 0], [2, 2, 1], None),   # coincident camera centres
        ]
        for origin, direction, expected in cases:
            with self.subTest(origin=origin, direction=direction):
                self.assertEqual(_visible_ray_segment(origin, direction, identity, shape), expected)

    def test_old_frozen_locate_config_round_trip(self):
        for cls in (LocateToolConfig, ResolvedLocateToolConfig):
            old = {"enabled": True, "sam3": False, "methods": ["triangulate"]}
            self.assertEqual(cls.model_validate(old).model_dump(mode="json"), old)
            active = dict(old, epipolar_guidance=True)
            self.assertEqual(cls.model_validate(active).model_dump(mode="json"), active)
