"""Tests for compact rounding in model-facing snapshot_metadata."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from pi_rua.embodied.perception.perception import snapshot_metadata
from pi_rua.embodied.presentation import compact_embodied_tool_payload, round_locate_payload
from pi_rua.runtime.tools.presentation import round_compact


class _StubMirror:
    def local_path(self, item):
        return Path(f"/tmp/{item['artifact_id']}.png")


class SnapshotMetadataCompactTests(unittest.TestCase):
    def test_round_compact_handles_zero_negative_zero_and_integers(self):
        self.assertEqual(round_compact(-7.268184421666336e-08, 4), 0)
        self.assertIs(type(round_compact(-7.268184421666336e-08, 4)), int)
        self.assertEqual(round_compact(-0.0, 4), 0)
        self.assertIs(type(round_compact(-0.0, 4)), int)
        self.assertEqual(round_compact(0.9999999999999858, 4), 1)
        self.assertIs(type(round_compact(0.9999999999999858, 4)), int)
        self.assertEqual(round_compact(-0.9999870905389697, 4), -1)
        self.assertIs(type(round_compact(-0.9999870905389697, 4)), int)
        self.assertEqual(round_compact(160.0, 1), 160)
        self.assertIs(type(round_compact(160.0, 1)), int)
        self.assertEqual(round_compact(386.2741689898184, 1), 386.3)
        self.assertEqual(round_compact(1794998618.9129367, 0), 1794998619)
        self.assertIs(type(round_compact(1794998618.9129367, 0)), int)
        self.assertIsNone(round_compact(None, 4))
        self.assertIs(round_compact(True, 0), True)

    def test_snapshot_metadata_quantizes_calibration_and_timestamp_without_mutating_manifest(self):
        manifest = {
            "snapshot_id": "snap_1",
            "state_version": 40,
            "captured_at": 1794998618.9129367,
            "state": {},
            "cameras": {
                "agentview": {
                    "rgb": {"artifact_id": "img_agentview"},
                    "image_size": [320, 320],
                    "intrinsic_K": [
                        [386.2741689898184, 0.0, 160.0],
                        [0.0, 386.2741689898184, 160.0],
                        [0.0, 0.0, 1.0],
                    ],
                    "T_world_from_optical": [
                        [-7.268184421666336e-08, 0.6282664402823681, -0.7779982519356431, 0.6586132049560547],
                        [0.9999999999999858, -7.26818412093305e-08, -1.5211525934920275e-07, 0.0],
                        [-1.5211525791227594e-07, -0.7779982519356431, -0.6282664402823539, 1.6103500127792358],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    "calibration": {"status": "valid", "source": "mujoco_render_camera"},
                },
                "uncalibrated": {
                    "rgb": {"artifact_id": "img_raw"},
                    "image_size": [320, 320],
                    "intrinsic_K": None,
                    "T_world_from_optical": None,
                },
            },
        }
        original = copy.deepcopy(manifest)

        meta = snapshot_metadata(manifest, ["agentview", "uncalibrated"], mirror=_StubMirror())

        self.assertEqual(meta["captured_at"], 1794998619)
        self.assertIs(type(meta["captured_at"]), int)

        cal = meta["camera_calibration"]["agentview"]
        self.assertEqual(
            cal["intrinsic_K"],
            [[386.3, 0, 160], [0, 386.3, 160], [0, 0, 1]],
        )
        self.assertEqual(
            cal["T_world_from_optical"],
            [
                [0, 0.6283, -0.778, 0.6586],
                [1, 0, 0, 0],
                [0, -0.778, -0.6283, 1.6104],
                [0, 0, 0, 1],
            ],
        )

        serialized = json.dumps(meta)
        self.assertNotIn("-0.0", serialized)
        self.assertNotIn("160.0", serialized)
        self.assertNotIn("1.0", serialized)
        self.assertNotIn("0.0", serialized)

        self.assertIsNone(meta["camera_calibration"]["uncalibrated"]["intrinsic_K"])
        self.assertIsNone(meta["camera_calibration"]["uncalibrated"]["T_world_from_optical"])
        self.assertEqual(manifest, original)

    def test_locate_numerical_principle_triangulate_project_epipolar_and_ground_target(self):
        triangulate_raw = {
            "method": "triangulate",
            "snapshot_id": "s1",
            "state_version": 0,
            "coordinate_order": "xy",
            "observations": [
                {"camera": "agentview", "pixel": [277, 365]},
                {"camera": "robot0_eye_in_hand", "pixel": [231, 182]},
            ],
            "geometry": {
                "valid": True,
                "min_ray_angle_deg": 1.0,
                "max_allowed_reprojection_error_px": 3.0,
                "ray_angle_deg": 56.63587,
                "reprojection_errors_px": [0.04545, 0.06029],
                "reprojected_pixels_xy": [[277.04536, 364.99709], [231.06027, 182.00143]],
                "in_front": [True, True],
                "ray_closest_distance_m": 0.00011,
                "point_xyz": [0.0441, 0.02597, 0.45409],
                "epipolar_guide": {
                    "anchor_camera": "agentview",
                    "target_camera": "robot0_eye_in_hand",
                    "segment_xy": [[10.4, 20.6], [100.2, 200.8]],
                    "samples": [
                        {"id": 1, "pixel": [10.4, 20.6], "point_xyz": [0.04414, 0.02597, 0.45409]},
                    ],
                },
            },
            "table_plane": {
                "normal": [0.00001, -0.00004, 0.99999],
                "offset_m": -0.82006,
                "residual_rms_m": 0.00046,
                "point_count": 3,
                "method": "fit_corresponding_table_surface_points",
            },
        }
        compact_tri = compact_embodied_tool_payload("locate", triangulate_raw)
        geom = compact_tri["geometry"]
        self.assertEqual(geom["point_xyz"], [0.0441, 0.026, 0.4541])
        self.assertEqual(geom["ray_closest_distance_m"], 0.0001)
        self.assertEqual(geom["reprojected_pixels_xy"], [[277, 365], [231, 182]])
        self.assertTrue(
            all(type(coord) is int for pair in geom["reprojected_pixels_xy"] for coord in pair)
        )
        self.assertEqual(geom["ray_angle_deg"], 56.64)
        self.assertEqual(geom["reprojection_errors_px"], [0.05, 0.06])
        guide = geom["epipolar_guide"]
        self.assertEqual(guide["segment_xy"], [[10, 21], [100, 201]])
        self.assertEqual(guide["samples"][0]["pixel"], [10, 21])
        self.assertEqual(guide["samples"][0]["point_xyz"], [0.0441, 0.026, 0.4541])
        self.assertEqual(compact_tri["table_plane"]["normal"], [0, 0, 1])
        self.assertEqual(compact_tri["table_plane"]["offset_m"], -0.8201)
        self.assertEqual(compact_tri["table_plane"]["residual_rms_m"], 0.0005)

        # Direct non-raw locate path (round_locate_payload) matches compact precision rules
        direct_tri = round_locate_payload(triangulate_raw)
        self.assertEqual(direct_tri["geometry"]["point_xyz"], geom["point_xyz"])
        self.assertEqual(direct_tri["geometry"]["reprojected_pixels_xy"], geom["reprojected_pixels_xy"])
        self.assertEqual(direct_tri["geometry"]["ray_angle_deg"], geom["ray_angle_deg"])
        self.assertEqual(direct_tri["geometry"]["reprojection_errors_px"], geom["reprojection_errors_px"])
        self.assertEqual(direct_tri["geometry"]["ray_closest_distance_m"], geom["ray_closest_distance_m"])

        # Project payload: points_xyz & depth_m -> 4 decimals; pixel_xy -> int (preserving None)
        project_raw = {
            "method": "project",
            "points_xyz": [[0.04414, 0.02597, 0.45409]],
            "projections": {
                "agentview": [
                    {"id": 1, "pixel_xy": [277.04536, 364.99709], "in_front": True, "in_bounds": True, "depth_m": 0.81236},
                    {"id": 2, "pixel_xy": None, "in_front": False, "in_bounds": False, "depth_m": -0.50006},
                ],
            },
        }
        compact_proj = compact_embodied_tool_payload("locate", project_raw)
        self.assertEqual(compact_proj["points_xyz"], [[0.0441, 0.026, 0.4541]])
        p0, p1 = compact_proj["projections"]["agentview"]
        self.assertEqual(p0["pixel_xy"], [277, 365])
        self.assertTrue(all(type(c) is int for c in p0["pixel_xy"]))
        self.assertEqual(p0["depth_m"], 0.8124)
        self.assertIsNone(p1["pixel_xy"])
        self.assertEqual(p1["depth_m"], -0.5001)

        # ground_target payload: point_3d -> 4 decimals; camera_pixels -> int; angle/error -> 2 decimals
        gt_raw = {
            "status": "ok",
            "point_3d": [0.04414, 0.02597, 0.45409],
            "camera_pixels": {"agentview": [277.4, 364.6]},
            "reprojection_error_px": 0.04545,
            "ray_angle_deg": 56.63587,
        }
        compact_gt = compact_embodied_tool_payload("ground_target", gt_raw)
        self.assertEqual(compact_gt["point_3d"], [0.0441, 0.026, 0.4541])
        self.assertEqual(compact_gt["camera_pixels"]["agentview"], [277, 365])
        self.assertTrue(all(type(c) is int for c in compact_gt["camera_pixels"]["agentview"]))
        self.assertEqual(compact_gt["reprojection_error_px"], 0.05)
        self.assertEqual(compact_gt["ray_angle_deg"], 56.64)


if __name__ == "__main__":
    unittest.main()
