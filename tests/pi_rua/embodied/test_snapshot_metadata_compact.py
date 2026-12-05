"""Tests for compact rounding in model-facing snapshot_metadata."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from pi_rua.embodied.perception.perception import snapshot_metadata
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


if __name__ == "__main__":
    unittest.main()
