"""CPU checks for RoboUse camera-calibration ablation at the environment boundary."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from pi_rua import DeploymentConfig
from pi_rua.core.contracts import EnvironmentState
from pi_rua.embodied.perception.provider import tool_specs
from pi_rua.embodied.perception.triangulation import triangulate
from pi_rua.envs.adapters.robouse.environment.adapter import RoboUseAdapter
from pi_rua.envs.services.environment.snapshots import CameraFrame


class CalibrationChecks(unittest.TestCase):
    def adapter(self, enabled: bool, extrinsics: bool = True) -> RoboUseAdapter:
        adapter = RoboUseAdapter.__new__(RoboUseAdapter)
        adapter.calibration_enabled = enabled
        adapter.extrinsics_enabled = enabled and extrinsics
        adapter.image_size = 4
        adapter.strict_image_size_check = False
        adapter._verified_cameras = set()
        adapter.episode_id = "test"
        self.frame = CameraFrame(
            np.zeros((4, 4, 3), dtype=np.uint8),
            None,
            np.eye(3),
            np.eye(4),
            {"status": "valid"},
        )
        adapter.camera = SimpleNamespace(
            cameras={"external": 1, "wrist": 2},
            capture=lambda names: {n: self.frame for n in names},
        )
        adapter.read_state = lambda: EnvironmentState(arms={}, state_version=3, native_steps=3)
        return adapter

    def test_all_capture_paths_remove_geometry_without_mutating_source(self) -> None:
        adapter = self.adapter(False)
        for cameras in [None, ["wrist"], ["external", "wrist"]]:
            observation = adapter.capture(cameras)
            for frame in observation.cameras.values():
                self.assertIsNone(frame.intrinsic_K)
                self.assertIsNone(frame.T_world_from_optical)
                self.assertIsNone(frame.depth_m)
                self.assertEqual(frame.calibration["status"], "unavailable")
                self.assertIs(frame.rgb, self.frame.rgb)
                frame.freeze()
            self.assertIsNotNone(self.frame.T_world_from_optical)
        frames = list(adapter.capture().cameras.values())
        with self.assertRaisesRegex(ValueError, "calibration"):
            triangulate(frames, [[1, 1], [1, 1]])

    def test_localization_not_advertised_without_geometry(self) -> None:
        specs = tool_specs(
            ["external", "wrist"],
            segmentation_enabled=False,
            depth_cameras=[],
            calibrated_cameras=[],
        )
        self.assertNotIn("locate", [s.name for s in specs])
        descriptions = " ".join(s.description for s in specs)
        self.assertIn("extrinsics are unavailable", descriptions)

    def test_intrinsics_only(self) -> None:
        adapter = self.adapter(True, extrinsics=False)
        for names in [None, ["wrist"], ["external", "wrist"]]:
            for frame in adapter.capture(names).freeze().cameras.values():
                np.testing.assert_array_equal(frame.intrinsic_K, np.eye(3))
                self.assertIsNone(frame.T_world_from_optical)
                self.assertEqual(frame.calibration["status"], "intrinsics_only")
        self.assertIsNotNone(self.frame.T_world_from_optical)
        with self.assertRaisesRegex(ValueError, "calibration"):
            triangulate(list(adapter.capture().cameras.values()), [[1, 1], [1, 1]])
        DeploymentConfig(
            integration="robouse",
            task="libero-spatial-0",
            camera_extrinsics=False,
            depth=False,
        ).resolve()
        with self.assertRaisesRegex(ValueError, "depth"):
            DeploymentConfig(
                integration="robouse",
                task="libero-spatial-0",
                camera_extrinsics=False,
                depth=True,
            ).resolve()

    def test_partial_calibration_validation(self) -> None:
        rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        for k, t in [
            (None, np.eye(4)),
            (np.eye(4), None),
            (np.full((3, 3), np.nan), None),
            (np.eye(3), np.eye(3)),
        ]:
            with self.assertRaises(ValueError):
                CameraFrame(rgb, intrinsic_K=k, T_world_from_optical=t).freeze()

    def test_default_preserves_geometry(self) -> None:
        adapter = self.adapter(True)
        frame = adapter.capture().cameras["external"]
        self.assertIs(frame, self.frame)
        self.assertIsNotNone(frame.intrinsic_K)
        self.assertIsNotNone(frame.T_world_from_optical)

    def test_config_rejects_depth_and_accepts_rgb_ablation(self) -> None:
        DeploymentConfig(
            integration="robouse",
            task="metaworld-reach-v3",
            runtime_profile="mujoco",
            camera_calibration=False,
            depth=False,
        ).resolve()
        with self.assertRaisesRegex(ValueError, "retired"):
            DeploymentConfig(
                integration="robouse",
                task="libero-spatial-0",
                runtime_profile="libero",
                camera_calibration=False,
                depth=False,
            ).resolve()
        with self.assertRaisesRegex(ValueError, "depth"):
            DeploymentConfig(
                integration="robouse",
                task="libero-spatial-0",
                camera_calibration=False,
                depth=True,
            ).resolve()
        with self.assertRaisesRegex(ValueError, "depth"):
            RoboUseAdapter(
                None,
                episode_id="test",
                cameras=[],
                depth_enabled=True,
                calibration_enabled=False,
            )


if __name__ == "__main__":
    unittest.main()
