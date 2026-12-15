"""Capture MuJoCo RGB and optional metric depth with exact OpenCV camera calibration."""

from __future__ import annotations

from typing import Any

import numpy as np

from pi_rua.embodied.perception.calibration import PIXEL_COORDINATES_INTEGER_CENTERS
from pi_rua.envs.services.environment.snapshots import CameraFrame


def optical_calibration(camera: Any, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Use the actual renderer camera under the integer_pixel_centers (-0.5 px) convention."""
    forward = np.asarray(camera.forward, dtype=float)
    up = np.asarray(camera.up, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.column_stack((right, down, forward))
    transform[:3, 3] = camera.pos
    near = float(camera.frustum_near)
    top, bottom = float(camera.frustum_top), float(camera.frustum_bottom)
    fy = height * near / (top - bottom)
    # Renderer uses square pixels; frustum_center is the horizontal near-plane offset.
    fx = fy
    cx = width / 2.0 - float(camera.frustum_center) * fx / near - 0.5
    cy = height * top / (top - bottom) - 0.5
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64), transform


class CameraCapture:
    def __init__(
        self,
        model: Any,
        data: Any,
        cameras: Any,
        *,
        depth_enabled: bool,
        size: int = 320,
        scene_option: Any = None,
    ) -> None:
        self.model, self.data, self.cameras = model, data, dict(cameras)
        self.depth_enabled, self.size = depth_enabled, size
        self.scene_option = scene_option
        self.renderer: Any = None

    def capture(self, names: Any) -> dict[str, CameraFrame]:
        import mujoco  # type: ignore[import-not-found]

        if self.renderer is None:
            # Some native backends allocate only a 256px framebuffer.
            self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, self.size)
            self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, self.size)
            self.renderer = mujoco.Renderer(self.model, height=self.size, width=self.size)
        frames: dict[str, CameraFrame] = {}
        for name in names:
            self.renderer.disable_depth_rendering()
            self.renderer.update_scene(self.data, camera=self.cameras[name], scene_option=self.scene_option)
            rgb = self.renderer.render().copy()
            camera = mujoco.mjv_averageCamera(self.renderer.scene.camera[0], self.renderer.scene.camera[1])
            k, transform = optical_calibration(camera, self.size, self.size)
            depth = None
            if self.depth_enabled:
                self.renderer.enable_depth_rendering()
                try:
                    depth = self.renderer.render().copy()
                finally:
                    self.renderer.disable_depth_rendering()
            frames[name] = CameraFrame(
                rgb,
                depth,
                k,
                transform,
                {
                    "status": "calibrated",
                    "pixel_coordinates": PIXEL_COORDINATES_INTEGER_CENTERS,
                    "source": "mujoco_frustum",
                },
            )
        return frames

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
