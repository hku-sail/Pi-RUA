"""Stationary RGB bundles bound to live controller feedback; never queries CAN."""

import time
import uuid

import numpy as np

from pi_rua.core.contracts import RequestRejected
from pi_rua.envs.adapters.i2rt.cameras import CameraRig, rectification_map, rectify
from pi_rua.envs.adapters.i2rt.commission import make_intrinsics
from pi_rua.envs.adapters.i2rt.control import checked_feedback


class ControllerCaptureSource:
    mode = "controller_capture"

    def __init__(self, config, controller, geometry, candidate):
        self.config, self.controller, self.geometry, self.candidate = config, controller, geometry, candidate
        self.rig, self.mappings = None, {}

    def read(self):
        self.ensure_rig()
        return self.capture()

    def ensure_rig(self):
        if self.rig is None:
            import pyrealsense2 as rs

            self.rig = CameraRig(self.config["cameras"], **self.config["profile"]).__enter__()
            try:
                for n, info in self.rig.report()["devices"].items():
                    self.mappings[n] = rectification_map(rs, make_intrinsics(rs, info["intrinsics"]))
            except BaseException:
                self.close()
                raise

    def capture(self):
        if self.rig is None:
            raise RequestRejected("Connect cameras before capture")
        before = checked_feedback(self.controller.state(), require_ready=True)
        frames = self.rig.bundle(after=time.monotonic())
        after = checked_feedback(self.controller.state(), require_ready=True)
        if (before["controller_session"], before["generation"]) != (after["controller_session"], after["generation"]):
            raise RequestRejected("Controller changed during camera acquisition")
        q = {}
        for n in ("left", "right"):
            a, b = np.asarray(before["arms"][n]["position"][:6]), np.asarray(after["arms"][n]["position"][:6])
            if np.max(abs(a - b)) > 0.002 or max(abs(np.asarray(after["arms"][n]["velocity"][:6]))) > 0.02:
                raise RequestRejected("Arm not stationary during camera bracket")
            q[n] = ((a + b) / 2).tolist()
        poses = self.geometry.cameras(q)
        images, cameras = {}, {}
        for n, frame in frames.items():
            mapping = self.mappings[n]
            images[n] = rectify(frame["rgb"], mapping)
            cameras[n] = dict(
                image_size=list(images[n].shape[:2]),
                intrinsic_K=mapping["K"].tolist(),
                T_world_from_optical=poses[n].tolist(),
                calibration=dict(
                    status="valid",
                    perception_candidate=self.candidate,
                    model_sha256=self.geometry.hashes,
                    serial=self.config["cameras"][n],
                    rectification=mapping["check"],
                    timing={k: v for k, v in frame.items() if k != "rgb"},
                    joint_timing=dict(policy="stationary_controller_feedback_bracket", exposure_sync_verified=False),
                    accuracy_validated=self.candidate["accuracy_validated"],
                ),
            )
        return dict(
            snapshot_id=str(uuid.uuid4()),
            captured_at=time.time(),
            cameras=cameras,
            state=dict(metadata=dict(measured_joints_rad=q, controller_generation=after["generation"])),
        ), images

    def close(self):
        if self.rig is not None:
            self.rig.__exit__(None, None, None)
            self.rig = None
