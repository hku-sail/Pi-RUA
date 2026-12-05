"""RoboUse lifecycle and primitive actions through the shared environment contract."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from pi_rua.core.contracts import (
    ArmCommand,
    ArmDescription,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    PoseCommand,
    RequestRejected,
    StepReceipt,
)
from pi_rua.envs.adapters._shared.camera import apply_calibration_policy
from pi_rua.envs.adapters._shared.deployment_helpers import validate_calibration_depth_coupling
from pi_rua.envs.services.environment.snapshots import CapturedObservation

from .backends import create
from .geometry import CameraCapture, resolve_cameras


class RoboUseAdapter:
    def __init__(
        self,
        episode: Any,
        *,
        episode_id: str,
        cameras: Any,
        depth_enabled: bool,
        snapshot_interval: int = 5,
        calibration_enabled: bool = True,
        extrinsics_enabled: bool = True,
        image_size: int = 320,
        strict_image_size_check: bool = False,
    ) -> None:
        validate_calibration_depth_coupling(
            depth=bool(depth_enabled),
            camera_calibration=bool(calibration_enabled),
            camera_extrinsics=bool(extrinsics_enabled),
        )
        self.calibration_enabled = bool(calibration_enabled)
        self.extrinsics_enabled = bool(calibration_enabled and extrinsics_enabled)
        self.image_size = int(image_size)
        self.strict_image_size_check = bool(strict_image_size_check)
        self.episode, self.episode_id = episode, episode_id
        kind = episode.spec.get("pi_rua_original_backend", episode.spec["backend"])
        self.binding: Any = create(episode.backend, kind)
        self.commands: dict[str, float] = {name: 1.0 for name in self.binding.names}
        measured = self.binding.read(self.commands)
        self.commands = {name: float(arm.gripper) for name, arm in measured.items()}
        if getattr(episode.backend, "pi_rua_worker", False):
            from .backends.worker_control import WorkerCamera

            self.commands = {"arm": float(episode.backend.control()["drive_opening"])}
            self.camera: Any = WorkerCamera(episode.backend, cameras, depth_enabled)
        else:
            views = resolve_cameras(episode.backend, kind, self.binding.model, cameras)
            record_scene_option = getattr(episode.backend, "record_scene_option", None)
            self.camera = CameraCapture(
                self.binding.model,
                self.binding.data,
                views,
                depth_enabled=depth_enabled,
                size=self.image_size,
                scene_option=record_scene_option() if callable(record_scene_option) else None,
            )
        self.closed = False
        self._outcome: dict[str, Any] | None = None
        actor_control = getattr(self.binding, "actor_control", None)
        yaw_enabled = (
            actor_control.rotation == "full"
            if actor_control is not None
            else bool(getattr(episode.backend, "yaw_enabled", False))
        )
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=n,
                    control_frame=getattr(self.binding, "control_point", "world"),
                    grasp_site_description="Native measured grasp reference; OSC backends use the midpoint of finger pads.",
                    rotation_radius_m=0.15,
                    control=actor_control,
                )
                for n in self.binding.names
            ],
            cameras=[
                CameraDescription(
                    name=n,
                    role="wrist" if ("eye_in_hand" in n or "wrist" in n) else "scene",
                    has_depth=depth_enabled,
                    has_calibration=self.extrinsics_enabled,
                )
                for n in cameras
            ],
            control_frequency_hz=float(self.binding.hz),
            max_episode_steps=episode.max_steps,
            observation_interval_steps=snapshot_interval,
            action_binding="robouse_cartesian" if actor_control else None,
            metadata={
                "backend": kind,
                "control_constraints": self.binding.constraint,
                "observation_mode": "rgb_and_robot_proprioception",
                "depth_enabled": depth_enabled,
                "camera_calibration_enabled": self.extrinsics_enabled,
                "camera_intrinsics_enabled": self.calibration_enabled,
                "camera_extrinsics_enabled": self.extrinsics_enabled,
                "yaw_enabled": yaw_enabled,
                "initial_orientation": {n: list(a.control_pose.quaternion) for n, a in measured.items()},
                **(
                    {"hand_geometry": self.binding.hand_geometry}
                    if getattr(self.binding, "hand_geometry", None)
                    else {}
                ),
            },
        )

    def read_state(self) -> EnvironmentState:
        ep = self.episode
        return EnvironmentState(
            arms=self.binding.read(self.commands),
            state_version=ep.steps,
            native_steps=ep.steps,
            ended=ep.finished or ep.steps >= ep.max_steps,
        )

    def validate_commands(self, commands: Any, mode: str) -> None:
        for command in commands:
            if not isinstance(command, PoseCommand) or command.solver != "native":
                raise RequestRejected("RoboUse accepts native-solver pose commands only")
            if set(command.arms) != set(self.commands) or not all(
                isinstance(v, ArmCommand) for v in command.arms.values()
            ):
                raise RequestRejected("Supply one pose and aperture for every registered arm")
            try:
                self.binding.encode(command.arms)
            except (ValueError, TypeError) as exc:
                raise RequestRejected(str(exc)) from exc

    def step_pose(self, command: Any) -> StepReceipt:
        self.validate_commands([command], "pose")
        if self.read_state().ended:
            raise RequestRejected("Episode has ended")
        action = self.binding.encode(command.arms)
        if len(action) != self.episode.backend.action_spec.dim or not np.isfinite(action).all():
            raise RequestRejected("Invalid native action layout")
        # Episode owns budgets, first-success termination and official grading.
        reply = self.episode.act(action, repeat=1)
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error", "Native action failed"))
        if not self.episode.finished and self.episode.steps >= self.episode.max_steps:
            self.episode.finish("budget_exhausted", "")
        self.commands = {n: float(v.gripper) for n, v in command.arms.items()}
        return StepReceipt(
            accepted=True,
            state=self.read_state(),
            diagnostics={"executed_steps": reply["result"]["executed_steps"]},
        )

    def step_joints(self, command: Any) -> StepReceipt:
        raise RequestRejected("Joint control is not exposed by this RoboUse binding")

    def step_native(self, command: Any) -> StepReceipt:
        raise RequestRejected("Raw actions are not exposed by this RoboUse binding")

    def preview_joints(self, commands: Any) -> Any:
        raise RequestRejected("Joint preview is unavailable")

    def capture(self, cameras: Any = None, *, high_resolution: bool = False) -> CapturedObservation:
        names = list(self.camera.cameras) if cameras is None else cameras
        if not names or len(set(names)) != len(names) or set(names) - set(self.camera.cameras.keys()):
            raise RequestRejected("Select unique configured cameras")
        raw_frames = self.camera.capture(names)
        frames = apply_calibration_policy(
            raw_frames,
            calibration_enabled=self.calibration_enabled,
            extrinsics_enabled=self.extrinsics_enabled,
        )
        state = self.read_state()
        return CapturedObservation(
            self.episode_id,
            state.state_version,
            time.time(),
            state.model_dump(mode="json"),
            frames,
            terminated=state.ended,
        )

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        if self._outcome is None:
            ep = self.episode
            if not ep.finished:
                outcome = "done" if status == "success" else "gave_up" if status == "give_up" else "agent_exited"
                ep.finish(outcome, "")
            result = ep.result
            self._outcome = {
                "task_success": bool(result["success"]),
                "native_steps": ep.steps,
                "reason": reason,
                "native_outcome": result["outcome"],
                "success_mode": ep.success_mode,
                "native_result_path": str(ep.run_dir / "result.json"),
            }
        return dict(self._outcome)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            try:
                self.camera.close()
            finally:
                self.episode.close()
