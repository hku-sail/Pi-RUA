"""Native single-process RoboCasa adapter using shared PandaOmron OSC_POSE & MuJoCo camera capture."""

from __future__ import annotations

import time
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np

from pi_rua.core.contracts import (
    ArmCommand,
    ArmControlCapabilities,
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

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
CONTROL_MODES = ("full_6dof", "translation_only")
DEFAULT_IMAGE_SIZE = 320
DEFAULT_SETTLE_STEPS = 60
FINISH_SETTLE_STEPS = 10


def _create_osc_binding(native, *, fixed_orientation: bool = False):
    from pi_rua.envs.adapters._shared.robosuite_osc import OSC

    return OSC(native, "robocasa", fixed_orientation=fixed_orientation)


def _create_camera_capture(model, data, cameras, *, depth_enabled: bool, size: int, scene_option=None):
    from pi_rua.envs.adapters._shared.mujoco_camera import CameraCapture

    return CameraCapture(
        model,
        data,
        cameras,
        depth_enabled=depth_enabled,
        size=size,
        scene_option=scene_option,
    )


def _infer_action_dim(env) -> int:
    dim = getattr(env, "action_dim", None)
    if dim is not None:
        return int(dim)
    spec = getattr(env, "action_spec", None)
    if isinstance(spec, tuple) and len(spec) >= 1:
        return int(np.asarray(spec[0]).shape[0])
    spec_dim = getattr(spec, "dim", None)
    if spec_dim is not None:
        return int(spec_dim)
    return 12


def _infer_grip_and_base_indices(env, action_dim: int) -> tuple[int, list[int]]:
    robots = getattr(env, "robots", None) or ()
    grip_index = 6
    base_indices: list[int] = []
    offset = 0
    for idx, robot in enumerate(robots):
        arms = getattr(robot, "arms", None)
        splits = getattr(robot, "_action_split_indexes", None)
        if arms and isinstance(splits, dict):
            arm = arms[0]
            if idx == 0 and f"{arm}_gripper" in splits:
                grip_index = offset + int(splits[f"{arm}_gripper"][0])
        comp = getattr(robot, "composite_controller", None)
        rdim = int(getattr(robot, "action_dim", action_dim))
        if comp is not None and type(comp).__name__ == "HybridMobileBase":
            base_indices.append(offset + rdim - 1)
        offset += rdim
    if not base_indices and action_dim >= 12:
        base_indices.append(action_dim - 1)
    return grip_index, base_indices


class RoboCasaAdapter:
    """Single-process native RoboCasa environment adapter (zero robouse / StdioWorker)."""

    def __init__(
        self,
        env,
        obs=None,
        *,
        episode_id: str,
        instruction: str | None = None,
        metadata: dict[str, Any] | None = None,
        max_steps: int = 400,
        control_mode: Literal["full_6dof", "translation_only"] = "full_6dof",
        cameras: Sequence[str] | None = None,
        depth_enabled: bool = False,
        calibration_enabled: bool = True,
        extrinsics_enabled: bool = True,
        image_size: int = DEFAULT_IMAGE_SIZE,
        strict_image_size_check: bool = False,
        settle_steps: int = 0,
        finish_settle_steps: int = FINISH_SETTLE_STEPS,
    ):
        if control_mode not in CONTROL_MODES:
            raise ValueError(f"Unsupported control_mode {control_mode!r}; expected one of {CONTROL_MODES}")
        validate_calibration_depth_coupling(
            depth=bool(depth_enabled),
            camera_calibration=bool(calibration_enabled),
            camera_extrinsics=bool(extrinsics_enabled),
        )
        if isinstance(max_steps, bool) or int(max_steps) < 1:
            raise ValueError("max_steps must be a positive integer")
        if isinstance(image_size, bool) or int(image_size) < 1:
            raise ValueError("image_size must be a positive integer")
        if isinstance(settle_steps, bool) or int(settle_steps) < 0:
            raise ValueError("settle_steps must be a nonnegative integer")
        if isinstance(finish_settle_steps, bool) or int(finish_settle_steps) < 0:
            raise ValueError("finish_settle_steps must be a nonnegative integer")

        selected = CAMERAS if cameras is None else tuple(cameras)
        if not selected or len(selected) != len(set(selected)):
            raise ValueError(f"Select unique non-empty RoboCasa cameras, got {selected!r}")

        self.env = env
        self.obs = obs
        self.episode_id = str(episode_id)
        self.metadata = dict(metadata or {})
        self.max_steps = int(max_steps)
        self.control_mode = str(control_mode)
        self.cameras = selected
        self.depth_enabled = bool(depth_enabled)
        self.calibration_enabled = bool(calibration_enabled)
        self.extrinsics_enabled = bool(calibration_enabled and extrinsics_enabled)
        self.image_size = int(image_size)
        self.strict_image_size_check = bool(strict_image_size_check)
        self.finish_settle_steps = int(finish_settle_steps)

        if instruction is None:
            ep_meta = env.get_ep_meta() if callable(getattr(env, "get_ep_meta", None)) else {}
            self.instruction = str((ep_meta or {}).get("lang", "")).strip()
        else:
            self.instruction = str(instruction).strip()

        self._action_dim = _infer_action_dim(env)
        self._grip_index, self._base_indices = _infer_grip_and_base_indices(env, self._action_dim)
        self._last_gripper_action = -1.0

        # Settle post-reset physics before measuring hand geometry and fixed target orientation.
        if int(settle_steps) > 0:
            settle_action = self._hold_action(gripper_action=-1.0)
            for _ in range(int(settle_steps)):
                self.obs, _, _, _ = self.env.step(settle_action)

        native = SimpleNamespace(
            env=env,
            action_spec=SimpleNamespace(dim=self._action_dim),
            mj_model_data=lambda: (env.sim.model._model, env.sim.data._data),
        )
        fixed_orientation = self.control_mode == "translation_only"
        self.binding = _create_osc_binding(native, fixed_orientation=fixed_orientation)
        binding_base = getattr(self.binding, "_hybrid_mobile_base_indices", None)
        if binding_base:
            self._base_indices = [int(i) for i in binding_base]
        entries = getattr(self.binding, "entries", None)
        if entries:
            self._grip_index = int(entries[0][4])

        model = getattr(self.binding, "model", None)
        data = getattr(self.binding, "data", None)
        if model is None or data is None:
            model, data = env.sim.model._model, env.sim.data._data
        if hasattr(model, "camera"):
            for name in self.cameras:
                model.camera(name)

        offscreen_ctx = getattr(getattr(env, "sim", None), "_render_context_offscreen", None)
        scene_option = getattr(offscreen_ctx, "vopt", None)
        self.camera = _create_camera_capture(
            model,
            data,
            {name: name for name in self.cameras},
            depth_enabled=self.depth_enabled,
            size=self.image_size,
            scene_option=scene_option,
        )

        self.commands = {name: 1.0 for name in getattr(self.binding, "names", ("arm",))}
        self.steps = 0
        self.success = False
        self.ended = False
        self.closed = False
        self.outcome: dict[str, Any] | None = None

        actor_control = getattr(self.binding, "actor_control", None) or ArmControlCapabilities(
            commands=["pose"],
            rotation="full" if self.control_mode == "full_6dof" else "fixed",
            rotation_reference="measured" if self.control_mode == "full_6dof" else "target",
        )
        cam_descs = [
            CameraDescription(
                name=name,
                role="wrist" if ("eye_in_hand" in name or "wrist" in name) else "scene",
                has_depth=self.depth_enabled,
                has_calibration=self.extrinsics_enabled,
            )
            for name in self.cameras
        ]
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=name,
                    control_frame=getattr(self.binding, "control_point", "panda_fingerpad_midpoint"),
                    rotation_radius_m=0.15,
                    grasp_site_description=(
                        "Midpoint of the Panda finger pads; opening is normalized 0 closed, 1 open."
                    ),
                    control=actor_control,
                )
                for name in getattr(self.binding, "names", ("arm",))
            ],
            cameras=cam_descs,
            control_frequency_hz=float(getattr(self.binding, "hz", 20.0)),
            max_episode_steps=self.max_steps,
            metadata={
                "control_constraints": getattr(
                    self.binding,
                    "constraint",
                    "Full world-frame pose control at the midpoint of the finger pads.",
                ),
                "control_mode": self.control_mode,
                "observation_source": "native_robocasa_env",
                "yaw_enabled": self.control_mode == "full_6dof",
                "depth_enabled": self.depth_enabled,
                "camera_calibration_enabled": any(c.has_calibration for c in cam_descs),
                "camera_intrinsics_enabled": self.calibration_enabled,
                "camera_extrinsics_enabled": self.extrinsics_enabled,
                **(
                    {"hand_geometry": self.binding.hand_geometry}
                    if getattr(self.binding, "hand_geometry", None)
                    else {}
                ),
            },
        )

    def _hold_action(self, *, gripper_action: float | None = None) -> list[float]:
        action = np.zeros(self._action_dim, dtype=float)
        if 0 <= self._grip_index < self._action_dim:
            action[self._grip_index] = float(
                self._last_gripper_action if gripper_action is None else gripper_action
            )
        for idx in self._base_indices:
            if 0 <= idx < self._action_dim:
                action[idx] = -1.0
        return action.tolist()

    def _check_env_success(self) -> bool:
        checker = getattr(self.env, "_check_success", None)
        if callable(checker):
            return bool(checker())
        alt = getattr(self.env, "check_success", None)
        if callable(alt):
            return bool(alt())
        return False

    def sample_physics(self) -> dict[str, float] | None:
        """Return MuJoCo simulation clock when available; telemetry falls back safely otherwise."""
        try:
            sim_time = float(self.env.sim.data.time)
        except Exception:
            return None
        return {"t": sim_time}

    def episode_identity(self) -> tuple[str, dict[str, Any]]:
        return self.instruction, self.metadata

    def read_state(self) -> EnvironmentState:
        return EnvironmentState(
            arms=self.binding.read(self.commands),
            state_version=self.steps,
            native_steps=self.steps,
            ended=self.ended,
        )

    def validate_commands(self, commands, mode: str) -> None:
        if mode != "pose":
            raise RequestRejected("Only native-solver pose control is available")
        expected_arms = set(self.commands)
        for command in commands:
            if (
                not isinstance(command, PoseCommand)
                or command.solver != "native"
                or set(command.arms) != expected_arms
                or not all(isinstance(v, ArmCommand) for v in command.arms.values())
            ):
                raise RequestRejected("Supply one native-solver pose and opening for arm")
            try:
                self.binding.encode(command.arms)
            except (ValueError, TypeError) as exc:
                raise RequestRejected(str(exc)) from exc

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        self.validate_commands([command], "pose")
        if self.ended or self.closed:
            raise RequestRejected("Episode has ended")
        action = self.binding.encode(command.arms)
        if len(action) != self._action_dim or not np.isfinite(action).all():
            raise RequestRejected("Invalid native action layout")
        if 0 <= self._grip_index < len(action):
            self._last_gripper_action = float(action[self._grip_index])
        self.obs, _, done, _ = self.env.step(action)
        self.steps += 1
        self.commands = {name: float(arm_cmd.gripper) for name, arm_cmd in command.arms.items()}
        self.success = bool(self._check_env_success())
        self.ended = bool(done or self.success or self.steps >= self.max_steps)
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

    def step_joints(self, command):
        raise RequestRejected("Joint control is unavailable")

    def step_native(self, command):
        raise RequestRejected("Raw action control is unavailable")

    def preview_joints(self, commands):
        raise RequestRejected("Joint previews are unavailable")

    def capture(self, cameras: list[str] | None = None, *, high_resolution: bool = False) -> CapturedObservation:
        names = list(self.cameras) if cameras is None else list(cameras)
        if not names or len(names) != len(set(names)) or set(names) - set(self.cameras):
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
            self.steps,
            time.time(),
            state.model_dump(mode="json"),
            frames,
            terminated=self.ended,
        )

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        if self.outcome is None:
            settle_ran = 0
            if not self.success and not self.closed:
                hold_action = self._hold_action()
                for _ in range(self.finish_settle_steps):
                    self.obs, _, _, _ = self.env.step(hold_action)
                    settle_ran += 1
                    if self._check_env_success():
                        self.success = True
                        break
            self.ended = True
            outcome: dict[str, Any] = {
                "task_success": bool(self.success),
                "native_steps": self.steps,
                "finish_settle_steps": settle_ran,
                "reason": reason,
                "benchmark": self.metadata.get("benchmark", "robocasa"),
                "control_mode": self.control_mode,
            }
            if "task_id" in self.metadata:
                outcome["task_id"] = self.metadata["task_id"]
            if not self.success and self.steps >= self.max_steps:
                outcome["native_outcome"] = "budget_exhausted"
            self.outcome = outcome
        return dict(self.outcome)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            try:
                self.camera.close()
            finally:
                self.env.close()
