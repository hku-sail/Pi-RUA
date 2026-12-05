"""CALVIN LH-MTLC PyBullet->OpenCV calibration and SequentialChainEpisode adapter (ADR-06)."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from PIL import Image

from pi_rua.core.contracts import (
    ArmCommand,
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    Pose,
    PoseCommand,
    RequestRejected,
    StepReceipt,
    SubtaskReceipt,
)
from pi_rua.embodied.manipulation.pose import quaternion_to_rpy, rpy_to_quaternion
from pi_rua.embodied.perception.calibration import PIXEL_COORDINATES_INTEGER_CENTERS
from pi_rua.envs.services.environment.snapshots import CameraFrame, CapturedObservation

CAMERAS = ("rgb_static", "rgb_gripper")
NATIVE_CAMERA_SIZES: dict[str, tuple[int, int]] = {
    "rgb_static": (200, 200),
    "rgb_gripper": (84, 84),
}
VALID_ADVANCE_MODES = ("agent_finish", "step_oracle")
STEP_ORACLE_BADGE = "[Step-Oracle-Advance]"


def _reshape_gl_matrix(mat: Any, name: str) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape == (16,):
        # PyBullet returns OpenGL column-major 16-element sequences.
        return arr.reshape((4, 4), order="F")
    if arr.shape == (4, 4):
        return arr.copy()
    raise ValueError(f"{name} must have shape (16,) or (4, 4), got {arr.shape}")


def pybullet_to_opencv_calibration(
    view_matrix: Any,
    projection_matrix: Any,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert PyBullet OpenGL view/projection matrices to OpenCV pinhole K (3x3) and T_world_from_optical (4x4).

    OpenGL camera frame: +X right, +Y up, -Z forward.
    OpenCV optical frame: +X right, +Y down, +Z forward.
    Change of basis: S = diag(1, -1, -1, 1), det(S[:3,:3]) = +1.
    """
    if isinstance(width, bool) or isinstance(height, bool) or int(width) <= 0 or int(height) <= 0:
        raise ValueError(f"Camera dimensions must be positive integers, got width={width!r}, height={height!r}")
    w, h = float(int(width)), float(int(height))

    v_gl = _reshape_gl_matrix(view_matrix, "view_matrix")
    p_gl = _reshape_gl_matrix(projection_matrix, "projection_matrix")
    if not np.isfinite(v_gl).all() or not np.isfinite(p_gl).all():
        raise ValueError("PyBullet view/projection matrices must be finite")

    s_cv_from_gl = np.diag([1.0, -1.0, -1.0, 1.0])
    t_opt_from_world = s_cv_from_gl @ v_gl
    t_world_from_optical = np.linalg.inv(t_opt_from_world)
    t_world_from_optical[3, :] = [0.0, 0.0, 0.0, 1.0]

    fx = 0.5 * w * float(p_gl[0, 0])
    fy = 0.5 * h * float(p_gl[1, 1])
    cx = 0.5 * w * (1.0 - float(p_gl[0, 2])) - 0.5
    cy = 0.5 * h * (1.0 + float(p_gl[1, 2])) - 0.5
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"Derived non-positive OpenCV focal lengths: fx={fx}, fy={fy}")
    intrinsic_k = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return intrinsic_k, t_world_from_optical


def _evaluate_calvin_oracle(oracle: Any, start_info: Any, current_info: Any, task_id: str) -> bool:
    """Evaluate CALVIN official task oracle cleanly across callable or Tasks.get_task_info_for_set()."""
    get_task_info = getattr(oracle, "get_task_info_for_set", None)
    if callable(get_task_info):
        completed: Any = get_task_info(start_info, current_info, {task_id})
        return bool(task_id in completed)
    if callable(oracle):
        return bool(oracle(start_info, current_info, task_id))
    raise TypeError(f"Unsupported CALVIN oracle object: {type(oracle).__name__}")


def _extract_robot_pose_and_gripper(
    obs: Mapping[str, Any],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float], float]:
    """Extract world TCP (xyz, wxyz_quat, normalized_gripper_0_to_1) from CALVIN robot_obs."""
    robot_obs = np.asarray(obs["robot_obs"], dtype=np.float64).ravel()
    if robot_obs.size < 7:
        raise ValueError(f"CALVIN robot_obs must have at least 7 values, got {robot_obs.size}")
    pos = (float(robot_obs[0]), float(robot_obs[1]), float(robot_obs[2]))
    q_list = [float(v) for v in rpy_to_quaternion(robot_obs[3:6]).tolist()]
    quat = (q_list[0], q_list[1], q_list[2], q_list[3])
    # CALVIN robot_obs[6] is gripper width in metres (~[0.0, 0.08]), robot_obs[14] is discrete action {-1, +1}.
    if robot_obs.size >= 15 and math.isfinite(float(robot_obs[6])):
        opening = float(np.clip(robot_obs[6] / 0.08, 0.0, 1.0))
    else:
        raw_g = float(robot_obs[6])
        opening = float(np.clip((raw_g + 1.0) / 2.0 if raw_g < 0.0 else raw_g, 0.0, 1.0))
    return pos, quat, opening


def _resize_rgb(rgb: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if (h, w) == target_hw:
        return arr.copy()
    # PIL resize expects (width, height)
    return np.asarray(
        Image.fromarray(arr).resize((target_hw[1], target_hw[0]), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


def _resize_depth(depth: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(depth, dtype=np.float32)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if (h, w) == target_hw:
        return arr.copy()
    return np.asarray(
        Image.fromarray(arr, mode="F").resize((target_hw[1], target_hw[0]), Image.Resampling.NEAREST),
        dtype=np.float32,
    )


class SequentialChainEpisode:
    """CALVIN LH-MTLC sequential multi-subtask episode adhering strictly to ADR-06.

    - ``agent_finish`` (default): zero step-level oracle leakage; agent calls ``submit_subtask(summary)``
      to evaluate current subtask once. Passing advances without resetting physics; failing or hitting
      ``subtask_max_steps`` stops the chain immediately at ``chain_completed_len = k``.
    - ``step_oracle`` (optional VLA alignment): evaluates oracle at each step, advances automatically
      without resetting physics, never exposes ``submit_subtask``, and marks ``oracle_assisted=True``
      + ``oracle_badge="[Step-Oracle-Advance]"``.
    """

    def __init__(
        self,
        env: Any,
        oracle: Any,
        subtasks: Sequence[Mapping[str, Any]],
        *,
        episode_id: str,
        metadata: Mapping[str, Any] | None = None,
        advance_mode: Literal["agent_finish", "step_oracle"] = "agent_finish",
        subtask_max_steps: int = 360,
        depth_enabled: bool = False,
        cameras: Sequence[str] | None = None,
        camera_sizes: Mapping[str, tuple[int, int]] | None = None,
        initial_obs: Mapping[str, Any] | None = None,
        initial_info: Any = None,
        control_frequency_hz: float = 30.0,
    ) -> None:
        if advance_mode not in VALID_ADVANCE_MODES:
            raise ValueError(f"advance_mode must be one of {VALID_ADVANCE_MODES}, got {advance_mode!r}")
        if isinstance(subtask_max_steps, bool) or int(subtask_max_steps) < 1:
            raise ValueError("subtask_max_steps must be a positive integer")
        if not subtasks:
            raise ValueError("SequentialChainEpisode requires at least one subtask")

        self.env = env
        self.oracle = oracle
        self.subtasks = [
            {
                "task_id": str(st["task_id"]),
                "instruction": str(st["instruction"]),
            }
            for st in subtasks
        ]
        self.episode_id = episode_id
        self.advance_mode = advance_mode
        self.oracle_assisted = advance_mode == "step_oracle"
        self.subtask_max_steps = int(subtask_max_steps)
        self.depth_enabled = bool(depth_enabled)

        selected = CAMERAS if cameras is None else tuple(cameras)
        if not selected or len(selected) != len(set(selected)) or set(selected) - set(CAMERAS):
            raise ValueError(f"CALVIN cameras must be a unique non-empty subset of {CAMERAS}, got {selected!r}")
        self.cameras = selected
        self.camera_sizes: dict[str, tuple[int, int]] = {
            cam: (int(camera_sizes[cam][0]), int(camera_sizes[cam][1]))
            if (camera_sizes and cam in camera_sizes)
            else NATIVE_CAMERA_SIZES[cam]
            for cam in self.cameras
        }

        self.obs: Mapping[str, Any] = initial_obs if initial_obs is not None else env.get_obs()
        self.start_info: Any = initial_info if initial_info is not None else env.get_info()
        self.steps = 0
        self.subtask_index = 0
        self.subtask_steps = 0
        self.subtask_start_step = 0
        self.chain_completed_len = 0
        self.subtask_results: list[dict[str, Any]] = []
        self.ended = False
        self._end_reason: str | None = None
        self.closed = False
        self.outcome: dict[str, Any] | None = None
        _, _, init_grip = _extract_robot_pose_and_gripper(self.obs)
        self.gripper_command = init_grip

        chain_meta: dict[str, Any] = {
            "total_subtasks": len(self.subtasks),
            "current_subtask_index": 0,
            "chain_completed_len": 0,
            "subtask_max_steps": self.subtask_max_steps,
            "advance_mode": self.advance_mode,
            "oracle_assisted": self.oracle_assisted,
        }
        if self.oracle_assisted:
            chain_meta["oracle_badge"] = STEP_ORACLE_BADGE

        self.metadata: dict[str, Any] = {
            **dict(metadata or {}),
            "benchmark": "calvin",
            "advance_mode": self.advance_mode,
            "oracle_assisted": self.oracle_assisted,
            "total_subtasks": len(self.subtasks),
            "subtask_max_steps": self.subtask_max_steps,
            "cameras": list(self.cameras),
            "camera_sizes": {k: list(v) for k, v in self.camera_sizes.items()},
        }
        if self.oracle_assisted:
            self.metadata["oracle_badge"] = STEP_ORACLE_BADGE

        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name="arm",
                    control_frame="world",
                    rotation_radius_m=0.15,
                    grasp_site_description="Franka Panda end-effector TCP in CALVIN world coordinates; gripper 0 closed, 1 open.",
                    control=ArmControlCapabilities(
                        commands=["pose"],
                        rotation="full",
                        rotation_reference="measured",
                    ),
                )
            ],
            cameras=[
                CameraDescription(
                    name=cam,
                    role="wrist" if cam == "rgb_gripper" else "scene",
                    has_depth=self.depth_enabled,
                    has_calibration=True,
                )
                for cam in self.cameras
            ],
            control_frequency_hz=float(control_frequency_hz),
            max_episode_steps=self.subtask_max_steps * len(self.subtasks),
            metadata={
                "control_constraints": "Full 6-DoF world pose + gripper opening on CALVIN Franka Panda.",
                "observation_source": "calvin_pybullet",
                "yaw_enabled": True,
                "depth_enabled": self.depth_enabled,
                "camera_calibration_enabled": True,
                "camera_intrinsics_enabled": True,
                "camera_extrinsics_enabled": True,
                "sequential_chain": chain_meta,
            },
        )

    @property
    def current_subtask(self) -> dict[str, str]:
        idx = min(self.subtask_index, len(self.subtasks) - 1)
        return self.subtasks[idx]

    def episode_identity(self) -> tuple[str, dict[str, Any]]:
        return self.current_subtask["instruction"], dict(self.metadata)

    def read_state(self) -> EnvironmentState:
        pos, quat, opening = _extract_robot_pose_and_gripper(self.obs)
        return EnvironmentState(
            arms={
                "arm": ArmState(
                    control_pose=Pose(position=pos, quaternion=quat),
                    gripper=opening,
                    gripper_command=self.gripper_command,
                )
            },
            state_version=self.steps,
            native_steps=self.steps,
            ended=self.ended,
            metadata={
                "subtask_index": self.subtask_index,
                "subtask_steps": self.subtask_steps,
                "subtask_remaining_steps": max(0, self.subtask_max_steps - self.subtask_steps),
                "total_subtasks": len(self.subtasks),
                "chain_completed_len": self.chain_completed_len,
                "current_instruction": self.current_subtask["instruction"],
                **({"stop_reason": self._end_reason} if self._end_reason else {}),
            },
        )

    def validate_commands(self, commands, mode: str) -> None:
        if mode != "pose":
            raise RequestRejected("CALVIN supports native-solver pose control only")
        for command in commands:
            if (
                not isinstance(command, PoseCommand)
                or command.solver != "native"
                or set(command.arms) != {"arm"}
                or not isinstance(command.arms["arm"], ArmCommand)
            ):
                raise RequestRejected("Supply one native-solver pose and gripper opening for 'arm'")
            q_arr = np.asarray(command.arms["arm"].pose.quaternion, dtype=np.float64)
            if q_arr.shape != (4,) or not np.isfinite(q_arr).all() or float(np.linalg.norm(q_arr)) <= 1e-12:
                raise RequestRejected("Invalid non-unit or zero quaternion")
            try:
                self._encode_action(command)
            except (ValueError, TypeError) as exc:
                raise RequestRejected(str(exc)) from exc

    def _encode_action(self, command: PoseCommand) -> tuple[tuple[float, float, float], tuple[float, float, float], int]:
        arm_cmd = command.arms["arm"]
        if not isinstance(arm_cmd, ArmCommand):
            raise RequestRejected("Supply one native-solver pose and gripper opening for 'arm'")
        pos = [float(v) for v in arm_cmd.pose.position]
        rpy = [float(v) for v in quaternion_to_rpy(arm_cmd.pose.quaternion).tolist()]
        target_pos = (pos[0], pos[1], pos[2])
        target_rpy = (rpy[0], rpy[1], rpy[2])
        # CALVIN absolute action format: (target_pos_xyz, target_orn_euler_xyz, gripper_action in {-1, +1})
        grip_action = 1 if float(arm_cmd.gripper) >= 0.5 else -1
        return (target_pos, target_rpy, grip_action)

    def _record_subtask_result(self, *, passed: bool, reason: str, summary: str | None = None) -> None:
        s0 = self.subtask_start_step + 1 if self.subtask_steps > 0 else self.subtask_start_step
        s1 = self.steps
        st = self.current_subtask
        entry: dict[str, Any] = {
            "subtask_index": self.subtask_index,
            "task_id": st["task_id"],
            "instruction": st["instruction"],
            "passed": bool(passed),
            "steps_used": self.subtask_steps,
            "physics_step_range": [s0, s1],
            "reason": reason,
        }
        if summary is not None:
            entry["summary"] = summary
        self.subtask_results.append(entry)

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        self.validate_commands([command], "pose")
        if self.ended or self.closed:
            raise RequestRejected("Episode has ended")

        action = self._encode_action(command)
        step_out = self.env.step(action)
        self.obs = step_out[0] if isinstance(step_out, tuple) else step_out
        self.steps += 1
        self.subtask_steps += 1
        arm_cmd = command.arms["arm"]
        if not isinstance(arm_cmd, ArmCommand):
            raise RequestRejected("Supply one native-solver pose and gripper opening for 'arm'")
        self.gripper_command = float(arm_cmd.gripper)

        diagnostics: dict[str, Any] = {
            "executed_steps": 1,
            "subtask_index": self.subtask_index,
            "subtask_steps": self.subtask_steps,
        }

        if self.advance_mode == "agent_finish":
            # STRICT ADR-06: NEVER query oracle during step_pose() in agent_finish mode!
            if self.subtask_steps >= self.subtask_max_steps:
                self._record_subtask_result(passed=False, reason="subtask_budget_exhausted")
                self.ended = True
                self._end_reason = "subtask_budget_exhausted"
                diagnostics["stop_reason"] = "subtask_budget_exhausted"
            return StepReceipt(accepted=True, state=self.read_state(), diagnostics=diagnostics)

        # step_oracle mode (optional VLA-aligned mode with mandatory oracle_assisted tagging)
        current_info = self.env.get_info()
        passed = _evaluate_calvin_oracle(self.oracle, self.start_info, current_info, self.current_subtask["task_id"])
        diagnostics["oracle_assisted"] = True
        diagnostics["oracle_badge"] = STEP_ORACLE_BADGE

        if passed:
            self._record_subtask_result(passed=True, reason="step_oracle_passed")
            self.chain_completed_len = self.subtask_index + 1
            if self.subtask_index + 1 < len(self.subtasks):
                # Advance WITHOUT resetting the physical world!
                self.subtask_index += 1
                self.subtask_steps = 0
                self.subtask_start_step = self.steps
                self.start_info = current_info
                diagnostics["advanced_to_subtask"] = self.subtask_index
                diagnostics["next_instruction"] = self.current_subtask["instruction"]
                diagnostics["chain_completed_len"] = self.chain_completed_len
            else:
                self.ended = True
                self._end_reason = "chain_completed"
                diagnostics["chain_completed_len"] = self.chain_completed_len
                diagnostics["stop_reason"] = "chain_completed"
        elif self.subtask_steps >= self.subtask_max_steps:
            self._record_subtask_result(passed=False, reason="subtask_budget_exhausted")
            self.ended = True
            self._end_reason = "subtask_budget_exhausted"
            diagnostics["stop_reason"] = "subtask_budget_exhausted"

        return StepReceipt(accepted=True, state=self.read_state(), diagnostics=diagnostics)

    def submit_subtask(self, summary: str) -> SubtaskReceipt:
        """Evaluate current subtask once on agent submission (agent_finish mode only)."""
        if self.advance_mode != "agent_finish":
            raise RequestRejected("submit_subtask is only available when advance_mode='agent_finish'")
        if self.ended or self.closed:
            raise RequestRejected("Episode has already ended")
        if not isinstance(summary, str) or not summary.strip():
            raise RequestRejected("submit_subtask requires a non-empty summary")

        idx = self.subtask_index
        current_info = self.env.get_info()
        passed = _evaluate_calvin_oracle(self.oracle, self.start_info, current_info, self.current_subtask["task_id"])

        if passed:
            self._record_subtask_result(passed=True, reason="agent_submitted_passed", summary=summary)
            self.chain_completed_len = idx + 1
            if idx + 1 < len(self.subtasks):
                # Keep physical state intact; reset ONLY per-subtask step counter and baseline info!
                self.subtask_index = idx + 1
                self.subtask_steps = 0
                self.subtask_start_step = self.steps
                self.start_info = current_info
                return SubtaskReceipt(
                    accepted=True,
                    subtask_index=idx,
                    subtask_passed=True,
                    chain_completed_len=self.chain_completed_len,
                    total_subtasks=len(self.subtasks),
                    next_subtask_index=self.subtask_index,
                    next_instruction=self.current_subtask["instruction"],
                    remaining_subtask_steps=self.subtask_max_steps,
                    ended=False,
                    state=self.read_state(),
                    diagnostics={"physics_reset": False},
                )
            # Final subtask passed!
            self.ended = True
            self._end_reason = "chain_completed"
            return SubtaskReceipt(
                accepted=True,
                subtask_index=idx,
                subtask_passed=True,
                chain_completed_len=self.chain_completed_len,
                total_subtasks=len(self.subtasks),
                next_subtask_index=None,
                next_instruction=None,
                remaining_subtask_steps=0,
                ended=True,
                state=self.read_state(),
                diagnostics={"physics_reset": False, "chain_completed": True},
            )

        # Failed submission -> STOP CHAIN IMMEDIATELY at chain_completed_len = idx (no iterative probing!)
        self._record_subtask_result(passed=False, reason="oracle_rejected", summary=summary)
        self.ended = True
        self._end_reason = "oracle_rejected"
        return SubtaskReceipt(
            accepted=True,
            subtask_index=idx,
            subtask_passed=False,
            chain_completed_len=self.chain_completed_len,
            total_subtasks=len(self.subtasks),
            next_subtask_index=None,
            next_instruction=None,
            remaining_subtask_steps=0,
            ended=True,
            state=self.read_state(),
            diagnostics={"physics_reset": False, "stopped_on_failure": True},
        )

    def step_joints(self, command):
        raise RequestRejected("Joint control is unavailable in CALVIN Direct adapter")

    def step_native(self, command):
        raise RequestRejected("Raw action control is unavailable in CALVIN Direct adapter")

    def preview_joints(self, commands):
        raise RequestRejected("Joint previews are unavailable in CALVIN Direct adapter")

    def _camera_matrices(self, cam_name: str) -> tuple[Any, Any]:
        """Fetch (view_matrix, projection_matrix) from CALVIN camera object or env helper."""
        get_mats = getattr(self.env, "get_camera_matrices", None)
        if callable(get_mats):
            matrices: Any = get_mats(cam_name)
            return matrices[0], matrices[1]
        cams = getattr(self.env, "cameras", None)
        cam_idx = 0 if cam_name == "rgb_static" else 1
        cam_obj = None
        if isinstance(cams, Mapping):
            cam_obj = cams.get(cam_name)
        elif isinstance(cams, Sequence) and cam_idx < len(cams):
            cam_obj = cams[cam_idx]
        if cam_obj is None:
            raise RuntimeError(f"CALVIN environment does not expose camera matrices for {cam_name!r}")
        view = getattr(cam_obj, "viewMatrix", getattr(cam_obj, "view_matrix", None))
        if view is None and callable(getattr(cam_obj, "get_view_matrix", None)):
            view = cam_obj.get_view_matrix()
        proj = getattr(cam_obj, "projectionMatrix", getattr(cam_obj, "projection_matrix", None))
        if proj is None and callable(getattr(cam_obj, "get_projection_matrix", None)):
            proj = cam_obj.get_projection_matrix()
        # Fallback for upstream calvin_env GripperCamera whose render() computes viewMatrix dynamically per step.
        if view is None and hasattr(cam_obj, "robot_uid") and hasattr(cam_obj, "gripper_cam_link"):
            try:
                import pybullet as pb  # type: ignore[import-not-found]

                cid = getattr(cam_obj, "cid", 0)
                link_state = pb.getLinkState(cam_obj.robot_uid, cam_obj.gripper_cam_link, physicsClientId=cid)
                cam_pos = np.asarray(link_state[0], dtype=np.float64)
                rot_mat = np.asarray(pb.getMatrixFromQuaternion(link_state[1]), dtype=np.float64).reshape(3, 3)
                cam_target = cam_pos + rot_mat @ np.array([0.0, 0.0, -1.0])
                cam_up = rot_mat @ np.array([0.0, 1.0, 0.0])
                view = pb.computeViewMatrix(cam_pos.tolist(), cam_target.tolist(), cam_up.tolist())
            except Exception as exc:
                raise RuntimeError(f"Failed to compute dynamic GripperCamera viewMatrix for {cam_name!r}: {exc}") from exc
        if view is None or proj is None:
            raise RuntimeError(f"CALVIN camera {cam_name!r} missing view/projection matrices")
        return view, proj

    def capture(self, cameras=None, *, high_resolution: bool = False) -> CapturedObservation:
        names = list(self.cameras) if cameras is None else list(cameras)
        if not names or len(names) != len(set(names)) or set(names) - set(self.cameras):
            raise RequestRejected("Select unique configured CALVIN cameras")

        rgb_obs = self.obs.get("rgb_obs") or {}
        depth_obs = self.obs.get("depth_obs") or {}
        frames: dict[str, CameraFrame] = {}
        for cam in names:
            if cam not in rgb_obs:
                raise RuntimeError(f"CALVIN observation missing rgb_obs[{cam!r}]")
            target_hw = self.camera_sizes[cam]
            rgb = _resize_rgb(rgb_obs[cam], target_hw)
            h, w = int(rgb.shape[0]), int(rgb.shape[1])
            view_m, proj_m = self._camera_matrices(cam)
            intrinsic_k, t_world_from_optical = pybullet_to_opencv_calibration(view_m, proj_m, w, h)

            depth = None
            if self.depth_enabled:
                depth_key = cam.replace("rgb_", "depth_")
                if depth_key not in depth_obs or depth_obs[depth_key] is None:
                    raise RuntimeError(f"CALVIN depth_enabled=True but depth_obs[{depth_key!r}] is missing")
                depth = _resize_depth(depth_obs[depth_key], target_hw)
            frames[cam] = CameraFrame(
                rgb=rgb,
                depth_m=depth,
                intrinsic_K=intrinsic_k,
                T_world_from_optical=t_world_from_optical,
                calibration={
                    "status": "calibrated",
                    "pixel_coordinates": PIXEL_COORDINATES_INTEGER_CENTERS,
                    "source": "pybullet_projection",
                },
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
            self.ended = True
            total = len(self.subtasks)
            completed = int(self.chain_completed_len)
            outcome: dict[str, Any] = {
                "task_success": completed == total,
                "chain_completed_len": completed,
                "total_subtasks": total,
                "reward": round(completed / total, 6),
                "subtask_results": list(self.subtask_results),
                "advance_mode": self.advance_mode,
                "oracle_assisted": self.oracle_assisted,
                "native_steps": self.steps,
                "max_steps": self.subtask_max_steps * total,
                "reason": reason,
                "benchmark": "calvin",
            }
            if completed < total and self._end_reason == "subtask_budget_exhausted":
                outcome["native_outcome"] = "budget_exhausted"
            if self.oracle_assisted:
                outcome["oracle_badge"] = STEP_ORACLE_BADGE
            self.outcome = outcome
        return dict(self.outcome)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            if hasattr(self.env, "close") and callable(self.env.close):
                self.env.close()


__all__ = [
    "CAMERAS",
    "NATIVE_CAMERA_SIZES",
    "STEP_ORACLE_BADGE",
    "SequentialChainEpisode",
    "VALID_ADVANCE_MODES",
    "pybullet_to_opencv_calibration",
]
