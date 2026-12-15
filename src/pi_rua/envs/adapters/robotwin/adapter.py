"""Translate public TCP targets into pinned RoboTwin EE actions."""
import time

import numpy as np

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
)
from pi_rua.core.proprioception import (
    ArmProprioception,
    HandGeometry,
    JointLimitTightest,
    compute_revolute_joint_limits,
    rotate_local_axis,
)
from pi_rua.embodied.perception.calibration import PIXEL_COORDINATES_INTEGER_CENTERS
from pi_rua.envs.services.environment.snapshots import CameraFrame, CapturedObservation

ARMS = ("left", "right")
CAMERAS = ("head_camera", "left_camera", "right_camera")

# Static ALOHA-Agilex parallel-jaw geometry in RoboTwin TCP frame
# (+X approach toward fingertips, +/-Y finger closing axis, +Z perpendicular).
# Dimensions grounded in aloha-agilex/urdf/arx5_description_isaac.urdf and
# collision_aloha_left.yml (TCP is 0.12 m forward of ee_link along local +X).
ALOHA_HAND_GEOMETRY = HandGeometry(
    closing_axis_local=[0.0, 1.0, 0.0],
    approach_axis_local=[1.0, 0.0, 0.0],
    housing_closing_span_m=0.14,
    housing_perp_span_m=0.06,
    housing_back_m=0.12,
    fingertip_forward_m=0.038,
    max_opening_m=0.09,
)

_REVOLUTE_JOINT_TYPES = frozenset({"revolute", "revolute_unwrapped"})


def _extract_joint_limits(joint):
    """Extract (lo, hi) scalar limits from a SAPIEN joint, or (None, None)."""
    get_limits = getattr(joint, "get_limits", None)
    raw_limits = get_limits() if callable(get_limits) else getattr(joint, "limits", None)
    if raw_limits is None:
        return None, None
    try:
        arr = np.asarray(raw_limits, dtype=float)
        if arr.ndim == 2 and arr.shape[0] >= 1 and arr.shape[1] >= 2:
            return float(arr[0, 0]), float(arr[0, 1])
        if arr.ndim == 1 and arr.shape[0] >= 2:
            return float(arr[0]), float(arr[1])
    except Exception:
        return None, None
    return None, None


def _effective_gripper_scale(joint, multiplier, offset, closed, opened):
    """Clamp over-driven native gripper endpoints to physically reachable joint limits.

    Upstream RoboTwin embodiments (e.g. AgileX Aloha) configure an over-driven virtual
    closed endpoint (e.g. closed=-0.01 while the prismatic joint stops at qpos=0.0) so
    position control applies closing preload. Normalizing measured qpos against the
    clamped physically reachable span maps a fully closed empty gripper to 0.0 without
    altering outgoing commands in ``native_ee_action``.
    """
    closed, opened = float(closed), float(opened)
    lo_val, hi_val = _extract_joint_limits(joint)
    if (
        lo_val is None
        or hi_val is None
        or np.isnan(lo_val)
        or np.isnan(hi_val)
        or not (lo_val < hi_val)
    ):
        return closed, opened
    u_a = (lo_val - offset) / multiplier
    u_b = (hi_val - offset) / multiplier
    u_lo, u_hi = min(u_a, u_b), max(u_a, u_b)
    if opened > closed:
        eff_closed = max(closed, u_lo)
        eff_opened = min(opened, u_hi)
    else:
        eff_closed = min(closed, u_hi)
        eff_opened = max(opened, u_lo)
    raw_span = opened - closed
    eff_span = eff_opened - eff_closed
    if (
        np.isfinite(eff_closed)
        and np.isfinite(eff_opened)
        and abs(eff_span) > 1e-9
        and (eff_span > 0) == (raw_span > 0)
    ):
        return eff_closed, eff_opened
    return closed, opened


def _extract_revolute_joint_limits(arm_joints, active_joints, qpos):
    """Compute Tier-1 revolute joint limits from SAPIEN joints (no Tier-3 escape axis)."""
    rev_names, rev_q, rev_lo, rev_hi = [], [], [], []
    for idx, joint in enumerate(arm_joints):
        get_type = getattr(joint, "get_type", None)
        jtype = get_type() if callable(get_type) else getattr(joint, "type", "revolute")
        if str(jtype).lower() not in _REVOLUTE_JOINT_TYPES:
            continue
        get_name = getattr(joint, "get_name", None)
        jname = get_name() if callable(get_name) else getattr(joint, "name", f"joint_{idx}")
        q_val = float(qpos[active_joints.index(joint)])
        lo_val, hi_val = _extract_joint_limits(joint)
        rev_names.append(str(jname))
        rev_q.append(q_val)
        rev_lo.append(lo_val)
        rev_hi.append(hi_val)
    # Intentionally omit joint_axes_world (Tier 3) on 6-DoF IK / CuRobo arms.
    return compute_revolute_joint_limits(
        rev_names, rev_q, rev_lo, rev_hi, joint_axes_world=None
    )


def native_ee_action(commands):
    """RoboTwin's EE reference is 0.12 m behind its TCP along local X."""
    action = []
    for name in ARMS:
        target = commands[name]
        q = np.asarray(target.pose.quaternion, dtype=float)
        x_world = rotate_local_axis(q, (1.0, 0.0, 0.0))
        if x_world is None:
            raise ValueError("Invalid target pose quaternion")
        position = np.asarray(target.pose.position, dtype=float) - 0.12 * np.asarray(x_world, dtype=float)
        action.extend([*position, *q, target.gripper])
    return np.asarray(action, dtype=float)


def measured_arm(robot, name):
    """Use articulation qpos, not RoboTwin's cached gripper drive targets."""
    entity = getattr(robot, name + "_entity")
    joints, qpos = entity.get_active_joints(), entity.get_qpos()
    joint, multiplier, offset = getattr(robot, name + "_gripper")[0]
    closed, opened = getattr(robot, name + "_gripper_scale")
    if multiplier == 0 or opened == closed:
        raise ValueError("The native gripper has no invertible scalar opening")
    eff_closed, eff_opened = _effective_gripper_scale(joint, multiplier, offset, closed, opened)
    opening = ((float(qpos[joints.index(joint)]) - offset) / multiplier - eff_closed) / (eff_opened - eff_closed)
    tcp = getattr(robot, "get_" + name + "_tcp_pose")()
    arm_joints = getattr(robot, name + "_arm_joints")
    pos_list = [float(v) for v in tcp[:3]]
    quat_list = [float(v) for v in tcp[3:]]
    margin, tightest = _extract_revolute_joint_limits(arm_joints, joints, qpos)
    proprio = ArmProprioception(
        approach_axis_world=rotate_local_axis(quat_list, ALOHA_HAND_GEOMETRY.approach_axis_local),
        closing_axis_world=rotate_local_axis(quat_list, ALOHA_HAND_GEOMETRY.closing_axis_local),
        joint_limit_margin_rad=margin,
        joint_limit_tightest=JointLimitTightest.model_validate(tightest) if tightest is not None else None,
    )
    return ArmState(
        control_pose=Pose(
            position=(pos_list[0], pos_list[1], pos_list[2]),
            quaternion=(quat_list[0], quat_list[1], quat_list[2], quat_list[3]),
        ),
        joints=[float(qpos[joints.index(j)]) for j in arm_joints],
        gripper=float(np.clip(opening, 0.0, 1.0)),
        gripper_command=float(getattr(robot, "get_" + name + "_gripper_val")()),
        metadata=proprio.to_metadata(),
    )


def camera_frames(observation, names, depth_enabled):
    result = {}
    for name in names:
        item = observation["observation"][name]
        # Native depth is millimetres; extrinsic_cv maps world to optical.
        depth = np.asarray(item["depth"], dtype=np.float32) / 1000.0 if depth_enabled else None
        # SAPIEN exposes OpenCV [R|t] as 3x4, without the homogeneous row.
        world_to_optical = np.eye(4)
        world_to_optical[:3] = np.asarray(item["extrinsic_cv"])
        result[name] = CameraFrame(
            np.asarray(item["rgb"]).copy(),
            depth,
            np.asarray(item["intrinsic_cv"]).copy(),
            np.linalg.inv(world_to_optical),
            {
                "status": "calibrated",
                "pixel_coordinates": PIXEL_COORDINATES_INTEGER_CENTERS,
                "source": "sapien_camera",
            },
        )
    return result


class RoboTwinAdapter:
    def __init__(self, env, *, episode_id, instruction, metadata, depth_enabled):
        self.env, self.episode_id = env, episode_id
        self.instruction, self.metadata = instruction, metadata
        self.depth_enabled = depth_enabled
        self.closed, self.finished, self.outcome = False, False, None
        self.obs = env.get_obs()
        if set(CAMERAS) - self.obs["observation"].keys():
            raise ValueError("RoboTwin requires head and both wrist cameras")
        # Validate embodiment geometry before exposing the episode service.
        for name in ARMS:
            measured_arm(env.robot, name)
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=name,
                    control_frame="world",
                    rotation_radius_m=.15,
                    grasp_site_description="Native gripper TCP centre, local X approach axis; normalized scalar opening.",
                    control=ArmControlCapabilities(
                        commands=["pose"],
                        rotation="full",
                        rotation_reference="measured",
                    ),
                )
                for name in ARMS
            ],
            cameras=[
                CameraDescription(
                    name=name,
                    role="scene" if name == "head_camera" else "wrist",
                    has_depth=depth_enabled,
                    has_calibration=True,
                )
                for name in CAMERAS
            ],
            control_frequency_hz=30.0, max_episode_steps=int(env.step_lim), observation_interval_steps=1,
            metadata={"control_constraints": "Both arms receive coordinated absolute TCP poses and scalar openings.",
                      "step_unit": "native_policy_action", "native_action_type": "ee",
                      "control_timing": "30 Hz is the upstream nominal policy rate; native trajectory duration varies.",
                      "hand_geometry": {name: ALOHA_HAND_GEOMETRY.to_metadata() for name in ARMS}},
        )

    def episode_identity(self):
        return self.instruction, self.metadata

    def read_state(self):
        steps = int(self.env.take_action_cnt)
        return EnvironmentState(arms={name: measured_arm(self.env.robot, name) for name in ARMS},
            state_version=steps, native_steps=steps,
            ended=bool(self.finished or self.env.eval_success or steps >= self.env.step_lim))

    def validate_commands(self, commands, mode):
        if mode != "pose":
            raise RequestRejected("RoboTwin Direct accepts pose commands only")
        for command in commands:
            if (
                not isinstance(command, PoseCommand)
                or command.solver != "native"
                or set(command.arms) != set(ARMS)
                or not all(isinstance(value, ArmCommand) for value in command.arms.values())
            ):
                raise RequestRejected("Supply native-solver poses and openings for both arms")
            try:
                native_ee_action(command.arms)
            except ValueError as exc:
                raise RequestRejected(str(exc)) from exc

    def step_pose(self, command):
        self.validate_commands([command], "pose")
        if self.closed or self.read_state().ended:
            raise RequestRejected("Episode has ended")
        before = int(self.env.take_action_cnt)
        # One upstream EE action owns its native planning/servo execution. Shared
        # gripper tools still own waypoint composition and tool termination.
        self.env.take_action(native_ee_action(command.arms), action_type="ee")
        if self.env.take_action_cnt != before + 1:
            raise RuntimeError("Native action did not advance exactly one policy action")
        self.obs = self.env.get_obs()
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

    def step_joints(self, command):
        raise RequestRejected("Joint control is not exposed by this Direct binding")

    def step_native(self, command):
        raise RequestRejected("Raw action control is not exposed by this Direct binding")

    def preview_joints(self, commands):
        raise RequestRejected("Joint previews are unavailable")

    def capture(self, cameras=None, *, high_resolution=False):
        names = list(CAMERAS) if cameras is None else cameras
        if not names or len(names) != len(set(names)) or set(names) - set(CAMERAS):
            raise RequestRejected("Select unique configured cameras")
        state = self.read_state()
        return CapturedObservation(self.episode_id, state.state_version, time.time(),
            state.model_dump(mode="json"), camera_frames(self.obs, names, self.depth_enabled), terminated=state.ended)

    def finish(self, reason, status=None):
        if self.outcome is None:
            self.finished = True
            native_steps = int(self.env.take_action_cnt)
            task_success = bool(self.env.eval_success)
            outcome = {
                "task_success": task_success,
                "reason": reason,
                "native_steps": native_steps,
                "step_unit": "native_policy_action",
            }
            if not task_success and native_steps >= int(self.env.step_lim):
                outcome["native_outcome"] = "budget_exhausted"
            self.outcome = outcome
        return dict(self.outcome)

    def close(self):
        if not self.closed:
            self.closed = True
            self.env.close_env()
