"""Prepared i2rt perception/planning backend; all execution paths reject."""

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from pi_rua.core.contracts import (
    ArmCommand,
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    JointCommand,
    PoseCommand,
    RequestRejected,
    StepReceipt,
)
from pi_rua.embodied.perception.frames import CameraFrame
from pi_rua.envs.adapters.i2rt.geometry import StationGeometry
from pi_rua.envs.adapters.i2rt.kinematics import Kinematics
from pi_rua.envs.services.environment.snapshots import CapturedObservation

ARMS = ("left", "right")
CAMERAS = ("head", "left_wrist", "right_wrist")


class I2rtPreviewBackend:
    def __init__(
        self,
        station_config,
        source,
        *,
        episode_id,
        max_velocity=0.1,
        max_acceleration=0.2,
        max_jerk=1.0,
        sample_dt=0.05,
    ):
        self.config_path = Path(station_config).resolve()
        self.config = json.loads(self.config_path.read_text())
        if self.config.get("profile") not in (
            dict(width=848, height=480, fps=30),
            dict(width=1280, height=720, fps=30),
        ):
            raise ValueError("Formal i2rt preview supports explicit 848x480@30 or 1280x720@30 profiles")
        base = self.config_path.parent
        self.geometry = StationGeometry(
            (base / self.config["arm_urdf"]).resolve(), (base / self.config["station_urdf"]).resolve()
        )
        spec = self.config.get("perception_candidate", {})
        if spec.get("model") != "mounts_A_train":
            raise ValueError("Expected the retained mounts_A_train candidate")
        self.candidate = self.geometry.apply_perception_candidate(spec, base)
        self.kinematics = Kinematics(self.geometry, self.config.get("tcp_calibration"), base)
        self.control_contract = None
        if contract_spec := self.config.get("control_contract"):
            from .control_contract import ControlContract

            self.control_contract = ControlContract.load(base / contract_spec["path"], contract_spec["sha256"])
            self.control_contract.check_models(
                self.geometry.hashes, self.config.get("tcp_calibration", {}).get("sha256")
            )
            self.kinematics.configure(self.control_contract)
            self.geometry.control_contract = self.control_contract
        if not (
            0 < max_velocity <= 0.5 and 0 < max_acceleration <= 1.0 and 0 < max_jerk <= 5.0 and 0.01 <= sample_dt <= 0.1
        ):
            raise ValueError("Invalid bounded nominal preview timing")
        self.velocity = np.minimum(self.kinematics.velocity_limits, max_velocity)
        self.acceleration, self.sample_dt = max_acceleration, sample_dt
        self.jerk = max_jerk
        self.source, self.episode_id = source, episode_id
        if source.mode not in ("recorded", "supported_capture", "controller_capture"):
            raise ValueError("Unsupported observation mode")
        self._snapshot: dict[str, Any] | None = None
        self._images = None
        self._q: dict[str, Any] | None = None
        self.max_ik_joint_delta: float | None = None
        self._version = 0
        self._closed = False
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=n,
                    control_frame=f"{n}_grasp_tcp" if self.kinematics.tcp else f"{n}_urdf_gripper_flange",
                    grasp_site_description=(
                        "Official linear_4310 grasp_site with PEAR tool axes; model-defined grasp TCP used consistently by FK, IK and execution."
                        if self.kinematics.tcp
                        else "URDF gripper flange; identity control offset. NOT a fingertip or calibrated grasp TCP."
                    ),
                    rotation_radius_m=0.2,
                    joint_names=[f"joint{i}" for i in range(1, 7)],
                    control=ArmControlCapabilities(commands=["joints", "pose"], gripper="fixed", joint_preview=True),
                )
                for n in ARMS
            ],
            cameras=[
                CameraDescription(name=n, role="scene" if n == "head" else "wrist", has_depth=False) for n in CAMERAS
            ],
            control_frequency_hz=1 / sample_dt,
            max_episode_steps=1,
            action_binding="i2rt_preview_only",
            metadata=dict(
                mode="preview_only",
                motion_enabled=False,
                execution_allowed=False,
                observation_source=source.mode,
                camera_profile=self.config["profile"],
                camera_intrinsics_enabled=True,
                camera_extrinsics_enabled=True,
                control_frame=(
                    "Official grasp TCP with PEAR axes, world metres / wxyz"
                    if self.kinematics.tcp
                    else "URDF gripper flange, world metres / wxyz; fingertip TCP uncalibrated"
                ),
                tcp_calibration=self.config.get("tcp_calibration"),
                world="midpoint_of_parallel_arm_bases",
                collision_checked=False,
                robot_model_sha256=self.geometry.hashes,
                perception_candidate=self.candidate,
                timing_is_nominal=True,
                max_velocity_rad_s=self.velocity.tolist(),
                max_acceleration_rad_s2=max_acceleration,
                max_jerk_rad_s3=max_jerk,
                gripper_state_available=False,
                **({"control_contract": self.control_contract.metadata()} if self.control_contract else {}),
            ),
        )

    def _measured_joints(self):
        if self._q is None:
            raise RequestRejected("Initialize joint feedback before planning")
        return self._q

    def _active(self):
        if self._closed:
            raise RequestRejected("i2rt preview episode is closed")

    def read_state(self):
        self._active()
        if self._q is None or self._snapshot is None:
            raise RequestRejected("Initialize a capture before reading state")
        violations = {
            n: np.maximum(self.kinematics.limits_for(n)[:, 0] - q, 0).tolist()
            for n, q in self._measured_joints().items()
        }
        return EnvironmentState(
            state_version=self._version,
            native_steps=0,
            arms={
                n: ArmState(
                    control_pose=self.kinematics.fk(n, q, measured=True),
                    joints=q.tolist(),
                    gripper=0.0,
                    gripper_command=0.0,
                    metadata=dict(
                        gripper_available=False,
                        gripper_value_is_placeholder=True,
                        pose_source="URDF_FK_of_snapshot_joints",
                        control_frame=f"{n}_grasp_tcp" if self.kinematics.tcp else f"{n}_urdf_gripper_flange",
                        **self.kinematics.arm_state_metadata(n, q),
                    ),
                )
                for n, q in self._measured_joints().items()
            },
            metadata=dict(
                motion_enabled=False,
                execution_allowed=False,
                source_mode=self.source.mode,
                source_snapshot_id=self._snapshot["snapshot_id"],
                source_captured_at=self._snapshot["captured_at"],
                observation_age_s=max(0.0, time.time() - self._snapshot["captured_at"]),
                historical=True,
                continuous_joint_feedback=False,
                lower_limit_excursion_rad=violations,
                accuracy_validated=self.candidate["accuracy_validated"],
            ),
        )

    def capture(self, cameras=None, *, high_resolution=False):
        self._active()
        names = list(CAMERAS) if cameras is None else cameras
        if not names or len(names) != len(set(names)) or not set(names) <= set(CAMERAS):
            raise RequestRejected("Select unique configured cameras")
        manifest, images = self.source.read()
        if set(manifest["cameras"]) != set(CAMERAS):
            raise RequestRejected("Capture must include all three cameras")
        measured = manifest["state"]["metadata"]["measured_joints_rad"]
        if set(measured) != set(ARMS):
            raise RequestRejected("Capture must include both measured arms")
        q = {n: self.kinematics.check(n, measured[n], margin=self.kinematics.feedback_margin) for n in ARMS}
        poses = self.geometry.cameras(q)
        frames = {}
        for n, camera in manifest["cameras"].items():
            calibration = camera.get("calibration") or {}
            shape = [self.config["profile"]["height"], self.config["profile"]["width"]]
            if camera["image_size"] != shape or images[n].shape != (*shape, 3):
                raise RequestRejected("Capture profile differs from configured image size")
            candidate = calibration.get("perception_candidate") or {}
            if (
                candidate.get("sha256") != self.candidate["sha256"]
                or candidate.get("model") != "mounts_A_train"
                or candidate.get("motion_approved") is not self.candidate["motion_approved"]
                or (
                    self.candidate["motion_approved"]
                    and any(
                        candidate.get(k) != self.candidate[k]
                        for k in ("status", "accuracy_validated", "validation_basis", "validated_on")
                    )
                )
                or calibration.get("model_sha256") != self.geometry.hashes
            ):
                raise RequestRejected("Capture calibration provenance differs from configured geometry")
            if not np.allclose(camera["T_world_from_optical"], poses[n], atol=1e-7, rtol=0):
                raise RequestRejected("Capture optical transform disagrees with measured FK and configured mounts")
            k = np.asarray(camera["intrinsic_K"], dtype=float)
            if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
                raise RequestRejected("Invalid capture intrinsics")
            frames[n] = CameraFrame(images[n], intrinsic_K=k, T_world_from_optical=poses[n], calibration=calibration)
        if self._snapshot is not None and self._snapshot["snapshot_id"] != manifest["snapshot_id"]:
            self._version += 1
        self._snapshot, self._images, self._q = copy.deepcopy(manifest), images, q
        state = self.read_state()
        return CapturedObservation(
            self.episode_id,
            self._version,
            manifest["captured_at"],
            state.model_dump(mode="json"),
            {n: frames[n] for n in names},
        ).freeze()

    def _targets(self, commands):
        self.read_state()
        if not commands or len(commands) > 50:
            raise RequestRejected("Supply 1..50 preview commands")
        current = {n: q.copy() for n, q in self._measured_joints().items()}
        targets, solutions = [], []
        for command in commands:
            if (
                not isinstance(command, (JointCommand, PoseCommand))
                or not command.arms
                or not set(command.arms) <= set(ARMS)
            ):
                raise RequestRejected("Only named i2rt joint or pose targets are accepted for planning")
            if isinstance(command, PoseCommand) and command.solver != "native":
                raise RequestRejected("i2rt uses its own bounded numerical pose solver")
            target = {n: q.copy() for n, q in current.items()}
            solved = {}
            for n, value in command.arms.items():
                if value.gripper != 0:
                    raise RequestRejected(
                        "Gripper state is unavailable; keep placeholder gripper=0, no gripper planning"
                    )
                if isinstance(value, ArmCommand):
                    solved[n] = self.kinematics.ik(n, value.pose, current[n])
                    target[n] = np.array(solved[n]["joints"])
                else:
                    target[n] = self.kinematics.check(n, value.joints)
            targets.append(target)
            solutions.append(solved)
            current = target
        return targets, solutions

    def validate_commands(self, commands, mode):
        if mode not in ("preview", "validate"):
            raise RequestRejected("Execution is disabled; only preview/validate mode is supported")
        self._targets(commands)

    def preview_commands(self, commands):
        targets, solutions = self._targets(commands)
        current = {n: q.copy() for n, q in self._measured_joints().items()}
        trajectory, elapsed = [], 0.0
        # Quintic rest-to-rest interpolation: max s'=1.875, max |s''|=10/sqrt(3).
        for index, target in enumerate(targets):
            delta = {n: target[n] - current[n] for n in ARMS}
            duration = max(
                self.sample_dt,
                *(float(np.max(1.875 * np.abs(d) / self.velocity)) for d in delta.values()),
                *(math.sqrt(float(np.max(5.774 * np.abs(d) / self.acceleration))) for d in delta.values()),
                *(float(np.max(60 * np.abs(d) / self.jerk)) ** (1 / 3) for d in delta.values()),
            )
            steps = math.ceil(duration / self.sample_dt)
            duration = steps * self.sample_dt
            if len(trajectory) + steps + 1 > 6000:
                raise RequestRejected("Nominal preview exceeds 6000 samples")
            for t in np.linspace(0, duration, steps + 1):
                u = t / duration
                blend = 10 * u**3 - 15 * u**4 + 6 * u**5
                velocity = (30 * u**2 - 60 * u**3 + 30 * u**4) / duration
                acceleration = (60 * u - 180 * u**2 + 120 * u**3) / duration**2
                arms = {}
                for n in ARMS:
                    q = current[n] + blend * delta[n]
                    arms[n] = dict(
                        joints=q.tolist(),
                        velocity_rad_s=(velocity * delta[n]).tolist(),
                        acceleration_rad_s2=(acceleration * delta[n]).tolist(),
                        control_pose=self.kinematics.fk(n, q, measured=True).model_dump(mode="json"),
                    )
                trajectory.append(dict(time_s=elapsed + float(t), command_index=index, arms=arms))
            elapsed += duration
            current = target
        return dict(
            valid=True,
            validity_scope="joint_limits_and_nominal_kinematics_only",
            state_version=self._version,
            trajectory=trajectory,
            duration_s=elapsed,
            ik_solutions=solutions,
            source_state=self.read_state().model_dump(mode="json"),
            motion_enabled=False,
            execution_allowed=False,
            collision_checked=False,
            unverified=[
                "self_collision",
                "other_arm",
                "table",
                "camera_brackets",
                "cables",
                "scene",
                "controller_tracking",
            ],
            note="No motion occurred. Nominal trajectory in the explicitly declared control frame; scene collision clearance is checked by the operator/model, not this preview.",
        )

    def preview_joints(self, commands):
        if any(not isinstance(c, JointCommand) for c in commands):
            raise RequestRejected("Standard preview endpoint accepts joint commands only")
        return self.preview_commands(commands)

    def plan(self, request):
        state = self.read_state()
        if request.expected_state_version != state.state_version:
            raise RequestRejected("Planning observation is stale")
        if getattr(request, "move", None) is not None:
            from pi_rua.envs.adapters.i2rt.move_preview import preview_move

            result = preview_move(self, request.move, state)
        elif request.operation == "fk":
            result = dict(pose=self.kinematics.fk(request.arm, request.joints).model_dump(mode="json"))
        elif request.operation == "ik":
            if request.arm not in ARMS:
                raise RequestRejected("Unknown i2rt arm")
            seed = request.joints if request.joints is not None else self._measured_joints()[request.arm]
            result = self.kinematics.ik(
                request.arm, request.pose, seed, max_joint_delta=getattr(self, "max_ik_joint_delta", None)
            )
            if self.max_ik_joint_delta is not None and request.joints is not None:
                delta = float(np.max(abs(np.asarray(result["joints"]) - self._measured_joints()[request.arm])))
                if delta > self.max_ik_joint_delta:
                    from pi_rua.envs.adapters.i2rt.kinematics import IKRejected

                    raise IKRejected(
                        "IK_STEP_LIMIT",
                        required_joint_delta_rad=round(delta, 6),
                        max_joint_delta_rad=self.max_ik_joint_delta,
                        suggestion="Seed joints cannot bypass the measured-state step limit; preview move waypoints",
                    )
        elif request.operation == "validate":
            self.validate_commands(request.commands, "validate")
            result = dict(valid=True, validity_scope="target_joint_limits_and_IK_only")
        else:
            result = self.preview_commands(request.commands)
        return dict(
            result,
            state_version=self._version,
            execution_allowed=False,
            motion_enabled=False,
            collision_checked=False,
            source_snapshot_id=self._snapshot["snapshot_id"] if self._snapshot is not None else None,
        )

    def step_pose(self, command) -> StepReceipt:
        raise RequestRejected("i2rt preview-only backend: physical execution is disabled")

    step_joints = step_pose
    step_native = step_pose

    def finish(self, reason, status=None):
        return dict(
            task_success=None,
            reason=reason,
            claimed_status=status,
            native_steps=0,
            motion_enabled=False,
            execution_uncertain=False,
            evaluation_scope="preview_only",
            physical_task_evaluated=False,
        )

    def close(self):
        self._closed = True
