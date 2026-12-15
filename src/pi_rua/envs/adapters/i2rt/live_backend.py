"""RUA execution adapter over an independently supervised local PEAR controller."""

import threading
import time
import uuid
from typing import Any

import numpy as np

from pi_rua.core.contracts import (
    ArmCommand,
    ArmState,
    EnvironmentState,
    JointCommand,
    PoseCommand,
    RequestRejected,
    StepReceipt,
)
from pi_rua.envs.adapters.i2rt.backend import ARMS, I2rtPreviewBackend
from pi_rua.envs.adapters.i2rt.control import checked_feedback, motion_profile


class I2rtLiveBackend(I2rtPreviewBackend):
    def __init__(self, station_config, source, controller, *, episode_id, heartbeat=True, mode="commissioning"):
        super().__init__(station_config, source, episode_id=episode_id)
        if self.control_contract is None:
            raise ValueError("Live i2rt requires a pinned control_contract")
        if mode not in ("commissioning", "manipulation"):
            raise ValueError("Invalid execution mode")
        if mode == "manipulation" and self.kinematics.tcp is None:
            raise ValueError("Manipulation requires verified grasp TCP configuration")
        self.mode = mode
        self.max_ik_joint_delta = self._live_contract.value["max_ik_joint_delta_rad"]
        self.step_budget = 500 if mode == "manipulation" else 200
        self.controller = controller
        self._controller_state: dict[str, Any] = {}
        self._generation, self._steps, self._stop = None, 0, threading.Event()
        self._heartbeat_error = None
        self.description.action_binding = "i2rt_pear_commissioning"
        self.description.max_episode_steps = self.step_budget
        self.description.metadata.update(
            mode="live_" + mode,
            motion_enabled=True,
            execution_allowed=True,
            timing_is_nominal=False,
            gripper_state_available=True,
            collision_checked=False,
            commissioning_only=self.mode == "commissioning",
            max_ik_joint_delta_rad=self.max_ik_joint_delta,
            simultaneous_arm_motion=True,
        )
        self.description.control_frequency_hz = 50.0
        self.description.action_binding = "i2rt_pear_" + mode
        for arm in self.description.arms:
            if arm.control is None:
                raise ValueError("Live arms require control capabilities")
            arm.control.gripper = "binary"
        self._heartbeat_thread = None
        if heartbeat:
            controller.call("heartbeat")
            self._heartbeat_thread = threading.Thread(target=self._lease, daemon=True)
            self._heartbeat_thread.start()

    @property
    def _live_contract(self):
        if self.control_contract is None:
            raise ValueError("Live i2rt requires a pinned control_contract")
        return self.control_contract

    def _lease(self):
        while not self._stop.wait(0.5):
            try:
                self.controller.call("heartbeat")
            except Exception as exc:
                self._heartbeat_error = str(exc)
                self._stop.set()

    def read_state(self):
        self._active()
        if self._heartbeat_error:
            raise RequestRejected("Controller heartbeat failed: " + self._heartbeat_error)
        state = checked_feedback(self.controller.state())
        self._live_contract.check_peer(state)
        if state.get("execution_mode", "commissioning") != self.mode:
            raise RequestRejected("Controller/service execution mode mismatch")
        # Use the active controller's caps, including legacy bridges still running at 0.1 rad/s.
        timing = state.get("trajectory_limits", dict(motion_profile("commissioning"), dt=0.02))
        v, a, j, dt = (float(timing[k]) for k in ("velocity", "acceleration", "jerk", "dt"))
        if not (0 < v <= 0.5 and 0 < a <= 1.0 and 0 < j <= 5.0 and 0.02 <= dt <= 0.1):
            raise RequestRejected("Unsupported controller trajectory limits")
        expected = dict(
            self._live_contract.value["trajectory_profiles"][self.mode], dt=self._live_contract.value["sample_dt"]
        )
        if timing != expected:
            raise RequestRejected("Controller trajectory limits differ from pinned contract")
        self.velocity = np.minimum(self.kinematics.velocity_limits, v)
        self.acceleration, self.jerk, self.sample_dt = a, j, dt
        self.description.control_frequency_hz = 1 / dt
        self.description.metadata.update(
            max_excursion_rad=state.get("max_excursion_rad"),
            allow_gripper=state.get("allow_gripper", False),
            max_velocity_rad_s=self.velocity.tolist(),
            max_acceleration_rad_s2=a,
            max_jerk_rad_s3=j,
        )
        key = (state["controller_session"], state["generation"])
        if self._generation is not None and key != self._generation:
            self._version += 1
        self._generation, self._controller_state = key, state
        self._q = {
            n: self.kinematics.check(n, state["arms"][n]["position"][:6], margin=self.kinematics.feedback_margin)
            for n in ARMS
        }
        return EnvironmentState(
            state_version=self._version,
            native_steps=self._steps,
            arms={
                n: ArmState(
                    joints=self._q[n].tolist(),
                    control_pose=self.kinematics.fk(n, self._q[n], measured=True),
                    gripper=float(np.clip(state["arms"][n]["position"][6], 0, 1)),
                    gripper_command=float(state["targets"][n][6]),
                    metadata=dict(
                        gripper_available=True,
                        feedback_age_s=time.monotonic() - state["arms"][n]["sampled_monotonic_s"],
                        velocity_rad_s=state["arms"][n]["velocity"][:6],
                        control_frame=self.description.arms[ARMS.index(n)].control_frame,
                        **self.kinematics.arm_state_metadata(n, self._q[n]),
                    ),
                )
                for n in ARMS
            },
            metadata=dict(
                historical=False,
                continuous_joint_feedback=True,
                source_mode=self.source.mode,
                motion_enabled=True,
                controller_status=state["status"],
                controller_generation=state["generation"],
                controller_session=state["controller_session"],
                controller_settled=bool(state.get("arrival", {}).get("settled", False)),
                control_contract_sha256=self._live_contract.sha256,
                collision_checked=False,
                accuracy_validated=self.candidate["accuracy_validated"],
                allow_gripper=state.get("allow_gripper", False),
                max_excursion_rad=state.get("max_excursion_rad"),
                execution_mode=self.mode,
                trajectory_limits=timing,
                max_ik_joint_delta_rad=self.max_ik_joint_delta,
                commissioning_only=self.mode == "commissioning",
            ),
        )

    def capture(self, cameras=None, *, high_resolution=False):
        # The parent's snapshot-ID change counter is for recorded sources. Live state versions follow controller generations.
        self.read_state()
        self._snapshot = None
        return super().capture(cameras, high_resolution=high_resolution)

    def _targets(self, commands):
        self.read_state()
        checked_feedback(self._controller_state, require_ready=True)
        if not commands or len(commands) > 50:
            raise RequestRejected("Supply 1..50 commands")
        current = {n: q.copy() for n, q in self._measured_joints().items()}
        targets, solutions = [], []
        for command in commands:
            if (
                not isinstance(command, (JointCommand, PoseCommand))
                or not command.arms
                or not set(command.arms) <= set(ARMS)
            ):
                raise RequestRejected("Only named joint/pose commands are accepted")
            if isinstance(command, PoseCommand) and command.solver != "native":
                raise RequestRejected("i2rt requires its registered numerical IK")
            target, solved = {n: q.copy() for n, q in current.items()}, {}
            for n, value in command.arms.items():
                if (
                    not self._controller_state.get("allow_gripper", False)
                    and abs(value.gripper - self._controller_state["targets"][n][6]) > 1e-6
                ):
                    raise RequestRejected("Gripper execution not enabled for this commissioning session")
                if isinstance(value, ArmCommand):
                    solved[n] = self.kinematics.ik(n, value.pose, current[n], max_joint_delta=self.max_ik_joint_delta)
                    target[n] = np.asarray(solved[n]["joints"])
                else:
                    target[n] = self.kinematics.check(n, value.joints)
            targets.append(target)
            solutions.append(solved)
            current = target
        return targets, solutions

    def validate_commands(self, commands, mode):
        if mode not in ("preview", "validate", "execute"):
            raise RequestRejected("Unsupported command mode")
        targets, _ = self._targets(commands)
        state = self._controller_state
        full_targets = []
        intent = {n: state["targets"][n][6] for n in ARMS}
        for command, target in zip(commands, targets, strict=True):
            for n in command.arms:
                intent[n] = float(command.arms[n].gripper)
            full_targets.append({n: target[n].tolist() + [intent[n]] for n in ARMS})
        return self.controller.call(
            "validate", targets_sequence=full_targets, control_contract_sha256=self._live_contract.sha256
        )

    def preview_commands(self, commands):
        checked = self.validate_commands(commands, "preview")
        result = super().preview_commands(commands)
        result["controller_policy_validated"] = True
        if isinstance(checked, dict):
            result["controller_trajectory"] = checked
        result["note"] = (
            "Nominal declared-control-frame preview at active controller caps; controller_trajectory reports bounded chunk timing. "
            "Timing excludes settling and gripper operations. No collision certification. Use separate gripper operations."
        )
        return result

    def step_pose(self, command):
        if self._steps >= self.step_budget:
            raise RequestRejected("Commissioning step budget exhausted")
        targets, solutions = self._targets([command])
        state = self._controller_state
        full = {
            n: targets[0][n].tolist()
            + [float(command.arms[n].gripper if n in command.arms else state["targets"][n][6])]
            for n in ARMS
        }
        result = self.controller.call(
            "execute",
            request_id=str(uuid.uuid4()),
            session=state["controller_session"],
            generation=state["generation"],
            targets=full,
            control_contract_sha256=self._live_contract.sha256,
        )
        if result.get("status") != "completed":
            # Partial/unknown execution must fail the episode; never silently retry a physical command.
            raise RuntimeError("Controller execution did not complete: " + str(result))
        self._steps += 1
        after = self.read_state()
        if result.get("settled") is not True:
            raise RuntimeError("Controller completion did not establish settled arrival")
        checked_feedback(self._controller_state, require_ready=True)
        return StepReceipt(
            accepted=True,
            state=after,
            diagnostics=dict(controller=result, ik_solutions=solutions, collision_checked=False),
        )

    step_joints = step_pose

    def finish(self, reason, status=None):
        self.controller.stop()
        return dict(
            task_success=None,
            claimed_status=status,
            reason=reason,
            native_steps=self._steps,
            execution_uncertain=False,
            physical_task_evaluated=False,
            evaluation_scope="operator_" + self.mode,
            motion_enabled=True,
            stopped=True,
        )

    def close(self):
        if self._closed:
            return
        self._stop.set()
        try:
            self.controller.stop()
        finally:
            if self._heartbeat_thread:
                self._heartbeat_thread.join(timeout=2)
            if hasattr(self.source, "close"):
                self.source.close()
            self.controller.close()
            super().close()
