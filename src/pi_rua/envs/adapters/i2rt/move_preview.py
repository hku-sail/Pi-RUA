"""Run the actual shared move loop against a pure kinematic backend, never motors."""

import numpy as np

from pi_rua.core.contracts import RequestRejected, StepReceipt
from pi_rua.embodied.manipulation.motion import MotionExecutor
from pi_rua.envs.adapters.i2rt.control import checked_feedback, joint_chunks
from pi_rua.envs.adapters.i2rt.kinematics import IKRejected


class PredictedBackend:
    def __init__(self, backend, state):
        self.description = backend.description
        self.kinematics = backend.kinematics
        self.state = state.model_copy(deep=True)
        self.state.metadata = dict(self.state.metadata, simulated=True, continuous_joint_feedback=False)
        self.limit = getattr(backend, "max_ik_joint_delta", None)
        self.targets, self.commands, self.solutions = [], [], []

    def read_state(self):
        return self.state.model_copy(deep=True)

    def step_pose(self, command):
        target = {n: list(a.joints) + [a.gripper_command] for n, a in self.state.arms.items()}
        solved = {}
        for name, value in command.arms.items():
            if abs(value.gripper - self.state.arms[name].gripper_command) > 1e-6:
                raise RequestRejected("Move preview preserves gripper drive intent; use separate grasp/release")
            try:
                solved[name] = self.kinematics.ik(
                    name, value.pose, self.state.arms[name].joints, max_joint_delta=self.limit
                )
            except IKRejected as exc:
                raise IKRejected(
                    exc.diagnostics["code"],
                    **{k: v for k, v in exc.diagnostics.items() if k not in ("code", "arm")},
                    waypoint_index=len(self.targets),
                    failed_waypoint_position=[round(float(v), 6) for v in value.pose.position],
                    failed_waypoint_quaternion=[round(float(v), 6) for v in value.pose.quaternion],
                    arm=name,
                ) from exc
            target[name][:6] = solved[name]["joints"]
        for name, values in target.items():
            arm = self.state.arms[name]
            arm.joints = values[:6]
            arm.control_pose = self.kinematics.fk(name, values[:6])
            arm.metadata.pop("joint_limit_tightest", None)
            arm.metadata.update(self.kinematics.arm_state_metadata(name, values[:6]))
        self.state.native_steps += 1
        self.targets.append(target)
        self.commands.append(command.model_dump(mode="json"))
        self.solutions.append(solved)
        return StepReceipt(
            accepted=True, state=self.read_state(), diagnostics=dict(ik_solutions=solved, simulated=True)
        )


def preview_move(backend, request, state):
    if hasattr(backend, "controller"):
        checked_feedback(backend._controller_state, require_ready=True)
    virtual = PredictedBackend(backend, state)
    result = MotionExecutor(virtual).move(request)
    if not result["pose_reached"]:
        raise RequestRejected("MOVE_PREVIEW_INCOMPLETE: " + result["stop_reason"] + "; revise path or max_steps")
    controller = None
    if hasattr(backend, "controller") and virtual.targets:
        controller = backend.controller.call(
            "validate", targets_sequence=virtual.targets, control_contract_sha256=backend.control_contract.sha256
        )
    start = {n: list(a.joints) + [a.gripper_command] for n, a in state.arms.items()}
    elapsed, trajectory, segments = 0.0, [], []
    # Match controller joint interpolation as well as the high-level move waypoint generator.
    for index, target in enumerate(virtual.targets):
        for rows, rate in joint_chunks(
            start,
            target,
            velocity=float(np.min(backend.velocity)),
            acceleration=backend.acceleration,
            jerk=backend.jerk,
            dt=backend.sample_dt,
        ):
            if len(trajectory) + len(rows) > 6000:
                raise RequestRejected("Move preview exceeds 6000 trajectory samples; preview a shorter path")
            for row_index, row in enumerate(rows):
                trajectory.append(
                    dict(
                        time_s=elapsed + row_index / rate,
                        command_index=index,
                        arms={
                            n: dict(
                                joints=row[i * 7 : i * 7 + 6],
                                control_pose=backend.kinematics.fk(n, row[i * 7 : i * 7 + 6], measured=True).model_dump(
                                    mode="json"
                                ),
                            )
                            for i, n in enumerate(("left", "right"))
                        },
                    )
                )
            elapsed += len(rows) / rate
            segments.append(dict(waypoint_index=index, samples=len(rows), rate_hz=rate))
        start = target
    return dict(
        valid=True,
        planning_scope="shared_move_waypoints",
        move=request.model_dump(mode="json", exclude_none=True),
        source_state=state.model_dump(mode="json"),
        predicted_final_state=virtual.read_state().model_dump(mode="json"),
        trajectory=trajectory,
        duration_s=elapsed,
        waypoint_count=len(virtual.targets),
        waypoint_commands=virtual.commands,
        joint_targets=virtual.targets,
        segments=segments,
        controller_policy_validated=controller is not None,
        controller_trajectory=controller,
        simulated_move_feedback=result,
        no_execution=True,
        collision_checked=False,
        max_ik_joint_delta_rad=virtual.limit,
        resolved_move_parameters=request.parameters().model_dump(mode="json"),
        control_contract_sha256=backend.control_contract.sha256 if backend.control_contract else None,
        note="Read-only predicted path using the actual shared MotionExecutor and controller interpolation. "
        "Actual move replans from measured feedback; duration excludes settling/gripper/model time.",
    )
