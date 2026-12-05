"""Model-level gripper programs built from primitive environment steps.

The program is intentionally client-side.  It plans waypoints, checks tracking
progress, and chooses when to stop; each individual command is sent through
``EnvironmentClient.step`` by the small backend adapter used by the caller.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from pi_rua.core.contracts import (
    ArmCommand,
    EnvironmentState,
    GoalRegionRequest,
    JointCommand,
    JointTarget,
    NativeCommand,
    Pose,
    PoseCommand,
    RequestRejected,
    StepReceipt,
    StepRequest,
)
from pi_rua.embodied.manipulation.contracts import (
    GripperRequest,
    HoldRequest,
    MotionParameters,
    MoveRequest,
    MoveTarget,
)
from pi_rua.embodied.manipulation.diagnostics import (
    diagnose_proactive,
    diagnose_stop,
    sanitize_joint_limit_tightest,
)
from pi_rua.embodied.manipulation.opening import OpeningTracker, StationaryGripperMonitor
from pi_rua.embodied.manipulation.pose import (
    quaternion,
    quaternion_distance,
    relative_rotation,
    rpy_to_quaternion,
)
from pi_rua.embodied.manipulation.tracker import PoseTracker as _PoseTracker

_CHAIN_ADVANCE_KEYS = (
    "advanced_to_subtask",
    "next_instruction",
    "chain_completed_len",
    "oracle_assisted",
    "oracle_badge",
)
_RECOVERY_REASONS = frozenset({"ik_failed", "joint_jump_rejected", "ik_candidate_rejected"})


@dataclass
class _MoveLoopResult:
    state: EnvironmentState
    executed: int
    reason: str
    evidence: dict[str, Any] | None
    goal_recovery: dict[str, Any] | None
    ik_statistics: Counter
    chain_advance: dict[str, Any] | None


def _pose_values(pose: Pose) -> np.ndarray:
    return np.array([*pose.position, *pose.quaternion], dtype=float)


def _pose(values) -> Pose:
    return Pose(position=tuple(values[:3]), quaternion=tuple(values[3:]))


def _rejection_evidence(diagnostics: dict) -> dict:
    """Keep the failed planning evidence; full diagnostics live in primitive receipts."""
    evidence = {key: diagnostics[key] for key in ("reason", "arm", "solver", "message") if key in diagnostics}
    arms = {
        name: {key: item[key] for key in (
            "ik_status", "max_joint_delta_rad", "joint_delta_limit_rad", "exceeded_joint_indices", "recovery",
        ) if key in item}
        for name, item in diagnostics.get("arms", {}).items()
        if "arm" not in diagnostics or name == diagnostics["arm"]
    }
    if arms:
        evidence["arms"] = arms
    return evidence


def _extract_chain_advance(diagnostics: Mapping[str, Any]) -> dict[str, Any] | None:
    if diagnostics.get("advanced_to_subtask") is None:
        return None
    return {k: diagnostics[k] for k in _CHAIN_ADVANCE_KEYS if k in diagnostics}


def _check_move_arrival(
    trackers: Mapping[str, _PoseTracker],
    openings: Mapping[str, OpeningTracker],
) -> tuple[str, dict[str, Any] | None] | None:
    if not all(tracker.reached for tracker in trackers.values()):
        return None
    if all(opening.reached is True for opening in openings.values()):
        return ("targets_reached" if openings else "pose_reached"), None
    if any(opening.reached is None for opening in openings.values()):
        return "opening_unavailable", None
    if any(opening.stalled for opening in openings.values()):
        return "opening_stalled", {"arms": {name: opening.feedback() for name, opening in openings.items()}}
    return None


class MotionExecutor:
    """Run one bounded model action against a primitive-step backend."""

    def __init__(self, backend: Any, on_step: Callable[[EnvironmentState], None] | None = None) -> None:
        self.backend = backend
        self.on_step = on_step
        self.arms = {arm.name: arm for arm in backend.description.arms}

    def _participants(self, names: list[str]) -> list[str]:
        if not names or len(names) != len(set(names)) or not set(names) <= self.arms.keys():
            raise RequestRejected("arms must name distinct supported arms")
        return [name for name in self.arms if name in names]

    def _state(self) -> EnvironmentState:
        state = self.backend.read_state()
        if set(state.arms) != set(self.arms):
            raise RuntimeError("Environment state does not match its arm description")
        return state

    def _fixed_target_quaternion(self, name: str, arm_state) -> tuple[float, float, float, float] | None:
        control = self.arms[name].control
        if control is not None and control.rotation == "fixed":
            if control.rotation_reference == "target":
                target_q = (arm_state.metadata or {}).get("target_quaternion")
                if target_q is not None:
                    return tuple(quaternion(target_q).tolist())
            return arm_state.control_pose.quaternion
        return None

    def _held(self, state: EnvironmentState) -> dict[str, ArmCommand]:
        commands: dict[str, ArmCommand] = {}
        for name, arm in state.arms.items():
            fixed_q = self._fixed_target_quaternion(name, arm)
            pose = Pose(position=arm.control_pose.position, quaternion=fixed_q) if fixed_q is not None else arm.control_pose
            commands[name] = ArmCommand(pose=pose, gripper=arm.gripper_command)
        return commands

    def _advance(self, command) -> StepReceipt:
        if isinstance(command, PoseCommand):
            receipt = self.backend.step_pose(command)
        elif isinstance(command, JointCommand):
            receipt = self.backend.step_joints(command)
        elif isinstance(command, NativeCommand):
            receipt = self.backend.step_native(command)
        else:
            raise TypeError("Unsupported control command")
        if receipt.accepted and self.on_step is not None:
            self.on_step(receipt.state)
        return receipt

    _sanitize_joint_limit_tightest = staticmethod(sanitize_joint_limit_tightest)

    @staticmethod
    def _stall_kinematic_diagnostics(
        arm_state: Any, hand_geometry: Any, remaining_delta_xyz: Any, *, position_reached: bool = False,
    ) -> dict[str, Any]:
        return diagnose_stop(
            arm_state, remaining_delta_xyz=remaining_delta_xyz,
            position_reached=position_reached, hand_geometry=hand_geometry, kind="stall",
        )

    def _motion(self, before: EnvironmentState, after: EnvironmentState, active: set[str]) -> tuple[dict, list[str]]:
        motions, unsafe = {}, []
        for name in self.arms:
            old, new = _pose_values(before.arms[name].control_pose), _pose_values(after.arms[name].control_pose)
            moved = float(np.linalg.norm(new[:3] - old[:3]))
            rotated = quaternion_distance(new[3:], old[3:])
            motions[name] = {"translation_m": moved, "rotation_rad": rotated}
            translation_limit, rotation_limit = (0.2, 0.8) if name in active else (0.05, 0.25)
            if moved > translation_limit or rotated > rotation_limit:
                unsafe.append(name)
        return motions, unsafe

    def _init_move_trackers(
        self,
        targets: Mapping[str, MoveTarget],
        participants: list[str],
        state: EnvironmentState,
        profile: MotionParameters,
    ) -> tuple[dict[str, _PoseTracker], dict[str, OpeningTracker]]:
        trackers: dict[str, _PoseTracker] = {}
        openings: dict[str, OpeningTracker] = {}
        models = self.backend.description.metadata.get("gripper_opening_models", {})
        for name in participants:
            target, arm, arm_desc = targets[name], state.arms[name], self.arms[name]
            fixed_q = self._fixed_target_quaternion(name, arm)
            if target.pose is not None:
                target_xyz, target_quat = target.pose[:3], rpy_to_quaternion(target.pose[3:])
                if fixed_q is not None and (
                    quaternion_distance(target_quat, fixed_q) > 0.25
                    and quaternion_distance(target_quat, arm.control_pose.quaternion) > 0.25
                ):
                    raise RequestRejected(
                        f"Arm {name!r} uses fixed orientation; translation only (preserve target/current orientation)"
                    )
            else:
                if fixed_q is not None and target.rotate is not None:
                    raise RequestRejected(
                        f"Arm {name!r} uses fixed orientation; translation only (use position without rotate)"
                    )
                target_xyz = target.position if target.position is not None else arm.control_pose.position
                if target.rotate is not None:
                    target_quat = relative_rotation(
                        arm.control_pose.quaternion, target.rotate.axis, target.rotate.angle_rad, target.rotate.frame,
                    )
                elif fixed_q is not None:
                    target_quat = fixed_q
                elif (
                    arm_desc.control is not None
                    and arm_desc.control.rotation_reference == "target"
                    and (arm.metadata or {}).get("target_quaternion") is not None
                ):
                    target_quat = arm.metadata["target_quaternion"]
                else:
                    target_quat = arm.control_pose.quaternion
            trackers[name] = _PoseTracker(
                initial_pose=_pose_values(arm.control_pose),
                target_xyz=target_xyz,
                target_quaternion=target_quat,
                gripper=arm.gripper_command if target.gripper is None else target.gripper,
                rotation_radius_m=arm_desc.rotation_radius_m,
                profile=profile,
                fixed_orientation=fixed_q,
            )
            if target.gripper is not None and name in models:
                openings[name] = OpeningTracker(target.gripper, models[name])
                openings[name].update(arm)
        return trackers, openings

    def _attempt_goal_recovery(
        self,
        receipt: StepReceipt,
        trackers: Mapping[str, _PoseTracker],
        profile: MotionParameters,
        state: EnvironmentState,
        evidence: dict[str, Any],
    ) -> tuple[bool, bool, dict[str, Any] | None]:
        failed_arm = receipt.diagnostics.get("arm")
        if (
            not isinstance(failed_arm, str)
            or failed_arm not in trackers
            or receipt.diagnostics.get("reason") not in _RECOVERY_REASONS
            or not self.backend.description.metadata.get("goal_region_search")
        ):
            return False, False, None
        tracker = trackers[failed_arm]
        recovered = self.backend.solve_goal_region(GoalRegionRequest(
            arm=failed_arm,
            goal=_pose(np.r_[tracker.target_xyz, tracker.target_quaternion]),
            position_tolerance_m=profile.position_tolerance_m,
            orientation_tolerance_rad=profile.orientation_tolerance_rad,
            expected_state_version=state.state_version,
        ))
        goal_recovery = {"arm": failed_arm, "trigger": evidence, **recovered.model_dump(mode="json")}
        if recovered.state_version != state.state_version:
            raise RequestRejected("Recovered goal is based on a stale state")
        if recovered.found:
            tracker.set_execution_goal(recovered.pose)
            return True, True, goal_recovery
        return True, False, goal_recovery

    def _annotate_stall_failures(self, state: EnvironmentState, failures: dict[str, dict[str, Any]]) -> None:
        meta = self.backend.description.metadata or {}
        hand_geometries = meta.get("hand_geometry") if isinstance(meta, Mapping) else None
        for failed_name, diag in failures.items():
            diag.update(diagnose_stop(
                state.arms[failed_name],
                remaining_delta_xyz=diag.get("remaining_delta_xyz"),
                position_reached=bool(diag.get("position_reached")),
                hand_geometry=hand_geometries.get(failed_name) if isinstance(hand_geometries, Mapping) else None,
                kind="stall",
            ))

    def _run_move_loop(
        self,
        request: MoveRequest,
        participants: list[str],
        start: EnvironmentState,
        profile: MotionParameters,
        trackers: dict[str, _PoseTracker],
        openings: dict[str, OpeningTracker],
    ) -> _MoveLoopResult:
        state, executed = start, 0
        reason, evidence = "max_steps", None
        recovery_attempted, goal_recovery = False, None
        ik_statistics: Counter = Counter()
        chain_advance: dict[str, Any] | None = None
        active = set(participants)
        while executed < request.max_steps:
            if state.ended:
                reason = "native_end"
                break
            command_arms: dict[str, ArmCommand | JointTarget] = dict(self._held(start))
            command_arms.update({
                name: ArmCommand(pose=_pose(tracker.waypoint()), gripper=tracker.gripper)
                for name, tracker in trackers.items()
            })
            receipt = self._advance(PoseCommand(arms=command_arms))
            for arm in receipt.diagnostics.get("arms", {}).values():
                ik_statistics.update(arm.get("recovery", {}).get("stats", {}))
            motion, unsafe = self._motion(state, receipt.state, active)
            state = receipt.state
            if not receipt.accepted:
                reason, evidence = "planning_rejected", _rejection_evidence(receipt.diagnostics)
                # Rejection advances no command, but pooled physics may change observations.
                # Refresh measurements without counting an attempt as tracking progress.
                for name, tracker in trackers.items():
                    tracker.previous = _pose_values(state.arms[name].control_pose)
                for name, opening in openings.items():
                    opening.update(state.arms[name], advanced=False)
                if state.ended:
                    reason = "native_end"
                    break
                if unsafe:
                    reason, evidence = "unsafe_motion", {"arms": motion, "unsafe_arms": unsafe, "rejection": evidence}
                    break
                if not recovery_attempted:
                    attempted, recovered_ok, recovery_info = self._attempt_goal_recovery(
                        receipt, trackers, profile, state, evidence,
                    )
                    if attempted:
                        recovery_attempted, goal_recovery = True, recovery_info
                    if recovered_ok:
                        reason, evidence = "max_steps", None
                        continue
                break
            executed += 1
            failures = {}
            for name, tracker in trackers.items():
                failure = tracker.update(_pose_values(state.arms[name].control_pose))
                if failure is not None:
                    failures[name] = {"stop_reason": failure[0], **failure[1]}
            for name, opening in openings.items():
                opening.update(state.arms[name])
            chain_advance = _extract_chain_advance(receipt.diagnostics)
            if chain_advance is not None:
                reason = "subtask_advanced"
                break
            if state.ended:
                reason = "native_end"
                break
            if unsafe:
                reason, evidence = "unsafe_motion", {"arms": motion, "unsafe_arms": unsafe}
                break
            arrival = _check_move_arrival(trackers, openings)
            if arrival is not None:
                reason, evidence = arrival
                break
            if failures:
                self._annotate_stall_failures(state, failures)
                name = next(iter(failures))
                reason, evidence = failures[name]["stop_reason"], {"arm": name, **failures[name], "failures": failures}
                break
        return _MoveLoopResult(state, executed, reason, evidence, goal_recovery, ik_statistics, chain_advance)

    def _build_move_feedback(
        self,
        request: MoveRequest,
        targets: Mapping[str, MoveTarget],
        participants: list[str],
        start: EnvironmentState,
        trackers: Mapping[str, _PoseTracker],
        openings: Mapping[str, OpeningTracker],
        result: _MoveLoopResult,
    ) -> dict[str, Any]:
        state, evidence = result.state, result.evidence
        if result.reason == "max_steps" and evidence is None:
            unreached = {}
            for name, tracker in trackers.items():
                if not tracker.reached:
                    diag = tracker.stop_diagnostics()
                    diag.update(diagnose_stop(state.arms[name], kind="max_steps"))
                    unreached[name] = diag
            if len(unreached) == 1:
                sole_name, sole_diag = next(iter(unreached.items()))
                evidence = {"arm": sole_name, **sole_diag, "arms": unreached}
            elif unreached:
                evidence = {"arms": unreached}
        pose_reached = all(tracker.reached for tracker in trackers.values())
        opening_results = [opening.reached for opening in openings.values()]
        unmeasured = any(target.gripper is not None and name not in openings for name, target in targets.items())
        targets_reached = (
            False if not pose_reached or False in opening_results
            else None if unmeasured or None in opening_results else True
        )
        arms_feedback: dict[str, dict[str, Any]] = {}
        for name, tracker in trackers.items():
            arm_fb: dict[str, Any] = {
                **tracker.feedback(),
                "target_gripper": tracker.gripper,
                "actual_gripper": state.arms[name].gripper,
                "gripper_command_submitted": result.executed > 0,
                **(
                    openings[name].feedback()
                    if name in openings
                    else {
                        "opening_reached": None,
                        "opening_status": "not_requested" if targets[name].gripper is None else "unavailable",
                    }
                ),
            }
            proactive = diagnose_proactive(state.arms[name])
            if "joint_limit_tightest" in proactive and "joint_limit_tightest" not in arm_fb:
                arm_fb["joint_limit_tightest"] = proactive["joint_limit_tightest"]
            arms_feedback[name] = arm_fb
        return {
            "targets_reached": targets_reached,
            "goal_recovery": result.goal_recovery,
            "ik_statistics": dict(result.ik_statistics) if result.ik_statistics else None,
            "control_frames": {name: self.arms[name].control_frame for name in participants},
            "profile": request.profile,
            "arms": arms_feedback,
            "steps_executed": result.executed,
            "requested_max_steps": request.max_steps,
            "executed_native_steps": state.native_steps - start.native_steps,
            "pose_reached": pose_reached,
            "stop_reason": result.reason,
            "stop_evidence": evidence,
            "no_execution": result.executed == 0,
            **(result.chain_advance or {}),
        }

    def move(self, request: MoveRequest) -> dict:
        targets = {target.arm: target for target in request.targets}
        participants = self._participants([target.arm for target in request.targets])
        start = self._state()
        profile = request.parameters()
        trackers, openings = self._init_move_trackers(targets, participants, start, profile)
        result = self._run_move_loop(request, participants, start, profile, trackers, openings)
        return self._build_move_feedback(request, targets, participants, start, trackers, openings, result)

    def _stationary(self, steps: int, grippers: dict[str, float], *, action: str = "hold") -> dict:
        start = state = self._state()
        monitor = StationaryGripperMonitor(
            grippers,
            arms=self.arms,
            state=state,
            models=self.backend.description.metadata.get("gripper_opening_models", {}),
            action=action,
        )
        executed = 0
        reason, evidence = "requested_step_budget", None
        chain_advance: dict[str, Any] | None = None
        for _ in range(steps):
            if state.ended:
                reason = "native_end"
                break
            arms = self._held(start)
            for name, opening in grippers.items():
                arms[name] = ArmCommand(pose=arms[name].pose, gripper=opening)
            command_arms: dict[str, ArmCommand | JointTarget] = dict(arms)
            receipt = self._advance(PoseCommand(arms=command_arms))
            motion, unsafe = self._motion(state, receipt.state, set())
            state = receipt.state
            if not receipt.accepted:
                reason, evidence = "planning_rejected", _rejection_evidence(receipt.diagnostics)
                monitor.update(state, advanced=False)
                if state.ended:
                    reason = "native_end"
                elif unsafe:
                    reason, evidence = "unsafe_motion", {"arms": motion, "unsafe_arms": unsafe, "rejection": evidence}
                break
            executed += 1
            monitor.update(state, advanced=True)
            chain_advance = _extract_chain_advance(receipt.diagnostics)
            if chain_advance is not None:
                reason = "subtask_advanced"
                break
            if state.ended:
                reason = "native_end"
                break
            if unsafe:
                reason, evidence = "unsafe_motion", {"arms": motion, "unsafe_arms": unsafe}
                break
            if monitor.all_settled(executed):
                reason = monitor.settled_stop_reason()
                break
        if reason == "requested_step_budget" and monitor.has_unavailable_opening():
            reason = "opening_unavailable"
        return {
            "arms": monitor.arms_feedback(executed),
            "requested_steps": steps,
            "steps_executed": executed,
            "executed_native_steps": state.native_steps - start.native_steps,
            "stop_reason": reason,
            "stop_evidence": evidence,
            "no_execution": executed == 0,
            **(chain_advance or {}),
        }

    def gripper(self, request: GripperRequest) -> dict:
        participants = self._participants(request.arms)
        target = 0.0 if request.action == "grasp" else 1.0
        if not set(request.openings) <= set(participants) or any(
            not 0 <= value <= 1 for value in request.openings.values()
        ):
            raise RequestRejected("Invalid gripper targets")
        if request.action == "grasp" and request.openings:
            raise RequestRejected("grasp preserves the native closing preload")
        targets = {name: request.openings.get(name, target) for name in participants}
        feedback = self._stationary(request.steps, targets, action=request.action)
        feedback["action"] = request.action
        return feedback

    def hold(self, request: HoldRequest) -> dict:
        feedback = self._stationary(request.steps, {}, action="hold")
        feedback["action"] = "hold"
        return feedback


class ClientPrimitiveBackend:
    """Adapt ``EnvironmentClient`` to the motion program's step interface.

    The adapter keeps the latest state returned by each HTTP receipt, so the
    next command carries the exact ``state_version`` it was planned against.
    This avoids a read-before-every-step request while preserving the service's
    stale-observation guard.  The service remains responsible for one physical
    step; this object only translates its reply for tool-side orchestration.
    """

    def __init__(self, client, state: EnvironmentState | None = None, *, on_reply=None) -> None:
        self.client = client
        if client.info is None:
            raise RuntimeError("EnvironmentClient.connect() must precede motion tools")
        self.description = client.info.environment
        self._state = state.model_copy(deep=True) if state is not None else None
        self.last_reply = None
        self.on_reply = on_reply

    def read_state(self) -> EnvironmentState:
        if self._state is None:
            manifest = self.client.record(-1)
            self._state = EnvironmentState.model_validate(manifest["state"])
        return self._state.model_copy(deep=True)

    def _step(self, command) -> StepReceipt:
        before = self.read_state()
        reply = self.client.step(StepRequest(
            command=command, expected_state_version=before.state_version,
        ))
        self.last_reply = reply
        self._state = reply.state_after.model_copy(deep=True)
        if self.on_reply is not None:
            self.on_reply(reply)
        feedback = dict(reply.feedback)
        return StepReceipt(
            accepted=bool(feedback.get("accepted", True)),
            state=self._state,
            diagnostics=dict(feedback.get("diagnostics", feedback)),
        )

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        return self._step(command)

    def step_joints(self, command: JointCommand) -> StepReceipt:
        return self._step(command)

    def step_native(self, command: NativeCommand) -> StepReceipt:
        return self._step(command)

    def solve_goal_region(self, request: GoalRegionRequest):
        return self.client.solve_goal_region(request)

    def preview_joints(self, commands) -> dict:
        return self.client.preview(commands)


__all__ = ["ClientPrimitiveBackend", "MotionExecutor"]
