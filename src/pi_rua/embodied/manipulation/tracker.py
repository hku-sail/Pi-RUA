"""Per-arm pose error, waypoint planning, and stall/divergence tracking."""

from __future__ import annotations

import numpy as np

from pi_rua.core.contracts import Pose, RequestRejected
from pi_rua.embodied.manipulation.contracts import MotionParameters
from pi_rua.embodied.manipulation.pose import (
    pose_waypoint,
    quaternion,
    quaternion_distance,
    quaternion_to_rpy,
    vector,
)


class PoseTracker:
    """Per-arm tracking; the executor alone advances the complete world."""

    def __init__(
        self,
        *,
        initial_pose,
        target_xyz,
        target_quaternion,
        gripper: float,
        rotation_radius_m: float,
        profile: MotionParameters,
        fixed_orientation=None,
    ) -> None:
        self.previous = vector(initial_pose, 7, "initial_pose")
        self.start_xyz = self.previous[:3].copy()
        self.start_quaternion = self.previous[3:].copy()
        self.target_xyz = vector(target_xyz, 3, "xyz")
        self.fixed_orientation: np.ndarray | None = (
            quaternion(fixed_orientation) if fixed_orientation is not None else None
        )
        self.target_quaternion = (
            self.fixed_orientation.copy()
            if self.fixed_orientation is not None
            else quaternion(target_quaternion)
        )
        self.execution_xyz = self.target_xyz.copy()
        self.execution_quaternion = self.target_quaternion.copy()
        self.gripper = gripper
        self.rotation_radius_m = rotation_radius_m
        self.profile = profile
        self.position_errors: list[float] = []
        self.orientation_errors: list[float] = []
        self.prior_score = self._score(self.position_error, self.orientation_error)
        self.best_score = self.prior_score
        self.worsening = 0
        self.hold_pose: np.ndarray | None = None

    def _score(self, position_error: float, orientation_error: float) -> float:
        pos_excess = max(0.0, position_error - self.profile.position_tolerance_m)
        if self.fixed_orientation is not None:
            return pos_excess
        ori_excess = max(0.0, orientation_error - self.profile.orientation_tolerance_rad)
        return pos_excess + 0.1 * ori_excess

    def stop_diagnostics(self) -> dict:
        return {
            "position_reached": self.position_error <= self.profile.position_tolerance_m,
            "orientation_reached": (
                True
                if self.fixed_orientation is not None
                else self.orientation_error <= self.profile.orientation_tolerance_rad
            ),
            "total_translation_m": float(np.linalg.norm(self.previous[:3] - self.start_xyz)),
            "total_rotation_rad": quaternion_distance(self.previous[3:], self.start_quaternion),
            "remaining_delta_xyz": (self.target_xyz - self.previous[:3]).tolist(),
        }

    def position(self, pose) -> np.ndarray:
        return np.asarray(pose[:3], dtype=float)

    @property
    def position_error(self) -> float:
        return float(np.linalg.norm(self.position(self.previous) - self.target_xyz))

    @property
    def orientation_error(self) -> float:
        return quaternion_distance(self.previous[3:], self.target_quaternion)

    @property
    def reached(self) -> bool:
        if self.fixed_orientation is not None:
            return self.position_error <= self.profile.position_tolerance_m
        return (
            self.position_error <= self.profile.position_tolerance_m
            and self.orientation_error <= self.profile.orientation_tolerance_rad
        )

    def set_execution_goal(self, pose: Pose) -> None:
        xyz, orientation = vector(pose.position, 3, "execution_goal"), quaternion(pose.quaternion)
        if self.fixed_orientation is not None:
            orientation = self.fixed_orientation.copy()
        if (
            np.linalg.norm(xyz - self.target_xyz) > self.profile.position_tolerance_m
            or (
                self.fixed_orientation is None
                and quaternion_distance(orientation, self.target_quaternion)
                > self.profile.orientation_tolerance_rad
            )
        ):
            raise RequestRejected("Recovered goal exceeds the original target tolerance")
        self.execution_xyz, self.execution_quaternion = xyz, orientation
        self.position_errors.clear()
        self.orientation_errors.clear()
        self.prior_score = self._score(
            float(np.linalg.norm(self.previous[:3] - xyz)),
            quaternion_distance(self.previous[3:], orientation),
        )
        self.best_score = self.prior_score
        self.worsening = 0
        self.hold_pose = None

    def waypoint(self) -> np.ndarray:
        xyz = self.execution_xyz if self.hold_pose is None else self.position(self.hold_pose)
        if self.fixed_orientation is not None:
            origin = self.position(self.previous)
            delta = xyz - origin
            fraction = min(1.0, self.profile.max_step_m / max(float(np.linalg.norm(delta)), 1e-12))
            return np.concatenate((origin + fraction * delta, self.fixed_orientation))
        orientation = self.execution_quaternion if self.hold_pose is None else self.hold_pose[3:]
        return pose_waypoint(
            self.previous,
            xyz,
            orientation,
            max_step_m=self.profile.max_step_m,
            rotation_radius_m=self.rotation_radius_m,
            max_rotation_rad=self.profile.max_rotation_rad,
        )

    def update(self, actual) -> tuple[str, dict] | None:
        self.previous = vector(actual, 7, "actual_pose")
        # Progress follows the execution goal; acceptance always uses the original goal.
        position_error = float(np.linalg.norm(self.previous[:3] - self.execution_xyz))
        orientation_error = quaternion_distance(self.previous[3:], self.execution_quaternion)
        self.position_errors.append(position_error)
        self.orientation_errors.append(orientation_error)
        score = self._score(position_error, orientation_error)
        if self.reached:
            self.prior_score, self.worsening = score, 0
            self.best_score = min(self.best_score, score)
            if self.hold_pose is None:
                if self.fixed_orientation is not None:
                    self.hold_pose = np.concatenate((self.previous[:3], self.fixed_orientation))
                else:
                    self.hold_pose = self.previous.copy()
            return None
        self.worsening = self.worsening + 1 if score > self.prior_score + 0.01 else 0
        if self.worsening >= 2 or score > self.best_score + 0.05:
            return "diverging", {
                "previous_score": self.prior_score,
                "current_score": score,
                "best_score": self.best_score,
                "orientation_weight": 0.0 if self.fixed_orientation is not None else 0.1,
                "score_increase_threshold": 0.01,
                "consecutive_increases": self.worsening,
                **self.stop_diagnostics(),
            }
        self.prior_score = score
        self.best_score = min(self.best_score, score)
        position_threshold = self.profile.position_tolerance_m * 0.1
        if position_error > max(2.0 * self.profile.position_tolerance_m, 0.010):
            position_threshold = max(position_threshold, min(0.0015, self.profile.max_step_m * 0.04))
        orientation_threshold = self.profile.orientation_tolerance_rad * 0.1
        if (
            self.fixed_orientation is None
            and orientation_error > max(2.0 * self.profile.orientation_tolerance_rad, 0.15)
        ):
            orientation_threshold = max(
                orientation_threshold, min(0.005, self.profile.max_rotation_rad * 0.015)
            )
        if len(self.position_errors) >= 4:
            stalled_orientation = (
                True
                if self.fixed_orientation is not None
                else self.orientation_errors[-4] - min(self.orientation_errors[-3:]) <= orientation_threshold
            )
            if (
                self.position_errors[-4] - min(self.position_errors[-3:]) <= position_threshold
                and stalled_orientation
            ):
                return "stalled", {
                    "window_steps": 4,
                    "position_improvement_m": self.position_errors[-4] - min(self.position_errors[-3:]),
                    "orientation_improvement_rad": (
                        self.orientation_errors[-4] - min(self.orientation_errors[-3:])
                    ),
                    "position_improvement_threshold_m": position_threshold,
                    "orientation_improvement_threshold_rad": orientation_threshold,
                    **self.stop_diagnostics(),
                }
        return None

    def feedback(self) -> dict:
        return {
            "target_pose": [*self.target_xyz.tolist(), *quaternion_to_rpy(self.target_quaternion).tolist()],
            "actual_pose": [*self.position(self.previous).tolist(), *quaternion_to_rpy(self.previous[3:]).tolist()],
            "target_position": self.target_xyz.tolist(),
            "target_quaternion": self.target_quaternion.tolist(),
            "actual_position": self.position(self.previous).tolist(),
            "actual_quaternion": self.previous[3:].tolist(),
            "position_error_m": self.position_error,
            "orientation_error_rad": self.orientation_error,
            "position_tolerance_m": self.profile.position_tolerance_m,
            "orientation_tolerance_rad": self.profile.orientation_tolerance_rad,
            "pose_reached": self.reached,
            "execution_target_position": self.execution_xyz.tolist(),
            "execution_target_quaternion": self.execution_quaternion.tolist(),
        }
