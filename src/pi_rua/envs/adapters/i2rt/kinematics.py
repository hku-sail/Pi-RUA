"""URDF-based, bounded numerical kinematics; no native SDK or motor access."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from pi_rua.core.contracts import Pose, RequestRejected
from pi_rua.core.proprioception import compute_revolute_joint_limits
from pi_rua.envs.adapters.i2rt.geometry import origin

MAX_IK_JOINT_DELTA_RAD = 1.0
JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 7))


class IKRejected(RequestRejected):
    def __init__(self, code, **diagnostics):
        self.diagnostics = dict(code=code, **diagnostics)
        super().__init__(code + ": " + json.dumps(diagnostics, separators=(",", ":"), allow_nan=False))


def pose_matrix(pose):
    result = np.eye(4)
    result[:3, 3] = pose.position
    result[:3, :3] = Rotation.from_quat(np.asarray(pose.quaternion)[[1, 2, 3, 0]]).as_matrix()
    return result


def pose_fields(matrix):
    quaternion = Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]]
    return Pose(position=matrix[:3, 3], quaternion=quaternion)


class Kinematics:
    """Configured control point: legacy flange or provenance-checked official grasp TCP."""

    def __init__(self, geometry, tcp_spec=None, config_dir=None):
        self.geometry = geometry
        self.tcp = None
        self.tcp_transforms = {n: np.eye(4) for n in geometry.bases}
        if tcp_spec is not None:
            if config_dir is None:
                raise ValueError("TCP calibration requires a configuration directory")
            data = (Path(config_dir) / tcp_spec["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != tcp_spec["sha256"]:
                raise ValueError("TCP file hash mismatch")
            self.tcp = json.loads(data)
            if self.tcp["model_sha256"] != geometry.hashes or self.tcp["control_frame"] != "grasp_tcp":
                raise ValueError("TCP model or control frame mismatch")
            if self.tcp.get("units") != "metres" or set(self.tcp["T_flange_tcp"]) != set(geometry.bases):
                raise ValueError("Invalid TCP units or arms")
            for n, matrix in self.tcp["T_flange_tcp"].items():
                t = np.asarray(matrix, dtype=float)
                if (
                    t.shape != (4, 4)
                    or not np.isfinite(t).all()
                    or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
                    or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-8, rtol=0)
                    or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-8)
                ):
                    raise ValueError("TCP transform must be rigid")
                self.tcp_transforms[n] = t
        self.limits = geometry.limits.copy()
        self.contract = None
        self.feedback_margin = 0.002
        self.position_accept_m, self.orientation_accept_rad = 0.0001, 0.001
        self.solve_fraction = 0.5
        self.chain = [
            (
                origin(j.find("origin")),
                None if j.get("type") == "fixed" else np.fromstring(j.find("axis").get("xyz"), sep=" "),
            )
            for j in geometry.chain
        ]
        self.velocity_limits = np.array(
            [float(j.find("limit").get("velocity")) for j in geometry.chain if j.get("type") != "fixed"]
        )

    def configure(self, contract):
        self.contract = contract
        self.feedback_margin = float(contract.value["feedback_margin_rad"])
        ik = contract.value["ik"]
        self.position_accept_m = float(ik["position_accept_m"])
        self.orientation_accept_rad = float(ik["orientation_accept_rad"])
        self.solve_fraction = float(ik["solve_threshold_fraction"])

    def limits_for(self, arm):
        return self.contract.limits(arm) if self.contract else self.limits

    def finite_joints(self, arm, joints):
        if arm not in self.geometry.bases:
            raise RequestRejected("Unknown i2rt arm")
        q = np.asarray(joints, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise RequestRejected("Expected six finite joint angles in radians")
        return q.copy()

    def check(self, arm, joints, *, margin=0.0):
        q = self.finite_joints(arm, joints)
        limits = self.limits_for(arm)
        if np.any(q < limits[:, 0] - margin) or np.any(q > limits[:, 1] + margin):
            raise RequestRejected("Joint coordinates violate effective control bounds")
        return q

    def fk_matrix(self, arm, joints, *, measured=False):
        # Pure geometry. Callers validate feedback or target permissions separately.
        q = self.finite_joints(arm, joints)
        value = self.geometry.bases[arm].copy()
        index = 0
        for fixed, axis in self.chain:
            value = value @ fixed
            if axis is not None:
                rotation = np.eye(4)
                rotation[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * q[index]).as_matrix()
                value = value @ rotation
                index += 1
        return value @ self.tcp_transforms[arm]

    def fk(self, arm, joints, *, measured=False):
        return pose_fields(self.fk_matrix(arm, joints, measured=measured))

    def arm_state_metadata(self, arm, joints):
        q = self.finite_joints(arm, joints)
        limits = self.limits_for(arm)
        margin, tightest = compute_revolute_joint_limits(
            JOINT_NAMES, q.tolist(), limits[:, 0].tolist(), limits[:, 1].tolist()
        )
        out = {}
        if margin is not None:
            out["joint_limit_margin_rad"] = round(max(0.0, float(margin)), 4) or 0.0
        if tightest is not None:
            out["joint_limit_tightest"] = tightest
        if self.tcp:
            rot = self.fk_matrix(arm, q, measured=True)[:3, :3]
            out["closing_axis_world"] = rot[:, 0].tolist()
            out["approach_axis_world"] = (-rot[:, 2]).tolist()
        return out

    def ik(self, arm, target, seed, *, max_joint_delta=None):
        start = self.check(arm, seed, margin=self.feedback_margin)
        target_matrix = pose_matrix(target)
        lower, upper = self.limits_for(arm).T
        clipped = np.clip(start, lower, upper)

        def residual(q):
            current = self.fk_matrix(arm, q)
            rotation = Rotation.from_matrix(target_matrix[:3, :3] @ current[:3, :3].T).as_rotvec()
            return np.r_[current[:3, 3] - target_matrix[:3, 3], rotation * 0.15]

        def errors(q):
            err = residual(q)
            return float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:]) / 0.15)

        def convergence(intermediate_result):
            pos, angle = errors(intermediate_result.x)
            if (
                pos <= self.position_accept_m * self.solve_fraction
                and angle <= self.orientation_accept_rad * self.solve_fraction
            ):
                raise StopIteration

        candidates, attempts, pose_solutions = [], [], []
        for seed_q in (clipped, np.clip(clipped + [0, 0.15, 0.15, 0, 0, 0], lower, upper), (lower + upper) / 2):
            fit = least_squares(
                residual,
                seed_q,
                bounds=(lower, upper),
                max_nfev=150,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
                callback=convergence if self.contract else None,
            )
            err = residual(fit.x)
            pos, angle = float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:]) / 0.15)
            delta = float(np.max(abs(fit.x - start)))
            boundary_indices = [i for i in range(6) if min(fit.x[i] - lower[i], upper[i] - fit.x[i]) < 1e-5]
            boundary_details = [
                dict(
                    joint=JOINT_NAMES[i],
                    index_1based=i + 1,
                    state_joints_index_0based=i,
                    bound="lower" if (fit.x[i] - lower[i]) <= (upper[i] - fit.x[i]) else "upper",
                    candidate_rad=round(float(fit.x[i]), 6),
                    limit_rad=round(float(lower[i] if (fit.x[i] - lower[i]) <= (upper[i] - fit.x[i]) else upper[i]), 6),
                    seed_rad=round(float(start[i]), 6),
                )
                for i in boundary_indices
            ]
            attempts.append(
                dict(
                    position_error_mm=pos * 1000,
                    orientation_error_rad=angle,
                    joint_delta_rad=delta,
                    search_exhausted=fit.status == 0,
                    joints_at_boundary=[i + 1 for i in boundary_indices],
                    boundary_joints=boundary_details,
                    candidate_joints_rad=[round(float(v), 6) for v in fit.x],
                )
            )
            if pos <= self.position_accept_m and angle <= self.orientation_accept_rad:
                pose_solutions.append((delta, fit.x))
            if (
                pos <= self.position_accept_m
                and angle <= self.orientation_accept_rad
                and (max_joint_delta is None or np.max(abs(fit.x - start)) <= max_joint_delta)
            ):
                candidates.append((float(np.linalg.norm(fit.x - start)), fit.x, pos, angle))
        if not candidates:
            if pose_solutions:
                min_delta, best_pose_q = min(pose_solutions, key=lambda item: item[0])
                exceeded_joints = [
                    dict(
                        joint=JOINT_NAMES[i],
                        index_1based=i + 1,
                        state_joints_index_0based=i,
                        delta_rad=round(float(abs(best_pose_q[i] - start[i])), 6),
                    )
                    for i in range(6)
                    if max_joint_delta is not None and abs(best_pose_q[i] - start[i]) > max_joint_delta
                ]
                raise IKRejected(
                    "IK_STEP_LIMIT",
                    arm=arm,
                    required_joint_delta_rad=round(min_delta, 6),
                    max_joint_delta_rad=max_joint_delta,
                    exceeded_joints=exceeded_joints,
                    failure_stage="ik_waypoint",
                )
            best = min(
                attempts,
                key=lambda a: max(
                    a["position_error_mm"] / (1000 * self.position_accept_m),
                    a["orientation_error_rad"] / self.orientation_accept_rad,
                ),
            )
            code = (
                "IK_SEARCH_EXHAUSTED"
                if all(a["search_exhausted"] for a in attempts)
                else ("IK_JOINT_BOUNDARY" if best["joints_at_boundary"] else "IK_POSE_RESIDUAL")
            )
            pos_fit = least_squares(
                lambda q_pos: self.fk_matrix(arm, q_pos)[:3, 3] - target_matrix[:3, 3],
                clipped,
                bounds=(lower, upper),
                max_nfev=80,
                ftol=1e-8,
                xtol=1e-8,
                gtol=1e-8,
            )
            pos_only_err_m = float(np.linalg.norm(self.fk_matrix(arm, pos_fit.x)[:3, 3] - target_matrix[:3, 3]))
            extra_boundary = (
                dict(
                    joint_indexing="1_based_in_joints_at_boundary",
                    boundary_joints=best["boundary_joints"],
                )
                if best["boundary_joints"]
                else {}
            )
            raise IKRejected(
                code,
                arm=arm,
                position_error_mm=round(best["position_error_mm"], 6),
                orientation_error_rad=round(best["orientation_error_rad"], 6),
                joints_at_boundary=best["joints_at_boundary"],
                **extra_boundary,
                best_candidate_joints_rad=best["candidate_joints_rad"],
                target_position_m=[round(float(v), 6) for v in target_matrix[:3, 3]],
                position_only_in_bounds=bool(pos_only_err_m <= self.position_accept_m),
                position_only_error_mm=round(pos_only_err_m * 1000, 6),
                failure_stage="ik_waypoint",
                global_reachability_determined=False,
            )
        _, q, pos, angle = min(candidates, key=lambda v: v[0])
        return dict(
            joints=q.tolist(),
            pose=self.fk(arm, q).model_dump(mode="json"),
            position_error_m=pos,
            orientation_error_rad=angle,
            ik_acceptance=dict(position_m=self.position_accept_m, orientation_rad=self.orientation_accept_rad),
            ik_convergence_target=dict(
                position_m=self.position_accept_m * self.solve_fraction,
                orientation_rad=self.orientation_accept_rad * self.solve_fraction,
            ),
            max_joint_delta_rad=max_joint_delta,
            solution_joint_delta_rad=float(np.max(abs(q - start))),
            seed_clipped_to_limits=not np.array_equal(start, clipped),
            collision_checked=False,
            execution_allowed=False,
        )
