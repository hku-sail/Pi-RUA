"""Shared Panda OSC_POSE bindings with measured fingertip-centre reference points.

Supports both robosuite 1.4.0 (LIBERO / LIBERO-Plus / LIBERO-PRO) and
robosuite 1.5.x (RoboCasa PandaOmron with HybridMobileBase + base-frame OSC_POSE).
"""
import logging
from typing import Any

import numpy as np

from pi_rua.core.contracts import ArmControlCapabilities, RequestRejected
from pi_rua.core.proprioception import (
    DEFAULT_JOINT_LIMIT_WARN_RAD,
    compute_revolute_joint_limits,
    rotate_local_axis,
)

from .control import fixed_rotation, quaternion, rotation, state

logger = logging.getLogger(__name__)


class OSC:
    hz = 20.
    constraint = "Full world-frame pose control at the midpoint of the finger pads."

    def __init__(self, backend, kind, *, fixed_orientation: bool = False):
        self.b, self.kind = backend, kind
        self.fixed_orientation = bool(fixed_orientation)
        self.model, self.data = backend.mj_model_data()
        self.robots = backend.env.robots
        self.names = tuple("arm" if len(self.robots) == 1 else f"arm{i}" for i in range(len(self.robots)))
        if self.fixed_orientation:
            self.actor_control = ArmControlCapabilities(commands=["pose"], rotation="fixed", rotation_reference="target")
            self.constraint = "Translation only at the midpoint of the finger pads; preserve initial orientation."
        elif kind in {"libero", "robocasa"}:
            self.actor_control = ArmControlCapabilities(commands=["pose"], rotation="full", rotation_reference="measured")
        else:
            self.actor_control = None
        self.control_point = "panda_fingerpad_midpoint"
        self.entries = []
        self._hybrid_mobile_base_indices: list[int] = []
        offset = 0
        for robot in self.robots:
            if kind == "libero":
                gripper, controller, site = robot.gripper, robot.controller, robot.eef_site_id
                arm_slice, grip_index = slice(0, 6), 6
            else:
                if len(robot.arms) != 1:
                    raise ValueError("Only one Panda arm per robosuite robot is admitted")
                arm = robot.arms[0]
                gripper, controller, site = robot.gripper[arm], robot.part_controllers[arm], robot.eef_site_id[arm]
                start, end = robot._action_split_indexes[arm]
                gs, ge = robot._action_split_indexes[f"{arm}_gripper"]
                if end - start != 6 or ge - gs != 1:
                    raise ValueError("Expected a six-axis OSC arm and scalar gripper")
                arm_slice, grip_index = slice(offset + start, offset + end), offset + gs
                comp = getattr(robot, "composite_controller", None)
                if comp is not None and type(comp).__name__ == "HybridMobileBase":
                    self._hybrid_mobile_base_indices.append(offset + robot.action_dim - 1)
            if type(gripper).__name__ != "PandaGripper" or controller.name != "OSC_POSE":
                raise ValueError("Only PandaGripper with OSC_POSE is admitted in this release")
            pads = [gripper.important_geoms[k] for k in ("left_fingerpad", "right_fingerpad")]
            ids = [[self.model.geom(n).id for n in group] for group in pads]
            ref_frame = getattr(controller, "input_ref_frame", "world")
            if ref_frame not in {"world", "base"}:
                raise ValueError(f"Unsupported OSC controller input_ref_frame={ref_frame!r}; expected 'world' or 'base'")
            self.entries.append((controller, int(site), ids, arm_slice, grip_index, robot, gripper))
            offset += robot.action_dim
        self._closing_axis_local = {}
        self._approach_axis_local = {}
        self.hand_geometry = {}
        self._fixed_target_quats: dict[str, list[float]] = {}
        for name, entry in zip(self.names, self.entries, strict=True):
            centre, quat, _, _, axis_local, rot_mat = self._pose_with_axes(entry, name)
            if self.fixed_orientation:
                self._fixed_target_quats[name] = list(quat)
            if axis_local is not None:
                geom_info = {
                    "closing_axis_local": [round(float(v), 5) or 0.0 for v in axis_local],
                    "max_opening_m": 0.08,
                }
                geom_info.update(self._measure_hand_footprint(entry, name, centre, rot_mat, axis_local))
                self.hand_geometry[name] = geom_info

    def _geom_axis_bounds(self, gid: int, centre: np.ndarray, axis_world: np.ndarray) -> tuple[float, float] | None:
        """Exact signed projection interval [lo, hi] of a MuJoCo geom relative to ``centre`` along ``axis_world``."""
        if gid < 0 or not (hasattr(self.model, "geom_type") and hasattr(self.data, "geom_xmat")):
            return None
        centre_arr = np.asarray(centre, dtype=float)
        axis_arr = np.asarray(axis_world, dtype=float)
        if centre_arr.shape != (3,) or axis_arr.shape != (3,) or not (
            np.isfinite(centre_arr).all() and np.isfinite(axis_arr).all()
        ):
            return None
        axis_norm = float(np.linalg.norm(axis_arr))
        if not np.isfinite(axis_norm) or axis_norm <= 1e-9:
            return None
        axis_unit = axis_arr / axis_norm
        try:
            gpos = np.asarray(self.data.geom_xpos[gid], dtype=float)
            gmat = np.asarray(self.data.geom_xmat[gid], dtype=float).reshape(3, 3)
            gtype = int(self.model.geom_type[gid])
            gsize = np.asarray(self.model.geom_size[gid], dtype=float)
        except Exception:
            return None
        if not (gpos.shape == (3,) and np.isfinite(gpos).all() and np.isfinite(gmat).all() and np.isfinite(gsize).all()):
            return None
        c = float(np.dot(gpos - centre_arr, axis_unit))
        u_local = gmat.T @ axis_unit
        # 7 = mjGEOM_MESH
        if gtype == 7 and hasattr(self.model, "geom_dataid") and hasattr(self.model, "mesh_vert"):
            try:
                mid = int(self.model.geom_dataid[gid])
                if mid >= 0:
                    vadr = int(self.model.mesh_vertadr[mid])
                    vnum = int(self.model.mesh_vertnum[mid])
                    if vadr >= 0 and vnum > 0:
                        verts = np.asarray(self.model.mesh_vert[vadr : vadr + vnum], dtype=float)
                        if verts.shape == (vnum, 3) and np.isfinite(verts).all():
                            proj = verts @ u_local + c
                            return float(proj.min()), float(proj.max())
            except Exception:
                return None
        # Analytic MuJoCo primitives: 2=sphere, 3=capsule, 4=ellipsoid, 5=cylinder, 6=box
        if gtype == 2 and gsize.size >= 1 and gsize[0] >= 0.0:
            half = float(gsize[0])
        elif gtype == 3 and gsize.size >= 2 and gsize[0] >= 0.0 and gsize[1] >= 0.0:
            half = float(gsize[1]) * abs(float(u_local[2])) + float(gsize[0])
        elif gtype == 4 and gsize.size >= 3 and np.all(gsize[:3] >= 0.0):
            half = float(np.linalg.norm(gsize[:3] * u_local))
        elif gtype == 5 and gsize.size >= 2 and gsize[0] >= 0.0 and gsize[1] >= 0.0:
            half = float(gsize[1]) * abs(float(u_local[2])) + float(gsize[0]) * float(np.hypot(u_local[0], u_local[1]))
        elif gtype == 6 and gsize.size >= 3 and np.all(gsize[:3] >= 0.0):
            half = float(np.sum(np.abs(gsize[:3] * u_local)))
        else:
            return None
        return c - half, c + half

    @staticmethod
    def _orthogonal_approach_axis(ref_local: np.ndarray | None, closing_unit: np.ndarray) -> np.ndarray | None:
        if ref_local is None:
            return None
        raw = -np.asarray(ref_local, dtype=float)
        raw = raw - float(np.dot(raw, closing_unit)) * closing_unit
        norm = float(np.linalg.norm(raw))
        if not np.isfinite(norm) or norm <= 1e-4:
            return None
        return raw / norm

    def _collect_gripper_contact_geoms(
        self,
        gripper: Any,
        centre_arr: np.ndarray,
        rot_mat: np.ndarray,
    ) -> tuple[list[int], bool, list[np.ndarray], list[np.ndarray]]:
        contact_geoms = getattr(gripper, "contact_geoms", None)
        if contact_geoms is None or len(contact_geoms) == 0:
            return [], False, [], []
        pad_names: set[str] = set()
        imp = getattr(gripper, "important_geoms", None)
        if isinstance(imp, dict):
            for key in ("left_fingerpad", "right_fingerpad"):
                for gn in imp.get(key) or ():
                    pad_names.add(str(gn))
        valid_gids: list[int] = []
        seen_gids: set[int] = set()
        all_resolved = True
        all_centers: list[np.ndarray] = []
        non_pad_centers: list[np.ndarray] = []
        for gname in contact_geoms:
            try:
                gid = int(self.model.geom(gname).id)
                if gid < 0:
                    all_resolved = False
                    continue
                if gid in seen_gids:
                    continue
                gpos = np.asarray(self.data.geom_xpos[gid], dtype=float)
            except Exception:
                all_resolved = False
                continue
            if gpos.shape != (3,) or not np.isfinite(gpos).all():
                all_resolved = False
                continue
            seen_gids.add(gid)
            valid_gids.append(gid)
            c_local = rot_mat.T @ (gpos - centre_arr)
            all_centers.append(c_local)
            if str(gname) not in pad_names:
                non_pad_centers.append(c_local)
        return valid_gids, all_resolved, all_centers, non_pad_centers

    def _resolve_approach_axis(
        self,
        gripper: Any,
        centre_arr: np.ndarray,
        rot_mat: np.ndarray,
        closing_unit: np.ndarray,
        all_centers: list[np.ndarray],
        non_pad_centers: list[np.ndarray],
    ) -> np.ndarray | None:
        root_body = getattr(gripper, "root_body", None)
        if root_body is not None and hasattr(self.model, "body"):
            try:
                bid = int(self.model.body(root_body).id)
                xpos_arr = getattr(self.data, "xpos", None)
                if xpos_arr is None:
                    xpos_arr = getattr(self.data, "body_xpos", None)
                if bid >= 0 and xpos_arr is not None:
                    bpos = np.asarray(xpos_arr[bid], dtype=float)
                    if bpos.shape == (3,) and np.isfinite(bpos).all():
                        axis = self._orthogonal_approach_axis(rot_mat.T @ (bpos - centre_arr), closing_unit)
                        if axis is not None:
                            return axis
            except Exception as exc:
                logger.debug("Failed to read gripper root body %r for approach axis: %s", root_body, exc)
        ref_centers = non_pad_centers if non_pad_centers else all_centers
        return self._orthogonal_approach_axis(np.mean(ref_centers, axis=0), closing_unit)

    def _measure_housing_spans(
        self,
        valid_gids: list[int],
        centre_arr: np.ndarray,
        rot_mat: np.ndarray,
        closing_unit: np.ndarray,
        perp_local: np.ndarray,
        approach_local: np.ndarray,
    ) -> dict[str, float]:
        u_close = rot_mat @ closing_unit
        u_perp = rot_mat @ perp_local
        u_appr = rot_mat @ approach_local
        close_bounds = [b for gid in valid_gids if (b := self._geom_axis_bounds(gid, centre_arr, u_close)) is not None]
        perp_bounds = [b for gid in valid_gids if (b := self._geom_axis_bounds(gid, centre_arr, u_perp)) is not None]
        appr_bounds = [b for gid in valid_gids if (b := self._geom_axis_bounds(gid, centre_arr, u_appr)) is not None]
        if (
            len(close_bounds) != len(valid_gids)
            or len(perp_bounds) != len(valid_gids)
            or len(appr_bounds) != len(valid_gids)
        ):
            return {}
        close_lo = min(lo for lo, _ in close_bounds)
        close_hi = max(hi for _, hi in close_bounds)
        perp_lo = min(lo for lo, _ in perp_bounds)
        perp_hi = max(hi for _, hi in perp_bounds)
        appr_lo = min(lo for lo, _ in appr_bounds)
        appr_hi = max(hi for _, hi in appr_bounds)
        return {
            "housing_closing_span_m": round(float(close_hi - close_lo), 4) or 0.0,
            "housing_perp_span_m": round(float(perp_hi - perp_lo), 4) or 0.0,
            "housing_back_m": round(float(max(0.0, -appr_lo)), 4) or 0.0,
            "fingertip_forward_m": round(float(max(0.0, appr_hi)), 4) or 0.0,
        }

    def _measure_hand_footprint(self, entry, name, centre, rot_mat, closing_local) -> dict[str, Any]:
        centre_arr = np.asarray(centre, dtype=float)
        closing_arr = np.asarray(closing_local, dtype=float)
        if not (
            centre_arr.shape == (3,)
            and closing_arr.shape == (3,)
            and np.isfinite(centre_arr).all()
            and np.isfinite(rot_mat).all()
            and np.isfinite(closing_arr).all()
        ):
            return {}
        closing_norm = float(np.linalg.norm(closing_arr))
        if not np.isfinite(closing_norm) or closing_norm <= 1e-9:
            return {}
        closing_unit = closing_arr / closing_norm
        gripper = entry[6]
        valid_gids, all_resolved, all_centers, non_pad_centers = self._collect_gripper_contact_geoms(
            gripper, centre_arr, rot_mat
        )
        if not valid_gids:
            return {}
        approach_local = self._resolve_approach_axis(
            gripper, centre_arr, rot_mat, closing_unit, all_centers, non_pad_centers
        )
        if approach_local is None:
            return {}
        perp_local = np.cross(approach_local, closing_unit)
        perp_norm = float(np.linalg.norm(perp_local))
        if not np.isfinite(perp_norm) or perp_norm <= 1e-4:
            return {}
        perp_local = perp_local / perp_norm
        self._approach_axis_local[name] = approach_local
        result: dict[str, Any] = {
            "approach_axis_local": [round(float(v), 5) or 0.0 for v in approach_local],
        }
        if all_resolved:
            result.update(
                self._measure_housing_spans(
                    valid_gids, centre_arr, rot_mat, closing_unit, perp_local, approach_local
                )
            )
        return result

    def _pose(self, entry):
        centre, quat, width, _, _, _ = self._pose_with_axes(entry, None)
        return centre, quat, width

    def _pose_with_axes(self, entry, name):
        _, site, pads, _, _, robot, _ = entry
        points = [self.data.geom_xpos[ids].mean(axis=0) for ids in pads]
        centre = np.mean(points, axis=0)
        rot_mat = np.asarray(self.data.site_xmat[site], dtype=float).reshape(3, 3)
        quat = quaternion(rot_mat)
        indexes = robot._ref_gripper_joint_pos_indexes
        if isinstance(indexes, dict):
            indexes = indexes[robot.arms[0]]
        width = float(np.abs(self.data.qpos[indexes]).sum())
        delta = np.asarray(points[1], dtype=float) - np.asarray(points[0], dtype=float)
        dist = float(np.linalg.norm(delta))
        axis_world = None
        axis_local = self._closing_axis_local.get(name) if name is not None else None
        if np.isfinite(dist) and dist > 1e-6:
            axis_world = delta / dist
            if name is not None and axis_local is None and np.isfinite(rot_mat).all():
                candidate = rot_mat.T @ axis_world
                cand_norm = float(np.linalg.norm(candidate))
                if np.isfinite(cand_norm) and cand_norm > 0.5:
                    axis_local = candidate / cand_norm
                    self._closing_axis_local[name] = axis_local
        elif axis_local is not None and np.isfinite(rot_mat).all():
            axis_world = rot_mat @ axis_local
        return centre, quat, width, axis_world, axis_local, rot_mat

    _TIGHT_JOINT_LIMIT_WARN_RAD = DEFAULT_JOINT_LIMIT_WARN_RAD

    def _joint_limit_info(self, robot, controller=None) -> tuple[float | None, dict | None]:
        joint_names = getattr(robot, "robot_joints", None)
        if joint_names is None or len(joint_names) == 0:
            return None, None
        indexes = getattr(robot, "_ref_joint_pos_indexes", None)
        if isinstance(indexes, dict):
            arms = getattr(robot, "arms", None)
            indexes = indexes.get(arms[0]) if arms is not None and len(arms) > 0 else None
        allowed_qpos: set[int] | None = None
        ctrl_qpos = getattr(controller, "qpos_index", None) if controller is not None else None
        if ctrl_qpos is not None and len(ctrl_qpos) > 0:
            try:
                allowed_qpos = {int(v) for v in ctrl_qpos}
            except Exception:
                allowed_qpos = None
        elif indexes is not None and len(indexes) > 0:
            try:
                allowed_qpos = {int(v) for v in indexes}
            except Exception:
                allowed_qpos = None
        has_qposadr = hasattr(self.model, "jnt_qposadr")
        has_jnt_type = hasattr(self.model, "jnt_type")
        has_jnt_limited = hasattr(self.model, "jnt_limited")
        if not has_qposadr and (indexes is None or len(joint_names) != len(indexes)):
            return None, None
        xaxis_arr = getattr(self.data, "xaxis", None) if has_jnt_type else None
        rev_names: list[str] = []
        rev_q: list[float | None] = []
        rev_lo: list[float | None] = []
        rev_hi: list[float | None] = []
        rev_axes: list[Any] | None = [] if xaxis_arr is not None else None
        for idx, jname in enumerate(joint_names):
            try:
                jid = int(self.model.joint(jname).id)
                if jid < 0:
                    continue
                if has_jnt_type and int(self.model.jnt_type[jid]) != 3:
                    continue
                if has_qposadr:
                    qidx = int(self.model.jnt_qposadr[jid])
                elif indexes is not None:
                    qidx = int(indexes[idx])
                else:
                    continue
                if qidx < 0:
                    continue
                if allowed_qpos is not None and qidx not in allowed_qpos:
                    continue
            except Exception:
                continue
            is_limited = True
            if has_jnt_limited:
                try:
                    is_limited = bool(self.model.jnt_limited[jid])
                except Exception:
                    is_limited = False
            lo_val: float | None = None
            hi_val: float | None = None
            q_val: float | None = None
            if is_limited:
                try:
                    lo_val = float(self.model.jnt_range[jid][0])
                    hi_val = float(self.model.jnt_range[jid][1])
                    q_val = float(self.data.qpos[qidx])
                except Exception:
                    lo_val = hi_val = q_val = None
            rev_names.append(str(jname))
            rev_q.append(q_val)
            rev_lo.append(lo_val)
            rev_hi.append(hi_val)
            if rev_axes is not None and xaxis_arr is not None:
                try:
                    rev_axes.append(xaxis_arr[jid])
                except Exception:
                    rev_axes.append(None)
        return compute_revolute_joint_limits(
            rev_names,
            rev_q,
            rev_lo,
            rev_hi,
            joint_axes_world=rev_axes,
            warn_threshold_rad=self._TIGHT_JOINT_LIMIT_WARN_RAD,
        )

    def _joint_limit_margin(self, robot, controller=None) -> float | None:
        return self._joint_limit_info(robot, controller=controller)[0]

    def read(self, commands):
        result = {}
        for name, entry in zip(self.names, self.entries, strict=True):
            centre, quat, width, axis_world, _, _ = self._pose_with_axes(entry, name)
            arm_state = state(centre, quat, width / .08, commands[name])
            arm_state.metadata["gripper_opening_m"] = float(width)
            if axis_world is not None and np.isfinite(axis_world).all():
                arm_state.metadata["closing_axis_world"] = [float(v) or 0.0 for v in axis_world]
            approach_local = self._approach_axis_local.get(name)
            if approach_local is not None:
                approach_world = rotate_local_axis(quat, approach_local)
                if approach_world is not None:
                    arm_state.metadata["approach_axis_world"] = approach_world
            margin, tightest = self._joint_limit_info(entry[5], controller=entry[0])
            if margin is not None and np.isfinite(margin):
                arm_state.metadata["joint_limit_margin_rad"] = margin
            if tightest is not None:
                arm_state.metadata["joint_limit_tightest"] = tightest
            if self.fixed_orientation and name in self._fixed_target_quats:
                arm_state.metadata["target_quaternion"] = list(self._fixed_target_quats[name])
            result[name] = arm_state
        return result

    def encode(self, targets):
        action = np.zeros(self.b.action_spec.dim)
        for idx in self._hybrid_mobile_base_indices:
            action[idx] = -1.0  # Arm-only mode: lock mobile base and torso.
        for name, entry in zip(self.names, self.entries, strict=True):
            controller, site, _, arm_slice, grip_index, _, gripper = entry
            target = targets[name]
            centre, quat, _ = self._pose(entry)
            if self.fixed_orientation:
                ref_q = self._fixed_target_quats[name]
                fixed_rotation(target.pose.quaternion, ref_q)
                target_rotation = rotation(ref_q)
            else:
                target_rotation = rotation(target.pose.quaternion)
            current_rotation = rotation(quat)
            local_offset = current_rotation.inv().apply(centre - self.data.site_xpos[site])
            native_target = np.asarray(target.pose.position) - target_rotation.apply(local_offset)
            d_pos = native_target - self.data.site_xpos[site]
            d_rot = (target_rotation * current_rotation.inv()).as_rotvec()
            if getattr(controller, "input_ref_frame", "world") == "base":
                origin_ori = np.asarray(controller.origin_ori, dtype=float).reshape(3, 3)
                d_pos = origin_ori.T @ d_pos
                d_rot = origin_ori.T @ d_rot
            delta = np.r_[d_pos, d_rot]
            low, high = np.asarray(controller.output_min), np.asarray(controller.output_max)
            ilow, ihigh = np.asarray(controller.input_min), np.asarray(controller.input_max)
            if np.any(high <= low):
                raise RequestRejected("OSC controller has invalid scaling")
            action[arm_slice] = np.clip(ilow + (delta - low) * (ihigh - ilow) / (high - low), ilow, ihigh)
            opening_command = (1. + float(np.asarray(gripper.current_action).ravel()[0])) / 2
            error = opening_command - target.gripper
            action[grip_index] = 0. if abs(error) < float(gripper.speed) / 4 + 1e-8 else np.sign(error)
        return action.tolist()
