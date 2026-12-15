"""Official URDF camera mounts and Ultra v1 flange FK, without a robot driver."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .control_contract import ControlContract


def origin(element):
    from scipy.spatial.transform import Rotation

    value = np.eye(4)
    if element is not None:
        value[:3, 3] = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
        value[:3, :3] = Rotation.from_euler("xyz", np.fromstring(element.get("rpy", "0 0 0"), sep=" ")).as_matrix()
    return value


def required_link(joint, tag):
    element = joint.find(tag)
    if element is None or not element.get("link"):
        raise ValueError(f"URDF joint lacks {tag} link")
    return element.get("link")


class StationGeometry:
    def __init__(self, arm_urdf: Path, station_urdf: Path):
        self.control_contract: ControlContract | None = None
        self.hashes = {
            "arm_urdf": hashlib.sha256(arm_urdf.read_bytes()).hexdigest(),
            "station_urdf": hashlib.sha256(station_urdf.read_bytes()).hexdigest(),
        }
        arm = ET.parse(arm_urdf).getroot()
        by_child = {required_link(j, "child"): j for j in arm.findall("joint")}
        self.chain = []
        link = "gripper"
        seen = set()
        while link in by_child:
            if link in seen:
                raise ValueError("Cyclic URDF")
            seen.add(link)
            joint = by_child[link]
            self.chain.insert(0, joint)
            link = required_link(joint, "parent")
        moving = [j for j in self.chain if j.get("type") != "fixed"]
        if [j.get("name") for j in moving] != [f"joint{i}" for i in range(1, 7)]:
            raise ValueError("Expected Ultra six-joint chain ending at flange 'gripper'")
        if any(j.get("type") != "revolute" for j in moving):
            raise ValueError("Only revolute arm joints are supported")
        self.limits = np.array([[float(j.find("limit").get(k)) for k in ("lower", "upper")] for j in moving])
        fixed = {j.get("name"): j for j in ET.parse(station_urdf).getroot().findall("joint")}
        for name, parent, child in [
            ("top_camera_joint", "left_base", "top_camera"),
            ("right_base_joint", "left_base", "right_base"),
            ("left_camera_joint", "left_gripper", "left_camera"),
            ("right_camera_joint", "right_gripper", "right_camera"),
        ]:
            j = fixed[name]
            if j.get("type") != "fixed" or required_link(j, "parent") != parent or required_link(j, "child") != child:
                raise ValueError(f"Unexpected station joint {name}")
        right = origin(fixed["right_base_joint"].find("origin"))
        if not np.allclose(right[:3, :3], np.eye(3)):
            raise ValueError("Midpoint frame requires parallel bases")
        self.bases = {"left": np.eye(4), "right": np.eye(4)}
        self.bases["left"][:3, 3] = -right[:3, 3] / 2
        self.bases["right"][:3, 3] = right[:3, 3] / 2
        self.head = self.bases["left"] @ origin(fixed["top_camera_joint"].find("origin"))
        self.mounts = {side: origin(fixed[f"{side}_camera_joint"].find("origin")) for side in self.bases}

    def apply_perception_candidate(self, spec, config_dir):
        """Load immutable fitted geometry and its current deployment validation record."""
        path = (Path(config_dir) / spec["path"]).resolve()
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != spec["sha256"] or self.hashes != spec["model_sha256"]:
            raise ValueError("Candidate or URDF hash mismatch")
        candidate = json.loads(data)[spec["model"]]
        if candidate["status"] != "candidate_only_not_for_motion":
            raise ValueError("Unexpected calibration archive status")
        validation = spec.get("operational_validation")
        approved = validation is not None
        if approved and (
            validation.get("status") != "validated_for_manipulation"
            or validation.get("basis") != "operator_confirmed_batch_experiments"
            or validation.get("calibration_sha256") != digest
            or not validation.get("confirmed_on")
        ):
            raise ValueError("Invalid deployment calibration validation record")

        def rigid(value):
            t = np.asarray(value, dtype=float)
            if (
                t.shape != (4, 4)
                or not np.isfinite(t).all()
                or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
                or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-8, rtol=0)
                or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-8, rtol=0)
            ):
                raise ValueError("Candidate must contain finite rigid transforms")
            return t.copy()

        head = rigid(candidate["head"]["matrix"])
        mounts = {s: rigid(candidate["mounts"][s]["matrix"]) for s in ("left", "right")}
        self.head, self.mounts = head, mounts
        return dict(
            model=spec["model"],
            sha256=digest,
            status="validated_for_manipulation" if approved else candidate["status"],
            accuracy_validated=approved,
            motion_approved=approved,
            **(
                dict(validation_basis=validation["basis"], validated_on=validation["confirmed_on"])
                if approved
                else dict(assumptions=candidate["assumptions"], train_labels=candidate["train_labels"])
            ),
        )

    def normalize_joints(self, raw, arm=None):
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (6,) or not np.isfinite(raw).all():
            raise ValueError("Need six finite measured joints")
        if contract := getattr(self, "control_contract", None):
            if arm not in self.bases:
                raise ValueError("An explicit arm is required for contract-bound camera FK")
            lo, hi = contract.limits(arm).T
            margin = contract.value["feedback_margin_rad"]
            if np.any(raw < lo - margin) or np.any(raw > hi + margin):
                raise ValueError("Measured camera joints outside effective feedback bounds")
            return raw.copy()
        output = []
        for v, (lo, hi) in zip(raw, self.limits, strict=True):
            candidates = [v + 2 * np.pi * k for k in range(-4, 5) if lo - 0.15 <= v + 2 * np.pi * k <= hi + 0.15]
            if len(candidates) != 1:
                raise ValueError(f"Joint angle {v} has no unique branch within [{lo}, {hi}]")
            output.append(candidates[0])
        return np.array(output)

    def flange(self, joints, arm=None):
        from scipy.spatial.transform import Rotation

        q = self.normalize_joints(joints, arm)
        result = np.eye(4)
        i = 0
        for j in self.chain:
            result = result @ origin(j.find("origin"))
            if j.get("type") == "revolute":
                axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
                r = np.eye(4)
                r[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * q[i]).as_matrix()
                result = result @ r
                i += 1
        return result

    def cameras(self, measured_joints=None):
        poses = {"head": self.head.copy()}
        if measured_joints is not None:
            for side in ("left", "right"):
                poses[side + "_wrist"] = self.bases[side] @ self.flange(measured_joints[side], side) @ self.mounts[side]
        return poses
