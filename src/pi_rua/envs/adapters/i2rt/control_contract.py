"""Frozen i2rt control semantics. No robot SDK, transport, or hardware access."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from pi_rua.core.contracts import RequestRejected
from pi_rua.embodied.manipulation.contracts import MOTION_PROFILES

from .control import motion_profile

ARMS = ("left", "right")


def profile_values():
    return {name: value.model_dump(mode="json") for name, value in MOTION_PROFILES.items()}


def derive_contract(controller, controller_sha256, model_sha256, tcp_sha256):
    """Export only control facts from the approved frozen PEAR configuration."""
    r = controller["robot"]
    c = controller["control"]
    g = r["geometry"]
    if any(float(x) != 0 for a in r["arms"].values() for x in a["joint_offsets"]):
        raise ValueError("Nonzero software offsets require geometry reconciliation")
    return dict(
        schema_version=1,
        controller_config_sha256=controller_sha256,
        model_sha256=model_sha256,
        tcp_sha256=tcp_sha256,
        coordinates=dict(
            position="world_metres",
            joints="radians",
            quaternion="wxyz",
            control_frame="grasp_tcp" if tcp_sha256 else "urdf_gripper_flange",
        ),
        arms={
            n: dict(lower=r["arms"][n]["limits"]["lower_bounds"], upper=r["arms"][n]["limits"]["upper_bounds"])
            for n in ARMS
        },
        feedback_margin_rad=r["feedback_position_tolerance"],
        max_ik_joint_delta_rad=1.0,
        ik=dict(
            position_accept_m=g["position_residual_m"],
            orientation_accept_rad=g["rotation_residual_rad"],
            solve_threshold_fraction=0.5,
        ),
        settling=dict(
            joint_tolerance_rad=r["position_tolerance"],
            velocity_tolerance_rad_s=r["velocity_tolerance"],
            window_s=c["settle_window_s"],
            timeout_s=c["settle_timeout_s"],
        ),
        sample_dt=max(0.02, 1 / c["rate_hz"]),
        move_profiles=profile_values(),
        trajectory_profiles={m: motion_profile(m) for m in ("commissioning", "manipulation")},
        path_semantics="shared_cartesian_waypoints_then_synchronized_joint_interpolation",
    )


class ControlContract:
    def __init__(self, value, digest=None):
        self.value = copy.deepcopy(value)
        self.sha256 = (
            digest
            or hashlib.sha256(
                json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest()
        )
        if value["schema_version"] != 1 or set(value["arms"]) != set(ARMS):
            raise ValueError("Unsupported i2rt control contract")
        expected_coordinates = dict(
            position="world_metres",
            joints="radians",
            quaternion="wxyz",
            control_frame="grasp_tcp" if value["tcp_sha256"] else "urdf_gripper_flange",
        )
        if value["coordinates"] != expected_coordinates or value["move_profiles"] != profile_values():
            raise ValueError("Control coordinates or shared move profiles differ from frozen contract")
        if value["trajectory_profiles"] != {m: motion_profile(m) for m in ("commissioning", "manipulation")}:
            raise ValueError("Deployment trajectory limits differ from frozen contract")
        for a in value["arms"].values():
            lo, hi = np.asarray(a["lower"], float), np.asarray(a["upper"], float)
            if lo.shape != (7,) or hi.shape != (7,) or not np.isfinite([lo, hi]).all() or np.any(lo >= hi):
                raise ValueError("Invalid effective joint limits")
        ik = value["ik"]
        settle = value["settling"]
        numbers = [
            value["feedback_margin_rad"],
            value["max_ik_joint_delta_rad"],
            value["sample_dt"],
            *ik.values(),
            *settle.values(),
        ]
        if not np.isfinite(numbers).all() or min(numbers) <= 0:
            raise ValueError("Invalid control contract thresholds")
        if not (
            ik["position_accept_m"] <= 0.003
            and ik["orientation_accept_rad"] <= 0.02
            and 0 < ik["solve_threshold_fraction"] < 1
        ):
            raise ValueError("IK thresholds outside PEAR configuration contract")
        if value["max_ik_joint_delta_rad"] != 1.0 or value["feedback_margin_rad"] > 0.02:
            raise ValueError("Unexpected deployment continuity or feedback limit")

    @classmethod
    def load(cls, path, expected_sha256=None):
        data = Path(path).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("Control contract file hash mismatch")
        return cls(json.loads(data), digest)

    def limits(self, arm):
        a = self.value["arms"][arm]
        return np.array([a["lower"][:6], a["upper"][:6]], float).T

    def check_models(self, model_sha256, tcp_sha256):
        if self.value["model_sha256"] != model_sha256 or self.value["tcp_sha256"] != tcp_sha256:
            raise ValueError("Control contract model/TCP mismatch")

    def check_controller_config(self, path):
        data = Path(path).read_bytes()
        expected = derive_contract(
            json.loads(data), hashlib.sha256(data).hexdigest(), self.value["model_sha256"], self.value["tcp_sha256"]
        )
        if expected != self.value:
            raise ValueError("Control contract differs from frozen PEAR configuration")

    def check_peer(self, state):
        if state.get("control_contract_sha256") != self.sha256:
            raise RequestRejected("CONTROL_CONTRACT_MISMATCH: controller and adapter contracts differ")

    def metadata(self):
        return dict(sha256=self.sha256, **copy.deepcopy(self.value))
