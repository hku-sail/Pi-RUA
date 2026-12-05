"""Offline PEAR/SDK grasp-site reconciliation; never opens a robot driver."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from i2rt_controller import load_robot

from pi_rua.envs.adapters.i2rt.geometry import StationGeometry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controller-config", type=Path, required=True)
    p.add_argument("--station-config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    robot = load_robot(args.controller_config)  # configuration only, no open()
    from i2rt.robots.utils import ArmType, GripperType
    from pear.deploy.station.control.robots.yam.layout import ARM_TYPE, GRIPPER_TYPE
    from pear.deploy.station.control.robots.yam.motion.kinematics import YAMKinematics

    kin = YAMKinematics(robot.robot_config)
    cfg = json.loads(args.station_config.read_text())
    base = args.station_config.parent
    geom = StationGeometry(base / cfg["arm_urdf"], base / cfg["station_urdf"])
    rng = np.random.default_rng(20261130)
    transforms, samples, errors = {}, [], []
    for arm in ("left", "right"):
        limits = robot.robot_config.arms[arm].limits
        lo = np.maximum(geom.limits[:, 0], limits.lower_bounds[:6]) + 0.05
        hi = np.minimum(geom.limits[:, 1], limits.upper_bounds[:6]) - 0.05
        for q in [np.clip(np.zeros(6), lo, hi), *rng.uniform(lo, hi, (32, 6))]:
            flange = geom.bases[arm] @ geom.flange(q)
            for opening in (0.0, 0.5, 1.0):
                tcp = kin.pose(arm, np.r_[q, opening])
                offset = np.linalg.inv(flange) @ tcp
                if arm not in transforms:
                    transforms[arm] = offset
                error = float(np.max(abs(offset - transforms[arm])))
                errors.append(error)
                if error > 1e-6:
                    raise ValueError(f"Nonconstant or inconsistent flange/TCP transform: {arm} {error}")
                samples.append(dict(arm=arm, joints=q.tolist(), opening=opening, world_tcp=tcp.tolist()))
    xml_pins = {}
    # Preserve all model XML dependencies, not only the top-level include file.
    for path in (Path(ArmType(ARM_TYPE).get_xml_path()), Path(GripperType(GRIPPER_TYPE).get_xml_path())):
        for f in path.parent.rglob("*.xml"):
            xml_pins[str(f.resolve())] = hashlib.sha256(f.read_bytes()).hexdigest()
    result = dict(
        schema_version=1,
        source="PEAR YAMKinematics + official SDK grasp_site",
        control_frame="grasp_tcp",
        units="metres",
        orientation="PEAR GRASP_TO_TOOL",
        T_flange_tcp={n: t.tolist() for n, t in transforms.items()},
        model_sha256=geom.hashes,
        sdk_xml_sha256=xml_pins,
        controller_config_sha256=hashlib.sha256(args.controller_config.read_bytes()).hexdigest(),
        closing_axis_tcp=[1, 0, 0],
        approach_axis_tcp=[0, 0, -1],
        physical_accuracy_validated=False,
        validation=dict(
            samples=len(samples), openings=[0, 0.5, 1], max_matrix_error=max(errors), hardware_opened=False
        ),
        reference_samples=samples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        f.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("T_flange_tcp", "validation")}))


if __name__ == "__main__":
    main()
