"""Bounded read-only three-camera commissioning and immutable RUA snapshots.

Run with --help. CAN register queries are opt-in; motion drivers are never loaded.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pi_rua.embodied.perception.frames import CameraFrame
from pi_rua.envs.adapters.i2rt.cameras import CameraRig, rectification_map, rectify
from pi_rua.envs.adapters.i2rt.geometry import StationGeometry
from pi_rua.envs.services.environment.snapshots import CapturedObservation, SnapshotStore
from pi_rua.runtime.artifacts.store import ArtifactStore


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def make_intrinsics(rs, data):
    i = rs.intrinsics()
    for attr, key in [
        ("width", "width"),
        ("height", "height"),
        ("fx", "fx"),
        ("fy", "fy"),
        ("ppx", "cx"),
        ("ppy", "cy"),
    ]:
        setattr(i, attr, data[key])
    i.model = getattr(rs.distortion, data["distortion_model"].split(".")[-1])
    i.coeffs = data["coeffs"]
    return i


def checked_stationary_joints(before, after, geometry, *, max_delta_rad=0.002, max_span_s=0.5):
    span = after["ended_monotonic_s"] - before["started_monotonic_s"]
    if not 0 < span <= max_span_s:
        raise ValueError(f"Joint/image bracket too long: {span:.3f}s")
    q0 = {s: geometry.normalize_joints(q) for s, q in before["raw_joints_rad"].items()}
    q1 = {s: geometry.normalize_joints(q) for s, q in after["raw_joints_rad"].items()}
    if set(q0) != {"left", "right"} or set(q1) != set(q0):
        raise ValueError("Both measured arms required")
    change = max(float(np.max(np.abs(q0[s] - q1[s]))) for s in q0)
    if change > max_delta_rad:
        raise ValueError(f"Arms moved during RGB bracket: {change:.6f}rad")
    return {s: ((q0[s] + q1[s]) / 2).tolist() for s in q0}, dict(
        bracket_span_s=span,
        max_joint_delta_rad=change,
        policy="stationary_bracket_host_receipt_time",
        exposure_sync_verified=False,
    )


def acquire(config, config_dir, output, *, seconds, read_joints=False, joint_mode="register"):
    import pyrealsense2 as rs

    from pi_rua.envs.adapters.i2rt.joints import JointReader

    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError("seconds must be nonnegative")
    output.mkdir(parents=True, exist_ok=False)
    geometry = StationGeometry(
        (config_dir / config["arm_urdf"]).resolve(), (config_dir / config["station_urdf"]).resolve()
    )
    candidate = None
    if "perception_candidate" in config:
        candidate = geometry.apply_perception_candidate(config["perception_candidate"], config_dir)
    write_json(output / "config.json", config)
    write_json(
        output / "environment.json",
        {
            "packages": {
                p: importlib.metadata.version(p)
                for p in ["numpy", "pyrealsense2", "opencv-python-headless", "scipy", "pydantic", "pi-rua"]
            },
            "model_sha256": geometry.hashes,
            "official_sdk_commit": config["official_sdk_commit"],
            "mode": "read_only_perception",
            "motion_enabled": False,
            "optical_reference": config["optical_reference"],
            "perception_candidate": candidate,
        },
    )
    store = ArtifactStore(output)
    try:
        reader_context = JointReader(config["follower_serials"], mode=joint_mode) if read_joints else nullcontext(None)
        with reader_context as reader, CameraRig(config["cameras"], **config.get("profile", {})) as rig:
            mappings = {}
            for name, info in rig.report()["devices"].items():
                mappings[name] = rectification_map(rs, make_intrinsics(rs, info["intrinsics"]))
                write_json(output / f"{name}-rectification.json", mappings[name]["check"])
                Image.fromarray(mappings[name]["valid"].astype(np.uint8) * 255).save(output / f"{name}-valid.png")
            started = time.monotonic()
            while time.monotonic() - started < seconds:
                rig.check()
                write_json(output / "stream-health.json", rig.report())
                time.sleep(min(1.0, max(0, seconds - (time.monotonic() - started))))
            before = reader.sample() if reader else None
            frames = rig.bundle(after=before["ended_monotonic_s"] if before else 0)
            after = reader.sample() if reader else None
            q, joint_quality = checked_stationary_joints(before, after, geometry) if reader else (None, None)
            poses = geometry.cameras(q)
            cameras = {}
            for name, frame in frames.items():
                rgb = rectify(frame["rgb"], mappings[name])
                Image.fromarray(frame["rgb"]).save(output / f"{name}-raw.png")
                Image.fromarray(rgb).save(output / f"{name}-rectified.png")
                timing = {k: v for k, v in frame.items() if k != "rgb"}
                cameras[name] = CameraFrame(
                    rgb=rgb,
                    intrinsic_K=mappings[name]["K"],
                    T_world_from_optical=poses.get(name),
                    calibration={
                        "status": "valid" if name in poses else "intrinsics_only",
                        "extrinsics_source": "fitted_mounts" if candidate else "official_CAD_nominal",
                        "perception_candidate": candidate,
                        "accuracy_validated": bool(candidate and candidate["accuracy_validated"]),
                        "optical_reference": config["optical_reference"],
                        "model_sha256": geometry.hashes,
                        "serial": config["cameras"][name],
                        "raw_intrinsics": rig.info[name]["intrinsics"],
                        "rectification": mappings[name]["check"],
                        "timing": timing,
                        "joint_timing": joint_quality,
                        "invalid_pixels": "black border; see camera-valid.png",
                    },
                )
            receipt_times = [f["received_monotonic_s"] for f in frames.values()]
            state = dict(
                native_steps=0,
                state_version=0,
                arms={},
                metadata={
                    "read_only": True,
                    "measured_joints_rad": q,
                    "joints_before": before,
                    "joints_after": after,
                    "world": "midpoint_of_parallel_arm_bases_m",
                    "motion_enabled": False,
                },
            )
            snapshot = SnapshotStore(store).publish(
                CapturedObservation(
                    episode_id=output.name, state_version=0, captured_at=time.time(), state=state, cameras=cameras
                ),
                record=True,
            )
            write_json(output / "snapshot.json", snapshot)
            write_json(output / "stream-health.json", rig.report())
            names = list(config["cameras"])
            thumb = Image.new("RGB", (640 * len(names), 510), "#202020")
            draw = ImageDraw.Draw(thumb)
            for i, name in enumerate(names):
                preview = Image.fromarray(cameras[name].rgb)
                preview.thumbnail((640, 480))
                thumb.paste(preview, (640 * i, 30))
                draw.text((640 * i + 10, 10), name + " / " + config["cameras"][name], fill="white")
            thumb.save(output / "three-views.png")
            result = dict(
                snapshot_id=snapshot["snapshot_id"],
                calibrated_cameras=list(poses),
                joint_quality=joint_quality,
                receipt_skew_s=max(receipt_times) - min(receipt_times),
                geometry_accuracy_validated=bool(candidate and candidate["accuracy_validated"]),
                perception_candidate=candidate,
                motion_enabled=False,
            )
            write_json(output / "result.json", result)
            return result
    except BaseException as error:
        write_json(output / "failure.json", {"error": repr(error), "motion_enabled": False})
        raise
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New run directory; existing paths are refused")
    parser.add_argument(
        "--seconds", type=float, default=10, help="Steady stream observation duration after LUT preparation"
    )
    parser.add_argument(
        "--read-joints", action="store_true", help="Query xout registers on idle follower buses; never enable motors"
    )
    parser.add_argument(
        "--joint-mode",
        choices=["register", "disable-feedback"],
        default="register",
        help="disable-feedback removes torque and requires supported arms and explicit operator authorization",
    )
    args = parser.parse_args()
    result = acquire(
        json.loads(args.config.read_text()),
        args.config.resolve().parent,
        args.output,
        seconds=args.seconds,
        read_joints=args.read_joints,
        joint_mode=args.joint_mode,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
