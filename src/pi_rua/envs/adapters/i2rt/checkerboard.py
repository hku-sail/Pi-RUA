"""Diagnose nominal camera geometry with a measured planar checkerboard.

This writes diagnostic estimates only. It never updates station calibration.
Detector corner order MUST be visually checked against a physical board marking;
use --reverse-camera for a 180-degree detector-order reversal where necessary.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from pi_rua.envs.adapters.i2rt.commission import write_json
from pi_rua.envs.adapters.i2rt.replay import RecordedScene


def summarize(values):
    a = np.asarray(values, dtype=float)
    if not a.size:
        return None
    return {
        "count": int(a.size),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
    }


def rotation_deg(r):
    from scipy.spatial.transform import Rotation

    return float(np.degrees(Rotation.from_matrix(r).magnitude()))


def fit_board(points, pixels, k):
    """Fit both planar pose candidates; retain errors to expose pose ambiguity."""
    import cv2

    count, rotations, translations, _ = cv2.solvePnPGeneric(points, pixels, k, None, flags=cv2.SOLVEPNP_IPPE)
    candidates = []
    for r, t in zip(rotations, translations, strict=True):
        initial, _ = cv2.projectPoints(points, r, t, k, None)
        initial_rms = float(np.sqrt(np.mean(np.sum((initial.reshape(-1, 2) - pixels) ** 2, axis=1))))
        r, t = cv2.solvePnPRefineLM(points, pixels, k, None, r.copy(), t.copy())
        pose = np.eye(4)
        pose[:3, :3] = cv2.Rodrigues(r)[0]
        pose[:3, 3] = t.ravel()
        projected, _ = cv2.projectPoints(points, r, t, k, None)
        errors = np.linalg.norm(projected.reshape(-1, 2) - pixels, axis=1)
        if np.min((points @ pose[:3, :3].T + pose[:3, 3])[:, 2]) > 0:
            candidates.append((float(np.sqrt(np.mean(errors**2))), pose, initial_rms))
    if not count or not candidates:
        raise ValueError("No positive-depth board pose")
    candidates.sort(key=lambda c: c[0])
    return candidates[0][1], {
        "rms_px": candidates[0][0],
        "planar_candidates": [
            {"initial_rms_px": initial, "refined_rms_px": rms, "T_optical_from_board": pose.tolist()}
            for rms, pose, initial in candidates
        ],
    }


def cross_project(points, source_world_board, target_camera, target_k, target_pixels):
    camera_board = np.linalg.inv(target_camera) @ source_world_board
    optical = points @ camera_board[:3, :3].T + camera_board[:3, 3]
    if np.any(optical[:, 2] <= 0):
        return None, None
    projected = optical @ target_k.T
    return projected[:, :2] / projected[:, 2:3], np.linalg.norm(
        projected[:, :2] / projected[:, 2:3] - target_pixels, axis=1
    )


def diagnose(run, *, columns, rows, square_size_mm, reverse_cameras=(), order_verified=False):
    import cv2

    if columns < 3 or rows < 3 or not np.isfinite(square_size_mm) or square_size_mm <= 0:
        raise ValueError("Need a valid board shape and positive measured square size")
    output = run / ("checkerboard-diagnostic" if order_verified else "checkerboard-corners")
    output.mkdir(exist_ok=False)
    scene = RecordedScene(run)
    try:
        obj = np.zeros((columns * rows, 3), dtype=np.float64)
        obj[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * square_size_mm / 1000
        uv, poses, world, ks, ts, images = {}, {}, {}, {}, {}, {}
        report = {
            "snapshot_id": scene.manifest["snapshot_id"],
            "inner_corners": [columns, rows],
            "square_size_mm": square_size_mm,
            "corner_order_visually_verified": order_verified,
            "calibration_updated": False,
            "absolute_accuracy_validated": False,
            "scope": "single_board_pose_nominal_geometry_diagnosis",
            "cameras": {},
            "pairs": {},
        }
        for name, frame in scene.manifest["cameras"].items():
            image = cv2.imread(str(run / f"{name}-rectified.png"))
            if image is None:
                raise ValueError(f"Cannot read rectified image for {name}")
            ok, corners = cv2.findChessboardCornersSB(
                cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                (columns, rows),
                flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY,
            )
            if not ok or corners is None:
                report["cameras"][name] = {"detected": False}
                continue
            points = corners.reshape(-1, 2).astype(np.float64)
            if name in reverse_cameras:
                points = points[::-1].copy()
            uv[name], images[name] = points, image
            ks[name], ts[name] = np.array(frame["intrinsic_K"]), np.array(frame["T_world_from_optical"])
            poses[name], fit = fit_board(obj, points, ks[name])
            world[name] = ts[name] @ poses[name]
            report["cameras"][name] = {
                "detected": True,
                "corners_xy": points.tolist(),
                "T_optical_from_board": poses[name].tolist(),
                "T_world_from_board_nominal": world[name].tolist(),
                "reverse_detector_order": name in reverse_cameras,
                **fit,
            }
            annotated = image.copy()
            cv2.drawChessboardCorners(annotated, (columns, rows), points.astype(np.float32), True)
            for idx in (0, columns - 1, columns * (rows - 1), len(points) - 1):
                cv2.putText(
                    annotated,
                    str(idx),
                    tuple(int(v) for v in points[idx]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1,
                )
            cv2.imwrite(str(output / f"{name}-corners.png"), annotated)
        if not order_verified:
            report["status"] = "verify_corner_order_before_cross_camera_analysis"
            write_json(output / "report.json", report)
            return report
        for a, b in itertools.combinations(uv, 2):
            estimated = poses[a] @ np.linalg.inv(poses[b])
            nominal = np.linalg.inv(ts[a]) @ ts[b]
            result = {
                "board_origin_disagreement_m": float(np.linalg.norm(world[a][:3, 3] - world[b][:3, 3])),
                "board_orientation_disagreement_deg": rotation_deg(world[a][:3, :3].T @ world[b][:3, :3]),
                "T_optical_a_from_optical_b_observed": estimated.tolist(),
                "T_optical_a_from_optical_b_nominal": nominal.tolist(),
                "relative_translation_error_m": float(np.linalg.norm(estimated[:3, 3] - nominal[:3, 3])),
                "relative_rotation_error_deg": rotation_deg(estimated[:3, :3].T @ nominal[:3, :3]),
                "locate_calls": [],
            }
            for source, target in ((a, b), (b, a)):
                projected, errors = cross_project(obj, world[source], ts[target], ks[target], uv[target])
                if projected is None:
                    result[f"{source}_to_{target}_cross_projection_px"] = {
                        "status": "nominal_transform_places_board_partly_or_wholly_behind_camera"
                    }
                    continue
                result[f"{source}_to_{target}_cross_projection_px"] = summarize(errors)
                overlay = images[target].copy()
                for actual, predicted in zip(uv[target], projected, strict=True):
                    start, end = tuple(np.rint(actual).astype(int)), tuple(np.rint(predicted).astype(int))
                    cv2.circle(overlay, start, 2, (0, 255, 0), -1)
                    cv2.line(overlay, start, end, (0, 0, 255), 1)
                    cv2.drawMarker(overlay, end, (255, 0, 255), cv2.MARKER_CROSS, 5, 1)
                cv2.imwrite(str(output / f"{source}-to-{target}-nominal.png"), overlay)
            for idx in range(len(obj)):
                args = {
                    "method": "triangulate",
                    "observations": [
                        {"camera": n, "pixel": np.rint(uv[n][idx][::-1]).astype(int).tolist()} for n in (a, b)
                    ],
                }
                geometry = scene.locate(**args).extra["geometry"]
                result["locate_calls"].append({"corner_index": idx, "arguments": args, "geometry": geometry})
            result["locate_valid_count"] = sum(r["geometry"]["valid"] for r in result["locate_calls"])
            result["locate_max_view_reprojection_px"] = summarize(
                [
                    max(e for e in r["geometry"].get("reprojection_errors_px", []) if e is not None)
                    for r in result["locate_calls"]
                    if any(e is not None for e in r["geometry"].get("reprojection_errors_px", []))
                ]
            )
            report["pairs"][f"{a}--{b}"] = result
        report["status"] = (
            "diagnostic_complete_not_a_calibration_acceptance" if len(uv) >= 2 else "insufficient_cameras"
        )
        write_json(output / "report.json", report)
        return report
    finally:
        scene.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--columns", type=int, required=True, help="Inner corner columns")
    parser.add_argument("--rows", type=int, required=True, help="Inner corner rows")
    parser.add_argument("--square-size-mm", type=float, required=True)
    parser.add_argument("--reverse-camera", action="append", default=[])
    parser.add_argument("--corner-order-verified", action="store_true")
    args = parser.parse_args()
    result = diagnose(
        args.run,
        columns=args.columns,
        rows=args.rows,
        square_size_mm=args.square_size_mm,
        reverse_cameras=args.reverse_camera,
        order_verified=args.corner_order_verified,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "cameras": {
                    n: {k: v for k, v in r.items() if k in ("detected", "rms_px")} for n, r in result["cameras"].items()
                },
                "pairs": {
                    n: {
                        k: v
                        for k, v in r.items()
                        if k
                        not in (
                            "locate_calls",
                            "T_optical_a_from_optical_b_observed",
                            "T_optical_a_from_optical_b_nominal",
                        )
                    }
                    for n, r in result["pairs"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
