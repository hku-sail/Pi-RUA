"""Independent image matching followed by the real RUA locate tool.

Feature correspondences are filtered using image-only fundamental-matrix RANSAC,
before any official extrinsics are consulted. This measures geometric consistency,
not absolute metrology accuracy or semantic correspondence correctness.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from pi_rua.envs.adapters.i2rt.commission import write_json
from pi_rua.envs.adapters.i2rt.replay import RecordedScene


def stats(values):
    if not values:
        return None
    return dict(
        count=len(values),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
        max=float(np.max(values)),
    )


def validate(run):
    import cv2

    cv2.setRNGSeed(0)
    scene = RecordedScene(run)
    try:
        detector = cv2.SIFT.create(nfeatures=4000)
        features = {}
        for name, frame in scene.manifest["cameras"].items():
            if frame["T_world_from_optical"] is None:
                continue
            rgb = cv2.imread(str(run / f"{name}-rectified.png"))
            mask = cv2.imread(str(run / f"{name}-valid.png"), cv2.IMREAD_GRAYSCALE)
            if rgb is None:
                raise ValueError(f"Cannot read rectified image for {name}")
            kp, desc = detector.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), mask)
            features[name] = (rgb, kp, desc)
        report = {
            "scope": "image_correspondence_vs_nominal_CAD_consistency",
            "absolute_accuracy_validated": False,
            "snapshot_id": scene.manifest["snapshot_id"],
            "pairs": {},
        }
        matcher = cv2.BFMatcher()
        for a, b in itertools.combinations(features, 2):
            ia, ka, da = features[a]
            ib, kb, db = features[b]
            result = {"features": [len(ka), len(kb)], "matching": "SIFT mutual ratio .7; image-only F RANSAC 1px"}
            pair = f"{a}--{b}"
            report["pairs"][pair] = result
            if da is None or db is None or len(da) < 8 or len(db) < 8:
                result["status"] = "insufficient_features"
                continue
            forward = [
                m
                for rows in matcher.knnMatch(da, db, k=2)
                if len(rows) == 2
                for m, n in [rows]
                if m.distance < 0.7 * n.distance
            ]
            reverse = {
                (m.trainIdx, m.queryIdx)
                for rows in matcher.knnMatch(db, da, k=2)
                if len(rows) == 2
                for m, n in [rows]
                if m.distance < 0.7 * n.distance
            }
            matches = [m for m in forward if (m.queryIdx, m.trainIdx) in reverse]
            result["mutual_matches"] = len(matches)
            if len(matches) < 8:
                result["status"] = "insufficient_matches"
                continue
            pa = np.array([ka[m.queryIdx].pt for m in matches])
            pb = np.array([kb[m.trainIdx].pt for m in matches])
            f, mask = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1.0, 0.999)
            if f is None or mask is None:
                result["status"] = "image_geometry_estimation_failed"
                continue
            # Independent RANSAC selection, no filtering by nominal calibration.
            inliers = [m for m, keep in zip(matches, mask.ravel(), strict=True) if keep]
            result["image_only_ransac_inliers"] = len(inliers)
            records = []
            for match in inliers[:64]:
                p0 = [int(round(v)) for v in ka[match.queryIdx].pt[::-1]]
                p1 = [int(round(v)) for v in kb[match.trainIdx].pt[::-1]]
                arguments = {
                    "method": "triangulate",
                    "observations": [{"camera": a, "pixel": p0}, {"camera": b, "pixel": p1}],
                }
                try:
                    output = scene.locate(**arguments).extra
                    records.append({"arguments": arguments, "geometry": output["geometry"]})
                except (ValueError, LookupError) as error:
                    records.append({"arguments": arguments, "error": str(error)})
            result["locate_calls"] = records
            geometries = [r["geometry"] for r in records if "geometry" in r]
            result["locate_valid_count"] = sum(g["valid"] for g in geometries)
            result["tested_count"] = len(records)
            result["reprojection_error_px"] = stats(
                [
                    max(e for e in g.get("reprojection_errors_px", []) if e is not None)
                    for g in geometries
                    if any(e is not None for e in g.get("reprojection_errors_px", []))
                ]
            )
            result["status"] = "measured_consistency_only"
            if records:
                anchor = records[0]["arguments"]["observations"][0]
                preview = scene.locate(method="epipolar", camera=a, point=anchor["pixel"], target_camera=b)
                write_json(run / f"epipolar-{pair}.json", preview.extra)
                for image in preview.images:
                    (run / f"{pair}-{image.name}.png").write_bytes(image.data)
            valid_points = [g["point_xyz"] for g in geometries if g["valid"]][:4]
            if valid_points:
                projected = scene.locate(method="project", points_xyz=valid_points)
                write_json(run / f"project-{pair}.json", projected.extra)
                for image in projected.images:
                    (run / f"{pair}-{image.name}.png").write_bytes(image.data)
            # All selected matches are visualized, including those locate rejects.
            overlay = cv2.drawMatches(
                ia, ka, ib, kb, inliers[:64], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            )
            cv2.imwrite(str(run / f"matches-{pair}.png"), overlay)
        write_json(run / "locate-validation.json", report)
        return report
    finally:
        scene.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    report = validate(args.run)
    print(
        json.dumps(
            {
                **report,
                "pairs": {k: {n: v for n, v in r.items() if n != "locate_calls"} for k, r in report["pairs"].items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
