---
name: rgb-grounding
description: Multi-view RGB triangulation and pixel correspondence selection without depth. Use when performing RGB triangulation, improving view baseline, or resolving 3D localization of a target feature.
metadata:
  requires: [calibrated_pose]
---

# Calibrated Multi-View RGB Grounding

Use two views from one snapshot. An action receipt with both images, their `intrinsic_K` and `T_world_from_optical`, and a `snapshot_id` is ready for triangulation. Use `capture_scene` when a view or its calibration is missing.

## Selecting Reliable Correspondences

1. **Same physical point, not silhouette centers**: Pick a distinct corner, handle junction, rim edge, or label vertex visible in both cameras. Independent 2D box centers of a 3D object rarely correspond to the same 3D point. When `crop_zoom` is available, magnify tight targets with `draw_grid=true` to read exact full-image `[x, y]` coordinates (within `image_sizes_wh [width, height]`). When `locate(method="epipolar")` is available, project the anchor pixel from the clearer view onto the second view and read the matching visible landmark directly along the numbered cyan epipolar line (`samples`, where valid samples carry calibrated 3D `point_xyz` to verify depth plausibility and avoid redundant calls; call `triangulate` if sub-tick precision is needed).
2. **Check ray angle, reprojection error, and ray separation**:
   - Prefer `ray_angle_deg >= 10` and `reprojection_errors_px <= 2.5`.
   - Near-parallel rays (small `ray_angle_deg`) amplify 1–2 px errors into several centimetres of depth drift; inspect `ray_closest_distance_m` to gauge the 3D skew error and use `reprojected_pixels_xy` / `epipolar_guide` to correct mismatched correspondences instead of repeating unguided guesses.
3. **Use wrist motion to improve the viewpoint.** If the landmark is occluded or the rays are nearly collinear, move the wrist to see a distinctive surface and triangulate on the new snapshot. After moving an object, measure its current position before using it for contact.
4. **Verify overlay markers and target identity**: Inspect both returned overlay images. Low reprojection error only confirms the two rays intersect near the epipolar line—it does not prove both pixels hit the intended object rather than a similar neighbor or the table behind it. When similar-shaped objects or partial occlusions exist, verify distinguishing markings/color (checking candidates behind taller objects with a closer camera view when available) before committing to a grasp.
5. **Account for height offsets**: Triangulating the top rim or lid gives top-surface `z`; subtract the estimated grasp depth when choosing the grasp-site pose, and verify clearance before descent.
