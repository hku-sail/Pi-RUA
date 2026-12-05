---
name: robotwin
description: Use RoboTwin's head and wrist RGB cameras to recover a second view and ground dual-arm motion in calibrated observations.
metadata:
  requires: [bimanual, calibrated_pose]
---

# RoboTwin dual-arm RGB observations

1. Use `capture_scene` to inspect `head_camera`, `left_camera`, and `right_camera` together. The head view gives workspace context. Each wrist view follows its arm and may clip or miss the target at the initial pose. Use each frame's reported dimensions for `[row, col]` pixels.
2. Match a distinct corner or other fixed feature that appears in two views of the same snapshot. Call `locate` with `method="triangulate"` and inspect the overlays and geometric validation before using the resulting world point.
3. If the target is visible in only one camera, obtain a second view before planning contact. From the measured `control_pose`, use a short, collision-clear `move` for one wrist while keeping the other arm steady. Use the head image to choose a direction with clear space and preserve height above the scene. Capture the cameras again after the move and select both pixels from the new snapshot.
4. `move` targets the gripper TCP in world metres. Use `position` alone for a translation that preserves orientation. Check the returned pose and RGB before approaching an object. Treat the triangulated feature as a surface point and choose the contact pose using the visible shape and finger clearance.
