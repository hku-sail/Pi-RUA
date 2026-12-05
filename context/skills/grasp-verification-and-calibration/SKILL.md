---
name: grasp-verification-and-calibration
description: Map calibrated 3D locate points directly to TCP grasp poses without phantom wrist offsets, detect empty-closure mechanical stops, and recover cleanly from empty grasps. Use before every grasp or whenever a grasp closes empty.
metadata:
  requires: []
---

# Grasp Verification, TCP Calibration, and 3D Grounding Discipline

## 1. `control_pose` IS the Grasp Site Center (Zero Phantom Offset!)

- Read the environment's `grasp_site_description`: **`control_pose.position` is ALREADY the gripper TCP center between the finger pads**—it is **NOT** a wrist point 12–15 cm above the fingers!
- **`rotation_radius_m` is NOT a finger-length offset**: `rotation_radius_m` (e.g., `0.15 m`) is only a conservative swept-sphere radius for collision/orientation planning. **NEVER** add `rotation_radius_m` (or `+0.10–0.15 m`) above a triangulated object when commanding a grasp!
- **Direct `locate` -> TCP height rule**: When a valid two-view `locate` returns an object's top surface `z_top` (for a top-down grasp), the finger pads clamp the object when the TCP is placed right at `z ≈ z_top - 0.01` to `z_top + 0.02` (clamping the upper-middle body, with fingertips clearing the table), NOT `10 cm` higher in thin air.

## 2. Trust Valid Two-View `locate` Over Single-View Math

- **Never override a valid `locate` (`geometry.valid=true`) with manual single-camera back-projection!** Mental ray-plane intersections from a single oblique or wrist camera routinely drift `3–10 cm` and cause repeated empty grasps.
- **Refine `locate` until `geometry.valid=true` (0 physics steps!)**: If `locate` returns `valid=false` (`inconsistent_reprojection`), use the returned `reprojected_pixels_row_col` directly to correct the mismatched pixel and re-call `locate` immediately before moving.
- **Support-plane consistency**: Multiple objects on the same flat table must share a consistent base `z` within `1–2 cm`. Discard any point floating far above or dipping below the established table plane, and never reuse an unverified plane after an object is bumped or dropped.

## 3. Mechanical Closed-Limit Trap (`empty_floor`)

Some parallel-jaw grippers hit a mechanical minimum opening above `0.0` (e.g., `~0.182`) when closing on empty air, and still report `opening_status="stalled"` even when **nothing is gripped**.

- **Record `empty_floor`**: Whenever a closure visually misses (or stops at the repeated bare-minimum opening `~0.182`), treat that reading as `empty_floor`.
- **Never trust `stalled` at `empty_floor`**: Any `grasp` ending at `actual_opening <= empty_floor + 0.02` is **likely empty**. Never carry across the workspace or release the holding arm in a handover on that reading alone—verify with a `4–6 cm` vertical lift (`profile="approach"`) and check that the object left its table spot.
- **Confirmed grip**: A solid object thicker than the closed gap stalls well above `empty_floor` (e.g., `>0.25`) and maintains that opening during the lift.

## 4. Closing-Axis Check & Fast Empty-Grasp Diagnosis

- When `arms[arm].metadata` omits `closing_axis_world`, derive it once from the TCP frame (for `local X` approach parallel-jaw hands, jaws close along **`local Y`**). Align the closing axis **perpendicular** to thin, flat, or cylindrical objects before descending.
- After an empty closure (`~empty_floor`), do **NOT** tweak `(x, y)` three times at the same height! Check in strict order:
  1. **TCP `z` vs `locate.point_xyz[2]`**: Did you accidentally add a phantom offset above `z_top`?
  2. **Fresh valid `locate`**: Did the object move or was `(x, y)` hand-projected?
  3. **Closing axis**: Are the jaws closing along the object's long axis instead of across its narrow width?
