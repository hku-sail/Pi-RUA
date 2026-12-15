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
- **Refine `locate` until `geometry.valid=true` (0 physics steps!)**: If `locate` returns `valid=false` (`inconsistent_reprojection`), use the returned `reprojected_pixels_xy` directly to correct the mismatched pixel and re-call `locate` immediately before moving.
- **Support-plane consistency**: Multiple objects on the same flat table must share a consistent base `z` within `1–2 cm`. Discard any point floating far above or dipping below the established table plane, and never reuse an unverified plane after an object is bumped or dropped.

## 3. Mechanical Closed-Limit Trap

Some parallel-jaw grippers have a non-zero mechanical minimum opening when closing on empty air, and still report `opening_status="stalled"` even when **nothing is gripped**. Infer that closed minimum from an empty closure in the current environment or robot profile rather than assuming a fixed constant.

- **Record the observed closed minimum**: Whenever a closure visually misses (or repeatedly stops at the bare-minimum closed reading), treat that reading as the gripper's mechanical closed minimum.
- **Never trust `stalled` near the closed minimum**: Any `grasp` ending near the mechanical closed minimum in measured opening (`actual_opening_m` when metric calibration is exposed, otherwise `state.arms[arm].gripper` / `actual_gripper`) is **likely empty**. Never carry across the workspace or release the holding arm in a handover on that reading alone—verify with a `4–6 cm` vertical lift (`profile="approach"`) and check that the object left its table spot.
- **Confirmed grip**: A solid object thicker than the closed gap stalls clearly above the mechanical closed minimum and maintains that measured opening during the lift.

## 4. Closing-Axis Check & Fast Empty-Grasp Diagnosis

- Read `closing_axis_world` from `arms[arm].metadata` when reported; otherwise derive the jaw closing axis from the current environment's `hand_geometry` or robot profile and TCP frame (do not assume a single fixed local axis across robots). Align the closing axis **perpendicular** to thin, flat, or cylindrical objects before descending.
- After an empty closure (measured opening near the closed minimum), do **NOT** tweak `(x, y)` three times at the same height! Check in strict order:
  1. **TCP `z` vs `locate.point_xyz[2]`**: Did you accidentally add a phantom offset above `z_top`?
  2. **Fresh valid `locate`**: Did the object move or was `(x, y)` hand-projected?
  3. **Closing axis**: Are the jaws closing along the object's long axis instead of across its narrow width?
