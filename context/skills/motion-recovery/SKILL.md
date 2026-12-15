---
name: motion-recovery
description: Recover from IK rejection, joint jumps, stalled/diverging tracking, or difficult wrist reorientations. Use when move returns planning_rejected, stalled, diverging, or before a large reorientation.
metadata:
  requires: [calibrated_pose]
---

# Motion Failure Diagnosis and Recovery

A rejected pose is planning feedback, not proof that the task is impossible. Earlier steps inside the same `move` call may have executed—always inspect `steps_executed` and `feedback.arms[arm].actual_pose` before planning recovery.

## Diagnosis

- **`planning_rejected` (`ik_failed`)**: Native IK found no valid solution for the next waypoint. Do not retry the exact same line with higher `max_steps`. Change approach direction, intermediate waypoint height, or task-compatible yaw.
- **`planning_rejected` (`joint_jump_rejected`)**: IK found a solution requiring an unsafe joint jump. Break a large rotation or reach into a clear intermediate waypoint (often higher or closer to a previously reached compatible pose), orient there, then approach.
- **`stalled` / `diverging`**: Physical obstruction, contact resistance, or a joint/workspace limit stopped tracking. Read `stop_evidence` (`cause_hint`, `remaining_delta_xyz`, `total_translation_m`, `total_rotation_rad`, `position_reached`, `orientation_reached`, `joint_limit_margin_rad`, `joint_limit_tightest`, `hand_extent_along_remaining_m`, `hand_min_extent_after_yaw_m`, `housing_wide_axis_world`, `housing_lateral_half_extents_m`):
  - If `cause_hint="joint_limit_pinned"` (or `joint_limit_margin_rad < 0.08 rad`), an arm joint is pinned at its mechanical stop—inspect `joint_limit_tightest` (`index/total_joints`, `bound`, `escape_rotation_axis_world`):
    - When `escape_rotation_axis_world` is reported, a **positive** world-frame rotation around it (`rotate: {axis: escape_rotation_axis_world, angle_rad: 0.5, frame: "world"}`, typically `0.4–0.6 rad`, `profile="standard"`) projects rotational torque directly away from that revolute joint's bound.
    - For a **distal wrist joint** (`index >= total_joints - 1`), that positive rotation around `escape_rotation_axis_world` (or unwinding the wrist opposite to the bound when omitted) relieves it directly.
    - For a **proximal shoulder/elbow joint** (`index <= total_joints - 2`), pure translation (even toward mid-workspace) or pure wrist yaw often stays locked at the joint stop—**combine** the positive rotation around `escape_rotation_axis_world` (when reported, or a horizontal-axis tilt otherwise) with moving `position` partway toward neutral mid-workspace reach/height in the same `move` call (omit `max_steps`, `profile="standard"`), then re-orient once `joint_limit_margin_rad` recovers.
  - If `cause_hint="external_collision_check_housing_overhang"` (arm joints are free `> 0.2 rad` with an asymmetric hand housing), treat housing overhang as a **hypothesis to verify visually first** (vertical descent stalls on an asymmetric hand also report this hint during routine fingertip, held-object, or table/support contact): check the latest views along `±housing_wide_axis_world` (at distance `housing_back_m` behind `control_pose`) or along `remaining_delta_xyz` (when `hand_extent_along_remaining_m - hand_min_extent_after_yaw_m >= 0.02 m`). **Only if** a nearby wall/fixture/overhang is visually obstructing the wider lateral housing span, compare `housing_closing_span_m` vs `housing_perp_span_m`, withdraw along the clear reverse axis (`position` only), rotate yaw about `approach_axis_world` by the angle needed (not blindly 90°) so the **wider** lateral housing axis runs **parallel** to/clear of the obstruction (putting the narrower thickness toward it), and keep subsequent translations `position`-only (avoid absolute `pose` RPY that unwinds the new yaw); otherwise handle it as fingertip, held-object, or normal support contact.
  - If `cause_hint="external_collision_joints_free"` (arm joints are free `> 0.2 rad` with no asymmetric housing overhang), inspect overhead/fingertip/held-object clearance, retract clear, or change approach azimuth/tilt with `rotate`.
- **Orientation stall / joint-limit saturation** (`max_steps` with minimal `total_rotation_rad` or `orientation_error_rad` progress): Check `stop_evidence` first—if `profile="precision"` capped step rotation (`<=0.10 rad`), switch to `standard` (and omit `max_steps`). If `cause_hint="joint_limit_pinned"`, unwind via positive `rotate` around `joint_limit_tightest.escape_rotation_axis_world` when reported (paired with moving `position` partway toward neutral mid-workspace if proximal, or unwinding wrist/retracting to neutral reach when omitted). Otherwise the requested wrist orientation is likely near a joint limit or Euler gimbal lock (`pitch ≈ ±π/2`): move to clear workspace height/reach before rotating, use `rotate: {axis, angle_rad, frame}` instead of Euler RPY, or switch to a moderate tilt (30°–50°) or alternative approach azimuth.
- **Quaternion/angle reminder**: `q` and `-q` represent the same orientation; never attempt to "fix" IK by flipping signs or issuing dummy steps.

## Loaded Recovery Rules

1. When carrying a held object, preserve grip and support while recovering—do not open the gripper mid-air or run an aggressive reorientation over obstacles.
2. Change **one meaningful constraint** per recovery segment (height, yaw, approach azimuth) and verify arrival and retention before dependent actions.
3. If the same rejection repeats twice at the same region, switch grasp azimuth or retreat to a known reachable pose first.
