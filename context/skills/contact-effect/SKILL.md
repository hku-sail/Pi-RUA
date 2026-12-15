---
name: contact-effect
description: Articulated mechanisms and non-prehensile contact (drawers, doors, buttons, switches, stoves, sliding/pushing). Use when interacting with articulated parts, knobs, buttons, or when contact failed to actuate a mechanism.
metadata:
  requires: []
---

# Contact Effect and Articulated Mechanisms

## Drawers, Doors, and Hinges

1. **Follow the mechanism's kinematic axis**:
   - **Prismatic (drawers)**: Pull/push strictly along the slide axis; lateral offset causes binding and `stalled` feedback.
   - **Revolute (cabinet doors, microwave doors, lids)**: Move in short segments approximating the arc around the hinge rather than pulling straight back; re-observe door angle between segments.
2. **Engage before pulling and clear overhangs/housing**: For handles, verify finger enclosure or hook engagement in the wrist view before applying pull displacement; for pushing closed, align fingers behind the front panel face rather than glancing off an edge. Account for the full finger housing and upright wrist body (not just fingertips): when a tight lateral gap or upper cabinet overhang blocks entry or prevents pushing a recessed drawer/panel flush, rotate yaw 90° so the narrow hand axis fits the gap or tilt the wrist using `rotate` to clear the overhang/door.
3. **Reachable handle engagement without gimbal lock**: When orientation control permits, prefer top-down hooking or a moderate wrist tilt (30°–50°) over extreme 90° twists near the robot base; if a horizontal approach (`pitch ≈ ±π/2`) is needed, reorient in clear high workspace using `move` with `rotate: {axis, angle_rad, frame}`, verify finger clearance behind the bar, then pull/push with `position` only so orientation stays locked in SO(3) without Euler gimbal lock.

## Buttons, Switches, and Knobs

Match contact strategy to the mechanism's actuation mode:

1. **Rotary knobs, dials, and grippable levers**: Keep the gripper open during descent, enclose and firmly `grasp` the knob/lever body (omit `steps` so closure settles), then apply a decisive rotation (`profile="standard"`, using `rotate: {axis, angle_rad, frame}` about the mechanism's observed actuation axis—never `profile="precision"` for >20° turns) while inspecting visual angle/indicator change. Do not close the fingers in mid-air to push a rotary knob unless enclosing it is physically blocked.
2. **Push buttons and flat toggle switches**: Use closed fingers (or an aligned fingertip pad when open geometry gives better clearance) so the contact surface is compact and rigid; move with `profile="approach"` to 2–3 cm in front/above the cap, then push across that final <=3 cm with a bounded `precision` move along the actuation axis and inspect visual state change.
3. **Recover from stalls**: A stall at the travel limit may mean the mechanism is fully actuated—verify visually in both cameras (e.g., flush drawer, fully closed door) before pushing harder, reversing, or calling `finish`.

## Sliding and Pushing Objects

Clear tall intervening obstacles during lateral transit before descending, and compare `housing_closing_span_m` vs `housing_perp_span_m` to orient yaw about `approach_axis_world` so the **wider** lateral housing axis runs **parallel** to any adjacent wall or furniture (putting the narrower lateral thickness toward the obstacle) while the fingers clear the trailing edge. For thin or gently sloped flat objects (plates, trays, flat boxes), do not try to push from inside the concave slope with closed fingers (which rides up over the rim); when approaching top-down, lower behind the **outer trailing edge** at `surface_z + hand_geometry[arm].fingertip_forward_m + ~0.003 m` (when `hand_geometry` is reported) so the fingertip tips sit right at the base of the outer rim without scraping hard into the table, using open fingers perpendicular to the push direction for a wide contact face if a narrow closed tip glances off. Execute a short initial push (4–6 cm) using `position` only and confirm measurable object displacement before committing to full-stroke sweeps.
