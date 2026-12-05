---
name: placement-and-engagement
description: Stable placement, container insertion, stacking, and support verification. Use when placing into tight containers/drawers, stacking objects, or when an object tipped, bounced, or caught on a rim during release.
metadata:
  requires: []
---

# Placement and Engagement

## Before Lowering

1. **Clear the rim and center the object body**: Use `profile="standard"` for clear long-distance transit (>8 cm) to a safe height above the highest obstacle or container rim, accounting for how far the held object extends below the grasp site. When holding an off-center feature (such as a bowl rim or handle), offset the target horizontally so the **object body center**—not merely the gripper center—aligns inside the container or plate.
2. **Align orientation before final descent**: Match the required placement yaw/pitch at clear height rather than rotating inside a tight container or near the table.

## Controlled Descent & Release

1. **Lower to verified support height**: Use `profile="approach"` (with tighter `position_tolerance_m` if needed) to descend to 2–3 cm above the target support surface, then finish that final <=3 cm descent (`approach` or `precision`) until the held object is 1–2 cm above or gently touching the support surface before opening (or until mild vertical stall indicates support contact). Do not descend from high clearance in `precision`.
2. **Avoid high drops and rim perches**: Dropping from height causes tipping or bouncing out of shallow baskets/plates; releasing while straddling a rim leaves the object unstable.
3. **Verify before retreating and finishing**: After `release`, inspect the returned scene and wrist images to confirm the object settled inside/on the target and did not catch on a finger, then lift vertically clear of the object and container. If `state.ended` is still `false` and steps remain, re-check for off-center rim overhang or incomplete containment before calling `finish`.
4. **If an object tips or shifts**: Do not immediately call `finish`; reassess whether the goal requires upright placement or full containment, and re-grasp or nudge cleanly from a clear approach.
