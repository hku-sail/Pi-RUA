---
name: goal-state-verification
description: Verify full-footprint placement centering, off-center rim/handle grasp compensation, elongated-object axis alignment on rectangular supports, horizontal row alignment for ordering tasks, surface-normal facing direction, and stacking stability before calling finish.
metadata:
  requires: []
---

# Goal-State Geometry, Axis Alignment, Row Alignment, and Orientation Verification

Never call `finish` merely because an action sequence completed or because a cropped wrist camera looks locally plausible. Verify the actual physical goal relation from an unobstructed global view.

## 1. Placement Centering, Off-Center Grasp Compensation & Axis Alignment

- **Localize the destination itself**: Before lowering an object onto a mat, pad, coaster, plate, or marked zone, triangulate the destination's actual center (or opposite edges) with `locate` (`geometry.valid=true`)—never rely on a rough single-camera guess.
- **Compensate for off-center rim/edge grasps (CRITICAL for cups, bowls, mugs, handles)**:
  - When you grip a round container by its **rim or side wall** (rather than its center), the container's **body center** sits offset from the gripper TCP by the container's radius (~`3–4 cm`) toward the interior of the cup/bowl!
  - Before descending onto a coaster/plate, shift the gripper TCP **past** the coaster center by that exact radius offset so the **object's base center**—not the gripper TCP—lands squarely on the coaster center! After releasing and retracting clear, confirm in `head_camera` that the entire base sits centered on the coaster (not perched off one edge).
- **Align elongated objects with rectangular supports (mats, pads, trays, slots)**:
  - Inspect the destination rectangle in the full `head_camera` view: determine whether its **long axis** runs vertically in the image (`world Y`, front-to-back) or horizontally (`world X`, left-to-right).
  - Rotate the held elongated object **before lowering** so its **long axis is parallel to the destination's long axis** (e.g., if the mat is taller vertically than wide horizontally in `head_camera`, orient the object's long axis along `world Y`—NEVER leave it sideways along `world X` overhanging the narrow side edges!).
- **Unobstructed global check (never trust a cropped wrist view)**: Close-up wrist cameras clip destination boundaries. After `release`, retract completely clear and inspect `head_camera`: confirm the entire footprint rests cleanly inside all four boundaries with visible margin on every side.

## 2. Row Alignment for Spatial Ordering / Ranking Tasks

- When arranging multiple objects in a left-to-right order (by color, size, or category):
  - **Align all objects along a single straight horizontal row**: match their `world Y` coordinate within `~2–3 cm` (choosing a shared reachable `y` near workspace center, e.g., the unmoved reference block's `y` or `y ≈ -0.05..0.0`) with compact, even left-to-right `world X` spacing (`~8–14 cm` between neighbors).
  - **Never leave a V-shape or widely scattered layout**: even if `x_1 < x_2 < x_3` is monotonic, leaving one object `>8 cm` further front or back in `y` can fail row-ordering checks! Verify both left-to-right order AND straight-row `y` alignment in the unobstructed `head_camera` before calling `finish`.

## 3. Surface-Normal & Facing-Direction Verification (Rotation / Alignment Tasks)

- **Oblique visibility != facing the target direction**: In a tilted overhead scene camera, a vertical face turned `70°–90°` sideways can still be partially visible at a grazing angle.
- **Two-part orientation check before `finish`**:
  1. **Broad, square projection**: The required front face/marking must appear wide and squarely presented toward the viewer/target axis—not foreshortened edge-on.
  2. **Structural rear check**: Structural elements behind the face (base plate, rear stand, back panel) must sit directly **behind** the face along the viewing/target axis, not sticking out to the left or right side.
- If turned >`25°` off-axis, re-grasp cleanly, apply the remaining `world Z` rotation at clear mid-height, verify while held, set down gently, and re-check after withdrawal.

## 4. Stacking Stability

- After releasing onto a stack, lift straight upward (`position`-only) first to avoid snagging, then withdraw clear and verify in `head_camera` that the upper object rests squarely atop the lower object (not slid beside it).
