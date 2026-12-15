---
name: pose-targeting
description: Construct Direct pose targets with the correct position frame and rotation semantics. Use when switching motion tools, changing orientation, or aligning a held object's feature.
metadata:
  requires: [calibrated_pose]
---

# Specify the point and orientation that must reach the goal

Choose the physical intent first: the approach direction, finger closing axis
and object feature needed for the next operation. A numerically valid pose
does not certify reachability, clearance or contact.

## Construct a pose target cleanly

`move.targets[]` supports three mutually-exclusive ways to specify the registered
grasp site (metres in world frame; read `control_frame` and `grasp_site_description`,
and do not add a controller offset; the site is not automatically the working tip
of a held object):

1. **Pure translation (`position: [x,y,z]`, omit `pose`)**: Moves to `[x,y,z]` while
   preserving the current orientation directly in SO(3)—zero Euler round-trip, zero
   copy-paste drift, and zero gimbal lock at `pitch ≈ ±π/2`.
2. **Singularity-free relative rotation (`rotate: {axis, angle_rad, frame}`, optionally
   combined with `position`)**: Applies a right-hand axis-angle turn (`|angle_rad| <= 3.0`,
   `frame` in `"world"` or `"local"`) directly onto the arm's measured quaternion at call
   start. Omit `position` to rotate in place; split turns >170° into two calls.
3. **Absolute 6D pose (`pose: [x,y,z,roll,pitch,yaw]`)**: Fixed/extrinsic XYZ Euler
   radians (`R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`). Use when setting a specific absolute
   orientation or continuing toward a prior `feedback.arms[arm].target_pose`. Do not
   combine `pose` with `position` or `rotate`.

When compact formatting is active, measured state already provides `state.arms[arm].pose`
(`[x,y,z,roll,pitch,yaw]`) directly—you do not need to convert `control_pose.quaternion`
by hand. In raw mode (where only `control_pose` is returned), prefer `position`/`rotate`
rather than manually converting quaternions.

These specify a Cartesian grasp-site target, not particular wrist joints.
The wrist, fingers and held features may sweep arcs around the grasp site.

Profiles set waypoint limits and final arrival tolerances; they add no approach
height. Match profile to distance and turn angle: use `standard` for clear
long-distance transit (>8 cm) and rotations (>20°), `approach` (with tighter
`position_tolerance_m` when needed) for 3–8 cm final approaches and test lifts,
and reserve `precision` strictly for the last <=3 cm local contact adjustment
(`precision` caps every step to <=1 cm and <=0.10 rad—never use it for >3 cm travel
or >20° rotations such as rotary knobs). Use the current tool contract for supported
recovery behavior. If feedback distinguishes a requested goal from an adjusted
execution endpoint, inspect both and verify measured arrival against the requested
goal. Choose tolerances that the intended operation permits before submitting `move`.
Select a pre-grasp offset from observed geometry. Preserve the distinction between
arrival tolerance, object localization uncertainty and contact margin; tightening
arrival cannot fix the wrong target.

## Preserve task constraints and stage order

Prefer an orientation this arm has reached when it suits the current contact,
finger closing direction and route—large in-place rotations consume substantial
step budget, so avoid rotating yaw unless finger clearance, object geometry, or
task actuation requires it. Do not copy orientations between arms merely
because positions appear symmetric. If IK rejects a target, the agent may choose
a different absolute orientation only when the task and held object allow it;
the tool does not search for or silently substitute one.

One `move` interpolates position and orientation together. It does not mean
"translate, then rotate". When clearance must be established first, move to the
clearance pose while preserving orientation, inspect the completed feedback and
images, then send the reorientation target. Likewise, verify pre-grasp arrival
before a dependent approach or close, and withdraw from an insertion before a
large turn. Combine translation and rotation only when their combined sweep is
appropriate. A two-arm target list coordinates steps; list order is not time order.

## Relative rotation and continuation

Use `rotate: {axis, angle_rad, frame}` directly on `move` for relative world-axis or
tool-local turns instead of adding angles to Euler components or manually converting
quaternions—this avoids gimbal-lock oscillation near `pitch ≈ ±π/2`. A held object's
tip is a different pivot and may require a changed `position` target alongside `rotate`.

If a call runs out of steps (`max_steps`) while making progress, inspect `stop_evidence`
(`position_reached`, `orientation_reached`, `total_translation_m`, `total_rotation_rad`,
`remaining_delta_xyz`). Continue toward the same `feedback.arms[arm].target_pose` (or
remaining `position` / remaining `rotate` angle) when the route is still valid—never
re-apply the full original `rotate.angle_rad` after partial rotation. Euler wraparound
and gimbal-lock representations can change numbers without changing physical orientation;
compare rotations, not component subtraction. Quaternions `q` and `-q` are also equivalent.
Read `motion-recovery/SKILL.md` for rejection or lost progress.

## Example: the hand aligns but the object's tip misses

A long held part must enter an opening. Aligning the finger center with that
opening does not align an offset tip. Observe the tip and axis relative to the
hand, then choose the hand pose that places the entering feature appropriately.
After reorientation, update that relationship and check retention. A previous
world-axis offset cannot simply be reused after the object rotates.
Use `held-object-geometry/SKILL.md` for the feature relationship
and `placement-and-engagement/SKILL.md` for actual entry evidence.
If the tip is occluded, obtain useful evidence rather than assuming the hand
target proves alignment. Do not silently tighten tolerance to compensate for
targeting the wrong point.

## Schema examples

These illustrate request shapes, not recommended scene coordinates. Replace values
with the desired registered site targets from current evidence.

```json
{"profile":"approach","targets":[{"arm":"left","position":[0.2,-0.1,0.9]}]}
{"profile":"standard","targets":[{"arm":"left","rotate":{"axis":[0,1,0],"angle_rad":1.57,"frame":"world"}}]}
{"profile":"approach","targets":[{"arm":"left","pose":[0.2,-0.1,0.9,0,0,0]}]}
{"profile":"approach","position_tolerance_m":0.01,"targets":[{"arm":"left","position":[0.2,-0.1,0.9],"gripper":1.0}]}
```

Keep top-level fields (`profile`, `max_steps`, `position_tolerance_m`,
`orientation_tolerance_rad`) outside `targets[]`; keep per-target fields (`arm`,
`pose` or `position`/`rotate`, and the declared opening field) inside each
`targets[]` object. Omit `max_steps` by default so the full per-call budget is
available.

When metric opening calibration is exposed, move targets use `gripper_opening_m`.
Otherwise follow the declared opening parameter and units. Omit opening to preserve
the drive target. Native reviewer prefixes retain their declared convention; do
not convert them to metres unless their schema requires it.
Read the current environment's robot description and published manual for
units, frames and capability limits.

A supplied metric opening changes during the pose motion. Inspect `targets_reached`
and per-arm `opening_reached` as well as `pose_reached`; the pose can arrive first.
Omitting opening retains the complete drive intent and preserves closing preload.
It does not copy the measured gap. Use separate stages when full opening must
precede entry into a constrained region; keep independent work concurrent.
