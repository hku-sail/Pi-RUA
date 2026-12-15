---
name: grasp-geometry
description: Choose contact region, closing orientation, pregrasp opening, and precision approach for thin, hollow, sloped, or crowded objects. Use when planning a grasp on difficult geometry, after a grasp missed/slipped, or when fingers hit neighbors.
metadata:
  requires: []
---

# Grasp Geometry Selection

Choose contact region, closing yaw, and contact height as one coherent geometry with clearance for both fingers and the downstream placement. On rotationally symmetric objects (e.g., round bowls, cans, bottles) or whenever the current closing axis already gives opposing pad contact with clearance for both fingers, keep the current yaw by default—large in-place rotations consume substantial step budget.

## Core Rules

1. **Match closing axis to exposed solid material**:
   - Close across the narrow solid thickness of upright or flat parts rather than along a wide/tapered face.
   - For hollow containers, rings, or handles, target observed solid wall/handle material—never the center hole. On curved or tapered rims (bowls, mugs, cups), target the **upper upright rim lip** rather than descending deep onto curved lower walls or the supporting surface.
   - If fingers catch a holder or neighbor during descent, withdraw and shift to an exposed face (or rotate yaw only when shifting at the current yaw cannot provide clearance) instead of descending deeper into the same obstruction.
2. **Preserve access for the next operation**: Leave the insertion end, supporting base, or mating face unobstructed so placement does not require an awkward regrasp.
3. **Compare arrival error with contact margin**: `pose_reached=true` under `standard` tolerance (3 cm) can still miss a narrow handle or rim. Use `profile="standard"` (omitting `max_steps`) for clear long-distance transit (>8 cm) to a safe pre-grasp height, switch to `profile="approach"` (and tighter `position_tolerance_m` such as `0.008–0.01` when needed) to reach 2–3 cm above the target, inspect `feedback.arms[arm].actual_pose`, and reserve `profile="precision"` for the final <=3 cm descent—never descend from high clearance in `precision`.
4. **Recover by failure stage**:
   - **Empty closure**: verify pad-to-material overlap and height; re-capture from a closer wrist view.
   - **Slip on lift / carry**: first check `opening_status` and measured opening—on a thin or curved rim, if `grasp` stops with `opening_status="pending"` or a jaw opening noticeably wider than the wall thickness (indicating fingertip wedge/table contact on a lower sloped wall) and slips on lift, **raise** grasp height 1.5–3 cm onto the upright rim lip rather than descending deeper or applying an extreme ~90° wrist tilt; conversely, if closure settled cleanly on a straight vertical face and still slipped, the pinch was too shallow—re-localize after the object settles and engage firmer opposing material before a short vertical `approach` lift.

For detailed shape-specific strategies (handles, rims, flat plates, cylinders), read `grasp-geometry/references/shape-based-grasping.md`. Only when this session provides both file/code tools and metric opening calibration (`gripper_opening_m`), you may also read `grasp-geometry/references/contact-calculation.md` for pad-contact and finger-clearance geometry calculations.
