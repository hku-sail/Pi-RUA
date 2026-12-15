---
name: bimanual-handover-and-workspace
description: Reorient safely at home height without divergence, stay inside the forward reachable workspace, partition dual-arm roles, and execute collision-free handovers (receiving handled tools by their handle/grip section, not working head) or table relays.
metadata:
  requires: [bimanual]
---

# Safe Reorientation, Bimanual Workspace Partitioning, and Handovers

## 1. Safe Reorientation & Forward-Workspace Envelope (Prevent `diverging` / `unsafe_motion`)

- **Reorient IN PLACE at the initial mid-height home pose (`z ≈ home_z`, e.g., `~0.94 m`)**: Do **NOT** lift the arm to extreme ceiling height (`>1.05 m`) before pitching down—high ceiling heights pin shoulder/elbow joints and cause top-down rotations to stall partway or diverge.
- **Use local-axis `rotate`, NEVER gimbal-lock Euler `pose`**: To switch a horizontal arm (`local X` approach) to a straight-down top-down grasp, send ONE clean in-place call at home:
  - `rotate: {axis: [0, 1, 0], angle_rad: 1.5708, frame: "local"}` (omit `position` and `pose`).
  - **NEVER** pass raw Euler `pose: [..., 0, 1.57, ...]` to pitch vertically (gimbal lock triggers `diverging` / joint winding), and **never** combine large translation and large rotation near the table or objects.
- **Stay in the forward workspace**: Never move an arm behind its starting base (`y < home_y - 0.05`) to get a camera view or clear space—moving behind the base triggers singular IK branches and `unsafe_motion` lockups. To obtain a second camera view, tilt the wrist downward in place at home (local Y `+0.7` to `+1.57 rad`) and translate forward/inward over the table.
- **2-strike escape from `diverging`/`stalled`**: If an arm hits `diverging`, `unsafe_motion`, or zero-motion `stalled` twice in a row, stop repeating guesses—either recover gently with `profile="approach"` toward home or switch to the other healthy arm.

## 2. Workspace Partitioning & Reach-Limit Discipline

- **Pick with the nearer arm**: Use the left arm for `-x` objects and the right arm for `+x` objects.
- **Stage bases inside the next arm's comfortable reach**: When staging a base object for stacking or multi-object assembly, place it inside the shared reach zone (not past the acting arm's midline limit).
- **Top-down vs moderate tilt**: Pure vertical top-down (`pitch ≈ 90°`) has shorter cross-midline reach than a moderate `30°–50°` tilt. If an arm stalls short across the midline once, immediately switch arms, shift the base into reach, or use a moderate tilt instead of pulling repeatedly against the limit.
- **Batch independent dual-arm moves**: When both arms need to pitch down or move to clear staging poses without colliding, batch both targets in a single `move` call to save physics steps.

## 3. Non-Colliding In-Air Handover & Table Relay

- **Prefer table relay when permitted**: When a task moves an object across the workspace (e.g., left-side object to a right-side pad) and does not strictly require mid-air transfer, prefer a **table relay**: arm A places the object stably near the midline and retracts clear, then arm B picks it up from the table.
- **When mid-air handover is required**:
  1. **Grip the right end so the receiver gets the handle/body (CRITICAL for handled tools!)**:
     - For handled tools (microphone, hammer, brush, utensil), **do NOT let the receiving arm clamp the delicate/bulky working head (e.g., microphone grille/capsule)**! Instead, have arm A grip near the **base/tail or upper end** of the handle so `5–8 cm` of the **main handle shaft** stays exposed for arm B to grasp cleanly.
     - Never drive arm B into the exact TCP already occupied by arm A's fingers.
  2. **Present at clear mid-workspace elevation (`z ≈ 0.90–0.96 m`)**: Move arm A to a stable, elevated presentation pose near workspace center so the transferred object stays well clear of the table and both cameras have clean visibility.
  3. **Staged opposite-side approach**: Move arm B first to a `6–8 cm` pre-contact waypoint on the opposite side of the exposed handle/segment, verify alignment in arm B's wrist view, then advance `position`-only (`profile="approach"`).
  4. **Hard release gate & carry back to receiver's own side**: After arm B calls `grasp`, **do NOT call `release` on arm A** unless arm B's measured opening is clearly above its empty-closure minimum AND arm B's wrist view confirms the object's handle/body sits cleanly between arm B's jaws. After arm A releases and retracts completely clear, **move arm B cleanly back into its own workspace side (`+x` for right arm, `-x` for left arm) at clear elevation (`z >= 0.90 m`)** so the transferred object is clearly held on the receiver's side (not left parked on the donor's side) before calling `finish`.
