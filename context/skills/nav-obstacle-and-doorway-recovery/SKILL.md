---
name: nav-obstacle-and-doorway-recovery
description: "Recover from furniture collisions, corner snags, narrow or half-open doorways, and 3D scan-mesh doorway voids. Use when visual_progress is stagnant, forward motion stops advancing, or approaching a tight doorway."
metadata:
  requires: []
---

# Obstacle & Doorway Recovery

When forward actions return `visual_progress="stagnant"` or consecutive RGB views barely change, geometry is blocking your agent radius (typically a chair leg, table corner, handrail end, or door jamb). Do not keep nudging forward along the same line.

## 3-Step Obstacle Unstick Procedure

1. **Halt repeated forward probes**: Never repeat `[1, ...]` into the same view or apply tiny `15°` micro-turns against the same obstacle.
2. **Create clearance decisively**:
   - *Side obstruction (chair, table edge, wall graze)*: Turn `45°–60°` (`3–4` turns) toward the widest visible open floor and advance `3–4` steps (`0.75–1.0 m`) to sidestep the obstacle completely.
   - *Boxed corner or tight alcove*: Turn `180°` (`12` turns), step back `2–3` steps (`0.5–0.75 m`) into open space, then turn back toward your target direction.
3. **Re-align with the passage centerline**: Once clear of the obstacle, face straight down the corridor or doorway axis before resuming batched forward motion.

## Narrow & Half-Open Doorways

- **Stage square before crossing**: Position yourself roughly `~1 m` (`4` steps) in front of the doorway rather than cutting diagonally across the jamb.
- **Center the open gap**: For half-open doors, align the middle of the *walkable gap* between the open door leaf and the frame—not the whole doorframe—with the horizontal center of the image.
- **Commit through the threshold**: Once centered, issue `3–4` straight forward steps (`[1, 1, 1, 1]`) to clear the doorway in one call. If you snag mid-threshold, back out `2` steps (`180°`, `[1, 1]`, `180°`) and re-center instead of scraping forward.

## 3D Scan-Mesh Black Voids in Doorways

- Irregular dark/black cutouts inside an indoor doorway are usually missing 3D scan mesh rather than a solid barrier.
- If the floor, walls, or furniture of the next room are visible around or behind the dark patch, treat the doorway as passable: center on the opening and walk straight through (`3–4` steps).
- Treat a dark opening as genuinely blocked only if a flat closed door panel fills the frame or a centered straight-through attempt still produces `visual_progress="stagnant"`.
