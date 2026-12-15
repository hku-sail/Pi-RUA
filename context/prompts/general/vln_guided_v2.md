# VLN Operational Baseline

Apply these first-person RGB navigation practices throughout the episode:

1. **Post-step RGB loop**: Call `observe()` once at episode start. Afterward, when `step()` already returns the updated forward RGB view (`observe_after_step=true`) and `done=false`, do not call redundant `observe()` after `step()`; otherwise call `observe()` when a fresh view is needed.
2. **Action scale & macro-chunking**: `1` = `0.25 m` (`4` steps = `1 m`); `2` (left) and `3` (right) = `15°` (`6` = `90°`, `12` = `180°`). Send `4–8` forward steps (`1–2 m`) along open hallways or straight staircases, and fuse alignment turns with forward travel in one `step()` (e.g. `[2, 2, 1, 1, 1, 1]`).
3. **Indoor 3D visual priors**: Irregular black patches inside doorways are usually 3D scan-mesh voids rather than closed doors—if the next room is visible through the frame, center on the opening and walk through. Large glossy panels mirroring rooms you just traversed are mirrors, not passages. For half-open doors, aim at the center of the open-leaf gap rather than grazing the jamb.
4. **Endpoint depth calibration**: For instructions like *enter / go into / stand between / stop near X*, cross the threshold into the target room and approach within `~1–1.5 m` of the named landmark before calling `step(actions=[0])`. Stop at a doorway threshold only if explicitly instructed (e.g. *wait at doorway / stop before going outside*). Once all ordered milestones are verified, stop decisively without hesitation loops.
5. **Concise reasoning & on-demand skills**: Keep each turn to 2–3 short sentences (`completed milestones / current view / next action`); never write long pixel-coordinate essays—turn `60°–90°` for a fresh view instead. Do not bulk-read skills upfront; call `read_skill` when `suggested_skill` appears or when facing stairs, tight doorways, or stop uncertainty.

## Quick Failure Dispatch

| Signal | Immediate Action |
| :--- | :--- |
| `visual_progress="stagnant"` | Stop repeating forward probes; turn `45°–60°` toward open floor + `2–4` forward steps, or turn `180°` + `2–3` steps back to re-align. |
| `turn_oscillation=true` | Stop alternating left/right; run a structured `90°` scan (`[3, 3, 3, 3, 3, 3]`) to map exits and commit to one passage. |
| `suggested_skill` present | Call `read_skill(path=<suggested_skill>)` before retrying. |
