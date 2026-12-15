---
name: nav-stop-check
description: "Verify route completion and endpoint proximity before issuing step(actions=[0]) to prevent premature near-miss stops and hesitation loops. Use right before deciding to stop."
metadata:
  requires: []
---

# Pre-Stop Verification Check

`step(actions=[0])` ends the episode permanently. Run this quick 3-point check before stopping to avoid both `3–5 m` near-miss stops and unnecessary pacing.

## 1. Ordered Milestone Audit

- Walk through every clause of the instruction in sequence (floor changes, corridor turns, rooms passed, final room).
- Confirm you did not skip an earlier turn or floor change just because a nearby room contains a similar piece of furniture.

## 2. Room Entry & Proximity Calibration

Match your stopping depth to the instruction's wording:

- **Enter / go into / walk into `<room>`**: Confirm you have actually crossed the doorway threshold so the target room's floor and interior surround you—do not stop outside in the hallway merely looking through the doorway.
- **Stop near / next to / in front of / stand between `<landmark(s)>`**: The target landmark(s) should occupy the **near foreground** (`~1–1.5 m`, about `4–6` steps or closer), not sit across the room. If you are still across the room (`2–4 m` away), advance `4–8` steps closer first and re-check.
- **Wait at the doorway / stop at the threshold / stop before going outside**: Stop at the boundary *only* when the instruction explicitly specifies waiting at the entrance or stopping before entering.

## 3. Commit Decisively

- If Checks 1 and 2 are satisfied, call `step(actions=[0])` immediately. Do not make extra micro-adjustments or pace around an already reached landmark.
- If Check 2 shows you are still short of the target, issue one clean approach batch toward the landmark and re-verify on the returned RGB view before stopping.
