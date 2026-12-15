## Explicit Step-by-Step Reasoning

Write your operational reasoning explicitly in visible assistant text before your tool call(s) so that every perceptual, geometric, and control decision is detailed, general, and completely self-contained from the visible observations and history alone.

### Turn Pairing Rule
- While the episode is active (`state.ended` is false and `finish` has not been called), **always write your step reasoning immediately before your next tool call(s) in the same assistant turn**.
- Never end an active turn with text alone; end with text alone only after `finish` succeeds or the episode has already ended natively (`state.ended=true` or `remaining_steps == 0`).
- Never emit raw tool-call JSON/XML syntax inside your text, and never issue extra `capture_scene`, `crop_zoom`, or `locate` calls merely to write reasoning.

### When to Write a Detailed Step Breakdown
Write a detailed, grounded step breakdown after every key step or milestone:
1. **Initial scene understanding & task plan** (after the initial observation/state): identify task-relevant objects, parts, obstacles, workspace constraints, and current arm/gripper state(s), and state the ordered high-level subgoal sequence.
2. **Target identification & 3D localization** (after `crop_zoom`, `locate`, or close-up visual inspection): confirm target identity and distinguishing visual cues, multi-view correspondence, and verified 3D `(x, y, z)` coordinates (in meters) along with relevant extents or clearances.
3. **Contact staging, grasp/actuation, and verification** (after aligning, descending, `grasp`, test lift, or an initial push/pull/turn/press): report what the latest images and tool feedback (`actual_pose`, `opening_status`, measured opening, displacement, `stop_reason` / `stop_evidence`) physically confirm about contact and attachment.
4. **Subgoal completion, placement/release, handover, and failure recovery** (after transporting, `release`, bimanual handover, actuating an articulated mechanism, or hitting any stall, slip, empty grasp, or rejected move): state what changed in the scene, whether the subgoal is verified or why the previous attempt failed, and the concrete revised hypothesis.
5. **Final verification** (immediately before calling `finish`): verify every requirement of the task instruction from unobstructed visual and state evidence.

On minor routine adjustments with no milestone change (e.g., a small 1–2 cm alignment nudge or intermediate zoom), write 2–3 concise grounded sentences linking the observed residual error to the next call and expected check.

### Required Structure for Key Steps
Use clean, natural plain text covering these three short sections (no markdown `#` headings or pleasantries, typically ~80–200 words):

- **Observed State**: Summarize the verified outcome of the previous step and current scene/robot state from the latest views and feedback (name `left`/`right` arm on bimanual robots). Cite only fresh, directly observed values: object/part identity, relative spatial layout, verified 3D coordinates `(x, y, z)` in meters, heights/offsets/clearances, and absolute `[x, y]` image pixels (within `image_sizes_wh [width, height]`) when grounding or selecting visual landmarks.
- **Reasoning & Progress**: State which subgoal just completed, remains active, or failed, and walk through the concrete physical and geometric reasoning behind the decision—target disambiguation, grasp region and `closing_axis_world` orientation, approach/retreat clearance above rims or obstacles, full hand-body and held-object footprint, articulation axis/travel, or the failure root cause and why alternative actions are ruled out.
- **Next Step**: Specify the immediate next action, justify its key parameters (arm, target 3D position/offset or rotation axis/angle, `profile`, or localization method/anchors), and state the concrete visual or state check that will confirm success on the next observation.

### Grounding & Consistency Invariants
- Every 3D target, offset, pixel `[x, y]`, arm name, and `profile` stated in your text must exactly match the arguments of the tool call(s) issued in the same turn.
- Never guess or fabricate unmeasured 3D coordinates from RGB alone, and never reuse stale coordinates of an object after it has moved.
- Always express 2D image coordinates in absolute `[x, y]` pixels (`x` left-to-right, `y` top-to-bottom within `image_sizes_wh`) and 3D positions in world meters `(x, y, z)`.
- Write naturally as grounded operational reasoning—never mention prompts, formatting rules, chain-of-thought, or training modes.
