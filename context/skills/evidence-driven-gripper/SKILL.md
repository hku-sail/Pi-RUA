---
name: evidence-driven-gripper
description: Choose and verify contact operations, placements and recoveries from current observations and the available gripper capabilities across tasks and environments.
metadata:
  requires: []
---

# Evidence-driven gripper

Choose the operation from the current instruction and observations. Push or slide
an object on its support when requested; a grasp-and-lift is not a substitute.
Pressing needs visible contact and effect, not attachment. The acquisition and
transport checks below apply when lifting is appropriate.

## Apply the current robot and runtime contract

Use only the arms, tools and feedback capabilities exposed in this session.
Two-hand guidance applies when two arms are available; single-arm tasks can use
existing support or a permitted supported relay. Tool examples assume the stated
uni-robot-agent interface, not universal robot geometry. Read the environment's robot
manual and declared calibration when needed. Follow the current scheduling and
physics-advancement contract before applying batching or waiting examples.

## Plan the available hands' roles before committing

Before acquisition or a new contact operation, assess the available hands against
the complete route. Assign the needed roles: carry, restrain, reposition the receiver,
receive a transfer, or remain clear. Do not default to the first-used arm for
every phase. Preserve any instructed hand assignment and existing support.
When one hand holds the load and the receiver needs adjustment, assess whether
the free hand can establish a usable destination without losing that hold.

Repeated single-arm route failures require reassessing hand assignments before
another attempt. Coordination can be sequential. Keep a reliable single-arm route
when existing support suffices; moving both arms adds no value without a useful second role.

Coordinated Direct calls can move both hands together, but do not guarantee
collision-free paths, synchronized arrival or a fixed relative pose. Read each
arm's feedback and keep checkpoints where the next motion depends on new evidence.
Use `pose-targeting/SKILL.md` for constructing pose targets.

## Keep a small evidence ledger

For each relevant object, retain its identity, required relation, confirmation
status and supporting observation. Track the operation actually needed; push,
press and insert operations need not follow a pickup-to-placement sequence.
Use `contact-effect/SKILL.md` when contact effects need testing or correction.
Read skills when needed, not per call. Derive quantities, order and final
relationships from the current instruction.

## Reuse coordinates only while their evidence remains valid

Use existing evidence to choose the next action. Use `view_env_state` for missing
visual evidence or hand state, and `capture_scene` when new coordinates are needed.
Snapshots remain readable historical measurements after physical actions.
Their coordinates remain useful while the objects, supports and relevant
geometry remain unchanged; a readable snapshot need not describe the current scene.
Re-localize affected features after slip, displacement or uncertain release;
known lifts and clear waypoints can use measured hand state. A mask median is
not automatically a grasp pose. Use `rgb-grounding/SKILL.md` when repeated
queries fail to resolve the next action, rather than restarting scene mapping.

## Separate alignment, contact and attachment

- Alignment means the hand reached the requested pose within its tolerance.
  Before closure, compare the actual contact-region pose with the grasp margin;
  `pose_reached` can still leave a thin object below the fingers. Use the arrival
  and slip cases in `grasp-geometry/SKILL.md` when evidence conflicts.
- `call_ok` reports a valid call, not motion or object success. Read the completed
  action's stop reason, executed steps and measured state. Hand geometry and
  opening do not establish attachment; compare object motion and its support.

## Verify before committing to transport

1. Retain a pre-lift observation and the target's source location. Check visible
   material and clearance for both fingers before closing. A mask center may lie
   in a hole or between objects; it is not automatically a graspable point.
2. After closing, inspect execution feedback and the attached operating-side
   wrist image; use `view_env_state` if another view is needed. If visibly empty,
   reopen and realign. When lifting is intended and clearance permits, use a
   small verification lift. Compare source and hand views: did the intended
   object leave its support and follow the hand? A centered wrist image alone
   is insufficient. For constrained or fragile objects, choose a compatible
   probe. Dependent transport or insertion waits for confirmed control.
3. If attachment is confirmed, continue without extra numeric proof. If evidence
   conflicts, use a distinguishing view or compatible probe; missing segmentation
   alone does not prove loss.
4. Begin loaded carry with a short segment at the same orientation and confirm
   retention. Then follow the known clear route to the next meaningful checkpoint.
   Recheck changed load/support after substantial reorientation, obstacle contact
   or transfer, and check retention before release. On loss, reopen acquisition.

For Direct verification lifts (3–6 cm) and initial loaded transport, use short
`move(profile="approach")` segments with `position` only (holds orientation in SO(3),
omitting opening to retain closing preload). Reserve `profile="precision"` strictly for
the final <=3 cm contact or tight-clearance adjustment (`precision` caps every step to
<=1 cm and <=0.10 rad—never use it for >3 cm travel or >20° rotations such as rotary
knobs). A command does not guarantee retention; if the object shifts, revise the contact
geometry and motion using `grasp-geometry/SKILL.md` rather than repeating the same weak
grasp more slowly. Use the exposed tool contract for limits and defaults.

## Batch the known route, stop at unresolved decisions

Submit already-determined independent queries or known route segments when inputs
are known, ending at the next unresolved decision. In particular, measure a
manipuland and its receiver together when both queries are known. Preserve closure,
attachment, support-transfer and release checks when later motion depends on their
effects. Once confirmed, continue without another check for each small waypoint.
Ordered execution does not certify route clearance.

Before a route crosses the shared workspace, inspect wrists, forearms and held
objects. If motion stalls, treat interference as a hypothesis, not a proven cause.
Check actual pose and visible clearance. After changing the route, verify that
change completed, then test the previously blocked segment. Shorter steps along
the same blocked line can still stall and consume physics.

## Preserve support and plan the whole route

Use `held-object-geometry/SKILL.md` when the load's actual extent determines
clearance, and `placement-and-engagement/SKILL.md` for container/support geometry.

- Choose grasps compatible with the assigned roles and full route; plan any
  necessary relay before pickup. A failed pose does not prove all poses fail.
- Reuse an already stable, reachable base instead of moving it for a uniform
  setup routine. Move it when the layout blocks later placements or withdrawal.
  Preserve useful racks and containers; follow any instructed hand-support role
  rather than assuming every container should be left on the table.
- Plan clearance for the held object, both fingers and the forearms. A wrist or
  finger center above a rim does not prove the bottom of the load clears it.
- Before placing, plan the empty-hand AND forearm withdrawal corridor. Release
  into stable support, withdraw clear and inspect the actual object and neighbors.
  If withdrawal disturbs the arrangement, reopen affected ledger entries.

## Match recovery to the observed failure

| Feedback or observation | Next decision |
|---|---|
| `max_steps` with decreasing pose error | Check `stop_evidence` (`total_translation_m`, `total_rotation_rad`, `position_reached`, `orientation_reached`): if throttled by `profile="precision"`, switch to `standard`/`approach`; otherwise continue toward the same absolute target if the route remains clear. |
| IK failure, `joint_jump_rejected` or `unsafe_motion` | Read executed steps and current state; use `motion-recovery/SKILL.md` to choose a changed, checkable recovery. |
| `stalled` or `diverging` | Read `stop_evidence` (`remaining_delta_xyz`, `total_translation_m`, `total_rotation_rad`, `position_reached`/`orientation_reached`) to pinpoint the blocked axis vs near-target arrival. Check visible obstructions and withdraw from contact before changing approach; do not merely raise the budget or push deeper. |
| Hand closes but object stays at source | Check actual arrival error first. If alignment was sufficient, inspect material and two-finger clearance, then change grasp region or closing direction. |
| Object lifts but slips in transport | Re-localize, then revise the grip/support relationship and route. Slower repetition of the same weak grasp is not necessarily an improvement. |
| Object tips or neighbors move after placement | Reopen affected items and restore stable support before continuing nearby work. |

Use `motion-recovery/SKILL.md` for partial execution, difficult reorientation and
changed recovery routes. A previously reached pose does not certify the route back
or clearance with a load. Separate substantial reorientation from carrying a fragile
load, checking clearance and attachment. Tighter pose tracking does not prove
object placement.

## Spend recovery effort on a changed hypothesis

After unsuccessful attempts, distinguish the observed effect from a hypothesized
cause. Change the relevant material region, closing axis, approach, support,
route or arm based on that evidence. Avoid repeating an unchanged contact
relationship without new evidence. If order is unconstrained, keep a difficult
object pending and work on another reachable one. For a prescribed sequence,
resolve the current item rather than skipping it. Use `remaining_steps` and costs
observed in this episode to retain room for the remaining acquisition, transport,
placement checks and safe withdrawal. Do not spend the remaining budget refining
an already verified pickup.

## Inspect the physical result

Check the instructed object relationships using current observations and
still-valid process evidence. Occlusion alone does not invalidate a confirmed
relation; an unverified relation remains unresolved. Recheck affected relations
and their dependencies after a disturbance. Use available action images or
`view_env_state` for missing visual evidence, and calibrated geometry only when a
correction needs new coordinates. Withdraw empty hands through clear space without
disturbing the result. For an instructed lift distance, compare the same object's
position before and after pickup using visible geometry; hand displacement alone is
insufficient, especially after slip or reorientation. Track the object rather than
a rising corner caused only by rotation. Keep the measurement unresolved if occluded.
Report visible progress and uncertainty faithfully during recovery; follow the
system prompt's completion and stopping conditions.

For robot frames, hand dimensions, jaw commands and camera calibration, use the
current environment's published robot manual and capability description. Read
available calibration for asset-specific numbers rather than guessing from a
normalized drive value; metric openings require an exposed calibrated interface.
