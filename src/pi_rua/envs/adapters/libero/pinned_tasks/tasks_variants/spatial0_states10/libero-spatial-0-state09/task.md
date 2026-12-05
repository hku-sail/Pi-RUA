---
schema_version: '1.3'
task:
  name: robouse/libero-spatial-0
  description: Pick up the black bowl between the plate and the ramekin and place
    it on the plate.
metadata:
  source_benchmark: LIBERO (Liu et al. 2023)
  source_task: pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate
  suite: libero
  libero_suite: libero_spatial
  libero_task_index: 0
  language_instruction: pick up the black bowl between the plate and the ramekin and
    place it on the plate
  category: manipulation
  difficulty: easy
  tags:
  - franka
  - mujoco
  - robosuite
  - single-arm
  - language
  initial_state_index: 9
agent:
  timeout_sec: 1200
verifier:
  timeout_sec: 120
robouse:
  id: libero-spatial-0-state09
  backend: libero
  suite: libero_spatial
  env: pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate
  task_index: 0
  seed: 0
  max_steps: 280
  camera: agentview
  cameras:
  - agentview
  - robot0_eye_in_hand
  image_size: 256
  settle_steps: 50
  skills: true
  success_mode: first
  obs_mode: state
  init_source: pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.pruned_init
    states[9]; file_sha256=cbbc73792ce546c9bec181fd328a411d3183074840b282671dee481511381d0a
  init_state:
  - 0.0
  - -0.012673795456988443
  - -0.16001443348854233
  - -0.020317469405685715
  - -2.444978243045527
  - -0.002286351379243614
  - 2.2602608641032758
  - 0.7798575779546951
  - 0.020833
  - -0.020833
  - -0.04569876403280952
  - 0.20109494424445493
  - 0.97
  - 0.7071067811865475
  - 0.0
  - 0.0
  - 0.7071067811865476
  - -0.18523919114092566
  - 0.3138549809108557
  - 0.97
  - 0.7071067811865475
  - 0.0
  - 0.0
  - 0.7071067811865476
  - 0.08410181136422508
  - 0.023751331794494984
  - 0.97
  - 0.7071067811865475
  - 0.0
  - 0.0
  - 0.7071067811865476
  - -0.1898435521464692
  - 0.20486422822521186
  - 0.97
  - 0.7071067811865475
  - 0.0
  - 0.0
  - 0.7071067811865476
  - 0.06845452245690967
  - 0.19903196687434632
  - 0.97
  - 0.7071067811865475
  - 0.0
  - 0.0
  - 0.7071067811865476
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
  - 0.0
---

# Pick up the black bowl between the plate and the ramekin and place it on the plate

A Franka Panda arm with a parallel-jaw gripper works at a table in a LIBERO scene (MuJoCo / robosuite; LIBERO suite `libero_spatial`, task `pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate`). LIBERO-Spatial: the same objects in different layouts; the instruction says which of two identical bowls to move.

**Goal (LIBERO's language instruction):** pick up the black bowl between the plate and the ramekin and place it on the plate.

The episode ends as solved the moment LIBERO's own success check (the task's goal predicates) passes; you do not need to call `robo done` after that. If you finish without the check passing, call `robo done` (or `robo give-up`).

## This robot

- The action has 7 numbers, not 4: `robo act DX DY DZ DROLL DPITCH DYAW GRIPPER`, each in [-1, 1]. It is LIBERO's delta end-effector command (robosuite's OSC_POSE controller, 20 steps per second). Holding DX/DY/DZ at 1.0 moves the hand about 1 cm per step; DROLL/DPITCH/DYAW rotate the hand (1.0 asks for 0.5 rad; usually leave them at 0). GRIPPER -1 opens, +1 closes.
- `robo move-to X Y Z [--grip G]` and `robo grip G` are available (they keep the hand's orientation).
- World frame, metres: +x points forward, away from the robot's base; +y is to the robot's left; +z is up. The table surface is at about z = 0.90.
- `robo observe` fields: `hand_pos` (end-effector position), `eef_quat` (orientation quaternion x, y, z, w) and `eef_axis_angle`, `gripper_qpos` (the two finger joints), `gripper_open` (finger gap in metres, about 0.08 when fully open), and `objects`: the position and quaternion of every object in the scene, under LIBERO's names (e.g. `akita_black_bowl_1`, `plate_1`; `..._1`, `..._2` number identical objects); `fixtures`: the position and quaternion of each piece of furniture (cabinet, stove, microwave, rack, shelf, ...); `articulated`: each movable part of a fixture (drawer slide, door hinge, stove knob), keyed by its joint name (e.g. `wooden_cabinet_1_top_level` is the cabinet's top drawer), with `qpos` (joint position), `range` (joint limits), LIBERO's thresholds for that fixture (`open_ranges` / `close_ranges`, or `turnon_ranges` / `turnoff_ranges` for a stove knob: the joint positions at which LIBERO counts the part as open / closed or on / off) and `box_min` / `box_max` (the world-frame bounding box of the moving part).
- `robo observe --image` saves the front camera (`agentview`); add `--camera robot0_eye_in_hand` for the wrist camera. Both are 256x256.
- The step budget is 280 steps (LeRobot's LIBERO evaluation budget for this suite).

## How to control the robot

You are the robot's policy. You act only through the `robo` command in your shell. There is no other way to move the robot, and you cannot read or change the simulator, the scoring, or other files to succeed; the episode server judges the final physical state itself.

```
robo info                         # action space, available skills, step budget
robo observe                      # robot and object state as numbers
robo observe --image              # also saves a camera image and prints its path (open it to look)
robo act DX DY DZ GRIP [--repeat N]   # low-level action, applied N times (N <= 50)
robo move-to X Y Z [--grip G]     # skill: move the gripper toward a point (if enabled for this task)
robo grip G [--steps N]           # skill: hold position and set the gripper (+1 close, -1 open)
robo done "short summary"         # end the episode and ask for scoring
robo give-up "reason"             # end the episode without claiming success
```

- Positions are in metres in the world frame (x, y on the table plane, z up).
- The episode has a fixed step budget (see `robo info`); every simulated step counts, including skills.
- Unless the task says otherwise, success is judged about 10 steps after you call `robo done`, with the robot holding still, so the goal must still be true when the robot stops.
- Work in small steps and re-observe after each motion. Call `robo done` exactly once when finished.
