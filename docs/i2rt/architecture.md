# i2rt Architecture, Prompts & Control

The agent chooses objects, grasp orientations, paths and recovery actions from observations. The adapter supplies consistent geometry, tool schemas, execution constraints and traceable results.

## Runtime connections

```mermaid
flowchart TD
    Browser[Browser / SSH tunnel] --> Panel[Station Console / operator lease]
    Panel --> Camera[CameraRig / three RealSense cameras]
    Panel --> Bridge[Single control bridge / PEAR SDK]
    Panel --> Sandbox[Isolated agent / Codex]
    Sandbox --> Proxy[Host proxy / credentials and pause recovery]
    Proxy --> API[Model API]
    Sandbox --> Env[Prepared EnvironmentService]
    Env --> Adapter[i2rt perception and manipulation adapter]
    Adapter --> Bridge
    Adapter --> Camera
    Bridge --> Robot[YAM dual arms / linear_4310]
    Panel --> Records[Episode / telemetry / video / Trace]
```

Camera access uses the panel's internal subscription endpoint; episodes do not open duplicate RealSense pipelines. The browser owns no devices. The control bridge is the sole robot SDK owner; the deployment layer manages commands, stop, state and run scope. Agent tools access the environment, while the agent shell has no direct USB/CAN or operator-management access.

`get_integration_spec()` registers `i2rt`. `PreparedEpisodeSession` connects to an existing service, with no automatic deployment recipe or episode retry. `session.py` verifies mode, motion capability and frozen harness consistency before assembling scene, planning, gripper, skills and completion providers.

The normal service mode is `live_manipulation`. Code also supports `preview_only` and `live_commissioning`, but only the final manipulation protocol is published. Read-only tests must explicitly disable move/grasp/release/hold; the full protocol cannot attach unchanged to a read-only service.

## Model inputs and prompt layers

| Layer | Source | Responsibility |
| --- | --- | --- |
| Robot facts | [adapter prompt.py](../../src/pi_rua/envs/adapters/i2rt/prompt.py) | Frames, units, control point, feedback and image dimensions; dynamic Environment and initial Snapshot state |
| Shared principles | [manipulation_common_core.md](../../context/prompts/domains/manipulation_common_core.md) | Observation evidence, execution uncertainty and success criteria |
| Shared strategy | [manipulation_v1.md](../../context/prompts/general/manipulation_v1.md) | Selected manipulation strategy; record the version for comparisons |
| Robot rules | [i2rt_yam_ultra.md](../../context/prompts/robots/i2rt_yam_ultra.md) | TCP, wrist cameras, dual-arm coordination, grippers, preview/execution and takeover |
| Harness | [i2rt_manipulation.yaml](../../configs/protocols/i2rt_manipulation.yaml) | Prompts, skills, tools, image format and budgets |
| Task | Panel description or private task file | Task and observable completion conditions, supplied as user input |

The final protocol uses `max_turns: 80`, `episode_timeout_s: 2400` and `context_policy: identity`. Configuration and context freeze when a new run starts. Later prompt changes do not rewrite old inputs; inspect each run's bundle, model-system/model-user files and provider request details.

Skills are enabled, read-only, filtered by environment capabilities and disclosed through `mcp_unified`. Shell and image_view are Codex sandbox capabilities; `read_skill` is a model tool. Neither grants hardware-management privileges. A model label alone does not identify the actual prompt or available tools.

## Observation and coordinate conventions

The world origin is midway between the parallel arm bases, with the left base on +y. World z=0 is not necessarily the tabletop. Positions use meters and joint/angular values use radians. `plan_motion` Pose uses `position` and **wxyz** quaternions; `move` uses its own position/rotate or fixed-axis XYZ RPY schema. These representations are not interchangeable.

FK, IK, state, preview and move share the published grasp TCP. The adapter applies flange-to-TCP transforms; callers must not add that offset again. Gripper width is normalized from 0 (closed) to 1 (open), not millimeters. Contact feedback can differ from the retained drive command.

`capture_scene` freezes images, intrinsics and `T_world_from_optical`. Wrist extrinsics combine that capture's joint feedback, base/flange FK and mounting transform. `locate` pixels are **[row, col]** and must reference the matching snapshot. New wrist images after motion cannot use old wrist extrinsics.

JPEG model inputs apply across profiles without rewriting original captures. Smaller images do not eliminate accumulated-history limits. The three cameras have no established hardware exposure synchronization guarantee.

## Model tools

| Tool | Purpose and boundary |
| --- | --- |
| view_env_state / capture_scene | State queries and frozen snapshots; feedback timestamps establish freshness |
| crop_zoom / locate | Detailed point selection and multiview geometry; a surface point is not a complete grasp pose |
| plan_motion | Read-only FK, IK, validation and preview with current expected_state_version |
| move | Bounded motion planned from fresh feedback; one or two arm targets |
| grasp / release / hold | Shared semantics with i2rt constraints; gripper changes and displacement use separate calls |
| read_skill | Read this run's frozen, capability-filtered skills |
| finish | Summary only; requests stop-to-hold, without a physical-success score |

High-level previews use `plan_motion(operation="preview", move={...}, expected_state_version=...)`, followed by the same move arguments in `move`. A `commands` preview represents primitive commands, not a complete high-level move path. [planning.py](../../src/pi_rua/envs/adapters/i2rt/planning.py) expands the full schema; inspect the actual run's exported definitions.

Completion providers carry the shared completion and main-agent-only metadata tags, so the current Codex lifecycle recognizes `finish`. This does not change the i2rt summary-only schema or introduce simulator success scoring.

## Geometry, planning and arrival criteria

| Criterion | Definition and source |
| --- | --- |
| Legal joint range | Effective bounds from frozen PEAR configuration; feedback margins do not expand legal targets |
| IK acceptance residual | Position/rotation thresholds exported from PEAR geometry; candidates checked again with FK |
| IK convergence target | Contract solve_threshold_fraction, exported as 0.5 of acceptance thresholds |
| Continuity | Live IK allows 1 rad per waypoint relative to its starting joints, not a cumulative episode limit |
| Trajectory rates | Manipulation caps: 0.5 rad/s, 1.0 rad/s² and 5.0 rad/s³; also constrained by URDF, segmentation and contract |
| Sample period | Exported as max(0.02 s, 1/control rate), matching the bridge rather than the UI refresh rate |
| Native settling | Joint/velocity tolerances and settle window/timeout in controller configuration |
| Move arrival | Shared move profile or explicit requested TCP position/orientation tolerances; native settled alone is insufficient |

IK residuals describe geometric accuracy; move arrival describes execution with measured feedback. They need not be numerically identical. Actual residuals and settling windows come from the private contract, not this document.

Preview runs the shared `MotionExecutor` against ideal predicted tracking, validates waypoints through the controller and renders the same joint interpolation. Actual move replans from fresh feedback and may differ. A valid preview neither certifies clearance nor bypasses state-version checks.

An omitted arm retains its current drive intent. Dual-arm targets use one trajectory clock, while operator Home visits left then right sequentially. A combined gripper change and displacement request is rejected.

## Source and consistency boundaries

| Component | Files |
| --- | --- |
| Registration, session and tools | `__init__.py`, `session.py`, `planning.py`, `manipulation.py` |
| Calibration and FK/IK | `geometry.py`, `kinematics.py` |
| State, preview and execution | `backend.py`, `live_backend.py`, `move_preview.py`, `control.py` |
| Frozen constraints and SDK lifecycle | `control_contract.py`, `managed.py`, `scripts/deployment/i2rt_controller.py` |
| Cameras and snapshots | `cameras.py`, `live_source.py`, `remote_capture.py` |
| Operator, proxy and archive | `tools/station_console/station_console/`, `scripts/deployment/i2rt_*` |

Adapter files live in the [i2rt directory](../../src/pi_rua/envs/adapters/i2rt/). Model assets, TCP, native configuration, control contract and service/bridge hashes must agree. Do not remove pins or rewrite prompts to hide mismatches. See [Troubleshooting & Validation](troubleshooting.md).
