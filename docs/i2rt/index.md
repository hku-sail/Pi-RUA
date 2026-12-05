# i2rt Real-Robot Integration

`integration: i2rt` connects YAM Ultra v1 dual arms, linear_4310 grippers and three RealSense cameras to Pi-RUA prepared episodes, shared perception/manipulation tools and Trace. The Station Console runs on the robot server; a local browser connects through SSH port forwarding.

The repository supplies software and the final protocol. Each station privately manages its SDK environments, URDFs, device serials, controller configuration, camera calibration and TCP files. There is no automatic `./exp env install i2rt` recipe, and real-robot tasks do not use the simulator batch retry scheduler.

## Reading guide

| Goal | Documentation |
| --- | --- |
| Understand model, tool, camera and controller connections | [Architecture, Prompts & Control](architecture.md) |
| Prepare the server, private assets and launchers | [Station Setup](station-setup.md) |
| Connect, Home, run/pause tasks, replay and export | [Panel Operations](operations.md) |
| Diagnose model, localization, IK, execution and video failures | [Troubleshooting & Validation](troubleshooting.md) |

Read architecture, setup and operations in that order for a new installation. For an existing station, first verify its configuration and current device state.

## Capabilities

| Area | Behavior |
| --- | --- |
| Observation | `head`, `left_wrist`, `right_wrist`; panel profile 848x480@30; rectified RGB, snapshot intrinsics/extrinsics and joint feedback |
| Localization | `crop_zoom`; `locate` epipolar, triangulate and project; final protocol excludes depth localization and SAM3 |
| Planning | `plan_motion` FK, IK, validate and preview; high-level move previews reuse the execution waypoint planner |
| Execution | Grasp-TCP control; single-arm or dual-arm motion on one trajectory clock; gripper changes separated from translation |
| Operator | Control lease, enable/disable, software stop, single/dual-arm Home, camera connect/disconnect |
| Models | Codex backend; deployment profiles for DeepSeek and GPT models; JPEG input across profiles |
| Records | Model messages, tool results, raw requests, measured-FK trajectories, gripper curves, three videos, exports and shared Trace |
| Outcome | Model summary and execution evidence; no automatic physical-success score or automatic Home at task end |

There is no collision certification or established hardware exposure synchronization. Published capabilities, current feedback and the frozen control contract define what the station can execute; another machine's configuration or an old run does not establish current state.

## Configuration and source

- Final protocol: [i2rt_manipulation.yaml](../../configs/protocols/i2rt_manipulation.yaml), enabling skills, shell, image_view, crop_zoom, plan_motion and manipulation tools.
- Robot facts: [prompt.py](../../src/pi_rua/envs/adapters/i2rt/prompt.py); operating rules: [i2rt_yam_ultra.md](../../context/prompts/robots/i2rt_yam_ultra.md).
- Adapter: [src/pi_rua/envs/adapters/i2rt](../../src/pi_rua/envs/adapters/i2rt/).
- Panel: [tools/station_console](../../tools/station_console/); launchers and isolation: [scripts/deployment](../../scripts/deployment/).

Shared principles and skills follow [Skills & Prompts](../guides/skills-and-prompts.md). See [Model Providers](../guides/models.md) for general model configuration and [Dashboard & Trace Viewer](../guides/viewer-and-trajectories.md) for analysis. The station selector uses a deployment allowlist; it does not discover every model YAML automatically.
