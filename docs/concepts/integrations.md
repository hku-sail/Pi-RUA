# Environment Integrations

**Pi-RUA** (`pi_rua`) runs shared embodied tools across simulator and prepared robot environments. Each benchmark YAML under `configs/benchmarks/*.yaml` (and each `EpisodeRunSpec` / `SessionConfig`) selects an explicit `integration` name; there is no implicit default. Python extras install harness-side dependencies, while simulators, hardware runtimes, assets, and model checkpoints live in separate service environments. Managed benchmark runtimes use `./exp env`; hardware stations use their integration-specific deployment guides.

---

## Included Integrations

| Integration | Use | Setup & Guide |
|---|---|---|
| `libero` | Native standard LIBERO suites (`hf-libero` + `robosuite 1.4.0`), Direct 6-DoF control | [LIBERO Guide](../guides/benchmarks/libero.md), [LIBERO adapter](../../src/pi_rua/envs/adapters/libero/) |
| `libero_plus` | Official LIBERO-Plus perturbation tasks, Direct control | [LIBERO Guide](../guides/benchmarks/libero.md), [LIBERO-Plus adapter](../../src/pi_rua/envs/adapters/libero_plus/) |
| `libero_pro` | Official LIBERO-PRO suites, Direct control | [LIBERO Guide](../guides/benchmarks/libero.md), [LIBERO-PRO adapter](../../src/pi_rua/envs/adapters/libero_pro/) |
| `robocasa` | Native single-process RoboCasa kitchen tasks (`PandaOmron`, `full_6dof` default or `translation_only`) | [RoboCasa & CALVIN Guide](../guides/benchmarks/robocasa-calvin.md), [RoboCasa adapter](../../src/pi_rua/envs/adapters/robocasa/) |
| `robouse` | RoboUse bridge for `mujoco`, `maniskill` (`maniskill_cpu`, `maniskill_gpu`), `genesis`, and `factory` profiles | [ManiSkill 3](../guides/benchmarks/maniskill.md), [RoboUse adapter](../../src/pi_rua/envs/adapters/robouse/) |
| `robotwin` | RoboTwin 2.0 dual-arm tasks, Direct control | [RoboTwin 2.0 Guide](../guides/benchmarks/robotwin.md), [RoboTwin adapter](../../src/pi_rua/envs/adapters/robotwin/) |
| `calvin` | CALVIN LH-MTLC sequential chain tasks, Direct control | [RoboCasa & CALVIN Guide](../guides/benchmarks/robocasa-calvin.md), [CALVIN adapter](../../src/pi_rua/envs/adapters/calvin/) |
| `habitat` | Habitat R2R-CE discrete navigation tasks | [Habitat VLN Guide](../guides/benchmarks/habitat.md), [Habitat adapter](../../src/pi_rua/envs/adapters/habitat/) |
| `robodojo` | Official RoboDojo dual-arm simulation, task requirements, and bundled gripper skills | [RoboDojo & RoboLab Guide](../guides/benchmarks/robodojo-robolab.md), [RoboDojo adapter](../../src/pi_rua/envs/adapters/robodojo/) |
| `robolab` | RoboLab DROID, Direct scalar-gripper control (external `env_url` or local owned-launch adopting an externally prepared RoboLab/IsaacLab runtime; RGB cameras) | [RoboDojo & RoboLab Guide](../guides/benchmarks/robodojo-robolab.md), [RoboLab adapter](../../src/pi_rua/envs/adapters/robolab/) |
| `i2rt` | YAM Ultra v1 dual-arm hardware, grasp TCP, calibrated RGB and operator-owned execution | [i2rt Guide](../i2rt/index.md), [Station Setup](../i2rt/station-setup.md) |

All manipulation integrations share scene, gripper, skill, and episode tools; `habitat` composes discrete `NavigationTools` (`observe`, `step`)—and optionally `SkillTools` when `skills.enabled: true`—over the same `EnvironmentService` contract, paired with `context/prompts/domains/vln_common_core.md` as its protocol `prompts.core_file`. i2rt uses a station-owned prepared service and does not enable automatic episode retries; see its [control contract](../i2rt/architecture.md). RoboLab supports both externally hosted `env_url` connections and local owned-launch via [`envs/adapters/robolab/deployment.py`](../../src/pi_rua/envs/adapters/robolab/deployment.py) + [`deployment.toml`](../../src/pi_rua/envs/adapters/robolab/deployment.toml), which adopts an externally prepared RoboLab/IsaacLab Python interpreter rather than building IsaacLab from scratch.

Enable SAM3 (`mcp_tools.locate.sam3: true` with `sam3_url`) only where the integration supports it; otherwise leave `sam3: false` (default in the realistic RGB protocols). Depth-based pixel localization (`pixels`) requires paired depth and calibration; RGB triangulation (`triangulate`) requires at least two calibrated views.

---

## Real-Robot Release Status

The **i2rt YAM** adapter and Station Console are included, with [deployment and operation guides](../i2rt/index.md). Station-specific assets and hardware acceptance remain deployment responsibilities. Public support for **ARX One** and **Franka** is **coming soon**.

---

## Managing & Inspecting Integrations

Use `./exp env` to inspect, install, and verify managed benchmark runtimes:

```bash
./exp env list
./exp env install <env_name>
./exp env doctor <env_name> --gpu 0
```

Each integration's typed options schema lives on `IntegrationSpec.config_model` (extending `IntegrationOptions`), and is validated offline by `./exp plan <experiment.yaml>` or `pi-rua --episode-spec <path|-> --validate-config`. See the [repository README](../../README.md) and [5-Layer Architecture](architecture.md) for the full configuration pipeline.

---

## Prepared Episodes and Shared Tools

Every episode runs against either:

- **A self-managed local service** configured in `configs/benchmarks/*.yaml` (resolved into `EpisodeRunSpec.deploy` / `LocalDeploySpec` or SDK `DeploymentConfig`), or
- **An already prepared external episode service** referenced by `EpisodeRunSpec.env_url` (or `SessionConfig(env_url=...)` / `PI_RUA_ENV_URL`), including its full allocated path when using a service pool.

When connecting to an existing `env_url`, the harness checks optional expected identity fields (`run_id`, `task`) and never creates or resets the simulator. The episode's `EnvironmentDescription` supplies its task instruction, arms, cameras, calibration, and action binding. `EpisodeRunSpec.instruction` (or `SessionConfig(instruction=...)`) overrides the instruction when needed.

| Tool family | Interface |
|---|---|
| Scene | `view_env_state` reads recorded RGB/state; `capture_scene` freezes RGB/state plus available calibration and paired depth; `locate` queries the immutable snapshot using advertised capabilities; optional `crop_zoom` inspects regions |
| Direct motion | `move(targets, profile="standard")`, `grasp`, `release`, `hold` |
| Navigation | `observe`, `step` (for `discrete_navigation` integrations such as `habitat`) |
| Guidance | `read_skill(path=...)` reads a skill's content and SHA256; enabling `skills.writing` adds `write_skill` within the attempt's isolated overlay |
| Completion | `finish` (or `submit_subtask` for sequential chains) submits termination; the official task outcome stays outside model-visible feedback |

Tool definitions live in [`embodied/manipulation/`](../../src/pi_rua/embodied/manipulation/), [`embodied/perception/`](../../src/pi_rua/embodied/perception/), [`embodied/navigation/`](../../src/pi_rua/embodied/navigation/), [`embodied/guidance/skills.py`](../../src/pi_rua/embodied/guidance/skills.py), and [`embodied/episode.py`](../../src/pi_rua/embodied/episode.py).

---

## RoboDojo

`integration: robodojo` adds the RoboDojo hardware/coordinate facts prompt (`resources/prompts/robodojo/system.md`) and optional task-requirements loader (`integration_options.include_extra_task_requirements`, default `true`) to the shared prepared-episode lifecycle. When enabled, it loads the `resources/prompts/robodojo/instruction_supplements.json` catalog to clarify the task instruction and required sequence. Higher-level ARX X5 operational guidance lives outside the package in `context/prompts/robots/arx_x5_robodojo.md` and is selected via `prompts.system_files`.

### Realistic Observation Settings

Following the **Realistic** principle (see [Design Principles](design-principles.md)), default evaluation excludes simulator-provided depth and live task-verifier feedback from agent/tool interaction. RGB images, proprioception, camera calibration, robot descriptions, and task instructions remain available. Static task requirements describe the task and are separate from a verifier's live assessment of progress or success. `finish` acknowledges submission without returning the official outcome; outcomes are saved for evaluation in `result.json`.

Native RoboDojo captures simulator depth by default. For the realistic RGB-only input setting:

- In `./exp` recipes, set `harness_overrides.sensors.depth: false` (the default in `direct_rgb_compact_v2.yaml`).
- In the Python SDK, set `DeploymentConfig(integration="robodojo", depth=False, ...)`.
- When connecting to a pre-started external `env_url`, launch the native RoboDojo environment server with `--no-depth`; the client connection validates capabilities against the frozen bundle and cannot disable service-side depth acquisition remotely.

With at least two calibrated RGB-only cameras, `locate` supports multi-view triangulation. Optional depth localization and physical paired RGB-D sensors remain supported when `sensors.depth: true` is selected explicitly.

### Camera-Calibration Ablation

For RoboDojo or RoboUse local deployments, disable both camera intrinsics and extrinsics by setting:

- In `./exp` recipes: `harness_overrides.sensors.depth: false` and `harness_overrides.sensors.calibration: {intrinsics: false, extrinsics: false}`.
- In the Python SDK: `DeploymentConfig(camera_calibration=False, depth=False, ...)`.

The environment declares `has_calibration=false` and omits camera matrices and depth from captures and action records; image paths, dimensions, robot proprioception, and robot geometry remain available. `locate` exposes only 2D SAM segmentation (when SAM3 is enabled), or is omitted entirely when SAM3 is unavailable. Triangulation, pixel-to-world localization, and plane fitting are not exposed. RoboLab does not support this switch. In external `env_url` mode, configure the environment service at startup instead.

### Coordinated Arm Targets

`move`, `grasp`, and `release` accept one or two distinct arm targets. RoboDojo (and dual-arm integrations such as RoboTwin) applies them together in each native control step, including in serial execution mode. Unlisted arms hold; an arm reaching tolerance holds its achieved pose while the other continues. A fault on either arm stops the call.

List order does not set execution order. Separate tool calls remain separate actions even when emitted together. This coordinates target tracking without planning collision-free paths or maintaining a rigid relative pose between hands.

`move` requires absolute world `[x, y, z, roll, pitch, yaw]` in metres and fixed-axis XYZ radians (`R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`). State and primitive poses keep `wxyz` quaternions at the same registered grasp site. Feedback includes six-value `target_pose`/`actual_pose` alongside position/quaternion fields. Retain measured XYZ for an in-place turn. Translation and rotation interpolate together; dependent stages require separate calls and completed feedback checks.

Each integration registers `control_frame`, `grasp_site_description`, and `rotation_radius_m` on its arm descriptors; shared tools interpolate poses without loading a robot model. RoboDojo merges a fixed-site URDF extension into the native X5 chain for FK/DLS and converts site targets once for native `link6` IK. RoboUse supplies backend-specific grasp-site and controller conversions. The registered site is a geometric convention, not object-attachment evidence.

Environment protocol 4 and tool schema 8 define this interface; upgrade services and clients together and verify coordinate conventions when replaying saved commands.

### Active Gripper Guidance

Shared atomic robot skills live in [`context/skills/`](../../context/skills/) for gripper control, pose targeting, contact, placement, verification, and recovery. The agent selects references based on the observed situation and available capabilities.

[RoboDojo SOURCE.md](../../src/pi_rua/envs/adapters/robodojo/SOURCE.md) records pinned upstream revisions and retained licenses. The official environment server requires `native_root` pointing to a clean pinned official checkout, including its submodules. External runtime trees are not packaged.

---

## RoboUse

`integration: robouse` composes the shared scene, gripper, skill, and episode tools for RoboUse tasks across active profiles (`mujoco`, `maniskill_cpu`, `maniskill_gpu`, `genesis`, `factory`; LIBERO and RoboCasa use the dedicated native `libero` and `robocasa` integrations). The `robouse_cartesian` binding supports public world-frame absolute poses or latest-ACK-relative deltas on admitted controllers. Other RoboUse families remain Direct-only until their native capability contracts are explicitly validated. Each native backend keeps its own dependencies, task admission, step budget, scoring, and camera configuration.

Prepare a native runtime with `./exp env install <env>` (or `pi_rua.setup(SetupConfig(integration="robouse", runtime_profile=...))`), then run benchmarks via `./exp launch <experiment.yaml>` (or `DeploymentConfig(integration="robouse", runtime_profile=..., task=...)`). See [Local Service Deployment](architecture.md#local-service-deployment), the [LIBERO Guide](../guides/benchmarks/libero.md), and the [RoboUse adapter](../../src/pi_rua/envs/adapters/robouse/).

### RoboUse RGB-Only Geometry Ablation

RoboUse supports full calibration ablation (`has_calibration=false`) with depth disabled (its default) via `harness_overrides.sensors.calibration: {intrinsics: false, extrinsics: false}` or `DeploymentConfig(camera_calibration=False, depth=False, ...)`. The environment strips both `intrinsic_K` and `T_world_from_optical` before publishing snapshots, keeping those frame fields `null` in the shared snapshot format across initial observations, explicit captures, and action feedback. Images, camera names, image dimensions, and robot proprioception remain available.

With SAM3 disabled (`mcp_tools.locate.sam3: false`), no localization method remains and `locate` is absent from the model's tool schemas. With SAM3 configured, only 2D segmentation remains; no calibrated depth or triangulation method is advertised. The native renderer may still use camera geometry internally to render images, without exposing that geometry through the observation contract. This is an observation ablation, not filesystem isolation for a shell agent.

### Intrinsics-Only RoboUse Observations

RoboUse also supports disabling world-frame extrinsics while retaining camera intrinsics:

- In `./exp` recipes: `harness_overrides.sensors.depth: false` and `harness_overrides.sensors.calibration: {intrinsics: true, extrinsics: false}`.
- In the Python SDK: `DeploymentConfig(integration="robouse", camera_extrinsics=False, depth=False, ...)`.

RGB snapshots retain `intrinsic_K` while `T_world_from_optical` is `null` and calibration status is `intrinsics_only`. Full calibration capability is `false`, so calibrated 3D localization is unavailable. Intrinsics-only camera frames are valid; extrinsics without intrinsics are rejected.

---

## RoboLab

`integration: robolab` composes the shared scene, gripper, skill, and `finish` providers for a single-DROID episode. It supports two launch modes:

- **Externally hosted service**: connect directly to a running RoboLab episode service via `env_url`.
- **Local owned-launch (adopted external runtime)**: [`envs/adapters/robolab/deployment.py`](../../src/pi_rua/envs/adapters/robolab/deployment.py) and [`deployment.toml`](../../src/pi_rua/envs/adapters/robolab/deployment.toml) adopt an externally prepared RoboLab 0.3.1 / IsaacLab Python interpreter (`--runtime-python`), verify required native imports (`robolab`, `isaaclab`, `torch`, `scipy`, `trimesh`, `fcl`, `pxr`), and launch/supervise the foreground episode server locally.

See the [RoboLab adapter](../../src/pi_rua/envs/adapters/robolab/) for runtime requirements, coordinate frames, and supported features. The integration uses RGB and calibrated multi-view triangulation, with the optional `robolab_droid_joint` actor binding and no SAM3 binding.

---

## Model Bindings and Backends

| Environment | Binding | Actor semantics |
|---|---|---|
| RoboDojo | `robodojo_pi05` | Explicit legacy Pi0.5 config, images, RNG, and clipping |
| RoboDojo X5 | `robodojo_x5_joint` | Absolute X5 joints and continuous normalized openings at 25 Hz |
| RoboLab DROID | `robolab_droid_joint` | Seven measured joints plus normalized finger angle; joint and physical-gap targets |
| RoboUse LIBERO / RoboCasa | `robouse_cartesian` | World public-control-point absolute poses or latest-ACK-relative deltas; native rotation constraints |

Except for the pinned legacy Pi0.5 path, bindings validate semantics without requiring a particular backend runtime. Compatible checkpoint changes remain deployment configuration, while a new action representation requires an explicit binding conversion or reusable capability rather than a duplicated actor loop.

---

## Integration Contract

Expose `get_integration_spec()` from an integration module. The [`IntegrationSpec` and `IntegrationSession` contracts](../../src/pi_rua/core/integration_contracts.py) keep the runtime independent of any simulator or transport:

1. **Configuration:** declare typed `config_model` (`IntegrationOptions`), validation (`validate_cli`), and available tool policies. Declare `deployment_module` only when automatic local preparation/deployment is supported.
2. **Lifecycle:** return a session from `create_session(IntegrationContext)` implementing `start`, `finalize`, and `close`.
3. **Tools:** provide `tool_providers`, `episode`, and `task_succeeded()`. Return structured `ToolOutput` values.
4. **Scheduling:** declare resource policies for physical operations and lifecycle barriers; transport order does not establish exclusion.
5. **Outcomes:** return `EpisodeOutcome` with acceptance and failure classification. Retryable infrastructure failures are never accepted evaluation results. Set `allow_automatic_retry=False` when replay is unsuitable.

Register environment prompt builders explicitly; otherwise the generic builder is used. Keep heavy simulator imports in service processes or behind startup so offline validation (`./exp plan`, `--validate-config`) works without native runtimes.

---

## Integration Layout

```text
src/pi_rua/envs/adapters/<name>/
├── __init__.py             # integration registration (get_integration_spec)
├── prompt.py               # environment-specific context
├── deployment.py           # local venv / Docker runtime adapter (optional)
├── recipes/ | deployment.toml  # pinned runtime recipe (optional)
└── environment/
    ├── adapter.py          # EnvironmentBackend implementation
    ├── native_compat.py    # pinned runtime compatibility checks
    ├── server.py           # prepare episode and mount shared routes
    └── ...                 # native geometry, controllers, and kinematics
```

Shared tools and HTTP service contracts stay in `embodied/` and `envs/services/`.

---

## Prepared Episode Composition

Reuse [`PreparedEpisodeSession`](../../src/pi_rua/envs/adapters/prepared_episode.py) (`PreparedEpisodeSession(context, configure_tools=...)`) for URL-backed episodes. Its callback creates providers against `session.episode` and registers auxiliary clients with `session.own()`. The session closes owned clients even if later setup fails, then releases its environment client. The outer session owns `IntegrationContext.artifacts`; integrations use that store without closing it or creating duplicate image copies.

Observation providers return `ObservationData.image_paths` pointing to ready files in the shared store. Publish image bytes through the store at the provider boundary, then pass `local_path(artifact_id)` to `ObservationHub`. Runtime paths are absolute; persisted observation references are relative to the session directory.

RoboUse, RoboDojo, LIBERO-Plus, LIBERO-PRO, RoboTwin, and CALVIN reuse `envs/adapters/gripper.py` (`create_session`), while Habitat supplies its own `NavigationTools` callback without adding action-name dispatch to the runtime or duplicating episode state.

See [5-Layer Architecture](architecture.md) for module ownership and [Service Boundaries](architecture.md#service-boundaries) for backend extensions.
