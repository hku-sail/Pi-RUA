# Design Principles & Realistic Evaluation

**Pi-RUA** (`./exp` and the underlying **`pi_rua`** harness engine) is built around a core operational model — **One Config, One Harness** — and four architectural principles (**Unified**, **Efficient**, **Realistic**, and **Modular**) so agents can be configured declaratively and evaluated fairly across simulators and prepared physical-robot stacks without benchmark-specific forks.

## One Config, One Harness

An experiment recipe composes benchmark, taskset, protocol, and model settings so controlled changes stay explicit and reviewable. Follow [One Config, One Harness](../guides/one-config-one-harness.md) to build a recipe.

Launch freezes the resolved harness and selected prompt/skill assets; the session records its observed capabilities after startup. See [Reproducibility](../guides/reproducibility.md#what-the-harness-fingerprint-covers) for the records and fingerprint scope.

---

## The Four Principles

### 1. Unified

Shared embodied tools give actions, observations, and feedback a common meaning across environments, including argument schemas, SI units (`metres`, fixed-axis XYZ `radians`), and structured tool results. Environment adapters translate native observations and controllers into one typed contract (`EnvironmentDescription`, `ArmState`, `ArmCommand`), so adding a benchmark or robot does not require reimplementing every tool.

Uniform run artifacts (`events.jsonl`, `effective_harness.json`, `result.json`, recorded provider exchanges, and ATIF Parquet archives) also let researchers inspect and compare trajectories across ecosystems using a single viewer and evaluation pipeline.

### 2. Efficient

The execution scheduler supports overlapping agent reasoning with tool execution while enforcing deterministic safety ordering:

- **Per-resource FIFO scheduling** (`resource_scheduling: per-resource`, default): exclusive physical actions, scene captures, and episode submission serialize cleanly on the `episode` queue in submission order, while read-only snapshot tools (`locate`, `crop_zoom`) can execute concurrently on immutable historical snapshots.
- **Background vs. immediate returns** (`tool_return_mode`): `immediate` (default) returns completed results inline; `background` returns job handles (`wait_for_tool`, `wait_for_tools`, `get_tool_result`) so reasoning can overlap long-running robot motions.
- **Model batching**: `model_parallel_tool_calls` (enabled by default) is controlled independently from MCP dispatch concurrency (`mcp_parallel_dispatch`) and resource exclusion. See [Concurrency Controls](architecture.md#concurrency-controls).

### 3. Realistic

The default evaluation protocol restricts the agent to information realistically available in physical robot deployments:

- **Available to the agent**: multi-view RGB images, robot proprioception, camera calibration (when enabled), robot geometry descriptions, and task instructions.
- **Excluded from agent feedback**: simulator-provided privileged depth (by default) and live task-verifier feedback.

Calibrated multi-view RGB observations support 3D spatial grounding (such as triangulation and epipolar guidance), while post-action images and proprioceptive feedback let the agent assess progress itself. Official simulator success verifiers still grade every episode and persist results in `result.json`, but `finish` returns only a submission acknowledgement — never the verdict.

### 4. Modular

Explicit typed interfaces decouple pure domain contracts, agent/provider runtimes, embodied capabilities, concrete environment adapters/services, and CLI/SDK entry points. `src/pi_rua/` forms a strict **5-layer unidirectional DAG** with dependencies directed from `interfaces → envs → embodied → runtime → core`, enforced by AST boundary tests. See [5-Layer Architecture](architecture.md) and [Development Boundaries](development.md).

---

## Observation & Calibration Ablations

The harness enforces sensor and calibration settings at the **environment service boundary** (never merely hiding fields in a UI), so tool schemas, prompts, and localization capabilities stay strictly consistent with the configured observation regime.

| Regime | Depth | Intrinsics (`K`) | Extrinsics (`T_world_from_optical`) | Available 3D / 2D `locate` Methods | Typical Use |
|---|:-:|:-:|---|---|---|
| **Calibrated RGB** *(default)* | Off | On | On | `triangulate`, `epipolar`, `project` (≥ 2 calibrated cameras); `segment` if SAM3 enabled | Default realistic evaluation across LIBERO, RoboTwin, RoboCasa, CALVIN, ManiSkill, RoboDojo |
| **Intrinsics-Only** *(RoboUse)* | Off | On | Off (`intrinsics_only`) | 2D `segment` only (if SAM3 enabled); no calibrated 3D localization | Ablating world-frame camera extrinsics while keeping lens geometry |
| **Uncalibrated RGB** *(RoboDojo / RoboUse)* | Off | Off | Off (`has_calibration=false`) | 2D `segment` only (if SAM3 enabled); `locate` omitted if SAM3 disabled | Pure vision-proprioception baseline without camera matrices |
| **Paired RGB-D** *(optional)* | On | On | On | `pixels` (depth-backed pixel-to-world), plus RGB methods | Depth-sensor studies and physical paired RGB-D deployments |

!!! note "RoboDojo depth default"
    Native RoboDojo captures simulator depth by default. For realistic RGB-only evaluation, explicitly set `sensors.depth: false` in your protocol/experiment YAML (or `depth=False` in `DeploymentConfig` / `--no-depth` on the native environment server).

### Configuring Ablations in `./exp` Recipes

Express sensor ablations inline under `harness_overrides.sensors` in any experiment YAML (see [Batch Experiments & Ablation](../guides/experiments.md)):

```yaml
# Default realistic setting: Calibrated RGB (no depth)
harness_overrides:
  sensors:
    depth: false
    calibration:
      intrinsics: true
      extrinsics: true
```

```yaml
# Uncalibrated RGB ablation (RoboUse / RoboDojo; requires depth: false)
harness_overrides:
  sensors:
    depth: false
    calibration:
      intrinsics: false
      extrinsics: false
  mcp_tools:
    locate:
      enabled: false   # omit locate when neither calibration nor SAM3 is enabled
```

```yaml
# Intrinsics-only ablation (RoboUse only; requires depth: false)
harness_overrides:
  sensors:
    depth: false
    calibration:
      intrinsics: true
      extrinsics: false
```

```yaml
# Optional paired RGB-D configuration
harness_overrides:
  sensors:
    depth: true
    calibration:
      intrinsics: true
      extrinsics: true
```

When launching local services programmatically via the Python SDK, the equivalent controls live on `DeploymentConfig(depth=..., camera_calibration=..., camera_extrinsics=...)`. When connecting to a pre-started external service (`env_url`), configure depth and calibration flags on that environment service at startup; the client session validates actual capabilities against the frozen Harness v2 bundle (`EffectiveCapabilities`) and refuses mismatches.

See [Environment Integrations](integrations.md#realistic-observation-settings) for per-integration capability details and [5-Layer Architecture](architecture.md) for how frozen bundles enforce these contracts end-to-end.
