# ADR-0001: 5-Layer Unidirectional Package DAG & Workspace Boundaries

- **Status**: Accepted
- **Date**: 2026-11
- **Scope**: `src/pi_rua/`, `tools/{exp_runner,viewer,traj_store}/`, `context/`, `configs/`

## Context

As the project scaled from a single-simulator prototype to six heterogeneous embodied benchmarks (LIBERO / LIBERO-Plus / LIBERO-PRO, RoboCasa, ManiSkill 3, RoboTwin 2.0, CALVIN, and Habitat VLN) plus batch orchestration, live monitoring, and ATIF-v1.8 trajectory archival, two failure modes emerged:

1. **Cross-layer coupling**: Runtime scheduling, payload projection, and SDK adapters began hardcoding concrete robot tool names and simulator assumptions, making every new tool or simulator require edits across 7–9 files.
2. **Dependency conflicts & rebuild friction**: Simulator native runtimes (MuJoCo, SAPIEN/Vulkan, PyBullet, RoboSuite 1.4 vs 1.5, CuRobo) conflict with planner SDK dependencies, and editing prompts/skills or dashboard UI previously risked disturbing running evaluation batches.

## Decision

1. **Strict 5-Layer Unidirectional DAG inside `src/pi_rua/`**:
   - Layer 0 `core/` → pure domain specs, contracts, resolver, constants (zero heavy dependencies).
   - Layer 1 `runtime/` → agent SDK adapters, provider gateway, context policies, executor, MCP transport, artifacts, telemetry.
   - Layer 2 `embodied/` → shared manipulation, perception, navigation, skills, and episode submission tools.
   - Layer 3 `envs/` → concrete simulator adapters, environment/perception HTTP services, deployment, observation hub.
   - Layer 4 `interfaces/` → CLI entrypoint (`--episode-spec`), config wiring, and session assembly.
   - Enforced mechanically by AST tests in `tests/pi_rua/core/test_layer_boundaries.py`.

2. **One-Way `uv` Workspace Package Boundaries**:
   - `tools/exp_runner`, `tools/viewer`, and `tools/traj_store` depend on `pi-rua`, never the reverse.
   - `pi-rua` and `pi-rua-runtime` wheels remain pure and never bundle `tools/*`.

3. **Zero-Rebuild External Assets & Immutable Thin Overlays**:
   - Prompts (`context/prompts/`), skills (`context/skills/`), declarative YAML (`configs/`), and visualization/storage tools (`tools/viewer`, `tools/traj_store`) take effect immediately without rebuilding `src/`.
   - Code edits to `src/pi_rua/` or `tools/exp_runner/` publish an immutable Thin Overlay snapshot via `./exp rebuild`, isolating active running experiments from ongoing development.

## Consequences

- Adding a new model-visible embodied tool converges to a single self-describing `@tool` + Pydantic `args_model` declaration in `src/pi_rua/embodied/`.
- Adding a new simulator adapter requires zero changes to `core/`, `runtime/`, or shared `embodied/` tools.
- Running batches remain reproducible (pinned overlay + frozen `context/` assets + `harness_sha256`) while developers iterate freely.
