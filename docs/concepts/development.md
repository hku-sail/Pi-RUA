# Development Boundaries and Extension Guide

Read this alongside [Design Principles](design-principles.md), [5-Layer Architecture](architecture.md), [Environment Integrations](integrations.md), [Coding Standards](../coding_standards.md), and the [Contributing Guide](../../CONTRIBUTING.md). This guide describes where to implement behavior and how layers stay decoupled in `pi_rua`.

---

## Choose Where to Make a Change

| If you want to change… | Start here | Boundary to preserve |
|---|---|---|
| Core domain schemas or Harness v2 specs | `core/` (`episode_spec.py`, `harness_spec.py`, `canonical.py`; `spec.py` is a compatibility re-export) | Zero heavy external dependencies; keep canonical hashing deterministic |
| Run configuration, typed SDK, or session lifecycle | `interfaces/` (`episode_entry.py`, `config.py`, `session.py`, `assembly.py`) | Validate offline via `SessionConfig.resolve()` → immutable `ResolvedSessionConfig`; keep `Session.prompt` a pure cached read after startup; delegate SDK/tool/native execution to their owners |
| Planner SDK support | `runtime/agents/` | Translate SDK behavior into shared execution/events rather than scheduling or executing tools twice |
| Model vendor or subloop transport support | `runtime/provider/` (`backends/`, `gateway.py`, `subloop_client.py`) | Convert upstream request/response formats and isolate subloop transport behind `SubloopModelClient`; do not change robot behavior to suit a vendor |
| Prompt, history, or memory policies | `runtime/context/` (`prompt.py`, `policies/`, `memory/contracts.py`), `embodied/manipulation/memory/adapter.py`, and `interfaces/assembly.py` | Keep Layer 1 domain-agnostic via `MemoryDomainAdapter`; implement manipulation memory semantics in Layer 2 and inject via `interfaces/assembly.py`; never query hardware from context assembly |
| Agent-visible robot operations, grounding subloops, calibration, or working state | `embodied/` (`manipulation/`, `manipulation/working_state/`, `perception/calibration.py`, `perception/grounding_subloop.py`, `navigation/`) | Define domain operations here using typed clients/bindings and `SubloopModelClient`; never import concrete simulator SDKs or provider HTTP code |
| Concurrency or background jobs | `runtime/execution/` | Enforce declared resource policies without interpreting SDK/environment names |
| A physical or simulated environment | `envs/adapters/<environment>/` (reusing `envs/adapters/_shared/deployment_helpers.py`) | Supply native backend/data and compose existing or newly added tool families |
| Managed runtime install or staged health checks | `envs/deployment/` (`doctor.py`, `setup.py`, `manager.py`) | Keep the 6-stage `doctor.py` pipeline and runtime records pure-local (zero LLM calls) |
| Remote execution or model inference contract | The owning package in `envs/services/` | Keep typed requests, ownership, admission, and cleanup explicit |
| Observation scheduling or freshness | `envs/observation/` | Coordinate observations; capture/calibration still belong to the environment and localization semantics to perception tools |
| Events and diagnostics | `runtime/events/`, `runtime/telemetry/` | Normalize native SDK events in its adapter; keep observation of execution separate from control |
| Stored images, records, or exports | `runtime/artifacts/` and domain record producers | Preserve artifact identity and ownership; domain producers supply meaning |
| Batch scheduling, durable run state, or projection | `tools/exp_runner/exp_runner/` (`run_store/store.py`, `run_store/projector.py`, `slot_runner/async_store.py`) | Keep `AttemptStore` filesystem ledger mutations isolated behind `AsyncAttemptStoreFacade` and keep `project_dynamic_run` strictly read-only |
| Live monitoring and replay UI | `tools/viewer/viewer/` (`app.py`, `routers/`, `catalog.py`, `study_builder.py`, `trace_service.py`) | Read persisted run artifacts and shared `project_dynamic_run` snapshots; never call native hardware directly |

A new planner need not introduce new robot tools, a new model API need not introduce a new planner, and a UI redesign need not change scheduling. A feature spanning layers should change each owning interface deliberately; these boundaries do not require every contribution to touch only one directory.

---

## Design Philosophy

Follow the four [design principles](design-principles.md): **Unified** tool semantics and feedback across environments; **Efficient** overlap of reasoning and execution with explicit resource ordering; **Realistic** interaction using deployable observations without privileged simulator inputs; and **Modular** components connected by explicit interfaces. Document optional capabilities and defaults separately from default realistic evaluation settings. In particular, official task-verifier outcomes belong in evaluation records, outside model-visible tool feedback.

Components communicate through explicit contracts so each can evolve without reimplementing the others. Planner SDKs, model APIs, tool semantics, scheduling, native environments, and presentation have different owners. Put behavior with its owner; extend a shared contract when a new use case actually needs it.

Existing components, including gripper tools, are open to modification. You can improve an existing tool, add one to its family, or create a new family under `embodied/`. The environment supplies native execution and observations and selects compatible providers. It does not define the model-facing tool implementation.

Share code when its semantics match. New tool families can reuse scene tools and the prepared episode lifecycle. Keep embodiment-specific behavior in its own family rather than forcing it into the scalar-gripper interface.

---

## Directory Responsibilities

Paths below are relative to `src/pi_rua/` unless noted otherwise.

| Path | Owns | Keep out |
|---|---|---|
| `core/` (`episode_spec.py`, `harness_spec.py`, `canonical.py`; `spec.py` re-export shim) | Pure domain contracts, `EpisodeRunSpec` / `HarnessSpec` / `MemoryOptions`, canonical hashing, resolver, events, constants, proprioception | Heavy external dependencies (`numpy`, `PIL`, `fastapi`, SDKs) |
| `interfaces/cli.py`, `interfaces/config.py`, `interfaces/episode_entry.py` | Typed SDK & CLI config path (`EpisodeRunSpec` / `SessionConfig` → offline `SessionConfig.resolve()` → immutable `ResolvedSessionConfig`), validation, process supervision | Native robot control and SDK tool handlers |
| `interfaces/session.py`, `interfaces/assembly.py` | Top-level `Session` lifecycle (`Session.prompt` cached read after startup), provider/executor assembly, `MemoryDomainAdapter` selection & injection, finalization | Branches implementing individual tools or native robots |
| `runtime/agents/` | Planner SDK configuration, lifecycle, tool delivery, SDK events/records | Robot semantics and environment control |
| `runtime/provider/` (`gateway.py`, `backends/`, `subloop_client.py`) | Model gateway, upstream codecs, model request retries, transport-agnostic `SubloopModelClient` protocol & factory | Physical action retries or tool execution |
| `runtime/context/` (`prompt.py`, `policies/`, `memory/contracts.py`) | Prompt/history assembly, context policies, `MemoryDomainAdapter` protocol & domain-agnostic `GenericMemoryDomainAdapter` | Hardware queries, manipulation-specific tool/payload hardcoding, and hidden task controllers |
| `embodied/<family>/` | Existing or new tool sets: schemas, handlers, orchestration, feedback, resource policies | Concrete environment imports and native device connections |
| `embodied/manipulation/` (`memory/adapter.py`, `working_state/`) | Direct scalar-gripper motion, companion arm orchestration, `ManipulationMemoryAdapter`, and Tier-1 deterministic online working-state ledger (`working_state/`) | Dexterous joint semantics and native SDK imports |
| `embodied/perception/` (`calibration.py`, `grounding_subloop.py`, `methods/`) | Shared state viewing, snapshot capture, unified pinhole calibration validation (`calibration.py`), localization, `crop_zoom`, epipolar guidance, and isolated `ground_target` subloop (`grounding_subloop.py` via `SubloopModelClient`) | Per-robot camera endpoints, provider HTTP clients, and device calibration procedures |
| `embodied/navigation/` | Discrete navigation tools (`observe`, `step`) | Simulator-specific navigation engines |
| `embodied/guidance/`, `embodied/episode.py`, `embodied/presentation.py` | Runtime guidance, finish request, model-visible presentation | Native success evaluators or developer workflow instructions |
| `runtime/execution/` | Scheduling, resource exclusion, jobs, and execution lifecycle | Environment-name or SDK-name dispatch |
| `envs/adapters/base.py`, `envs/adapters/prepared_episode.py` | Integration contracts, one acknowledged episode projection, owned connections | A separate state cache per provider |
| `envs/adapters/gripper.py`, `envs/adapters/simulation.py`, `envs/adapters/_shared/deployment_helpers.py` | Compose shared providers/bindings for a tool family and shared deployment argument/host/port helpers | Tool schemas or hardware connections |
| `envs/adapters/<environment>/` | Registration/config, environment context, native backend, preparation, controllers, resource/model bindings | Model tool definitions or a copied service/executor |
| `envs/deployment/` (`doctor.py`, `setup.py`, `manager.py`, `launchers.py`) | Versioned local/Docker runtime records, explicit preparation, foreground process supervision, and 6-stage pure-local `doctor.py` health checks | LLM calls or agent/tool orchestration |
| `envs/services/environment/` | Typed command/state contracts, client, routes, sequencing, receipts, snapshots, interruption | High-level tool programs or an endpoint for every tool |
| `envs/services/perception/` | Independent perception service and its backends | Environment episode ownership |
| `runtime/mcp/`, `runtime/transport/` | SDK transport bridge, result encoding, connection/host mechanics | Tool semantics and duplicate dispatch |
| `envs/observation/` | Observation coordination and freshness/insight policies | A second authoritative environment state |
| `runtime/artifacts/` | Shared artifact storage, persistence, export | Robot-specific or provider-specific decisions |
| `runtime/events/` | Shared event vocabulary and publication/subscription | SDK-specific parsing and robot control |
| `runtime/telemetry/` | Traces, logs, diagnostics, and their persistence | Decisions that change task execution |
| `resources/prompts/`, root `context/prompts/`, root `context/skills/` | Packaged and external robot-facing guidance; general and environment scopes | Coding-agent instructions and deployment secrets |
| Repository `tools/exp_runner/exp_runner/` | `./exp` orchestrator, filesystem ledger (`run_store/store.py` `AttemptStore`), authoritative read-only `run_store/projector.py` (`project_dynamic_run`), non-blocking `slot_runner/async_store.py` (`AsyncAttemptStoreFacade`), Thin Overlay management | Duplicating core `pi_rua` harness/tool logic |
| Repository `tools/viewer/viewer/` | Unified Hub, Monitor, and Trace Viewer (`app.py`, `routers/*`, `catalog.py` `RunCatalogService`, `study_builder.py`, `trace_service.py`) consuming `project_dynamic_run` and `traj_store.reader` (never mutates execution state; metadata tag/note edits are disabled under `--readonly`) | Mutating run execution state or invoking simulators directly |
| Repository `tools/traj_store/traj_store/` & `scripts/` | 5-stage ATIF-v1.8 ingest pipeline, Parquet store, pluggable SFT exporters, persistent `pack-worker`, and helper launchers | Reverse imports from `src/pi_rua/` or the only implementation of reusable harness core behavior |
| Repository `docs/` and `tests/` | Maintained explanation and focused regression evidence | Claims that fixture success establishes physical success |

Planner adapters live in `runtime/agents/` (implementing [`Agent`](../../src/pi_rua/runtime/agents/contracts.py)). Dependencies flow downward through contracts and supplied bindings (enforced by [`test_layer_boundaries.py`](../../tests/pi_rua/core/test_layer_boundaries.py)). Integration assembly may import shared providers; shared providers must not import a concrete robot.

---

## How the Components Fit Together

The main control path is:

```text
interfaces (EpisodeRunSpec / config -> session assembly)
  -> runtime/agents (planner SDK adapter)
    -> runtime/execution -> embodied tool provider
      -> typed service client -> envs/services -> native backend
```

Alongside that path, `runtime/provider/` connects the planner to a model API, `runtime/context/` prepares model context, and `envs/observation/` coordinates observation work. Events connect execution to presentation and recording; the artifact store gives those consumers consistent file identities. These components cooperate through their interfaces rather than taking over one another's decisions.


---

## Add an Environment to an Existing Family

1. Read `IntegrationSpec`, `PreparedEpisodeSession`, the selected family's composition, and the environment backend contract. Use RoboUse or RoboDojo for gripper structure. An example adapter does not establish hardware validation for a new device.
2. Prepare native services and publish an accurate `EnvironmentDescription`: device names, frames/units, limits, camera availability, calibration, task identity, and supported capabilities. Static validated facts become context; unsupported operations remain unavailable.
3. Implement native execution, observation, and outcome handling in the environment adapter. Start the existing `EnvironmentService` and mount its routes. Native servo loops and high-frequency constraints stay with hardware.
4. Supply model/resource bindings where the family needs them: robot geometry, joint/control decoding, posture resources, or storage. Bindings return domain data/results, not tool providers or arbitrary tool dispatch functions.
5. Register the integration and reuse the family composition and prepared lifecycle. Register additional clients with the session's ownership mechanism (`session.own(...)`); use its artifact store. Do not clone the episode or close outer-owned stores.
6. Add focused tests, benchmark YAML under `configs/benchmarks/`, and setup/doctor documentation. When migrating an existing implementation, explain which features are retained, replaced, or removed.

Adding an environment should principally change its integration, registration, configs, tests, and documentation. If it reveals a missing shared capability, implement that capability in the owning layer explicitly rather than hiding a private toolset inside the environment. Do not require unrelated backends to implement it.

---

## Add a Tool or Capability

Choose the smallest coherent extension:

- Modify an existing tool when improving its behavior or contract. Changing `embodied/manipulation/` is a normal contribution; describe the effect on its callers and update tests and documentation.
- Add a tool to an existing family when its purpose, inputs, and dependencies fit that family. Perception tools (`embodied/perception/`) can evolve too.
- Create `embodied/<family>/` when a distinct set of operations needs its own provider and semantics. Define Pydantic `args_model` schemas, `ToolConfigSpec`, handlers, feedback, and resource policies there, then compose the provider through integration assembly. A new tool set does not need multiple production environments before it can be introduced.

Use typed environment commands for physical work. Pure geometry or library work can use CPU bindings without a physical service command. Supply native models/resources through bindings; do not move tool dispatch into those bindings. Use existing service contracts where they fit and extend them when needed.

Registration and schemas should reflect supported capabilities. Do not advertise an operation that the selected environment cannot implement, or fabricate scalar grippers, step counters, or success evaluators to force it into another contract. For an additive capability, keep unrelated configurations unchanged (preserving `harness_sha256` on baseline configs). For an intentional API change, update affected clients/backends together and document compatibility or migration instead of preserving obsolete paths indefinitely.

Native diagnostic endpoints and CLIs may remain inside the integration. They are not automatically planner tools. Expose agent capabilities through shared tool providers and keep native device diagnostics in the integration.

---

## Cameras, Preparation, and Runtime Observations

The scene flow is `capture_scene` followed by `locate(snapshot_id=...)`. Capture freezes observations from running streams; it does not commission or calibrate cameras. View/state tools expose the recorded observation/state.

The environment adapter prepares RGB, depth, distortion handling, intrinsics, extrinsics, units, and timing so shared localization can interpret each snapshot. An RGB-only view can coexist with a paired RGB-D view. Equal image dimensions or intrinsics do not prove pixel alignment, calibration, or temporal pairing. Never take an RGB pixel from one snapshot and sample a fresh, unpaired depth frame.

Preparation records stable setup and validates available calibration. Runtime checks still reject stale, mismatched, or invalid observations; changed camera profiles or calibration require re-preparation. A prompt statement does not replace these checks. Missing depth disables depth localization while calibrated multi-view triangulation remains available according to the advertised contract.

---

## Lifecycle and Physical Execution

The shared episode projection follows acknowledged service state. Commands carry identity and expected state version; receipts settle accepted or uncertain work. Model-request retries in `runtime/provider/` do not authorize physical-command retries. After a lost action acknowledgement, reconcile rather than resend the action.

Keep physical ordering/resource exclusion, snapshot identity, finalization, and ownership explicit. Interruption must use the independent interruption path, not wait behind the movement it is meant to stop. A software hold/cancel is not a hardware emergency stop. Preserve native limits and authorization semantics. Task success comes from the environment or external assessment, not tool success.

---

## Add a Planner

Implement the plugin under `runtime/agents/<name>/` and register its lazy import in [`runtime/agents/registry.py`](../../src/pi_rua/runtime/agents/registry.py). Use the shared executor, model runtime contract, events, and artifact lifecycle. Add an upstream adapter under `runtime/provider/` only when a new wire conversion is actually needed. Do not add agent-name branches to robot tools, environment adapters, or the shared session to reproduce SDK-specific behavior. See [`runtime/agents/contracts.py`](../../src/pi_rua/runtime/agents/contracts.py) for the `Agent` contract methods.

---

## Extend the Other Components

- **Model vendor:** implement its backend and registry entry in `runtime/provider/backends/` (registered in [`runtime/provider/registry.py`](../../src/pi_rua/runtime/provider/registry.py)) and test request conversion, response delivery, error handling, and recording. Provider retries concern model exchanges, not physical actions. A new planner using an existing protocol should reuse that provider path.
- **Perception model:** add a backend to [`envs/services/perception/`](../../src/pi_rua/envs/services/perception/) and declare its input/output profile. Put environment-specific conversions in the integration's binding. Keep native model loading in its service process.
- **Scheduling:** extend `runtime/execution/` against declared tool policies and test resource ownership, cancellation, and job completion. Tools declare what resources they need; the executor decides when work can run. Service/native layers still enforce their own execution and lifecycle constraints.
- **Observation & context:** distinguish obtaining observations from choosing what context the model sees. Observation providers own sampling; `envs/observation/` coordinates versions, concurrency, and persistence, not sampling frequency or native environment ownership. Apply prompt/history policies in `runtime/context/`; use acknowledged episode state and artifact references rather than maintaining a second authority.
- **Events, persistence, & UI:** emit explicit identities and lifecycle data at the source, then project them for consumers. Do not infer operation identity from timing or screen order. Keep persistent artifact ownership in the store and execution decisions in the runtime. Rendering never executes a robot command directly.

---

## Validation and Review

Add focused tests for new behavior with explicit fixtures and optional native runtime dependencies. Keep installation and package-content checks runnable without simulator packages (see [`pyproject.toml`](../../pyproject.toml) and [`scripts/build_local.py`](../../scripts/build_local.py)).

| Change | Evidence to include |
|---|---|
| Layering/import changes | Inspect dependency direction; run [`test_layer_boundaries.py`](../../tests/pi_rua/core/test_layer_boundaries.py) |
| Environment protocol/lifecycle | CPU HTTP fixtures for receipts, stale state, uncertainty, shutdown, and optional-capability absence |
| Shared tool/perception change | Focused checks of schemas, prompts, feedback, budgets, and ordering |
| Planner/provider work | Session/transport checks for dispatch, cancellation, and delivery |
| Packaging/dependencies/resources | Build/install checks via `./exp rebuild --allow-legacy-base --test` |
| Documentation only | Verify paths, links, and commands via [`test_docs_integrity.py`](../../tests/pi_rua/core/test_docs_integrity.py) |

Scale validation to the affected behavior and callers. A behavior-preserving refactor should preserve existing contracts (including `harness_sha256` on baseline configs); an intentional behavior change should test the new contract and describe its compatibility implications. See [Coding Standards](../coding_standards.md#8-definition-of-done-mandatory-verification-gate) for the mandatory verification commands.

Review for behavior placed in the wrong layer: integration-local model tools, tool-name dispatch in environment services, native robot SDKs in shared tools, planner-specific scheduling, UI-owned physical execution, or duplicated state authority. Static setup usually belongs in metadata; a new inspection tool is appropriate when inspecting it is itself an agent capability, implemented in `embodied/`.

---

## Developer Instructions vs. Robot Prompts

`AGENTS.md` is the canonical coding-agent entry. `CLAUDE.md` imports it using `@AGENTS.md` for Claude Code compatibility; keep one set of rules. Detailed docs are read for the affected task. Avoid copying the entire architecture into each entry or maintaining parallel per-agent versions.

These files are not packaged runtime skills or robot task prompts. Coding SDKs may discover repository instructions from their working directory, so verify instruction discovery when running experiments from this checkout. Do not alter SDK defaults or runtime prompts as an incidental documentation change.

---

## SDK & Wheel Validation

Use [`scripts/validation/sdk_release.py`](../../scripts/validation/sdk_release.py) to check an installed wheel outside the checkout. Integration Python options extend `IntegrationOptions` and are registered on `IntegrationSpec.config_model`; use the shared integration validator. Session callbacks are output consumers, not robot controllers. The release check installs a wheel with dependencies and checks public imports, offline configuration, and packaged resources; it does not establish HTTP execution, GPU, hardware, or provider availability.
