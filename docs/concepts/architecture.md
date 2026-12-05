# 5-Layer Architecture

**Pi-RUA** (`./exp` and the `pi_rua` harness engine) orchestrates multi-benchmark robot-use agent evaluations built on Codex (`codex`), Claude Code (`claude_code`), and Pi Agent (`pi_agent`) runtimes. The agent selects operations from task instructions and observations; the harness schedules tools, executes them, and returns structured feedback. Environment and perception services run independently in their own isolated interpreters or containers with native simulator dependencies.

For most workflows, `./exp` is the primary user-facing orchestrator (`configs/` + `tools/exp_runner/`). Underneath, each episode runs through the typed `pi-rua` subprocess entrypoint (`pi-rua --episode-spec <path|->` or `python -m pi_rua.run --episode-spec <path|->`) or the `pi_rua` Python SDK.

---

## Design Principles

The harness is organized around four principles — **Unified**, **Efficient**, **Realistic**, and **Modular**. See [Design Principles & Realistic Evaluation](design-principles.md) for the full breakdown and camera/depth observation ablations.

---

## Strict 5-Layer Unidirectional DAG

Explicit interfaces separate domain contracts, agent/provider runtimes, embodied capabilities, concrete environment services/adapters, and CLI/SDK entry points. `src/pi_rua/` is structured as a strict **5-layer unidirectional DAG** enforced automatically by AST boundary tests in [`tests/pi_rua/core/test_layer_boundaries.py`](../../tests/pi_rua/core/test_layer_boundaries.py):

![Pi-RUA 5-Layer Architecture](../assets/architecture-5layer-light.svg#only-light)
![Pi-RUA 5-Layer Architecture](../assets/architecture-5layer-dark.svg#only-dark)

| Rank | Layer | Responsibility | Package path |
|---:|---|---|---|
| 0 | `core` | Pure domain contracts, `EpisodeRunSpec` / `HarnessSpec`, resolver, events, env/wire constants, pure-stdlib proprioception | [`pi_rua/core/`](../../src/pi_rua/core/) |
| 1 | `runtime` | Agent SDK/CLI adapters (Codex, Claude Code, Pi Agent), provider gateway & protocols, context & memory policies, execution scheduler, MCP/HTTP transport, tool framework, artifacts & telemetry | [`pi_rua/runtime/`](../../src/pi_rua/runtime/) |
| 2 | `embodied` | Shared embodied tools and physics/geometry logic: manipulation (`move`/`grasp`/`release`/`hold`), perception (`capture_scene`/`locate`/`crop_zoom`/epipolar), navigation (`observe`/`step`), skills & episode submission | [`pi_rua/embodied/`](../../src/pi_rua/embodied/) |
| 3 | `envs` | Environment adapters (`libero`, `libero_plus`, `libero_pro`, `robocasa`, `robotwin`, `calvin`, `habitat`, `robodojo`, `robolab`, `robouse`), HTTP environment/perception services, local deployment & observer hub | [`pi_rua/envs/`](../../src/pi_rua/envs/) |
| 4 | `interfaces` | Public CLI (`pi-rua`, `python -m pi_rua.run`), typed `EpisodeRunSpec` runner, `Session`, `SessionConfig`/`AgentConfig`, and session assembly | [`pi_rua/interfaces/`](../../src/pi_rua/interfaces/) |

Rules enforced by [`test_layer_boundaries.py`](../../tests/pi_rua/core/test_layer_boundaries.py):

- **No upward imports**: layer `i` may import only layers `<= i`.
- **Top-level facade purity**: `pi_rua/` keeps only thin facades (`__init__.py`, `__main__.py`, `run.py`, `py.typed`) and packaged `resources/`; only `interfaces` may import `pi_rua` or `pi_rua.run`.
- **Core purity**: `pi_rua.core` forbids heavy/framework external dependencies (`numpy`, `PIL`, `fastapi`, `openai`, `anthropic`, `claude_agent_sdk`).

[`interfaces/session.py`](../../src/pi_rua/interfaces/session.py) and [`interfaces/assembly.py`](../../src/pi_rua/interfaces/assembly.py) assemble these layers and own the run lifecycle. Reliable interaction is supported by immutable observations, receipt reconciliation, coordinated arm/gripper control, progress-based motion stopping, actionable feedback, and visual context management.

---

## Execution Flow

1. [`interfaces/episode_entry.py`](../../src/pi_rua/interfaces/episode_entry.py) (invoked via `./exp`, `pi-rua --episode-spec <path|->`, or `python -m pi_rua.run --episode-spec <path|->`) parses and validates the strict `EpisodeRunSpec` JSON and cryptographically verified frozen Harness v2 bundle. `--print-config` and `--validate-config` exit offline before opening services or creating run output.
2. [`interfaces/session.py`](../../src/pi_rua/interfaces/session.py) and [`interfaces/assembly.py`](../../src/pi_rua/interfaces/assembly.py) load the requested `IntegrationSpec` from `pi_rua.envs.adapters.<name>`, start its `IntegrationSession`, validate actual environment capabilities against the frozen bundle, register tool providers into `Toolkit`, and assemble the prompt and context policy.
3. Codex, Claude Code, or Pi Agent (`@earendil-works/pi-coding-agent` CLI via RPC) invokes tools through the `pi_rua` MCP/SDK adapter and [`runtime/execution/`](../../src/pi_rua/runtime/execution/). Each provider owns its Pydantic schemas and handlers.
4. Manipulation and scene tools read one shared `Episode` projection. Motion tools compose primitive HTTP steps; scene and perception tools operate on immutable snapshots and calibration. Discrete navigation environments (such as Habitat R2R-CE) expose dedicated navigation tools over the same `EnvironmentService` contract.
5. A run drains outstanding execution, finalizes the episode, writes `result.json` / `effective_harness.json` / `events.jsonl`, and closes resources.

Tool-call success, agent completion, and task success are separate. Under the default realistic observation policy, official task verifiers stay outside model-visible feedback: the `finish` tool submits a termination request without revealing the environment's verdict to the agent. `EpisodeOutcome` records official success, acceptance, retryability, and failure category.

---

## Module Map

Use the [change-to-owner index](development.md#choose-where-to-make-a-change) to locate an extension point, then consult [Directory Responsibilities](development.md#directory-responsibilities) for the detailed package map and import boundaries.

---

## Shared Tools and Episode Ownership

[`PreparedEpisodeSession`](../../src/pi_rua/envs/adapters/prepared_episode.py) owns service connections and creates one `Episode` shared by independently composed providers:

| Provider | Package | Public tools |
|---|---|---|
| `GripperTools` | [`embodied/manipulation/provider.py`](../../src/pi_rua/embodied/manipulation/provider.py) | `move`, `grasp`, `release`, `hold` |
| `SceneTools` | [`embodied/perception/provider.py`](../../src/pi_rua/embodied/perception/provider.py) | `view_env_state`, `capture_scene`, `locate`, optional `crop_zoom` |
| `SkillTools` | [`embodied/guidance/skills.py`](../../src/pi_rua/embodied/guidance/skills.py) | `read_skill`, optional `write_skill` (when MCP skill disclosure is enabled) |
| `EpisodeTools` | [`embodied/episode.py`](../../src/pi_rua/embodied/episode.py) | `finish` (or `submit_subtask` for sequential agent-finish chains) |
| `NavigationTools` | [`embodied/navigation/provider.py`](../../src/pi_rua/embodied/navigation/provider.py) | `observe`, `step` (for `discrete_navigation` environments such as Habitat R2R-CE) |

Arm and camera names come from the environment description. Manipulation motion uses arm poses and scalar gripper opening; `discrete_navigation` environments declare empty `arms` and compose `NavigationTools` over the same `EnvironmentService` stepping contract. Environments reuse shared tool providers with their own adapters and deployment recipes.

`envs/adapters/gripper.py` is shared composition code, not a selectable integration. Physical actions, `capture_scene`, and `finish` share the exclusive `episode` resource queue. `locate` and `crop_zoom` operate on immutable historical snapshots and can overlap motion; their output is evidence about that snapshot, not a guarantee of an object's current position.

---

## Service Boundaries

```text
Domain client → HttpTransport → typed FastAPI routes → domain service → native backend
                                Uvicorn host
```

[`envs/services/environment/`](../../src/pi_rua/envs/services/environment/) owns native state, snapshots, execution receipts, and one primitive step at a time through `/steps`. Opt-in device episodes add typed bounded `/device-steps` and an independent `/interrupts` channel; native real-time servo loops remain beside the hardware. [`embodied/manipulation/motion.py`](../../src/pi_rua/embodied/manipulation/motion.py) composes these steps into higher-level motion programs and checks stopping conditions. There are no server-side move, grasp, or multi-action prefix routes.

[`envs/services/perception/`](../../src/pi_rua/envs/services/perception/) owns a bounded `BatchWorker` (from [`runtime/transport/batching.py`](../../src/pi_rua/runtime/transport/batching.py)) and pluggable segmentation backends (such as `Sam3Backend`).

The Codex MCP HTTP adapter ([`runtime/mcp/http.py`](../../src/pi_rua/runtime/mcp/http.py)), Pi Agent RPC/MCP bridge (`@earendil-works/pi-coding-agent` routed through the OpenAI Responses `ProviderGateway`, recording wire exchanges under `pi_agent_responses/`), and Claude in-process SDK adapter ([`runtime/agents/claude_code/tools.py`](../../src/pi_rua/runtime/agents/claude_code/tools.py)) share tool-result encoding ([`runtime/mcp/results.py`](../../src/pi_rua/runtime/mcp/results.py)) and single-source backend policy compilation ([`runtime/agents/policy_compiler.py`](../../src/pi_rua/runtime/agents/policy_compiler.py)). For `pi_agent`, `agent.sdk_tools` controls the seven native builtins (`read`, `bash`, `edit`, `write`, `grep`, `find`, `ls`; default `mcp_only` disables all builtins), and `agent.pi_agent` configures `thinking_level`, `binary`, `startup_timeout_s`, `mcp_timeout_s`, and `auto_compaction`. The model gateway ([`runtime/provider/gateway.py`](../../src/pi_rua/runtime/provider/gateway.py)) reuses the HTTP transport and host while retaining its own provider adapters, retries, and exchange recording. A lost physical response is reconciled through its receipt, never automatically replayed.

---

<a id="three-concurrency-controls"></a>

## Concurrency Controls

| Setting | Controls |
|---|---|
| `model_parallel_tool_calls` | Whether the provider gateway permits multiple tool calls per model response. Defaults to `true`; explicit control requires a provider URL. Native SDK behavior is unchanged without the gateway. |
| `mcp_parallel_dispatch` | Whether Codex dispatches calls concurrently to the MCP server. Defaults to `false`. |
| `tool_return_mode` | `immediate` by default (returns completed results and hides job controls); `background` returns job handles for overlapping reasoning with execution. Both allow model batches. |
| `resource_scheduling` | `per-resource` by default; `global-serial` maps all calls onto one exclusive FIFO resource. |

MCP parallel dispatch is Codex-only; Claude maps disabled model parallelism to Messages `disable_parallel_tool_use`. Concurrent MCP dispatch does not establish model-output order at the executor boundary.

Each `ToolExecutionPolicy` selects a return mode (`immediate` or `background`) and placement (`exclusive` or `parallel`). Exclusive jobs enter a FIFO resource queue in submission order. A background reply may acknowledge enqueueing rather than completed motion. Use `wait_for_tool`, `wait_for_tools`, or `get_tool_result` to inspect completion. Cancelling queued work does not interrupt a running physical action.

Coordinated arm targets are a separate per-tool capability; see [Coordinated Arm Targets](integrations.md#coordinated-arm-targets).

---

## Prompts, Skills, Observations, and Context Policies

Environment prompt builders supply the effective instruction, measured state, calibration, and task context. Providers contribute their tool guidance. The shared assembler ([`runtime/context/prompt.py`](../../src/pi_rua/runtime/context/prompt.py)) adds runtime, parallel, optional skill-writing, and observer sections when enabled, then writes `effective_prompt.md`. Registered prompt sources preserve their assembly order.

Skills are supplied via the Harness v2 bundle or an explicit external skills root (`PI_RUA_SKILLS_DIR`, with legacy fallback `UNI_ROBOT_AGENT_SKILLS_DIR` via [`core/env.py`](../../src/pi_rua/core/env.py)). When MCP skill disclosure (`mcp_unified`) is enabled, available skills are advertised in `<available_skills>` and loaded on demand through `read_skill(path=...)`. Optional `write_skill` writes UTF-8 Markdown notes into the attempt's isolated writable overlay without mutating frozen base skills. When `skills.disclosure_mode: native_sdk` is selected with native file-read authorization, eligible frozen skills are mounted under `scratch/.agents/skills` (for `codex` and `pi_agent`) or `scratch/.claude/skills` (for `claude_code`) and verified by `strict_startup_audit`.

The default observation profile is `none`. Selecting a built-in profile (for example `robouse` or `robodojo`) requires `per-resource` scheduling and a matching integration. Profiles add snapshot and insight tools from [`envs/observation/`](../../src/pi_rua/envs/observation/); freshness and state versions describe evidence, not task completion.

Context history policies live in [`runtime/context/policies/`](../../src/pi_rua/runtime/context/policies/):

- `identity`: forwards full history unmodified (supported by Codex, Claude Code, and Pi Agent).
- `sliding_window`: trims older observation images while keeping recent context within configured budgets (Codex and Pi Agent via the Responses provider gateway).
- `memory`: maintains structured rolling memory checkpoints/summaries via [`runtime/context/memory/`](../../src/pi_rua/runtime/context/memory/) (Codex Responses backend).

History transforms require an explicit provider gateway URL.

### Structured Memory Policy & Layer 2↔1 Dependency Inversion

The `memory` context policy uses a mode-structured nested schema (`MemoryOptions` in [`core/harness_spec.py`](../../src/pi_rua/core/harness_spec.py)) separating `mode`, `trigger` (`fixed_round` or `high_water_mark`), `keyframes`, `aux`, and `card_layout`. Legacy flat memory YAML keys remain supported via automatic coercion for backward compatibility, though mixing flat and nested sections is rejected.

Minimal nested configuration for deterministic `structured_facts` handoffs:

```yaml
harness_overrides:
  execution:
    context_policy: memory
    memory:
      mode: structured_facts
      card_layout: interleaved_timeline
      trigger:
        policy: high_water_mark
        soft_input_tokens: 140000
        hard_input_tokens: 180000
        keep_recent: 8
      keyframes:
        preserve_initial_frame: true
        max_keyframes: 6
```

To preserve the strict unidirectional DAG without hardcoding robot semantics in Layer 1:

- **Memory domain inversion**: [`runtime/context/memory/contracts.py`](../../src/pi_rua/runtime/context/memory/contracts.py) defines the `MemoryDomainAdapter` protocol and domain-agnostic `GenericMemoryDomainAdapter`. Layer 2 implements [`ManipulationMemoryAdapter`](../../src/pi_rua/embodied/manipulation/memory/adapter.py) for manipulation anchor extraction, keyframe slot selection, and structured/interleaved handoff rendering. Layer 4 ([`interfaces/assembly.py`](../../src/pi_rua/interfaces/assembly.py)) selects the matching adapter for the active session and injects it into the Layer 1 memory policy.
- **Provider-agnostic perception subloops**: [`runtime/provider/subloop_client.py`](../../src/pi_rua/runtime/provider/subloop_client.py) exposes the transport-agnostic `SubloopModelClient` protocol and runtime factory (`create_runtime_subloop_client`), keeping Layer 2 isolated visual grounding subloops ([`embodied/perception/grounding_subloop.py`](../../src/pi_rua/embodied/perception/grounding_subloop.py)) decoupled from concrete HTTP transport, wire codecs, auth headers, and provider SDKs.

---

## Extending the Agent

- **Integration:** implement the [integration contract](integrations.md#integration-contract) under `pi_rua/envs/adapters/<name>/`, including lifecycle handling, scheduling, and official outcomes.
- **Agent:** implement the [`Agent` contract](../../src/pi_rua/runtime/agents/contracts.py) and register it with [`register_agent`](../../src/pi_rua/runtime/agents/registry.py). The adapter owns SDK events, cancellation, and cleanup; the session owns shared robot resources.
- **Tool:** declare Pydantic `args_model` + `ToolConfigSpec` / `ToolSpec` schemas, bind handlers through a `ToolProvider`, return structured `ToolOutput`, and declare resource policies. Final schemas are saved in `tools.json` after assembly.
- **Service backend:** implement the domain's backend contract under `pi_rua/envs/services/`; reuse its client, routes, and receipts.
- **Prompt or history policy:** register under [`runtime/context/`](../../src/pi_rua/runtime/context/) without coupling to a transport.

See [Development Boundaries](development.md) for ownership rules and validation checklists.

---

## Tool Definitions and Names

`pi_rua` tools use `ToolSpec` (or `@tool` with Pydantic `args_model`) for explicit descriptions and JSON schemas, then bind those declarations to handlers via `ToolProvider`. Fixed and environment-dependent schemas follow this same path. `ToolDef` is the bound runtime entry, not a second declaration API. Argument validation runs before the handler; missing or unknown fields are not silently repaired.

The harness MCP server namespace is `pi_rua` (`mcp__pi_rua__*`, defined in [`core/constants.py`](../../src/pi_rua/core/constants.py)). Tool providers define local names unique within the harness toolkit; the SDK's declarations determine the callable names visible in each session. `passthrough.responses` preserves those declarations, names, namespaces, and structured history. Profiles that require flat tool lists encode each declared namespace and local name into a distinct wire name, then restore the original route in responses. Distinct namespaces may contain the same local name; conflicting declarations or wire names fail before forwarding.

Kimi's native search requires `$web_search` on its wire; its training records use `web_search`. Qwen uses ordinary function tools. Other training tool names retain the adapter's declared names, including any flattened namespace. Codex configured without a provider gateway and the Claude Code SDK retain their native tool naming.

Recorded wire exchanges store deduplicated image references under `$pi_rua_image` (with downstream readers preserving dual-read compatibility for historical `$uni_robot_agent_image` artifacts).

---

## Registered Grasp-Site Boundary (Environment Protocol 4)

Each manipulation integration registers one grasp site per arm in `EnvironmentDescription.arms`. `control_frame` names it; `grasp_site_description` explains the point, axes, and opening semantics. `ArmState.control_pose`, `ArmCommand.pose`, and Direct arrival feedback all refer to this same site in world metres / `wxyz` quaternion. `move` accepts `[x, y, z, roll, pitch, yaw]` with fixed-axis XYZ radians and converts to that internal quaternion representation. Retaining XYZ requests an in-place turn. `rotation_radius_m` preserves conservative waypoint displacement budgets even when the public site is displaced from a native controller point.

Shared motion tools do not load URDF or solve IK. Robot-model loading and native conversion stay inside the integration (such as X5 URDF plus fixed-site extension for RoboDojo FK/DLS and native grasp-site/OSC conversion in RoboUse). Environment protocol 4 requires coordinated client/service upgrades. Native task grading remains in its original frame, including finite return tolerances.

---

## Local Service Deployment

[`envs/deployment/`](../../src/pi_rua/envs/deployment/) owns versioned runtime records, explicit preparation, process groups, and structured readiness. Each integration or perception service provides a lightweight `deployment.py` adapter and packaged recipe (`deployment.toml` / `recipes/*.toml`); native libraries remain in the selected service interpreter or container.

- `./exp env install <env>` (and the SDK `pi_rua.setup(SetupConfig(...))` helper) prepares isolated runtimes and assets.
- `./exp launch` / `EpisodeRunSpec.deploy` (and the SDK `pi_rua.deploy(DeploymentConfig(...))` helper) supervises a foreground environment service for an episode.
- External `env_url` endpoints grant no process ownership.

---

## Public Python Entry Points

Top-level [`pi_rua/__init__.py`](../../src/pi_rua/__init__.py) lazily exports the public SDK surface (`SessionConfig`, `AgentConfig`, `Session`, `run`, `ToolClient`, `ToolJob`, `ToolOutput`, `RunResult`, `RunRecord`, `SetupConfig`, `DeploymentConfig`, `Deployment`, `setup`, `deploy`) without importing heavy planner or native runtimes on package import.

`Session` owns assembly, subscriptions, executor draining, and finalization; [`interfaces/episode_entry.py`](../../src/pi_rua/interfaces/episode_entry.py) owns `EpisodeRunSpec` parsing, timeout/signal supervision, and exit codes. Integration option schemas live on `IntegrationSpec.config_model`; `core` and `runtime` have no concrete environment branches.

---

## Artifacts, Replay, and Monitoring

The harness core does not bundle a TUI or embedded web server. Instead:

- [`runtime/artifacts/run_reader.py`](../../src/pi_rua/runtime/artifacts/run_reader.py) provides zero-HTTP append-only `RunReader` and state projection from persisted run artifacts (`events.jsonl`, `result.json`, `effective_harness.json`, snapshots, and recorded exchanges).
- Batch live monitoring, replay UI, and trajectory inspection live in the repository tooling layer (`tools/viewer/`, launched via `./exp viewer`), while ATIF Parquet archival lives in `tools/traj_store/` (`./exp traj`).

`ToolExecution` records queue/start/finish/cancellation facts separately from SDK acknowledgements. Execution context carries transport-neutral call and batch IDs across worker threads. Codex MCP responses carry an opaque call receipt in `_meta` (`pi_rua/call_id`), which the SDK event adapter reads; Claude propagates its existing tool-use identity. `ModelRequest` records gateway request wall time, and `events.jsonl` preserves canonical source metadata and IDs.
