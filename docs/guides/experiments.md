# Batch Experiments, Scheduling & Ablation

An experiment recipe selects a benchmark, taskset, model and agent protocol. `./exp` resolves that recipe into a batch of episodes, freezes the selected harness assets, and records the run so it can be inspected and resumed.

For fields, defaults and merge rules, see [Experiment YAML Reference](experiment-config.md). For command flags, see [`./exp` CLI Reference](../reference/cli-exp.md).

---

## 1. One Config, One Harness: Writing an Experiment Config

Recipes live under `configs/experiments/<benchmark>/<name>.yaml` and compose four reusable axes (`benchmark`, `taskset`, `protocol`, `model`):

<!-- example-source: configs/experiments/libero/deepseek_libero_managed_demo.yaml -->
```yaml title="configs/experiments/libero/deepseek_libero_managed_demo.yaml"
name: deepseek_libero_managed_demo
description: "Single LIBERO Goal task with DeepSeek Flash and the managed EGL runtime"

benchmark: libero_managed
taskset: libero/demo_goal7
protocol: direct_rgb_compact_v2
model: deepseek_official

harness_overrides:
  execution:
    context_policy: identity

execution:
  repeats: 1
  concurrency: 1
  gpus: [0]
  base_port: 19700

tags: [demo, libero, deepseek, harness_v2]
```

Use this managed single-task recipe for a first run. To create an ablation, copy it to a new recipe, change `name`, and edit the desired settings. Top-level `execution` controls batch scheduling; `harness_overrides.execution` controls behavior within each episode. Lists in overrides replace inherited lists rather than appending to them.

### One-Line Ablations (`harness_overrides`)

Use `configs/protocols/direct_rgb_compact_v2.yaml` (pure MCP tools) or `configs/protocols/direct_rgb_compact_v2_shell.yaml` (adds controlled scratch helper scripts) as your base protocol, and express ablations inline via `harness_overrides`:

```yaml
protocol: direct_rgb_compact_v2
harness_overrides:
  agent:
    backend: auto              # auto | codex | claude_code | pi_agent
  prompts:
    # Inherits protocol core_file (manipulation_common_core.md); set to null or another file to swap
    system_files:
      - context/prompts/general/manipulation_v1.md
    hint: null
  mcp_tools:
    crop_zoom: true
    locate:
      epipolar_guidance: true
  sensors:
    image_size: 384
  execution:
    context_policy: identity   # identity | sliding_window | memory
```

When switching `agent.backend` to `pi_agent` (`@earendil-works/pi-coding-agent` CLI via RPC over the OpenAI Responses `ProviderGateway`), optional `agent.pi_agent` settings (`thinking_level`, `binary`, `startup_timeout_s`, `mcp_timeout_s`, `auto_compaction`) can be overridden inline alongside `agent.sdk_tools` (which governs Pi Agent's native tools `read`, `bash`, `edit`, `write`, `grep`, `find`, `ls`; default `mcp_only`). `pi_agent` supports `identity` and `sliding_window` context policies (`memory` is `codex`-only) and mounts `native_sdk` skills under `scratch/.agents/skills` when native `read` is authorized.

Prompt overrides support three fields under `harness_overrides.prompts`: `core_file` (domain baseline, inherited unless explicitly replaced or set to `null`), `system_files` (ordered Markdown fragments; overriding replaces the inherited list without dropping `core_file`), and `hint` (optional short inline text appended to the end of the system prompt). See [Skills & Prompts](skills-and-prompts.md) and the [Configuration Schema Reference](../reference/config-schema.md) for assembly order and provenance details.

!!! note "Explicit `context_policy` required"
    Every experiment recipe under `configs/experiments/` must explicitly declare `harness_overrides.execution.context_policy` (`identity`, `sliding_window`, or `memory`) so context-management ablations are always unambiguous.

### Early Exit on Native Episode End (`stop_on_episode_ended`)

`harness_overrides.execution.stop_on_episode_ended` is opt-in and defaults to `false`. When set to `true` on Codex, Claude Code, or Pi Agent, the agent loop exits immediately (`stop_reason="episode_ended"`) once a successful non-completion tool receipt reports native environment termination (`state.ended=true`, `remaining_steps=0`, or `feedback.stop_reason="native_end"`) before an explicit `finish` call, skipping trailing post-end confirmation turns. Explicit `finish` calls still return their receipt to the model so its final response ends the turn normally. Official task success still comes solely from the environment verifier during episode finalization.

---

## 2. Standard Run Lifecycle

### Discover & Validate (No Model Calls)

```bash
# List available recipes and current experiment ledger (updates work_dirs/EXPERIMENTS.md)
./exp recipes
./exp ls

# Inspect the resolved configuration, episode count, and package verification result
./exp plan configs/experiments/libero/deepseek_libero_managed_demo.yaml
```

For the unchanged demo, expect `units_count: 1`, `repeats: 1`, and `total_planned_episodes: 1`. Review `packages_verified` and `package_warning`; the plan may return successfully even when package verification fails. The benchmark doctor verifies simulator startup and rendering, and model preflight verifies provider access separately.

### Launch & Supervise

```bash
# Start a new run in a background tmux session (socket: robot-exp)
# To resume an interrupted run and skip already-completed units, use ./exp resume <run_id> --bg
./exp launch configs/experiments/libero/deepseek_libero_managed_demo.yaml --bg

# Tail run logs
./exp logs <run_id> -f
```

### Dynamic Concurrency (`dynamic_worklist`)

By default, `./exp launch` uses the **`dynamic_worklist`** scheduler:

- Worker slots pull pending units dynamically from a shared worklist. `execution.concurrency` is the total slot count across all GPUs, capped by the number of jobs; slots are assigned round-robin across `execution.gpus`.
- Durable run state lives in `AttemptStore` (`tools/exp_runner/exp_runner/run_store/store.py`) and the filesystem ledger: frozen `manifest.json`, `run_control.json`, and append-only per-attempt records (`episodes/<job_id>/attempt_*/` with `status.json`, immutable `outcome.json`, and `archive_commit.json`), persisted via atomic `fsync` writes under an exclusive per-run advisory file lock (`flock`).
- During live runs, `AsyncAttemptStoreFacade` (`tools/exp_runner/exp_runner/slot_runner/async_store.py`) serializes blocking ledger I/O onto a dedicated worker thread and publishes coalesced derived views (`worklist_state.json`, `live_index.json`, and `orchestrator.json`).
- `worklist_state.json` and `live_index.json` are derived views rather than the source of truth; `project_dynamic_run()` (`tools/exp_runner/exp_runner/run_store/projector.py`) provides the single strictly read-only projection shared by reporting, crash recovery, and the viewer (reading fresh consistent views or reconstructing directly from the filesystem ledger).

### Resume Interrupted Runs

If a run is stopped or encounters transient provider errors, resume from its persisted state without re-running completed units:

```bash
./exp resume <run_id> --bg
```

`./exp resume` automatically reuses the exact immutable Thin Overlay and frozen `context/` assets recorded when the run originally started.

### Cross-Benchmark Dynamic Slot Pool (`./exp pool`)

When evaluating multiple `dynamic_worklist` recipes against a shared model endpoint (for example, LIBERO + RoboCasa + CALVIN), use `./exp pool` to share one global episode-level concurrency budget across all runs instead of waiting for one benchmark's long tail to finish before starting the next:

```bash
# Dry-run validate and inspect the combined slot schedule
./exp pool configs/experiments/libero/deepseek_libero_managed_demo.yaml \
  configs/experiments/robocasa/deepseek_robocasa_atomic24_identity.yaml \
  --max-slots 48 --policy priority --plan

# Prepare independent standard work_dirs/<benchmark>/<run>/ directories and run in tmux
./exp pool recipe_a.yaml recipe_b.yaml --max-slots 48 --gpus 0 --bg

# Resume an interrupted pool directory (or mix existing dynamic_worklist run dirs + new recipes)
./exp run-pool --pool-dir work_dirs/_pools/<pool_name>_<timestamp> --resume --bg
```

- **Per-episode backfill (`--policy priority`, default)**: earlier targets saturate up to their own `execution.concurrency` cap first, and every single freed episode slot immediately backfills into the next queued recipe (including during a prior recipe's tail).
- **Balanced sharing (`--policy fair`)**: distributes active episode permits evenly across all ready recipes.
- **Standard isolated outputs**: each recipe still creates its own standard `work_dirs/<benchmark>/<run>/` directory (`RESULTS.md`, `summary.json`, `resolved_harness.json`, `./exp report`, `./exp compare`, and `./exp viewer` work unchanged), while pool coordination state lives under `work_dirs/_pools/<pool>/pool_state.json`. Target lists may also be loaded from `@path/to/queue.txt`.

---

## 3. Comparing Runs & Generating Reports

Compare models, protocols, or ablations side by side:

```bash
# Print summary report for one run
./exp report <run_id>

# Cross-run comparison (success rate, steps, latency, token & cache accounting)
./exp compare <run_a> <run_b>

# Tag notable runs in the registry (choices: official, pilot, aborted, prepared, archived)
./exp tag <run_id> --tag official --note "baseline-v2"
```

Reusable comparison specs live in `configs/comparisons/`.

---

## 4. What a Run Records

With the default output root, runs live under `work_dirs/<benchmark>/<run_id>/`. Keep the run manifest and artifacts together:

- **`resolved_harness.json` & `harness_sha256`**: Pre-launch resolved harness semantics and selected asset manifest. Runtime `effective_harness.json` records the actual capabilities, policies, and per-section prompt provenance (`provenance.prompt_sections`) after startup.
- **`frozen_assets/`**: Selected `prompts.core_file`, `prompts.system_files`, skill files, and referenced skill assets frozen at preparation time, rather than an indiscriminate copy of every file under `context/`.
- **Pinned Thin Overlay**: Exact immutable overlay snapshot of `src/pi_rua` and `tools/exp_runner`.
- **Task & Environment Metadata**: Pinned taskset SHA256 hashes, camera calibration flags, and model exchange records.

The harness hash does not independently identify the model weights, taskset, repeat count, or complete software environment. Preserve code and runtime versions, resolved experiment settings, task identifiers, and model details as well. See [Evaluation Setting](evaluation-setting.md) for reporting rules and [Reproducibility](reproducibility.md) for the evidence to preserve.
