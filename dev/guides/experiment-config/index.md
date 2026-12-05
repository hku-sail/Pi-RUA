# Experiment YAML Reference

Use an experiment recipe to choose what to evaluate and how many episodes to schedule. Use `harness_overrides` inside that recipe to change how the agent behaves within each episode.

!!! tip "Choosing the right configuration guide"
    - **Want a step-by-step walkthrough?** Start with [One Config, One Harness](one-config-one-harness.md).
    - **Authoring prompts or skills?** See [Skills & Prompts](skills-and-prompts.md).
    - **Need exact Pydantic schemas?** See the generated [Config & Harness Schema](../reference/config-schema.md).

## Start with a Runnable Recipe

The following is the same managed LIBERO recipe used by the [Quickstart](../getting-started/quickstart.md):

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

Copy it to a new file under `configs/experiments/libero/`, give it a distinct `name`, and change one setting at a time. Run `./exp plan <recipe.yaml>` before launching. Planning does not call a model or start a simulator, but it does inspect local files and any configured trusted credential file.

## Recipe Fields

| Field | Required / default | Meaning |
| --- | --- | --- |
| `name` | Required | Experiment name used in the output directory and reports. Use a short descriptive name (always required explicitly on child recipes using `extends:`). |
| `extends` | Optional path | Single-level parent experiment YAML inside `configs/`; see [Experiment Recipe Inheritance (`extends:`)](#experiment-recipe-inheritance-extends). |
| `benchmark` | Required (or inherited) | File stem under `configs/benchmarks/`, without `.yaml`. For example, `libero_managed` selects the managed runtime. |
| `taskset` | Required (or inherited) | Relative file stem under `configs/tasksets/`, such as `libero/demo_goal7`. Its `benchmark` must match the selected benchmark file's internal `name`. |
| `protocol` | Required (or inherited) | File stem under `configs/protocols/`. The protocol must declare `schema_version: 2`. |
| `model` | Required (or inherited) | File stem under `configs/models/`; selects the endpoint, model ID, credentials and provider adapter. |
| `harness_overrides` | Optional mapping | Overrides the selected protocol; see the merge rules below. Declare `execution.context_policy` explicitly in repository recipes. |
| `execution` | Optional mapping | Batch scheduling controls, documented below. |
| `tags` / `tags_append` | Optional list | Run labels. `tags` replaces inherited tags; `tags_append` appends unique tags onto the parent's tag list (mutually exclusive). |
| `output_dir` | Optional | Exact run directory, optionally containing template fields. |
| `output_root` | Runtime `work_dirs`, then `work_dirs` | Parent directory for generated `<benchmark>/<name>_<timestamp>` run directories. |
| `trajectory_store` | Runtime settings, then built-in defaults | Optional archive configuration; see [Trajectory Store](trajectory-store.md). |

The four selectors load separate files; an arbitrary top-level field does not automatically override a field in one of those files. Keep machine paths in `configs/runtime.local.yaml` and agent behavior in `harness_overrides`.

## The Two `execution` Blocks

```yaml
# Batch scheduling: one worker slot for each of up to two concurrent episodes.
execution:
  repeats: 2
  concurrency: 2
  gpus: [0]

# Within each episode: context selection and runtime limits.
harness_overrides:
  execution:
    context_policy: identity
    max_turns: 50
    episode_timeout_s: 600
```

These mappings have different schemas. Put GPU allocation and repeats at the top level; put turn limits, context policy, and tool execution policy under `harness_overrides.execution`.

### Batch Scheduling Defaults

Defaults below apply when a field is absent. A runtime fallback applies only to the fields that explicitly name one.

| `execution` field | Default | Behavior |
| --- | --- | --- |
| `scheduler` | Runtime `default_scheduler`, then `dynamic_worklist` | `dynamic_worklist` dynamically assigns jobs to slots; `legacy_static` is the compatibility scheduler. |
| `repeats` | `1` | Positive integer. Total jobs = expanded taskset units × repeats. Repeats do not independently define new seeds; seeds and initial states come from the taskset. |
| `concurrency` | `1` | Total simultaneous worker slots across all GPUs, **not slots per GPU**. Dynamic scheduling caps it at total jobs; legacy scheduling caps it at the number of expanded units. |
| `gpus` | Runtime `default_gpus`, then `[0]` | Non-empty list of nonnegative GPU indices. Slots are assigned round-robin across this list. |
| `base_port` | Runtime `default_base_port`, then `19500` | Starting port; integer from `1024` to `65500`. Dynamic scheduling scans a port pool; consult the plan's `port_range`. |
| `schedule_order` | `repeat_longest_first` | Dynamic worklist order: `repeat_longest_first`, `longest_first`, or `fifo`. |
| `max_retries_per_job` | `2` | Nonnegative retry budget for invalid attempts; at most `1 + max_retries_per_job` attempts per job. Failure classification may block a run before this limit. |
| `retry_backoff_s` | `[10.0, 30.0]` | Non-empty list of finite, nonnegative retry delays in seconds. |
| `stop_on_invalid` | `false` | Block further dispatch when an invalid attempt is recorded. An ordinary task failure is not automatically an invalid attempt. |
| `max_consecutive_invalid` | `6` | Positive integer. Block dispatch after this many consecutive invalid outcomes. |
| `max_slot_failures` | `3` | Positive integer. Isolate a slot after this many consecutive slot-scoped failures. |

Retry controls describe the dynamic worklist scheduler. More repeats and retries can increase model usage. Neither concurrency nor episode count sets a monetary budget.

### Per-Episode Controls

| `harness_overrides.execution` field | Schema default | Meaning |
| --- | --- | --- |
| `context_policy` | `identity` | `identity`, `sliding_window`, or `memory`. Declare it explicitly for reproducible comparisons. `memory` also requires a compatible `memory` configuration. |
| `max_turns` | `0` | Agent turn cap; `0` disables the cap. This is distinct from simulator `max_steps` in the taskset. |
| `episode_timeout_s` | `10800` | Episode wall-clock limit in seconds; `0` disables the timeout. |
| `stop_on_episode_ended` | `false` | Opt-in early exit: stop the agent loop immediately (`stop_reason="episode_ended"`) when a non-completion tool receipt succeeds and reports native episode termination (`state.ended=true`, `remaining_steps=0`, or `feedback.stop_reason='native_end'`) before an explicit `finish` call, skipping trailing post-end confirmation turns. Explicit `finish` calls still return their receipt to the model so its final response ends the turn. See [early-exit operational notes](experiments.md#early-exit-on-native-episode-end-stop_on_episode_ended) and inspect episode outcomes in [Dashboard & Trace Viewer](viewer-and-trajectories.md). |

The selected protocol may replace these schema defaults. Consult the plan's `harness.execution` before launch. Turn and time limits bound execution, but do not promise a fixed token or dollar cost. Model-specific output budgets belong to the [model profile](models.md); backend-specific options are in the [schema reference](../reference/config-schema.md).

## Harness Merge and Inheritance Rules

The effective harness applies schema defaults, the selected protocol, and then `harness_overrides`. The shared resolver also supports explicit overrides from lower-level callers after these layers; this does not mean that `./exp launch` exposes a flag for every harness field.

- **Mappings merge recursively.** Overriding `mcp_tools.move.max_steps_per_call` preserves other move settings.
- **Lists replace the entire list.** Setting `skills.select: [rgb-grounding]` selects that one skill; it does not append to the protocol's skills. The same rule applies to `prompts.system_files` and camera lists.
- **An omitted field preserves its inherited value.** An explicit `null` replaces the prior value and is accepted only if that field allows null. It is not a reset-to-default operator.
- **Tool boolean shorthand is normalized.** For tools with option models, `locate: false` means `locate.enabled: false`; inherited option fields remain available if the tool is enabled again.
- **`auto` and `inherit` are resolved after merging.** For example, `agent.backend: auto` uses model configuration, and `sensors.cameras: inherit` uses benchmark cameras. Benchmark and model mappings are not blindly merged into the protocol.
- **The harness schema rejects unknown fields.** Do not assume every outer recipe field has the same strict validation; check spelling against this reference and inspect the plan.

Example: adding the following to a recipe preserves the protocol's remaining tool options and explicitly replaces its skill selection:

```yaml
harness_overrides:
  mcp_tools:
    move:
      max_steps_per_call: 16
    crop_zoom: true
  skills:
    select: [rgb-grounding]
  execution:
    context_policy: identity
```

### Experiment Recipe Inheritance (`extends:`)

To create an ablation without duplicating a full experiment YAML, a child recipe can declare single-level inheritance via `extends:` (`tools/exp_runner/exp_runner/config/inheritance.py`):

- **Single parent inside `configs/` (no cycles or chains):** `extends:` must resolve to an existing YAML file confined strictly under `configs/`. Relative paths are searched in order from the child YAML's directory, then `configs/experiments/`, then `configs/`. Path traversal outside `configs/`, self-references, and multi-level inheritance (where the parent also declares `extends:`) are rejected.
- **Explicit child `name` required:** Every recipe that uses `extends:` must declare its own non-empty `name`; parent names are never inherited.
- **Recursive dictionary merge for batch/output sections:** `execution`, `dashboard`, `trajectory_store`, and `output` merge recursively from parent to child (nested mappings merge; lists replace). Other top-level selectors and scalars (`benchmark`, `taskset`, `protocol`, `model`, `description`) inherit from the parent unless overridden by the child.
- **Schema-aware merge of `harness_overrides`:** Parent and child `harness_overrides` merge through the harness resolver (`merge_harness_dicts` with the registered tool config registry), preserving tool boolean shorthand normalization and nested mapping merges.
- **`tags` vs. `tags_append`:** `tags` replaces the inherited list completely, whereas `tags_append` appends unique tags onto the parent's tag list in order. `tags` and `tags_append` are mutually exclusive in the same recipe YAML; omitting both inherits the parent's `tags`.

Example child recipe overriding only repeats, early-exit behavior, and extra tags on top of `configs/experiments/libero/deepseek_libero_managed_demo.yaml`:

```yaml title="configs/experiments/libero/deepseek_libero_early_exit_ablation.yaml"
extends: libero/deepseek_libero_managed_demo.yaml
name: deepseek_libero_early_exit_ablation
description: "Ablation enabling stop_on_episode_ended on the managed LIBERO demo"

harness_overrides:
  execution:
    stop_on_episode_ended: true

execution:
  repeats: 2

tags_append: [early_exit, ablation]
```

Run `./exp plan <child_recipe.yaml>` to inspect the merged configuration and parent provenance: the plan JSON includes `extends_parent` (`path` and `sha256`). During `./exp prepare` and `./exp launch`, the runner also snapshots `configs/experiment_parent.yaml`, emits a standalone flattened `resolved_config.yaml` (without `extends:` or `tags_append:`), and records provenance in `override_manifest.json`.

### Post-Merge CLI Overrides (`plan`, `prepare`, `launch`)

`./exp plan`, `./exp prepare`, and `./exp launch` share post-merge override flags (`tools/exp_runner/exp_runner/cli/run_cmds.py`) that apply **after** `extends:` merging without editing the YAML on disk:

- **Scheduling, selector, and metadata overrides:** `--gpus`, `--workers` / `--concurrency`, `--base-port`, `--repeats`, `--model`, `--taskset`, `--name`, and repeatable `--tag` (appends unique tags).
- **`--tasks-override <ids|@file>`:** Restricts expanded taskset units to an explicit allowlist of comma-separated `unit_key` or raw task `id` values, or `@path/to/tasks.txt` (newline- and/or comma-separated IDs; `#` comments are ignored). Unknown identifiers or an empty selection fail validation.
- **`--filter-remaining-from <run_id|path>` (with optional `--filter-states <STATE,...>`):** Inspects a prior run on the same benchmark (via `project_dynamic_run()` for `dynamic_worklist` runs or `BatchReader` for legacy runs) and retains every `unit_key` that has **any** prior job whose state matches the selected states. By default it excludes `COMPLETED_VALID` jobs and matches `PENDING`, `RUNNING`, `RETRY_WAIT`, `EXHAUSTED_INVALID`, `BLOCKED`, `INTERRUPTED`, and `NEEDS_REVIEW`. Pass `--filter-states` (for example, `--filter-states INTERRUPTED,BLOCKED`) to target specific `JobState` values; `--filter-states` requires `--filter-remaining-from`. Filtering operates at the unit level, and each retained unit is then scheduled with the new recipe's full `execution.repeats` count—for example, with `repeats: 2`, a unit that had one `COMPLETED_VALID` repeat and one `INTERRUPTED` repeat in the prior run will rerun both repeats in the new run. To continue an existing `dynamic_worklist` run in place without rerunning completed repeats, use `./exp resume <run_id>`.

`--tasks-override` and `--filter-remaining-from` are mutually exclusive. Use `--filter-remaining-from` when launching a **new** run for unfinished units (for example, with an updated model, protocol, or host); to continue an existing `dynamic_worklist` run in place with its original frozen harness and Thin Overlay, use `./exp resume <run_id>` (which accepts its own `--gpus`, `--workers`/`--concurrency`, and `--base-port` topology overrides). `./exp plan` reports applied flags under `cli_overrides` (and `filter_remaining_audit` when filtering from a prior run), and preparation freezes them into `override_manifest.json` and `resolved_config.yaml` (`task_filter`).

<a id="machine-settings-credentials-and-output-paths"></a>

## Machine Defaults

`configs/runtime.local.yaml` is optional when the tracked `configs/runtime.example.yaml` template is present: both `./exp` and the resolver (`resolve_runtime_config_path()`) use `configs/runtime.local.yaml` when present and fall back to `configs/runtime.example.yaml` otherwise. Copy the template to `configs/runtime.local.yaml` when you need host-specific overrides (see [Installation](../getting-started/installation.md)); it owns interpreter paths, overlay/cache/scratch directories, host defaults, and optional archive settings, and is not a general override layer for the harness.

## Credential Precedence

Model credentials resolve in this order:

1. The current process environment takes precedence over values loaded from the model profile's `env_file`.
2. The variable named by `provider_url_env` takes precedence over the profile's literal `provider_url`.
3. The variable named by `api_key_env` takes precedence over `api_key_default`.

Use environment variable names in committed YAML, not secret values. Leave `env_file: null` for a portable profile. When `env_file` is set, the resolver parses it in pure Python (`parse_env_file()`, including during offline planning) as `KEY=VALUE` / `export KEY=VALUE` assignment data with comments, single/double quotes, and simple `$VAR`/`${VAR}` expansion—it never invokes a shell or executes commands or `$(...)`/backtick substitutions. Offline resolution can proceed without a key; successful planning does not prove authentication or quota availability. Use model preflight for that check; it calls the provider.

## Output Paths

Output directory precedence is:

1. CLI `--output` chooses the exact directory.
2. Otherwise recipe `output_dir` (or `output.dir`) chooses it.
3. Otherwise the root comes from CLI `--output-root`, then recipe `output_root` (or `output.root`), then runtime `work_dirs`, then `work_dirs`.

Consequently, `--output-root` does not override an explicit recipe `output_dir`. Relative output paths resolve from the workspace root. Exact directory templates support `{name}`, `{benchmark}`, `{model}`, `{protocol}`, and `{timestamp}`. Use a new output directory for an ablation and `./exp resume <run_id>` to continue an existing run.

## Trajectory Archival

`trajectory_store` mappings merge recursively from runtime settings to recipe settings, with lists replaced. Enabling online ATIF output requires `dynamic_worklist`; see [Trajectory Store](trajectory-store.md) for archive settings and prerequisites.

## Validate the Resolved Plan

```bash
./exp plan configs/experiments/libero/deepseek_libero_managed_demo.yaml
```

Inspect `units_count`, `repeats`, `total_planned_episodes`, `concurrency`, `gpus`, `output_dir_preview`, and `harness`. For the unchanged recipe above, expect one unit, one repeat and one planned episode. Check `packages_verified` and `package_warning`: planning reports package verification failures as warnings, so exit status zero alone does not establish a working simulator or overlay. Run the benchmark doctor before launch.

The harness hash identifies resolved harness semantics and selected frozen prompt/skill assets. It does not by itself identify the taskset, model weights, scheduler settings, or software environment. Preserve those alongside the hash when sharing a run; see [Evaluation Setting](evaluation-setting.md).
