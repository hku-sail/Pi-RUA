# One Config, One Harness

This tutorial builds one named robot-agent configuration: a model, a baseline protocol, an additional resident prompt, a selected set of on-demand skills, tool options, observation settings, and episode limits. One experiment YAML is the entry point for planning and launching that composition.

**One config does not mean one self-contained file.** The recipe references reusable benchmark, taskset, protocol, model, and context files. The resolver combines them, and preparation freezes the resolved harness and selected assets for that run. Python tool implementations and simulator services remain code; YAML selects and configures capabilities that have been implemented and registered.

![Pi-RUA One Config, One Harness Workflow](../assets/workflow-one-config.svg)

Complete [Installation](../getting-started/installation.md) first. The tutorial uses managed LIBERO and one task on GPU `0`. Planning and asset checks are local; doctor needs the simulator/GPU, and preflight/launch make real model calls. The prompt and skill below demonstrate composition, not a validated performance improvement.

## 1. Create the Assets and the Entry Config

Run from the repository root. These commands create tutorial files; use different destination names if you already have assets with these names, and update the YAML paths accordingly.

```bash
mkdir -p context/prompts context/skills/evidence-check configs/experiments/libero
cp docs/_examples/context/prompts/task_evidence.md context/prompts/task_evidence.md
cp docs/_examples/context/skills/evidence-check/SKILL.md context/skills/evidence-check/SKILL.md
cp docs/_examples/configs/one_config_harness.yaml configs/experiments/libero/my_harness.yaml
```

The prompt is resident guidance included with the baseline system prompt:

<!-- example-source: docs/_examples/context/prompts/task_evidence.md -->
```markdown title="context/prompts/task_evidence.md"
# Task evidence

Before acting, identify the visible target and the observation supporting that choice.
After an action, compare the new observation with the intended effect. If the effect
is ambiguous, obtain another observation before repeating the action. Do not infer
task completion from a successful tool return alone.
```

The skill is an on-demand procedure. Creating the file alone does not select it:

<!-- example-source: docs/_examples/context/skills/evidence-check/SKILL.md -->
```markdown title="context/skills/evidence-check/SKILL.md"
---
name: evidence-check
description: Use when an action's visible effect is ambiguous or before claiming completion.
---

# Evidence check

1. State the intended visible change using the task instruction.
2. Read a fresh observation with an available observation tool.
3. Compare the observed state with the intended change. If evidence is missing,
   request another view using the tools actually available in this episode.
4. Continue only when the next action is justified. Report uncertainty when the
   observation cannot establish the outcome; do not invent hidden object state.
```

This is the complete experiment entry point, not a fragment to append to another YAML document:

<!-- example-source: docs/_examples/configs/one_config_harness.yaml -->
```yaml title="configs/experiments/libero/my_harness.yaml"
name: libero_evidence_harness
benchmark: libero_managed
taskset: libero/demo_goal7
protocol: direct_rgb_compact_v2
model: deepseek_official

harness_overrides:
  agent:
    backend: codex
    sdk_tools:
      mode: mcp_only
      allow_capabilities: []
  prompts:
    system_files:
      - context/prompts/general/manipulation_v1.md
      - context/prompts/task_evidence.md
  skills:
    enabled: true
    disclosure_mode: mcp_unified
    auto_filter_by_capabilities: true
    select:
      - rgb-grounding
      - grasp-geometry
      - evidence-check
  mcp_tools:
    crop_zoom: true
    locate:
      enabled: true
      methods: [triangulate]
      sam3: false
    move:
      max_steps_per_call: 16
  sensors:
    image_size: 320
    depth: false
  execution:
    context_policy: identity
    max_turns: 30
    episode_timeout_s: 600

execution:
  repeats: 1
  concurrency: 1
  gpus: [0]
  max_retries_per_job: 0
```

`prompts.system_files` and `skills.select` replace the baseline lists. The example deliberately keeps the baseline operational prompt and selects only three skills. All other protocol fields remain inherited; changing one tool option does not discard the other tools.

The top-level `execution` controls the batch. `harness_overrides.execution` controls each agent episode. One planned episode can make many model calls; a turn/time limit is not a dollar budget.

## 2. Check the Resolved Composition

```bash
./exp plan configs/experiments/libero/my_harness.yaml
```

Inspect these actual plan fields:

| Field | Expected for this example |
| --- | --- |
| `total_planned_episodes`, `concurrency` | Both `1` |
| `harness.backend`, `harness.sdk_tools_mode` | `codex`, `mcp_only` |
| `harness.prompts.frozen_core_file` | `core:manipulation_common_core.md` (inherited from `direct_rgb_compact_v2`) |
| `harness.prompts.frozen_system_files` | `prompt:0:manipulation_v1.md`, `prompt:1:task_evidence.md`, in that order |
| `harness.skills.selected_skills` | `rgb-grounding`, `grasp-geometry`, `evidence-check` |
| `harness.declared_mcp_tools` | Includes `crop_zoom`, `locate`, and `move` |
| `harness.sensors.image_size` | `320` |
| `harness.execution` | `context_policy: identity`, `max_turns: 30`, `episode_timeout_s: 600` |
| `harness.harness_sha256` | A fingerprint of the resolved harness and selected asset contents |

`harness.skills.capability_filtering` and `harness.runtime_environment_capabilities` can be `pending_runtime_probe`: plan selection does not prove runtime availability. Also inspect `packages_verified` and `package_warning`; plan can exit successfully while reporting missing runtime dependencies.

The plan summarizes tool names rather than every option. Inspect `resolved_harness.json` after preparation/launch for the resolved tool option values, including `move.max_steps_per_call: 16`.

<a id="7-launch-verify-and-compare"></a>

## 3. Launch, Verify, and Compare

Run the unchanged tutorial recipe with its selected model:

```bash
./exp env doctor libero --gpu 0 --image-size 320
export DEEPSEEK_API_KEY="<your-api-key>"
./exp preflight --model deepseek_official
./exp launch configs/experiments/libero/my_harness.yaml --bg
./exp dashboard --port 8768 --readonly
```

Preserve the run ID printed by launch. Check both levels of evidence:

1. **Prepared selection:** run-level `resolved_harness.json` and `frozen_assets/` contain the resolved settings and selected contents.
2. **Actual session:** episode-session `effective_tools.json`, `effective_skills.json`, and `effective_harness.json` show the runtime surface. Inspect filtered skills and their reasons, and the trace/model exchanges for actual tool calls and skill reads. These records require startup to reach the audit stage; planning alone does not create them.

Once this first run is complete, create an ablation: either extend the baseline recipe with single-level inheritance to override one dimension without duplicating the full YAML (see [Experiment Recipe Inheritance (extends:)](experiment-config.md#experiment-recipe-inheritance-extends)), or copy the recipe to a new file, change its `name` and one setting, then launch a new run. Use `./exp compare <baseline_run_id> <ablation_run_id>` and inspect task/seed pairing. Editing source assets does not update a running or resumed run: `resume` retains the original frozen setup. Use a new launch to evaluate edits.

## Customize the Working Harness

The sections below are optional. Start from the working recipe above, change one aspect at a time, then plan and launch a new variant.

<a id="3-change-the-model-through-this-same-config"></a>

### Change the Model

For an existing configured provider, change only `model` in `my_harness.yaml`, then inspect the new plan and preflight that profile. A model profile selects the API endpoint and model; `agent.backend` selects the planner runtime (`codex`, `claude_code`, or `pi_agent`, or `auto` to resolve from the model profile). They are different choices. This example explicitly selects `codex`; switching `agent.backend` to `pi_agent` (`@earendil-works/pi-coding-agent` CLI via RPC over the OpenAI Responses `ProviderGateway`, recording traces under `pi_agent_responses/`) or `claude_code` (Messages API) keeps the same prompts, skills, MCP tools, sensors, and verifier while adapting backend-specific options and provider/context-policy compatibility:

- **`agent.pi_agent` options:** `thinking_level` (`inherit` | `off` | `minimal` | `low` | `medium` | `high` | `xhigh` | `max`), `binary`, `startup_timeout_s`, `mcp_timeout_s`, and `auto_compaction`.
- **Native tools & skills on `pi_agent`:** `agent.sdk_tools` controls Pi Agent's native builtins (`read`, `bash`, `edit`, `write`, `grep`, `find`, `ls`; default `mcp_only` disables all builtins). With `skills.disclosure_mode: native_sdk` and native `read` authorized, eligible skills mount under `scratch/.agents/skills`.
- **Context policies:** `pi_agent` supports `identity` and `sliding_window` (`memory` is `codex`-only).
- **Runtime prerequisites:** `codex` and `claude_code` ship bundled with the planner install; `pi_agent` additionally requires Node.js `>=22.19.0` and `npm install -g @earendil-works/pi-coding-agent` (see [Agent Runtimes](../getting-started/installation.md#agent-runtimes)).

For a new endpoint, follow the complete [model profile walkthrough](models.md#3-writing-a-custom-model-profile), then set `model` in this same `my_harness.yaml` recipe to the new profile's file stem. Use that profile's credentials and preflight before launching. Keep the taskset and other harness settings fixed for a model-only comparison.

<a id="4-change-prompts-skills-or-existing-tools"></a>

### Change Prompts, Skills, or Existing Tools

Edit the existing `harness_overrides` mapping; do not append a second mapping with the same key.

- **Add another resident prompt:** create its Markdown file and add its workspace-relative path to the full `prompts.system_files` list, in the desired order. To replace or clear the protocol's inherited domain core, set `prompts.core_file` to a workspace-relative path or `null`; for a short inline reminder appended after `system_files`, set `prompts.hint`.
- **Add another skill:** create `context/skills/<name>/SKILL.md` and add its directory name to the full `skills.select` list. The agent is offered the skill; selection does not force it to read or follow it.
- **Disable skills for an ablation:** set `skills.enabled: false`. Merely leaving out `skills.select` inherits the baseline selection.
- **Toggle an existing tool:** set `mcp_tools.crop_zoom: false`, or change `mcp_tools.move.max_steps_per_call`. A skill describing a tool does not register that tool.
- **Change context policy:** set `execution.context_policy` inside `harness_overrides` and configure the selected policy's required options. Do not confuse this with the outer scheduler.

Run plan after each edit. Changes to selected prompt/skill contents or resolved harness options affect the fingerprint; the hash alone is not a fingerprint of the model, taskset or full software environment. See [Skills & Prompts](skills-and-prompts.md) for authoring and runtime filtering, and [Experiment YAML Reference](experiment-config.md) for list replacement and inheritance rules.

<a id="5-promote-the-composition-to-a-reusable-protocol"></a>

### Promote the Composition to a Reusable Protocol

Keep a one-off ablation in `harness_overrides` (or a thin child recipe using [`extends:`](experiment-config.md#experiment-recipe-inheritance-extends)). When several experiments should share the same composition, put it in `configs/protocols/` and select it with the recipe's `protocol` field. A protocol contains harness policy fields, not the outer experiment's benchmark/taskset/model/scheduling selectors.

Copy the baseline protocol:

```bash
cp configs/protocols/direct_rgb_compact_v2.yaml configs/protocols/my_evidence.yaml
```

In `my_evidence.yaml`, keep `schema_version: 2`, change `name` to `my_evidence`, and apply the tutorial recipe's `harness_overrides` fields directly at the protocol root. Merge mapping fields into the copied baseline; replace list fields intentionally. For example, `harness_overrides.prompts` becomes root-level `prompts` in the protocol, not a nested `harness_overrides` key.

In the experiment set `protocol: my_evidence`. Remove fields you moved from its `harness_overrides`, but retain an explicit `harness_overrides.execution.context_policy: identity` in the recipe. A leftover override still wins over the new protocol and can hide a protocol edit.

Plan again and compare prompts, selected skills, tools, sensors and episode settings. Changing the protocol's `name` can itself change the harness hash; compare the resolved fields rather than expecting hash equality across a rename. Promoting a protocol does not require rebuilding Python packages.

<a id="6-add-a-new-executable-tool-or-planner"></a>

### Add a New Executable Tool or Planner

YAML cannot implement a new tool. Add its argument model and handler, register its configuration, compose its provider in compatible environment sessions, and test it before selecting it under `harness_overrides.mcp_tools`. The complete [tool extension workflow](extending.md#2-define-and-exercise-an-embodied-tool) distinguishes schema registration from runtime provider composition. An unknown name or an uncomposed provider cannot be fixed by writing a prompt asking the model to call it.

After changes to `src/pi_rua/` or `tools/exp_runner/`, rebuild the Thin Overlay before a new run. Pure config, prompt, and skill edits need no rebuild. A new planner SDK adapter is a separate code extension under `runtime/agents/`; see [Add a Planner](../concepts/development.md#add-a-planner). Composing a new harness with existing capabilities normally needs no new planner adapter.

## Troubleshooting the Composition

| Symptom | Check |
| --- | --- |
| My new prompt has no effect | Is its path in `prompts.core_file` or `prompts.system_files` (or inline text in `prompts.hint`)? Did replacing `system_files` remove another prompt? Is this a new run rather than a resumed one? Inspect frozen content and the recorded model input. |
| Skill absent from the model's catalog | Check `enabled`, `select`, disclosure mode, frontmatter, and `effective_skills.json` filtering reasons. Selected does not mean capability-compatible. |
| Tool unknown in YAML | Use a registered name and valid option schema; a decorator alone does not register configurable options. |
| Tool selected but unavailable at runtime | Verify provider composition, environment capabilities, backend tool policy, the rebuilt overlay, and startup audit output. |
| Protocol change seems ignored | Remove stale recipe overrides and inspect resolved fields; mappings merge and lists replace. |
| Model changed but hash did not | The harness hash does not identify the full model configuration; preserve model/run provenance separately. |

## Validate the Tutorial Locally

With the [development environment](../../CONTRIBUTING.md#1-development-environment-setup) installed, run:

```bash
uv run --no-sync python -m pytest tests/docs/test_one_config_harness.py
```

These tests copy the tutorial assets into a temporary workspace, resolve the recipe, freeze its contents, check skill eligibility with synthetic capabilities, verify that source edits leave an existing frozen run unchanged, and check promotion to a protocol. They do not contact a provider or run a simulator.

For artifact and comparison boundaries, see [Reproducibility](reproducibility.md).
