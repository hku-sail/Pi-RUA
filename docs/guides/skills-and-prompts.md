# Skills & Prompts: Author, Select, and Verify

Prompts and skills change robot-agent behavior through the experiment YAML. A file in `context/` becomes active only when the resolved configuration selects it. Edits need no `./exp rebuild`, but they apply to a **newly prepared run**, not to an active or resumed run's frozen assets.

Use a system prompt fragment for a short rule that should always be present. Use a skill for a focused procedure that the model can read when needed. Neither creates a new executable tool; adding tool behavior requires the [extension workflow](extending.md).

!!! tip "How this page relates to other config guides"
    This page is the deep dive on **prompt layering, provenance, and skill authoring**. If you want a single end-to-end walkthrough of a complete YAML recipe first, start with [One Config, One Harness](one-config-one-harness.md).

## Prompt Layering, Fields & Provenance

The `prompts` section of a Harness v2 protocol (`configs/protocols/*.yaml`) or experiment override (`harness_overrides.prompts`) controls three orthogonal fields (see the auto-generated [`PromptsPolicy`](../reference/config-schema.md) schema):

| Field | Type | Merge / Override Semantics | Role in Assembled System Prompt |
| --- | --- | --- | --- |
| `prompts.core_file` | `string \| null` | **Scalar inheritance**: inherited from the protocol when omitted; set to a workspace-relative/absolute path to replace, or `null` to clear | Domain-level baseline guidance (`layer="domain_core"`), frozen as `frozen_assets/prompts/core_<name>` and previewed as `prompts.frozen_core_file` |
| `prompts.system_files` | `list[string]` | **Wholesale list replacement**: overriding `system_files` in `harness_overrides` replaces the protocol's list completely (without dropping `core_file`) | Ordered resident strategy/robot fragments (`layer="user_system_file"`), frozen as `frozen_assets/prompts/00_<name>`, `01_<name>`, ... and previewed as `prompts.frozen_system_files` |
| `prompts.hint` | `string \| null` | **Scalar inheritance**: inherited when omitted; set to a short string or `null` | Short inline guidance appended to the end of the system prompt after `system_files` (`layer="user_hint"`), preserving each episode's native task instruction (`prompt.user`) |

At episode startup, `assemble_prompt()` composes the system prompt in deterministic layer order:

```mermaid
flowchart LR
    L1["1. adapter_facts<br/>env & hardware"] --> L2["2. tool_contract<br/>mounted tools + skills"]
    L2 --> L3["3. runtime_mechanics<br/>scheduling & return mode"]
    L3 --> L4["4. domain_core<br/>prompts.core_file"]
    L4 --> L5["5. user_system_file<br/>prompts.system_files"]
    L5 --> L6["6. user_hint<br/>prompts.hint"]
    L6 --> L7["7. conditional<br/>optional runtime sections"]
```

1. **`adapter_facts`** — Environment description JSON and immutable hardware/coordinate-frame facts from the active integration adapter.
2. **`tool_contract`** — Prompt contributions from currently mounted tool providers (including `<available_skills>` when `skills.enabled: true` in `mcp_unified` mode).
3. **`runtime_mechanics`** — Domain-agnostic tool-calling, scheduling, and return-mode contracts (`tool_calling.md`, `resource_*.md`, `return_*.md`).
4. **`domain_core`** — Frozen `prompts.core_file` (when set).
5. **`user_system_file`** — Frozen `prompts.system_files` in declared order.
6. **`user_hint`** — Inline `prompts.hint` text (when non-empty).
7. **Conditional runtime sections** — `skill_writing`, `observation_profile`, and `storage_access` (only when enabled by policy).

Every episode persists the full rendered prompt to `effective_prompt.md` and records per-section provenance (`role`, `layer`, `source`, `chars`, `sha256`) under `provenance.prompt_sections` in `effective_harness.json`.

### Built-In Prompt Assets (`context/prompts/`)

| File | Scope | Purpose |
| --- | --- | --- |
| `domains/manipulation_common_core.md` | `core_file` (manipulation protocols) | Shared manipulation contract: observation grounding, physical feedback verification, `no_execution` / `execution_uncertain` semantics, and verified task completion |
| `domains/vln_common_core.md` | `core_file` (VLN protocols, e.g. `vln_rgb_minimal`, `vln_rgb_guided_v2`) | Navigation-specific contract: milestone-based batching, obstacle/doorway stagnation recovery, and `step(actions=[0])` as the sole permanent stop action |
| `general/manipulation_v1.md` | `system_files` (default manipulation protocols) | Concise embodied manipulation operational baseline (grasp verification, motion profile tiering, calibrated RGB grounding, failure dispatch) |
| `general/manipulation_v2.md` | `system_files` (`direct_rgb_compact_v4`) | Updated manipulation operational baseline aligned with `locate(method="project")`, cross-snapshot stereo, proactive joint-limit awareness, and event-routed skills |
| `general/vln_guided_v2.md` | `system_files` (`vln_rgb_guided_v2`) | Concise VLN operational playbook covering post-step RGB loop, macro-action chunking, indoor 3D visual priors, endpoint depth calibration, and failure dispatch |
| `robots/arx_x5_robodojo.md` | `system_files` (RoboDojo ARX X5) | Unified ARX X5 RoboDojo operational guidance (`step=0` pose retention and native `link6` return posture, frame/kinematic discipline, dual-arm/wrist coordination, press/goal verification) |
| `robots/aloha_agilex_robotwin.md` | `system_files` (RoboTwin Aloha-AgileX) | Aloha-AgileX RoboTwin hardware/workspace invariants (zero phantom TCP offset, in-place home reorientation, `empty_floor` trap, bimanual handover, goal geometry) |
| `legacy/*.md` | `system_files` (archived `r1` ablations) | Historical ablation fragments (`target_identity_check.md`, `ground_contact_and_destination.md`, `preview_correspondence.md`) kept for older `r1` recipes |

Directory convention when adding new prompts under `context/prompts/`:

- **`domains/`** — Domain-wide contracts referenced by `prompts.core_file` (shared across protocols in the same task family, such as manipulation or VLN).
- **`general/`** — Cross-robot operational baselines referenced by `prompts.system_files` (reusable strategies independent of a single robot embodiment).
- **`robots/`** — Embodiment- and simulator-specific hardware/kinematic invariants referenced by `prompts.system_files` (always layered *after* the general baseline).
- **`legacy/`** — Archived historical fragments preserved only so older recipes remain reproducible; avoid adding new active prompts here.
- **Local experiment fragments** — Short-lived custom rules for an experiment or tutorial (like `context/prompts/task_evidence.md` below) can live at the `context/prompts/` root or in a dedicated subfolder until promoted into one of the canonical directories above.

All paths are resolved relative to the workspace root (absolute paths are also supported, and `harness_sha256` normalizes asset paths so moving the workspace preserves the fingerprint).

## 1. Author a Resident Prompt Fragment

Create `context/prompts/task_evidence.md`:

<!-- example-source: docs/_examples/context/prompts/task_evidence.md -->
```markdown title="context/prompts/task_evidence.md"
# Task evidence

Before acting, identify the visible target and the observation supporting that choice.
After an action, compare the new observation with the intended effect. If the effect
is ambiguous, obtain another observation before repeating the action. Do not infer
task completion from a successful tool return alone.
```

The fragment is plain UTF-8 Markdown, without skill frontmatter. It is appended to the assembled system prompt in the order listed in `prompts.system_files`, after the integration facts, runtime mechanics, and protocol `prompts.core_file`. Keep task-independent operational conventions in the baseline prompt; use this fragment to express the behavior being tested.

Copy the baseline recipe to a new experiment file:

```bash
cp configs/experiments/libero/deepseek_libero_managed_demo.yaml \
  configs/experiments/libero/evidence_check.yaml
```

Set its `name` to `libero_evidence_check`. Add the following under its **existing** `harness_overrides` mapping, retaining the existing `execution.context_policy: identity`:

```yaml
harness_overrides:
  prompts:
    # Inherits core_file: context/prompts/domains/manipulation_common_core.md from protocol
    # (set core_file: null to run a zero-core ablation, or point to a custom file)
    system_files:
      - context/prompts/general/manipulation_v1.md
      - context/prompts/task_evidence.md
    # Optional short inline rule appended after system_files:
    # hint: "Verify object clearance visually before committing to placement."
  execution:
    context_policy: identity
```

Do not create two `harness_overrides` keys. Dictionaries merge recursively with the selected protocol, but **lists replace inherited lists**. Listing only `task_evidence.md` would remove `general/manipulation_v1.md` from `prompts.system_files`, while leaving the protocol's scalar `prompts.core_file` and built-in integration/runtime layers intact.

Paths are resolved relative to the workspace root, not the experiment file's directory. Absolute paths are supported, but workspace-relative paths make the experiment easier to share.

## 2. Author an On-Demand Skill

Create the directory `context/skills/evidence-check/` and save this as its `SKILL.md`:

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

The directory name and frontmatter `name` must match. Use lowercase letters, digits, hyphens, or underscores, with a lowercase letter or digit first. Supply a nonempty `description`: this is the trigger text shown to the model before it reads the full procedure. Both manipulation integrations and `habitat` mount `SkillTools` (`read_skill`) when `skills.enabled: true`.

The example has no special capability requirements. For a skill that does, add optional `metadata.requires` frontmatter, such as `metadata: {requires: [calibrated_pose]}`. These are actual prerequisites, not desired tools or benchmark names. Supported capability tags are:

| Tag | Runtime meaning |
| --- | --- |
| `calibrated_pose` | Camera extrinsics are available, with compatibility fallback to the calibration flag |
| `depth` | Depth observations are available |
| `bimanual` | The environment exposes at least two arms |
| `sam3` | The runtime has a SAM3 perception service |
| `metric_opening` | The environment exposes metric gripper opening calibration (`gripper_opening_models`) |
| `file_tools` | The agent backend policy permits file reading and shell execution (absent in `mcp_only` mode) |
| `epipolar` | The session exposes `locate(method="epipolar")` |
| `project` | The session exposes `locate(method="project")` |

A triangulation procedure can declare `requires: [calibrated_pose]`; unknown tags are errors. When `auto_filter_by_capabilities: true`, the runtime withholds skills whose requirements are not met. Declaring a capability does not enable that sensor, service, or tool.

The example has no reference files. For longer material, optionally add Markdown files under `references/` and refer to them from `SKILL.md`, for example `references/placement-checks.md`. Individual `references/*.md` files may also declare YAML frontmatter `metadata.requires` tags; when `auto_filter_by_capabilities: true`, references whose requirements are not met are excluded from both the MCP `read_skill` allowlist and the materialized `native_sdk` mount tree (without hiding the parent skill itself). The frozen skill bundle contains **`SKILL.md` and `references/**/*.md` only**. Arbitrary scripts, images, and other sibling files are not included by this mechanism. Referenced Markdown files must exist within the skill directory; symlink escapes are rejected.

## 3. Activate the Skill in the Same Experiment

Add `skills` alongside `prompts` under the same `harness_overrides`. To preserve the current `direct_rgb_compact_v2` baseline and add one skill, use:

```yaml
harness_overrides:
  prompts:
    system_files:
      - context/prompts/general/manipulation_v1.md
      - context/prompts/task_evidence.md
  skills:
    enabled: true
    root: context/skills
    disclosure_mode: mcp_unified
    auto_filter_by_capabilities: true
    select:
      - evidence-driven-gripper
      - rgb-grounding
      - pose-targeting
      - grasp-geometry
      - held-object-geometry
      - placement-and-engagement
      - contact-effect
      - motion-recovery
      - evidence-check
  execution:
    context_policy: identity
```

`skills.select` also **replaces** the inherited list. `select: [evidence-check]` deliberately selects only that skill; it does not append to the protocol. Recheck the protocol's list when rebasing an experiment onto a different protocol version.

Selection rules:

- A bare name such as `evidence-check` resolves strictly under `skills.root`; it never falls back to another workspace directory.
- A directory path such as `context/skills/evidence-check` is resolved relative to the workspace root. Explicit external directory paths are supported; use unique final directory names and share the source with the experiment.
- `select: all` discovers immediate child directories containing `SKILL.md`, in sorted order, excluding names beginning with `.` or `_`. Adding another directory then changes later runs' selection; explicit lists are easier to control for comparisons.
- `select: []` selects no skills. `enabled: false` disables skill discovery and skill tools.

With `mcp_unified`, the model sees names, descriptions, and logical paths in `<available_skills>`. It can then call:

```json
{"path": "evidence-check"}
```

as the arguments to `read_skill`. `evidence-check/SKILL.md` is equivalent. A reference is read with its catalog path, such as `evidence-check/references/placement-checks.md`, after that file has been added and frozen. These calls read guidance and do not advance physics.

Making a skill available does not force the model to read it. If the behavior must always be present, put a concise rule in a selected system fragment. Use the trace to determine whether an on-demand skill was actually read.

## 4. Check Selection Before Spending Model Tokens

```bash
./exp plan configs/experiments/libero/evidence_check.yaml
```

Inspect the harness section of the plan:

- `prompts.frozen_core_file` should contain `core:manipulation_common_core.md` (unless cleared with `core_file: null`).
- `prompts.frozen_system_files` should contain `prompt:0:manipulation_v1.md` and `prompt:1:task_evidence.md`.
- `skills.selected_skills` should contain `evidence-check` alongside the baseline skills.
- `skills.capability_filtering` should say `pending_runtime_probe` when filtering is enabled.
- `harness_sha256` identifies the resolved harness and frozen asset manifest. Editing a selected prompt or skill changes this fingerprint when the next plan is generated.

Planning resolves and copies selected assets into a temporary bundle to compute the preview. It does not persist the final run bundle, probe GPU capabilities, or guarantee that skill frontmatter and reference mentions pass runtime catalog validation. Frontmatter parsing and capability filtering occur when the runtime constructs the skill catalog. A passing plan therefore establishes selection and file freezing, not that a skill will be available or used in the episode.

For CPU-only authoring checks, tests can call `SkillCatalog.from_frozen_bundle` with an explicitly supplied capability set after freezing a temporary bundle. Such a fixture checks metadata and references, but its synthetic capability set is not hardware evidence. See [Development Boundaries](../concepts/development.md) for the validation workflow.

## 5. Launch and Verify Actual Runtime Behavior

After configuring model credentials, run:

```bash
./exp launch configs/experiments/libero/evidence_check.yaml --bg
./exp dashboard --port 8768
```

Use the run location printed by the CLI and the episode's trace to inspect these artifacts. The first two are run-level assets; the remaining files belong to each episode session or attempt:

| Artifact | What to verify |
| --- | --- |
| `resolved_harness.json` | Selected configuration, asset manifest, and `harness_sha256` |
| `frozen_assets/prompts/` and `frozen_assets/skills/` | Exact prompt and skill bytes used by the prepared run |
| `effective_prompt.md` | The domain core, prompt fragments, and optional hint are present; in MCP mode eligible skills are listed in `<available_skills>` |
| `effective_skills.json` | `effective_skills` lists eligible entries; `filtered_out` explains missing-capability exclusions |
| `effective_harness.json` | `effective_skills`, `filtered_out_skills`, observed `capabilities`, `provenance.prompt_sections`, and effective prompt fingerprint |
| `effective_tools.json` | `read_skill` is among the exposed MCP tools in MCP disclosure mode |
| Episode tool-call trace | A successful `read_skill` call shows that the model actually loaded the skill |

The assembled prompt records what the harness supplied. Provider adapters and context policies may transform later model requests; inspect recorded exchanges when checking the exact request sent to a provider. To evaluate the behavioral change, compare task outcomes and observations, not only prompt presence or a successful skill read.

## 6. Iterate Without Changing Existing Runs

Edit the source prompt or skill, then plan and launch a new experiment variant. Give variants distinct names and inspect their output locations before launch. Prompt, skill, and YAML-only edits do not require rebuilding engine wheels.

A prepared run uses its `frozen_assets/`; editing `context/` does not update those copies. `./exp resume <run_id>` continues with the existing frozen configuration and assets. It does not refresh the prompt or skills from the workspace. To test revised guidance, prepare a new run rather than editing frozen artifacts or resuming the old run.

To isolate effects, compare a baseline, a prompt-only variant, and a skill-only variant using the same taskset, seeds, model, and other harness settings. Adding both at once tests their combined effect.

## Troubleshooting Selection and Disclosure

| Symptom | Check and next action |
| --- | --- |
| New file has no effect | Confirm it appears in `prompts.core_file`, `prompts.system_files`, or `skills.select`; files are not activated just by creating them |
| A baseline prompt or skill disappeared | The override replaced a list; include every baseline entry that should remain (note `prompts.core_file` is inherited separately from `system_files`) |
| `Selected skill ... not found` | Check `skills.root`, directory spelling, and workspace-relative path resolution |
| Plan passes but startup rejects the skill | Check frontmatter delimiters, matching `name`, nonempty `description`, supported `metadata.requires`, and referenced Markdown files |
| Selected skill is missing at runtime | Inspect `effective_skills.json` and actual capability tags; do not disable filtering to conceal a missing prerequisite |
| Skill is visible but never read | Improve its trigger description or use a resident prompt fragment for an always-needed rule; inspect actual tool calls |
| `read_skill` is absent | Check `skills.enabled`, disclosure mode, and whether the selected integration composes the skill provider |
| Resumed run uses old guidance | Expected: resume reuses frozen assets. Launch a new variant |
| Reference cannot be read | Use the logical `<skill>/references/<file>.md` path from the frozen catalog; absolute paths and `..` are forbidden |

## Other Disclosure Modes and Runtime Notes

`native_sdk` is the alternative to `mcp_unified`. It mounts only eligible frozen skills into the backend's skill directory (`scratch/.agents/skills` for `codex` and `pi_agent`, or `scratch/.claude/skills` for `claude_code`), verified by `strict_startup_audit`, and does not expose MCP `read_skill`. The backend must allow native skill/file reading (for example, `read` on `pi_agent`, `Skill` + `Read` on `claude_code`, or shell/file read on `codex`); the default `mcp_only` SDK policy is incompatible. Keep `mcp_unified` for the workflow above. `legacy_list` is not a supported disclosure mode.

Optional `skills.writing: true` in MCP mode exposes `write_skill`. It writes UTF-8 Markdown to the episode attempt's isolated `skill_overlay/`, never to the repository or frozen base skills. Reads can resolve an updated overlay note during that attempt. These notes are not automatically promoted into future runs or shared across attempts; curate useful content into a source skill explicitly before selecting it in a new run. Native SDK disclosure with skill writing is rejected by the current resolver.
