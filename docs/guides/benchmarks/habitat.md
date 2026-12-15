# Habitat VLN (R2R-CE)

Evaluate vision-language navigation agents on **R2R-CE** in headless **Habitat-Sim** through `./exp` (`configs/benchmarks/r2r_ce.yaml`).

---

## Architecture Highlights

Unlike manipulation benchmarks that compose `GripperTools`, `habitat` declares empty `arms` and composes **`NavigationTools`** (`observe`, `step`) over the same typed `EnvironmentService` contract:

- **Benchmark config**: `configs/benchmarks/r2r_ce.yaml` (`integration: habitat`, `env_ref: r2r_ce`)
- **Protocols**: `configs/protocols/vln_rgb_minimal.yaml` (minimal baseline) and `configs/protocols/vln_rgb_guided_v2.yaml` (guided closed-loop VLN with post-step RGB, pure-RGB visual feedback, and event-routed skills)
- **Camera**: Single egocentric view (`ego`)
- **Default split**: `rand100` (configurable via `extra_cli_args`)

---

## Protocols, Navigation Options & On-Demand Skills

### `vln_rgb_minimal` vs `vln_rgb_guided_v2`

- **`vln_rgb_minimal`** (`configs/protocols/vln_rgb_minimal.yaml`): Minimal RGB baseline (`mcp_tools.navigation: true`, `skills.enabled: false`, domain core prompt only). Each `step()` sequence requires a separate `observe()` call to inspect the updated view.
- **`vln_rgb_guided_v2`** (`configs/protocols/vln_rgb_guided_v2.yaml`): Guided closed-loop protocol combining post-step RGB attachment, pure-RGB stagnation and turn-oscillation feedback, the concise VLN operational playbook, event-routed on-demand `nav-*` skills, and a bounded image sliding window for long-horizon episodes.

### Structured `mcp_tools.navigation` Options

In addition to a bare boolean (`mcp_tools.navigation: true`), `mcp_tools.navigation` supports structured pure-RGB options (no privileged simulator pose, depth, or collision flags):

- **`observe_after_step`**: Automatically attaches the updated post-step `ego` RGB frame to `step()` responses (except after `STOP` or budget exhaustion), avoiding redundant `observe()` turns.
- **`visual_progress`**: Enables pure-RGB frame-difference stagnation tracking (`visual_progress: "stagnant"` / `"moved"`) and in-place turn-oscillation detection (`turn_oscillation`).
- **`stagnant_mae_threshold`**: Mean absolute RGB pixel-difference threshold used to classify forward stagnation.

See the auto-generated [Configuration Schema Reference](../../reference/config-schema.md) for the full `mcp_tools.navigation` options schema, defaults, and validation constraints.

### Layered Prompts & Event-Routed VLN Skills

- **Domain core (`prompts.core_file`)**: Both protocols bind `context/prompts/domains/vln_common_core.md` as the shared navigation contract.
- **Operational playbook (`prompts.system_files`)**: `vln_rgb_guided_v2` layers `context/prompts/general/vln_guided_v2.md` on top of the domain core to cover macro-action chunking, indoor 3D visual priors, endpoint depth calibration, and failure dispatch (see [Skills & Prompts](../skills-and-prompts.md) for prompt layering and provenance).
- **Event-routed `nav-*` skills (`skills.event_routing: true`)**: Whenever `skills.enabled: true`, `habitat` mounts `SkillTools` (`read_skill`). Enabling `skills.event_routing: true` activates navigation skill routing so `step()` emits `suggested_skill` hints on repeated stagnation or turn oscillation, letting the agent load focused playbooks on demand from `context/skills/` (`nav-obstacle-and-doorway-recovery`, `nav-disorientation-reset`, `nav-staircase-navigation`, and `nav-stop-check`).

---

## Prerequisites and Scene Access

Complete [workspace installation](../../getting-started/installation.md). The managed runtime uses a Python 3.11 Linux `x86_64` Habitat-Sim wheel and requires an NVIDIA GPU with working headless EGL. Installing the Python runtime does **not** supply licensed Matterport3D scenes.

Obtain the scenes through the dataset's authorized access process and prepare the layout expected by the installed `embodiedscore-envs` package. `EMBODIEDSCORE_SCENE_ROOT` points to the directory containing `mp3d/`; the selected episode's scene and navigation assets must be present. The doctor uses episode `7` by default, so its scene must also be available.

## 1. Install, Configure Scenes, and Verify

```bash
./exp env install r2r_ce
export EMBODIEDSCORE_SCENE_ROOT="/absolute/path/to/scene-root"
mkdir -p work_dirs/habitat-install-check
./exp env doctor r2r_ce --gpu 0 \
  --report-path work_dirs/habitat-install-check/doctor.json
```

Set the scene root **before** running doctor. Continue when the command exits with status `0` and the report contains `"passed": true`. On failure, re-run with `--keep-artifacts` and inspect the asset, rendering, or service step that failed.

For experiment launches, also update `native_env.EMBODIEDSCORE_SCENE_ROOT` in `configs/benchmarks/r2r_ce.yaml` to the same path. The shipped config specifies a workspace-relative scene location, and its environment settings are applied to the launched process; do not assume a shell export alone replaces them. Likewise, remove or update `native_env.HABITAT_EGL_DIR` if you use standard host EGL drivers rather than that optional NVIDIA library bundle.

## 2. Plan and Launch One Episode

The checked-in debug recipe runs one episode. It currently selects GPU `1`; change `execution.gpus` to `[0]` for a single-GPU host before planning:

```bash
./exp plan configs/experiments/vln/deepseek_r2r_ce_debug1_identity.yaml
./exp launch configs/experiments/vln/deepseek_r2r_ce_debug1_identity.yaml --bg
./exp dashboard --port 8768
```

Configure [model credentials](../models.md) first. The model run can incur API charges. Check that the plan contains one episode and the intended GPU. A passing doctor and an episode that finishes are infrastructure checks; navigation success is a separate result.

## Evaluation and Limits

For the full 100-episode `OpenNav-100` (`r2r_ce/open_nav_100`) protocol and episode catalog, see [Evaluation Setting](../evaluation-setting.md). The larger recipe is `configs/experiments/vln/deepseek_r2r_ce_open_nav_100_identity.yaml`; inspect its GPU and concurrency settings before launch. Navigation reports include SR, SPL, and NE. This integration exposes monocular RGB and navigation actions, rather than the arm motion and multi-view calibration assumptions of manipulation benchmarks.
