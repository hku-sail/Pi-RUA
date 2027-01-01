

<h1 align="center">Pi-RUA</h1>

**π (Policy) · Robot-Use Agent** — **One Config, One Harness** to evaluate vision-language agents across swappable runtimes on embodied manipulation and navigation.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
[![Docs](https://img.shields.io/badge/docs-online-c85a32.svg)](https://hku-sail.github.io/Pi-RUA/)
![Benchmarks: 10](https://img.shields.io/badge/benchmarks-10%20environments-2a6f4e.svg)

[One Config, One Harness](#one-config-one-harness) · [Real-World Demo](#real-world-demo) · [Benchmarks](#supported-benchmarks) · [Results](#evaluation-results) · [Quick Start](#quick-start) · [Dashboard](#dashboard) · [i2rt](docs/i2rt/index.md) · [Docs](#documentation)

![Pi-RUA overview: One Config, One Harness — compiling one YAML recipe into a frozen policy across Codex, Claude Code, Pi Agent, 10 benchmarks, and physical robots](docs/assets/pi-rua-teaser.webp)

## One Config, One Harness

> $$
> \pi = \text{Harness}(\text{Model},\ \text{Prompts},\ \text{Skills},\ \text{Tools},\ \text{Runtime})
> $$

Every evaluation composes four reusable YAML axes and compiles into **one schema-validated, frozen robot harness** — runnable across **Codex**, **Claude Code**, and **Pi Agent** with zero glue code:

![Pi-RUA workflow: One Config to Harness, ./exp launch, and Live Dashboard & ATIF Export](docs/assets/workflow-readme-light.svg)

```yaml
# Example recipe (see configs/experiments/libero/deepseek_libero_managed_demo.yaml)
name: deepseek_libero_managed_demo
benchmark: libero_managed            # Isolated simulator runtime & cameras
taskset: libero/demo_goal7           # Tasks, seeds & initial states
protocol: direct_rgb_compact_v2      # Prompts, skills, MCP tools & sensors
model: deepseek_official             # Provider adapter, endpoint & credentials
harness_overrides:                   # Override runtime, prompts, skills, or tools in YAML
  agent:
    backend: auto                    # auto | codex | claude_code | pi_agent
    sdk_tools: { mode: mcp_only }    # mcp_only | allowlist | unrestricted
  prompts:
    core_file: context/prompts/domains/manipulation_common_core.md
    system_files: [context/prompts/general/manipulation_v1.md]
  skills: { disclosure_mode: mcp_unified, select: [rgb-grounding, grasp-geometry] }
  mcp_tools: { capture_scene: true, locate: { enabled: true }, move: { max_steps_per_call: 32 } }
  execution: { context_policy: identity }
execution: { repeats: 1, concurrency: 1, gpus: [0] }
```

- **System Prompts (**`prompts`**)** — compose Markdown fragments from `context/prompts/`, frozen per run into `effective_prompt.md`.
- **On-Demand Skills (**`skills`**)** — load `SKILL.md` playbooks from `context/skills/` via `read_skill`, auto-filtered by runtime capabilities.
- **Tools & Sandbox (**`mcp_tools` **·** `sdk_tools`**)** — toggle robot MCP tools while isolating built-in CLI tools (`mcp_only`), or add custom `@tool` providers ([Extending](docs/guides/extending.md#2-define-and-exercise-an-embodied-tool)).
- **Swappable Runtimes (**`harness_sha256`**)** — run the same frozen harness on **Codex**, **Claude Code**, or **Pi Agent** with no rebuild ([One Config, One Harness](docs/guides/one-config-one-harness.md) · [Skills & Prompts](docs/guides/skills-and-prompts.md)).

## Real-World Demo

![Real-world bimanual manipulation demo powered by DeepSeek (8x speed, head and dual-wrist RGB views)](docs/assets/demo-ds-realworld.webp)  
**Real-World Deployment (DeepSeek, 8× speed)** — pick-and-place on a physical bimanual robot using head and dual-wrist RGB cameras.

## Supported Benchmarks

| ![LIBERO tabletop manipulation](docs/assets/benchmarks/libero.webp)          | ![RoboTwin 2.0 bimanual manipulation](docs/assets/benchmarks/robotwin.webp) | ![RoboCasa kitchen manipulation](docs/assets/benchmarks/robocasa.webp)          | ![RoboDojo tabletop manipulation](docs/assets/benchmarks/robodojo.webp)     | ![Habitat 3D indoor navigation](docs/assets/benchmarks/habitat.webp)      |
| :--------------------------------------------------------------------------: | :-------------------------------------------------------------------------: | :-----------------------------------------------------------------------------: | :-------------------------------------------------------------------------: | :-----------------------------------------------------------------------: |
| **[LIBERO](docs/guides/benchmarks/libero.md)** Franka tabletop · +Plus / PRO | **[RoboTwin 2.0](docs/guides/benchmarks/robotwin.md)** Dual-arm SAPIEN 3    | **[RoboCasa](docs/guides/benchmarks/robocasa-calvin.md)** Kitchen mobile manip. | **[RoboDojo](docs/guides/benchmarks/robodojo-robolab.md)** MuJoCo + RoboLab | **[Habitat VLN](docs/guides/benchmarks/habitat.md)** 3D indoor navigation |

Also supports **LIBERO-Plus**, **LIBERO-PRO**, **CALVIN**, **ManiSkill 3**, and **RoboLab** — see the full [Benchmarks & Capability Matrix](docs/guides/benchmarks/index.md).

## Evaluation Results

Success rates (`SR`, 100% valid `294/294` episodes) across five core benchmarks from the [evaluation matrix](docs/guides/evaluation-setting.md#2-primary-evaluation-matrix-294-episodes) under zero privileged inputs (RGB + proprioception only, `mcp_only` tool isolation):

| Model / Runtime | LIBERO (40) | LIBERO-PRO (80) | RoboCasa (24) | RoboTwin 2.0 (50) | Habitat R2R-CE (100) | Macro Avg | Micro Avg (294) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DeepSeek** (`deepseek-flash`, Codex) | 57.5% | 45.0% | 54.2% | 38.0% | 44.0% | 47.7% | 45.9% |
| **DeepSeek** (`deepseek-flash`, Pi Agent) | 55.0% | 38.8% | 50.0% | 42.0% | 48.0% | 46.8% | 45.6% |
| **DeepSeek 1214** (`deepseek-flash`, Codex) | **82.5%** | **71.3%** | 70.8% | 54.0% | 52.0% | 66.1% | 63.3% |
| **GPT-6.1sol** (Codex) | 72.5% | 58.8% | **75.0%** | **72.0%** | **73.0%** | **70.2%** | **69.0%** |

Manipulation benchmarks use `direct_rgb_compact_v2`; Habitat R2R-CE uses `vln_rgb_guided_v2`. Macro Avg weights the 5 benchmarks equally; Micro Avg weights all 294 episodes equally (`135/294`, `134/294`, `186/294`, and `203/294`).

> **RoboCasa** · GPT-6.1sol completed **18/24** episodes on [24 atomic tasks](configs/tasksets/robocasa/atomic_24.yaml), one seed each. The separate RoboCasa365 agent benchmark includes 18 atomic and 32 composite tasks. [![External RoboCasa365 reference for agents on 50 kitchen tasks](https://img.shields.io/badge/RoboCasa365%20reference-50%20tasks-2E626E)](https://physicalysis.com/rankings/agents/kitchens#chart "View the results on Physicalysis")
## Quick Start

### Install with an Agent (Recommended)

Send this prompt to Codex, Claude Code, Cursor, or any coding agent that can run local commands:

> Help me install Pi-RUA from `<repo-url>` (or this local checkout). Read `README.md` and `docs/INSTALL_AGENT.md` first. Preserve any existing `configs/runtime.local.yaml`, `work_dirs/`, and running sessions. Set up the planner workspace with `uv`, run `./exp rebuild --allow-legacy-base`, and verify offline with `./exp plan`. If an NVIDIA GPU is available on Linux, also install and verify LIBERO with `./exp env install libero` and `./exp env doctor`. Do not call paid model APIs unless I ask. Report the verified versions, check results, and next steps when done.

See the [Agent Install Guide](docs/INSTALL_AGENT.md) for detailed rules, optional components, and cleanup.

### 1. Preview offline (no GPU or API key)

Install the planner environment expected by `configs/runtime.example.yaml` and dry-run the recipe above:

```bash
uv venv .venvs/libero-local/planner --python 3.11
uv pip install --python .venvs/libero-local/planner/bin/python \
  -e . -e tools/exp_runner -e tools/viewer -e tools/traj_store

./exp plan configs/experiments/libero/deepseek_libero_managed_demo.yaml
```

`./exp` falls back to `configs/runtime.example.yaml` until you customize host paths (`cp configs/runtime.example.yaml configs/runtime.local.yaml`). `codex` and `claude_code` ship bundled with the planner install; `pi_agent` additionally uses `@earendil-works/pi-coding-agent` on Node.js `>=22.19.0` (see [Agent Runtimes](docs/getting-started/installation.md#agent-runtimes)).

### 2. Launch and inspect on a GPU host (Linux + NVIDIA GPU)

Complete [Installation](docs/getting-started/installation.md) (`./exp rebuild --allow-legacy-base` and `./exp env install libero`), verify the simulator and credentials, then launch:

```bash
./exp env doctor libero --gpu 0 --image-size 320
export DEEPSEEK_API_KEY="<your-api-key>"
./exp preflight --model deepseek_official

./exp launch configs/experiments/libero/deepseek_libero_managed_demo.yaml --bg
./exp dashboard --port 8768 --readonly
```

Archive completed runs into Parquet and export SFT datasets (`openai_messages`, `ms_swift`, or `atif_dir`) with `./exp traj` — see [First Evaluation](docs/getting-started/quickstart.md) and [Trajectory Store](docs/guides/trajectory-store.md).



## Dashboard & Trace Viewer

| ![Pi-RUA Experiments Hub Dashboard](docs/assets/viewer/dashboard-hub.png) | ![Pi-RUA Batch Monitor showing an archived 40-task LIBERO run](docs/assets/viewer/dashboard-monitor.png) | ![Pi-RUA Trace Viewer episode replay showing dual-camera RGB views, end-effector telemetry, and MCP tool timeline](docs/assets/viewer/episode-detail-hero.png) |
| :-----------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| **Experiments Hub** Multi-benchmark runs, progress, pass rates, and cost  | **Batch Monitor** Suite pass rates, cache hit rate, dual-cam preview, and retry builder                  | **Trace Viewer** Synchronized external & wrist RGB, end-effector telemetry, and MCP tool timeline                                                              |

## Documentation

Read the online documentation at **[hku-sail.github.io/Pi-RUA](https://hku-sail.github.io/Pi-RUA/)**, browse the guides directly under [`docs/`](docs/index.md), or run `uv run --group docs mkdocs serve` locally for the full MkDocs site (including auto-generated CLI and schema references):

| What you want to do                             | Recommended guides                                                                                                                                                                                                                                                  |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Install & run your first task**               | [Getting Started](docs/getting-started/index.md) · [Agent Install Guide](docs/INSTALL_AGENT.md) · [Installation](docs/getting-started/installation.md) · [First Evaluation](docs/getting-started/quickstart.md) · [Troubleshooting](docs/guides/troubleshooting.md) |
| **Customize recipes, models, prompts & skills** | [One Config, One Harness](docs/guides/one-config-one-harness.md) · [Experiment YAML &](docs/guides/experiment-config.md) `extends:` · [Model Providers](docs/guides/models.md) · [Skills & Prompts](docs/guides/skills-and-prompts.md)                              |
| **Deploy i2rt YAM dual arms with the server-side Station Console** | [i2rt Overview](docs/i2rt/index.md) · [Architecture & Control](docs/i2rt/architecture.md) · [Station Setup](docs/i2rt/station-setup.md) · [Panel Operations](docs/i2rt/operations.md) · [Troubleshooting](docs/i2rt/troubleshooting.md) |
| **Run batches, compare & inspect traces**       | [Batch Experiments](docs/guides/experiments.md) · [Evaluation Setting](docs/guides/evaluation-setting.md) · [Dashboard & Trace Viewer](docs/guides/viewer-and-trajectories.md) · [Reproducibility](docs/guides/reproducibility.md)                                  |
| **Export trajectories, extend & contribute**    | [Trajectory Store](docs/guides/trajectory-store.md) · [5-Layer Architecture](docs/concepts/architecture.md) · [Extension Recipes](docs/guides/extending.md) · [Contributing](CONTRIBUTING.md)                                                                       |

## Acknowledgments

Pi-RUA builds upon the foundational robot-use agent harness and runtime design of **[uni-robot-agent](https://github.com/Open-RUA/uni-robot-agent)**. We thank its authors and contributors for open-sourcing the core architecture and environment integrations.

## Contributors

**Contributors:** Rui Yang, Xuankun Yang, Junyi Li, Tianhe Ren  
**Supervised by:** Yanwei Li and Hengshuang Zhao  

If you have any questions, please feel free to send an email to [rayyang0116@connect.hku.hk](mailto:rayyang0116@connect.hku.hk).

## License

Released under the [MIT License](LICENSE). External simulators, models, and benchmark assets retain their respective licenses. See [Changelog](CHANGELOG.md) for release history.
