# Benchmarks & Capability Matrix

Start with [managed LIBERO](libero.md) for the shortest setup path. Use the guides below to prepare other environments.

For Pi-RUA's standard 294-episode evaluation protocol and full task catalogs, see **[Evaluation Setting](../evaluation-setting.md)**.

---

## Setup Status and Validation Scope

Setup paths describe the available integrations. Run doctor on your target host before evaluation; see [Reproducibility](../reproducibility.md) for the evidence to retain when sharing results.

| Tier | Integration | Setup path | First-run boundary |
| --- | --- | --- | --- |
| **Tier 1 (Managed)** | [LIBERO](libero.md) | Managed runtime and checked-in single-task recipe | Recommended first run; requires assets and EGL |
| **Tier 1 (Managed)** | [LIBERO-Plus / PRO](libero.md) | Managed runtimes | PRO perturbation assets require additional preparation |
| **Tier 2 (Managed / Docker)** | [RoboCasa](robocasa-calvin.md) | Managed local runtime or Docker | Select the matching launch backend; begin with a small taskset |
| **Tier 2 (Managed / Docker)** | [CALVIN](robocasa-calvin.md) | Managed local runtime or Docker | Create the documented chain recipe; camera sizes differ |
| **Tier 2 (Managed / Docker)** | [ManiSkill 3](maniskill.md) | Managed package recipe; shipped benchmark uses a legacy worker layout | Create a managed benchmark config before launching |
| **Tier 2 (Docker Compose)** | [RoboDojo](robodojo-robolab.md#set-up-robodojo-from-a-fresh-checkout) | Repository Dockerfile + Compose + asset downloader + doctor | Image build and target-GPU validation pending; environment service only |
| **Tier 3 (Manual / Licensed)** | [Habitat R2R-CE](habitat.md) | Managed Python runtime plus user-supplied scenes | Licensed MP3D scenes are required before doctor |
| **Tier 3 (Manual / Licensed)** | [RoboTwin 2.0](robotwin.md) | Manually prepared native runtime | Build CuRobo, download assets, and register the runtime |
| **Tier 3 (External Runtime / Adapter)** | [RoboLab](robodojo-robolab.md#robolab-droid-integration-robolab) | External `EnvironmentService` (`env_url`), or adopt an externally prepared RoboLab/IsaacLab Python via packaged `robolab` deployment adapter | Native RoboLab/IsaacLab provisioning remains external; no checked-in batch recipe; validate on target GPU host |

## Benchmark Capability Matrix

Generated from `configs/benchmarks/*.yaml`; these are declared capabilities, not hardware validation results.

| Benchmark Config | Integration | Backend / Env Ref | Cameras | Native Verify | Description |
| --- | --- | --- | --- | --- | --- |
| `calvin` | `calvin` | env: `calvin`, `local_venv`, docker: `robot-gpt/calvin:latest` | `rgb_static`, `rgb_gripper` | `true` | CALVIN LH-MTLC 5-subtask sequential chains via isolated PyBullet runtime |
| `libero` | `libero` | custom `native_python` | `agentview`, `robot0_eye_in_hand` | `true` | Native LIBERO simulation with MuJoCo EGL headless rendering (zero robouse dependency) |
| `libero_managed` (`libero`) | `libero` | env: `libero`, `local_venv` | `agentview`, `robot0_eye_in_hand` | `true` | Native LIBERO through the managed runtime installed by ./exp env install libero |
| `libero_plus` | `libero_plus` | env: `libero_plus`, `local_venv` | `agentview`, `robot0_eye_in_hand` | `true` | LIBERO-Plus official perturbations via isolated robosuite 1.4.0 runtime |
| `libero_pro` | `libero_pro` | env: `libero_pro`, `local_venv` | `agentview`, `robot0_eye_in_hand` | `true` | LIBERO-PRO official perturbation suites via isolated robosuite 1.4.0 runtime |
| `maniskill_gpu` | `robouse` (`maniskill_gpu`) | custom `native_python` | `scene`, `front` | `true` | ManiSkill 3 GPU (SAPIEN 3 + PhysX/Vulkan) via RoboUse worker bridge |
| `r2r_ce` | `habitat` | env: `r2r_ce`, `local_venv` | `ego` | `false` | R2R-CE continuous navigation in headless Habitat-Sim |
| `r2r_ce_train` | `habitat` | env: `r2r_ce`, `local_venv` | `ego` | `false` | R2R-CE continuous navigation (official train split across 60 leak-free rebuilt MP3D train scenes) in headless Habitat-Sim |
| `robocasa` | `robocasa` | env: `robocasa`, `local_venv` | `robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand` | `true` | RoboCasa multi-view kitchen manipulation via native single-process robosuite 1.5.2 runtime |
| `robodojo` | `robodojo` | env: `robodojo`, `local_venv` | `head`, `left_wrist`, `right_wrist` | `false` | RoboDojo frozen-layout dual-arm manipulation in Isaac Sim |
| `robotwin` | `robotwin` | custom `native_python` | _simulator-defined_ | `false` | RoboTwin 2.0 dual-arm (aloha-agilex) native integration |
| `robotwin_train_clean` | `robotwin` | custom `native_python` | _simulator-defined_ | `false` | RoboTwin 2.0 dual-arm (aloha-agilex) training data collection — demo_clean, seen instructions, non-strict seed fallback |
| `robotwin_train_randomized` | `robotwin` | custom `native_python` | _simulator-defined_ | `false` | RoboTwin 2.0 dual-arm (aloha-agilex) training data collection — demo_randomized, seen instructions, non-strict seed fallback |

---

## Universal Health Check Workflow

For integrations with a registered runtime, the local doctor checks imports, assets, rendering, applicable calibration metadata, stepping, and cleanup without calling a model. Complete the integration-specific setup first:

```bash
./exp env list
./exp env doctor <benchmark_env> --gpu 0
```

A successful doctor exits with status `0` and reports `"passed": true`. Inspect skipped checks as well as failures. Use `--report-path` to save the report and `--keep-artifacts` to retain logs. Doctor verifies basic environment execution; task success is measured separately during evaluation.
