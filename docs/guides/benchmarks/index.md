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

<!-- AUTO-GEN:BENCHMARK_MATRIX -->

---

## Universal Health Check Workflow

For integrations with a registered runtime, the local doctor checks imports, assets, rendering, applicable calibration metadata, stepping, and cleanup without calling a model. Complete the integration-specific setup first:

```bash
./exp env list
./exp env doctor <benchmark_env> --gpu 0
```

A successful doctor exits with status `0` and reports `"passed": true`. Inspect skipped checks as well as failures. Use `--report-path` to save the report and `--keep-artifacts` to retain logs. Doctor verifies basic environment execution; task success is measured separately during evaluation.
